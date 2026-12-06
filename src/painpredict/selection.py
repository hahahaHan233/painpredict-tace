"""Selection-inclusive validation for the four-variable TACE pain model.

The locked four predictors were originally derived from the same 356-record
cohort that was later used for cross-validation. This module repeats predictor
screening inside each outer training partition, so the outer validation rows
do not contribute to the choice of predictors.

The outer split, inner split and penalty grid match the development analysis.
Preprocessing matches that pipeline: IQR capping, median imputation with
missing indicators, standardization, and reference-coded categoricals.
``modeling.py`` is not modified; this module supplies its own preprocessor
because the packaged model pipeline only accepts the four numeric predictors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .modeling import IQRCapper, RANDOM_STATE

GROUP = "record_id"
CATEGORICAL_COLUMNS = (
    "Gender",
    "LiverFunctionGrade",
    "Hypertension",
    "Diabetes",
    "PreviousSurgeryHistory",
    "GoodMentalStatus",
)


def make_candidate_preprocessor(features):
    """Match the development preprocessor for the 24 screened candidates."""

    features = list(features)
    categorical = [column for column in features if column in CATEGORICAL_COLUMNS]
    numeric = [column for column in features if column not in categorical]
    transformers = []
    if numeric:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        ("cap", IQRCapper()),
                        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "encode",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop="first"),
                        ),
                    ]
                ),
                categorical,
            )
        )
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


# The 24 pre-outcome candidates in the formal feature-set table (set "full").
CANDIDATES = (
    "Pre_PainScore",
    "Age",
    "Gender",
    "LiverFunctionGrade",
    "Hypertension",
    "Diabetes",
    "D-dimer",
    "Fibrinogen_CLAUSS",
    "ThrombinTime",
    "INR",
    "APTT",
    "TotalProtein",
    "Albumin",
    "ALT",
    "AST",
    "ALP",
    "GGT",
    "TotalBilirubin",
    "TotalBileAcid",
    "AFP",
    "PIVKA_II",
    "WBC",
    "NeutrophilCount",
    "EmbolicAgent_Epirubicin",
)
CORE4 = ("Pre_PainScore", "D-dimer", "AFP", "Albumin")
FALLBACK = ("Pre_PainScore",)
# Same eight values as classifier_search.
C_GRID = np.logspace(-3, 2, 8)
OUTER_FOLDS = 5
INNER_FOLDS = 4
_COEF_TOLERANCE = 1e-10


@dataclass(frozen=True)
class SelectionRule:
    """Frequency threshold applied to outer-training L1 bootstrap fits."""

    name: str
    threshold: float
    ineligible: tuple[str, ...] = ()
    fallback: tuple[str, ...] = FALLBACK


PRIMARY_RULE = SelectionRule("inclusive_primary", 0.70, ("Hypertension", "Diabetes"))
RULES = (
    PRIMARY_RULE,
    SelectionRule("inclusive_threshold_0.60", 0.60, ("Hypertension", "Diabetes")),
    SelectionRule("inclusive_threshold_0.80", 0.80, ("Hypertension", "Diabetes")),
    SelectionRule("inclusive_no_eligibility_exclusion", 0.70, ()),
)


@dataclass
class InclusiveResult:
    predictions: dict[str, pd.DataFrame]
    folds: pd.DataFrame
    frequencies: pd.DataFrame


def original_feature(name: str, candidates: tuple[str, ...] | list[str]) -> str:
    """Map a transformed column name back to its source predictor."""

    cleaned = str(name).replace("missingindicator_", "")
    exact = [feature for feature in candidates if cleaned == feature]
    if exact:
        return exact[0]
    matches = [feature for feature in candidates if cleaned.startswith(feature + "_")]
    return max(matches, key=len) if matches else cleaned


def iter_outer_splits(y: np.ndarray, repeats: int, seed: int = RANDOM_STATE):
    """Yield the same outer partitions as ``repeated_nested_oof``."""

    y = np.asarray(y)
    placeholder = np.zeros(len(y))
    for repeat in range(repeats):
        outer = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=seed + repeat)
        for fold, (train, test) in enumerate(outer.split(placeholder, y), start=1):
            yield repeat, fold, train, test


def _inner_seed(seed: int, repeat: int, fold: int) -> int:
    # repeat is zero-based here only when called directly. The outer loop in
    # repeated_nested_oof uses `for repeat in range(repeats)` and then
    # `random_state=RANDOM_STATE + repeat * 31 + fold` with fold starting at 1.
    return seed + repeat * 31 + fold


def _pipeline(features: tuple[str, ...] | list[str], kind: str, C: float) -> Pipeline:
    if kind == "l1":
        model = LogisticRegression(
            penalty="l1", solver="liblinear", C=float(C), max_iter=20_000, random_state=RANDOM_STATE
        )
    elif kind == "ridge":
        model = LogisticRegression(
            penalty="l2", solver="lbfgs", C=float(C), max_iter=20_000, random_state=RANDOM_STATE
        )
    else:
        raise ValueError(f"Unknown estimator kind: {kind}")
    return Pipeline([("preprocess", make_candidate_preprocessor(features)), ("model", model)])


def _mean_neg_log_loss(x: pd.DataFrame, y: np.ndarray, features, kind: str, C: float, splits) -> float:
    losses = []
    for train, test in splits:
        if np.unique(y[train]).size < 2:
            continue
        model = _pipeline(features, kind, C)
        model.fit(x.iloc[train], y[train])
        probability = model.predict_proba(x.iloc[test])
        losses.append(log_loss(y[test], probability, labels=[0, 1]))
    if not losses:
        return -np.inf
    return -float(np.mean(losses))


def tune_c(
    x: pd.DataFrame,
    y: np.ndarray,
    features: tuple[str, ...] | list[str],
    *,
    kind: str,
    inner_seed: int,
    n_splits: int = INNER_FOLDS,
) -> float:
    """Choose C by mean inner-fold log loss. Ties keep the smaller C."""

    y = np.asarray(y, dtype=int)
    x = x.loc[:, list(features)].reset_index(drop=True)
    if np.unique(y).size < 2:
        raise ValueError("Tuning data contains a single class.")
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=inner_seed)
    try:
        splits = list(splitter.split(x, y))
    except ValueError as exc:
        raise ValueError("Not enough events for inner cross-validation.") from exc
    best_c, best_score = float(C_GRID[0]), -np.inf
    for C in C_GRID:
        score = _mean_neg_log_loss(x, y, features, kind, float(C), splits)
        if score > best_score:
            best_score = score
            best_c = float(C)
    return best_c


def _l1_selected_features(x: pd.DataFrame, y: np.ndarray, features: tuple[str, ...], C: float, positions: np.ndarray):
    """Fit one L1 model on a bootstrap draw and return the selected source predictors."""

    try:
        sample_y = np.asarray(y, dtype=int)[positions]
        if np.unique(sample_y).size < 2:
            return "skip"
        sample_x = x.iloc[np.asarray(positions)].reset_index(drop=True)
        model = _pipeline(features, "l1", C)
        model.fit(sample_x, sample_y)
        names = model.named_steps["preprocess"].get_feature_names_out()
        coefficients = np.asarray(model.named_steps["model"].coef_).reshape(-1)
        selected = set()
        allowed = set(features)
        for name, value in zip(names, coefficients):
            if abs(float(value)) <= _COEF_TOLERANCE:
                continue
            source = original_feature(str(name), features)
            if source not in allowed:
                raise RuntimeError(f"Unmapped model component: {name}")
            selected.add(source)
        return frozenset(selected)
    except RuntimeError:
        raise
    except Exception as exc:  # noqa: BLE001 - one unstable draw should not abort the screen
        return ("error", repr(exc))


def l1_stability(
    x: pd.DataFrame,
    y: np.ndarray,
    features: tuple[str, ...] = CANDIDATES,
    *,
    C: float,
    n_boot: int,
    seed: int,
    n_jobs: int = 1,
) -> tuple[pd.Series, int]:
    """Bootstrap L1 selection frequencies computed only from the rows in ``x``.

    Cross-validation callers must pass the outer training rows alone. This
    function never looks at any row that was not supplied.
    """

    y = np.asarray(y, dtype=int)
    x = x.loc[:, list(features)].reset_index(drop=True)
    if len(x) != len(y):
        raise ValueError("Predictors and outcome have different lengths.")
    rng = np.random.default_rng(seed)
    draws = [rng.choice(len(x), size=len(x), replace=True) for _ in range(n_boot)]
    if n_jobs == 1:
        results = [_l1_selected_features(x, y, features, C, draw) for draw in draws]
    else:
        results = Parallel(n_jobs=n_jobs, prefer="threads")(
            delayed(_l1_selected_features)(x, y, features, C, draw) for draw in draws
        )
    errors = [item[1] for item in results if isinstance(item, tuple) and item and item[0] == "error"]
    valid = [item for item in results if isinstance(item, frozenset)]
    if errors and len(errors) > max(1, 0.10 * n_boot):
        raise RuntimeError(f"{len(errors)} of {n_boot} bootstrap L1 fits failed. First error: {errors[0]}")
    if not valid:
        raise RuntimeError("No bootstrap sample contained both outcome classes.")
    frequency = pd.Series(0.0, index=list(features), dtype=float)
    for selected in valid:
        for feature in selected:
            frequency[feature] += 1
    frequency /= len(valid)
    frequency.index.name = "feature"
    return frequency, len(valid)


def select_features(
    frequency: pd.Series,
    features: tuple[str, ...] = CANDIDATES,
    *,
    threshold: float,
    ineligible: tuple[str, ...] = (),
    fallback: tuple[str, ...] = FALLBACK,
) -> tuple[tuple[str, ...], bool]:
    """Apply the prespecified frequency rule. Returns (features, used_fallback)."""

    blocked = set(ineligible)
    chosen = tuple(
        feature
        for feature in features
        if feature not in blocked and float(frequency[feature]) + 1e-12 >= threshold
    )
    if chosen:
        return chosen, False
    missing = [feature for feature in fallback if feature not in features]
    if missing:
        raise KeyError(f"Fallback predictors are not candidates: {missing}")
    return tuple(fallback), True


def fit_ridge(x: pd.DataFrame, y: np.ndarray, features: tuple[str, ...], C: float) -> Pipeline:
    model = _pipeline(features, "ridge", C)
    model.fit(x.loc[:, list(features)], np.asarray(y, dtype=int))
    return model


def _prediction_frame(row_id, groups, y_continuous, event, probability) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "row_id": np.asarray(row_id, dtype=int),
            GROUP: np.asarray(groups),
            "y": np.asarray(y_continuous, dtype=float),
            "event": np.asarray(event, dtype=int),
            "probability": np.asarray(probability, dtype=float),
            "regression_prediction": np.nan,
        }
    )


def _average_predictions(raw: pd.DataFrame) -> pd.DataFrame:
    return raw.groupby("row_id", as_index=False).agg(
        {GROUP: "first", "y": "first", "event": "first", "probability": "mean", "regression_prediction": "mean"}
    )


def _fit_rule_probability(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_test: pd.DataFrame,
    features: tuple[str, ...],
    inner_seed: int,
) -> tuple[np.ndarray, float]:
    C = tune_c(x_train, y_train, features, kind="ridge", inner_seed=inner_seed)
    model = fit_ridge(x_train, y_train, features, C)
    probability = model.predict_proba(x_test.loc[:, list(features)])[:, 1]
    return probability, C


def selection_inclusive_oof(
    frame: pd.DataFrame,
    y: np.ndarray,
    *,
    groups: np.ndarray | None = None,
    y_continuous: np.ndarray | None = None,
    candidates: tuple[str, ...] = CANDIDATES,
    rules: tuple[SelectionRule, ...] = RULES,
    repeats: int = 5,
    n_boot: int = 200,
    n_jobs: int = 1,
    seed: int = RANDOM_STATE,
    seed_offset: int = 0,
) -> InclusiveResult:
    """Outer cross-validation with L1 stability screening inside each training fold.

    ``frame`` index labels must be the analysis row positions. ``l1_stability``
    receives ``frame.iloc[train]`` only.
    """

    y = np.asarray(y, dtype=int)
    frame = frame.reset_index(drop=True)
    if len(frame) != len(y):
        raise ValueError("Frame and outcome have different lengths.")
    if groups is None:
        groups = np.arange(len(frame)).astype(str)
    if y_continuous is None:
        y_continuous = np.full(len(frame), np.nan)
    groups = np.asarray(groups)
    y_continuous = np.asarray(y_continuous, dtype=float)
    missing = [feature for feature in candidates if feature not in frame.columns]
    if missing:
        raise KeyError(f"Missing candidate columns: {missing}")

    raw_rows: dict[str, list[pd.DataFrame]] = {rule.name: [] for rule in rules}
    fold_rows = []
    frequency_rows = []
    for repeat, fold, train, test in iter_outer_splits(y, repeats, seed):
        if set(train).intersection(test):
            raise RuntimeError("Outer training and validation partitions overlap.")
        x_train = frame.iloc[train]
        y_train = y[train]
        if not np.array_equal(np.asarray(x_train.index, dtype=int), np.asarray(train, dtype=int)):
            raise RuntimeError("Training-row index is not the outer-split position. Refusing to screen.")
        inner_seed = _inner_seed(seed, repeat, fold)
        stability_seed = seed + seed_offset + 100003 * (repeat + 1) + 1009 * fold
        C_l1 = tune_c(x_train, y_train, candidates, kind="l1", inner_seed=inner_seed)
        frequency, n_valid = l1_stability(
            x_train, y_train, candidates, C=C_l1, n_boot=n_boot, seed=stability_seed, n_jobs=n_jobs
        )
        for feature, value in frequency.items():
            frequency_rows.append(
                {
                    "repeat": repeat + 1,
                    "fold": fold,
                    "feature": feature,
                    "bootstrap_frequency": float(value),
                    "n_boot_valid": n_valid,
                    "l1_C": C_l1,
                }
            )
        fitted: dict[tuple[str, ...], tuple[np.ndarray, float]] = {}
        for rule in rules:
            chosen, fallback = select_features(
                frequency, candidates, threshold=rule.threshold, ineligible=rule.ineligible, fallback=rule.fallback
            )
            if chosen not in fitted:
                fitted[chosen] = _fit_rule_probability(x_train, y_train, frame.iloc[test], chosen, inner_seed)
            probability, C_ridge = fitted[chosen]
            raw_rows[rule.name].append(
                _prediction_frame(test, groups[test], y_continuous[test], y[test], probability)
            )
            fold_rows.append(
                {
                    "rule": rule.name,
                    "repeat": repeat + 1,
                    "fold": fold,
                    "n_train": int(len(train)),
                    "n_validation": int(len(test)),
                    "index_overlap": 0,
                    "events_validation": int(y[test].sum()),
                    "n_boot_valid": n_valid,
                    "l1_C": C_l1,
                    "ridge_C": C_ridge,
                    "n_selected": len(chosen),
                    "selected_features": "; ".join(chosen),
                    "fallback_used": bool(fallback),
                    "matches_core_four": set(chosen) == set(CORE4),
                }
            )
        chosen_primary, _ = select_features(
            frequency,
            candidates,
            threshold=rules[0].threshold,
            ineligible=rules[0].ineligible,
            fallback=rules[0].fallback,
        )
        print(
            f"[selection] repeat {repeat + 1}/{repeats} fold {fold}: {'; '.join(chosen_primary)}",
            flush=True,
        )
    predictions = {name: _average_predictions(pd.concat(parts, ignore_index=True)) for name, parts in raw_rows.items()}
    return InclusiveResult(predictions, pd.DataFrame(fold_rows), pd.DataFrame(frequency_rows))


def fixed_feature_oof(
    frame: pd.DataFrame,
    y: np.ndarray,
    features: tuple[str, ...],
    *,
    groups: np.ndarray | None = None,
    y_continuous: np.ndarray | None = None,
    repeats: int = 5,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Ridge out-of-fold predictions for a predictor set that is not re-selected."""

    y = np.asarray(y, dtype=int)
    frame = frame.reset_index(drop=True)
    if groups is None:
        groups = frame[GROUP].to_numpy() if GROUP in frame.columns else np.arange(len(frame)).astype(str)
    if y_continuous is None:
        y_continuous = np.full(len(frame), np.nan)
    parts = []
    for repeat, fold, train, test in iter_outer_splits(y, repeats, seed):
        inner_seed = _inner_seed(seed, repeat, fold)
        probability, _ = _fit_rule_probability(frame.iloc[train], y[train], frame.iloc[test], features, inner_seed)
        parts.append(_prediction_frame(test, np.asarray(groups)[test], np.asarray(y_continuous)[test], y[test], probability))
    return _average_predictions(pd.concat(parts, ignore_index=True))


def _score_pair(event: np.ndarray, probability: np.ndarray) -> tuple[float, float]:
    if np.unique(event).size < 2:
        raise ValueError("Both outcome classes are required.")
    return float(roc_auc_score(event, probability)), float(brier_score_loss(event, probability))


def bootstrap_optimism(
    frame: pd.DataFrame,
    y: np.ndarray,
    *,
    rule: SelectionRule = PRIMARY_RULE,
    candidates: tuple[str, ...] = CANDIDATES,
    replicates: int = 200,
    resamples: int = 100,
    n_jobs: int = 1,
    seed: int = RANDOM_STATE,
) -> tuple[dict, pd.DataFrame]:
    """Harrell optimism correction with the selection step repeated inside each replicate.

    The apparent model is fit on the full sample. Each replicate draws a
    bootstrap sample, repeats stability screening and ridge fitting on that
    sample only, then scores both the bootstrap sample and the original sample.
    """

    y = np.asarray(y, dtype=int)
    frame = frame.reset_index(drop=True)
    apparent, apparent_features, _ = _fit_selected_procedure(
        frame, y, rule=rule, candidates=candidates, resamples=resamples, n_jobs=n_jobs, seed=seed + 17
    )
    apparent_probability = apparent.predict_proba(frame.loc[:, list(apparent_features)])[:, 1]
    apparent_auc, apparent_brier = _score_pair(y, apparent_probability)
    rows = []
    for replicate in range(replicates):
        rng = np.random.default_rng(seed + 700001 + replicate)
        positions = rng.choice(len(frame), size=len(frame), replace=True)
        try:
            model, features, _ = _fit_selected_procedure(
                frame.iloc[positions],
                y[positions],
                rule=rule,
                candidates=candidates,
                resamples=resamples,
                n_jobs=n_jobs,
                seed=seed + 800011 + replicate,
            )
            boot_probability = model.predict_proba(frame.iloc[positions].loc[:, list(features)])[:, 1]
            original_probability = model.predict_proba(frame.loc[:, list(features)])[:, 1]
            auc_boot, brier_boot = _score_pair(y[positions], boot_probability)
            auc_original, brier_original = _score_pair(y, original_probability)
        except (RuntimeError, ValueError) as exc:
            print(f"[optimism] replicate {replicate + 1} skipped: {exc}", flush=True)
            continue
        rows.append(
            {
                "replicate": replicate + 1,
                "auc_bootstrap": auc_boot,
                "auc_original": auc_original,
                "optimism_auc": auc_boot - auc_original,
                "brier_bootstrap": brier_boot,
                "brier_original": brier_original,
                "optimism_brier": brier_boot - brier_original,
                "n_selected": len(features),
                "selected_features": "; ".join(features),
            }
        )
        if (replicate + 1) % 10 == 0:
            print(f"[optimism] {replicate + 1}/{replicates} replicates", flush=True)
    replicates_table = pd.DataFrame(rows)
    if replicates_table.empty:
        raise RuntimeError("Every optimism replicate failed.")
    optimism_auc = replicates_table.optimism_auc.to_numpy()
    optimism_brier = replicates_table.optimism_brier.to_numpy()
    summary = {
        "rule": rule.name,
        "apparent_features": "; ".join(apparent_features),
        "apparent_auc": apparent_auc,
        "apparent_brier": apparent_brier,
        "optimism_auc": float(np.mean(optimism_auc)),
        "optimism_auc_p2.5": float(np.quantile(optimism_auc, 0.025)),
        "optimism_auc_p97.5": float(np.quantile(optimism_auc, 0.975)),
        "optimism_brier": float(np.mean(optimism_brier)),
        "optimism_brier_p2.5": float(np.quantile(optimism_brier, 0.025)),
        "optimism_brier_p97.5": float(np.quantile(optimism_brier, 0.975)),
        "corrected_auc": float(apparent_auc - np.mean(optimism_auc)),
        "corrected_brier": float(apparent_brier - np.mean(optimism_brier)),
        "n_replicates": int(len(replicates_table)),
        "resamples_per_replicate": resamples,
    }
    # Apparent performance is treated as fixed, so the interval reflects the
    # bootstrap distribution of the optimism estimate.
    summary["corrected_auc_ci_low"] = float(apparent_auc - summary["optimism_auc_p97.5"])
    summary["corrected_auc_ci_high"] = float(apparent_auc - summary["optimism_auc_p2.5"])
    summary["corrected_brier_ci_low"] = float(apparent_brier - summary["optimism_brier_p97.5"])
    summary["corrected_brier_ci_high"] = float(apparent_brier - summary["optimism_brier_p2.5"])
    return summary, replicates_table


def _fit_selected_procedure(
    frame: pd.DataFrame,
    y: np.ndarray,
    *,
    rule: SelectionRule,
    candidates: tuple[str, ...],
    resamples: int,
    n_jobs: int,
    seed: int,
) -> tuple[Pipeline, tuple[str, ...], bool]:
    y = np.asarray(y, dtype=int)
    work = frame.reset_index(drop=True)
    C_l1 = tune_c(work, y, candidates, kind="l1", inner_seed=seed)
    frequency, _ = l1_stability(
        work, y, candidates, C=C_l1, n_boot=resamples, seed=seed + 19, n_jobs=n_jobs
    )
    features, fallback = select_features(
        frequency, candidates, threshold=rule.threshold, ineligible=rule.ineligible, fallback=rule.fallback
    )
    C_ridge = tune_c(work, y, features, kind="ridge", inner_seed=seed + 1)
    return fit_ridge(work, y, features, C_ridge), features, fallback


def permutation_null(
    frame: pd.DataFrame,
    y: np.ndarray,
    *,
    rule: SelectionRule = PRIMARY_RULE,
    candidates: tuple[str, ...] = CANDIDATES,
    n_perm: int = 100,
    n_boot: int = 200,
    n_jobs: int = 1,
    seed: int = RANDOM_STATE,
    groups: np.ndarray | None = None,
) -> pd.DataFrame:
    """Null AUCs for leaky selection and for selection kept inside training folds.

    Each permutation shuffles the outcome once. Both procedures then use one
    repeat of the same five outer folds.
    """

    y = np.asarray(y, dtype=int)
    frame = frame.reset_index(drop=True)
    rows = []
    for permutation in range(n_perm):
        y_perm = np.random.default_rng(seed + 91000 + permutation).permutation(y)
        try:
            row_pair = _one_permutation(
                frame,
                y_perm,
                rule=rule,
                candidates=candidates,
                n_boot=n_boot,
                n_jobs=n_jobs,
                seed=seed,
                permutation=permutation,
                groups=groups,
            )
        except (RuntimeError, ValueError) as exc:
            print(f"[permutation] {permutation + 1} skipped: {exc}", flush=True)
            continue
        rows.extend(row_pair)
        print(
            f"[permutation] {permutation + 1}/{n_perm}: leaky AUC {row_pair[0]['auc']:.3f}, "
            f"inclusive AUC {row_pair[1]['auc']:.3f}",
            flush=True,
        )
    completed = len(rows) // 2
    if completed < int(0.9 * n_perm):
        raise RuntimeError(f"Only {completed} of {n_perm} permutations completed.")
    return pd.DataFrame(rows)


def _one_permutation(frame, y_perm, *, rule, candidates, n_boot, n_jobs, seed, permutation, groups):
    _, leaky_features, _ = _fit_selected_procedure(
        frame,
        y_perm,
        rule=rule,
        candidates=candidates,
        resamples=n_boot,
        n_jobs=n_jobs,
        seed=seed + 93000 + permutation,
    )
    leaky_pred = fixed_feature_oof(frame, y_perm, leaky_features, groups=groups, repeats=1, seed=seed)
    inclusive = selection_inclusive_oof(
        frame,
        y_perm,
        groups=groups,
        candidates=candidates,
        rules=(rule,),
        repeats=1,
        n_boot=n_boot,
        n_jobs=n_jobs,
        seed=seed,
        seed_offset=100000 * (permutation + 1),
    )
    inclusive_pred = inclusive.predictions[rule.name]
    leaky_auc, leaky_brier = _score_pair(leaky_pred.event.to_numpy(), leaky_pred.probability.to_numpy())
    inclusive_auc, inclusive_brier = _score_pair(inclusive_pred.event.to_numpy(), inclusive_pred.probability.to_numpy())
    return [
        {
            "permutation": permutation + 1,
            "procedure": "full_cohort_selection_then_cv",
            "auc": leaky_auc,
            "brier": leaky_brier,
            "n_selected": len(leaky_features),
            "selected_features": "; ".join(leaky_features),
        },
        {
            "permutation": permutation + 1,
            "procedure": "selection_inside_folds",
            "auc": inclusive_auc,
            "brier": inclusive_brier,
            "n_selected": float(inclusive.folds.n_selected.mean()),
            "selected_features": "",
        },
    ]


def make_demo_frame(n: int = 356, seed: int = 1, *, signal: bool = True) -> pd.DataFrame:
    """Synthetic table with the 24 candidate columns. Not clinical data.

    When ``signal`` is true, the outcome depends on the four locked predictors.
    When false, the outcome is independent of every column.
    """

    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "Pre_PainScore": rng.choice([0, 1, 2, 3], size=n, p=[0.80, 0.10, 0.07, 0.03]).astype(float),
            "Age": rng.normal(58, 11, n).clip(25, 85),
            "Gender": rng.choice(["Male", "Female"], size=n, p=[0.90, 0.10]),
            "LiverFunctionGrade": rng.choice(["A", "B"], size=n, p=[0.97, 0.03]),
            "Hypertension": rng.choice(["Yes", "No"], size=n),
            "Diabetes": rng.choice(["Yes", "No"], size=n, p=[0.27, 0.73]),
            "D-dimer": np.exp(rng.normal(np.log(226), 0.95, n)).clip(14, 5000),
            "Fibrinogen_CLAUSS": rng.normal(2.8, 0.9, n).clip(0.5, 6),
            "ThrombinTime": rng.normal(17, 2, n).clip(10, 30),
            "INR": rng.normal(1.05, 0.12, n).clip(0.8, 2),
            "APTT": rng.normal(32, 5, n).clip(20, 60),
            "TotalProtein": rng.normal(68, 7, n).clip(40, 90),
            "Albumin": rng.normal(39.5, 6, n).clip(24, 55),
            "ALT": np.exp(rng.normal(3.4, 0.7, n)),
            "AST": np.exp(rng.normal(3.6, 0.7, n)),
            "ALP": np.exp(rng.normal(4.6, 0.45, n)),
            "GGT": np.exp(rng.normal(4.4, 0.7, n)),
            "TotalBilirubin": np.exp(rng.normal(2.6, 0.5, n)),
            "TotalBileAcid": np.exp(rng.normal(2.2, 0.8, n)),
            "AFP": np.exp(rng.normal(np.log(5.2), 2.0, n)).clip(1, 60000),
            "PIVKA_II": np.exp(rng.normal(4.5, 1.4, n)),
            "WBC": rng.normal(5.5, 1.8, n).clip(1, 18),
            "NeutrophilCount": rng.normal(3.4, 1.4, n).clip(0.5, 15),
            "EmbolicAgent_Epirubicin": rng.choice([10, 20, 30, 40, 50], size=n).astype(float),
        }
    )
    for column, rate in (("D-dimer", 0.08), ("AFP", 0.06), ("Albumin", 0.01), ("PIVKA_II", 0.08)):
        frame.loc[rng.random(n) < rate, column] = np.nan
    if signal:
        pain = frame["Pre_PainScore"].to_numpy()
        albumin = frame["Albumin"].fillna(frame["Albumin"].median()).to_numpy()
        ddimer = np.log(frame["D-dimer"].fillna(frame["D-dimer"].median()).to_numpy())
        afp = np.log(frame["AFP"].fillna(frame["AFP"].median()).to_numpy())
        linear = -1.4 + 0.85 * pain + 0.35 * (ddimer - np.mean(ddimer)) + 0.15 * (afp - np.mean(afp))
        linear += -0.08 * (albumin - np.mean(albumin))
        risk = 1 / (1 + np.exp(-linear))
        event = rng.random(n) < risk
    else:
        event = rng.random(n) < 0.21
    nrs = np.where(event, rng.integers(4, 8, n), rng.integers(0, 4, n)).astype(float)
    frame["record_id"] = [f"S{i:04d}" for i in range(1, n + 1)]
    frame["nrs_24h"] = nrs
    frame["event"] = event.astype(int)
    return frame
