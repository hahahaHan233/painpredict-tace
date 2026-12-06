"""Run selection-inclusive validation on a cohort file or on synthetic data.

The development analysis derived its four predictors from the same patients
later used for cross-validation. This script repeats that screen inside each
outer training fold. Summary tables are written under ``--out``. Files that
contain one row per patient use ``_oof`` in the name so they are not committed.

Examples
--------
python scripts/run_selection_inclusive_validation.py --synthetic --experiments A --repeats 1 --n-boot 20
python scripts/run_selection_inclusive_validation.py --data cohort.csv --experiments A,B,C
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from painpredict.modeling import RANDOM_STATE  # noqa: E402
from painpredict.selection import (  # noqa: E402
    CANDIDATES,
    PRIMARY_RULE,
    RULES,
    bootstrap_optimism,
    make_demo_frame,
    permutation_null,
    selection_inclusive_oof,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="CSV with the 24 candidate columns and an outcome.")
    parser.add_argument("--synthetic", action="store_true", help="Run on a synthetic demo cohort.")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "selection_inclusive")
    parser.add_argument("--experiments", default="A,B,C")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--n-boot", type=int, default=200)
    parser.add_argument("--optimism-replicates", type=int, default=200)
    parser.add_argument("--optimism-resamples", type=int, default=100)
    parser.add_argument("--n-perm", type=int, default=100)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    return parser.parse_args()


def load_frame(path: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    frame = pd.read_csv(path)
    if "Post_PainScore" in frame.columns:
        y_continuous = pd.to_numeric(frame["Post_PainScore"], errors="coerce").to_numpy(dtype=float)
        y = (y_continuous >= 4).astype(int)
    elif "nrs_24h" in frame.columns:
        y_continuous = pd.to_numeric(frame["nrs_24h"], errors="coerce").to_numpy(dtype=float)
        y = (y_continuous >= 4).astype(int)
    elif "event" in frame.columns:
        y = pd.to_numeric(frame["event"], errors="coerce").to_numpy(dtype=int)
        y_continuous = np.full(len(frame), np.nan)
    else:
        raise SystemExit("Provide an outcome column named Post_PainScore, nrs_24h, or event.")
    if np.isnan(y.astype(float)).any() or not set(np.unique(y)).issubset({0, 1}):
        raise SystemExit("The outcome column contains values other than 0 and 1 after coding.")
    missing = [column for column in CANDIDATES if column not in frame.columns]
    if missing:
        raise SystemExit(f"Missing candidate columns: {missing}")
    groups = frame["record_id"].astype(str).to_numpy() if "record_id" in frame.columns else np.arange(len(frame)).astype(str)
    return frame.reset_index(drop=True), y, y_continuous, groups


def score(prediction: pd.DataFrame) -> dict[str, float]:
    event = prediction.event.to_numpy(dtype=int)
    probability = prediction.probability.to_numpy(dtype=float)
    return {"auc": float(roc_auc_score(event, probability)), "brier": float(brier_score_loss(event, probability))}


def feature_frequency(folds: pd.DataFrame, frequencies: pd.DataFrame) -> pd.DataFrame:
    mean_frequency = frequencies.groupby("feature").bootstrap_frequency.mean()
    primary = folds.loc[folds.rule.eq(PRIMARY_RULE.name)]
    rows = []
    for feature in CANDIDATES:
        selected = primary.selected_features.map(lambda text, name=feature: name in set(str(text).split("; ")))
        rows.append(
            {
                "feature": feature,
                "eligible_for_primary_rule": feature not in PRIMARY_RULE.ineligible,
                "mean_bootstrap_frequency": float(mean_frequency.get(feature, np.nan)),
                "folds_selected_by_primary_rule": int(selected.sum()),
                "primary_fold_frequency": float(selected.mean()) if len(primary) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    if args.synthetic == bool(args.data):
        raise SystemExit("Choose exactly one of --data and --synthetic.")
    experiments = {item.strip().upper() for item in args.experiments.split(",") if item.strip()}
    unknown = experiments - {"A", "B", "C"}
    if unknown:
        raise SystemExit(f"Unknown experiments: {sorted(unknown)}")
    if args.synthetic:
        frame = make_demo_frame(seed=args.seed)
        y = frame.event.to_numpy(dtype=int)
        y_continuous = frame.nrs_24h.to_numpy(dtype=float)
        groups = frame.record_id.to_numpy()
        source = "synthetic"
    else:
        frame, y, y_continuous, groups = load_frame(args.data)
        source = str(args.data)
    output = args.out
    (output / "predictions").mkdir(parents=True, exist_ok=True)
    (output / "tables").mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    print(f"[data] {len(frame)} rows, {int(y.sum())} events, source {source}", flush=True)
    performance = []
    if "A" in experiments:
        result = selection_inclusive_oof(
            frame,
            y,
            groups=groups,
            y_continuous=y_continuous,
            rules=RULES,
            repeats=args.repeats,
            n_boot=args.n_boot,
            n_jobs=args.n_jobs,
            seed=args.seed,
        )
        for name, prediction in result.predictions.items():
            prediction.to_csv(output / "predictions" / f"{name}_oof.csv", index=False)
            performance.append({"experiment": name, "estimand": "out_of_fold", **score(prediction)})
        result.folds.to_csv(output / "tables" / "fold_selected_sets.csv", index=False)
        result.frequencies.to_csv(output / "tables" / "within_fold_bootstrap_frequency.csv", index=False)
        feature_frequency(result.folds, result.frequencies).to_csv(
            output / "tables" / "feature_selection_frequency.csv", index=False
        )
    if "B" in experiments:
        summary, replicates = bootstrap_optimism(
            frame,
            y,
            replicates=args.optimism_replicates,
            resamples=args.optimism_resamples,
            n_jobs=args.n_jobs,
            seed=args.seed,
        )
        pd.DataFrame([summary]).to_csv(output / "tables" / "bootstrap_optimism.csv", index=False)
        replicates.to_csv(output / "tables" / "bootstrap_optimism_replicates.csv", index=False)
        performance.append(
            {
                "experiment": "optimism_corrected",
                "estimand": "optimism_corrected",
                "auc": summary["corrected_auc"],
                "brier": summary["corrected_brier"],
            }
        )
    if "C" in experiments:
        null = permutation_null(
            frame,
            y,
            n_perm=args.n_perm,
            n_boot=args.n_boot,
            n_jobs=args.n_jobs,
            seed=args.seed,
            groups=groups,
        )
        null.to_csv(output / "tables" / "permutation_null.csv", index=False)
        summary_rows = []
        observed = {row["experiment"]: row["auc"] for row in performance if "auc" in row}
        for procedure, group in null.groupby("procedure"):
            row = {
                "procedure": procedure,
                "n_permutations": len(group),
                "auc_mean": float(group.auc.mean()),
                "auc_p2.5": float(group.auc.quantile(0.025)),
                "auc_p97.5": float(group.auc.quantile(0.975)),
            }
            for name, value in observed.items():
                hits = int(np.sum(group.auc.to_numpy() >= value))
                row[f"permutation_p_{name}"] = (hits + 1) / (len(group) + 1)
            summary_rows.append(row)
        pd.DataFrame(summary_rows).to_csv(output / "tables" / "permutation_null_summary.csv", index=False)
    if performance:
        pd.DataFrame(performance).to_csv(output / "tables" / "selection_inclusive_performance.csv", index=False)
    metadata = {
        "source": source,
        "n_records": len(frame),
        "events": int(y.sum()),
        "experiments": sorted(experiments),
        "repeats": args.repeats,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "elapsed_minutes": (time.perf_counter() - started) / 60,
    }
    (output / "analysis_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[done] {output}", flush=True)


if __name__ == "__main__":
    main()
