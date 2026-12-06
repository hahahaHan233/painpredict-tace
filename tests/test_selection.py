"""Tests for selection that stays inside outer training folds."""

import numpy as np
import pandas as pd

from painpredict.selection import (
    CANDIDATES,
    SelectionRule,
    iter_outer_splits,
    l1_stability,
    make_demo_frame,
    original_feature,
    select_features,
    selection_inclusive_oof,
)


def test_component_names_map_back_to_source_predictors():
    assert original_feature("missingindicator_D-dimer", CANDIDATES) == "D-dimer"
    assert original_feature("Gender_Male", CANDIDATES) == "Gender"
    assert original_feature("AFP", CANDIDATES) == "AFP"
    assert original_feature("LiverFunctionGrade_B", CANDIDATES) == "LiverFunctionGrade"


def test_frequency_rule_excludes_ineligible_predictors_and_falls_back():
    frequency = pd.Series(0.1, index=list(CANDIDATES))
    frequency["D-dimer"] = 0.91
    frequency["Hypertension"] = 1.0
    chosen, fallback = select_features(frequency, CANDIDATES, threshold=0.70, ineligible=("Hypertension", "Diabetes"))
    assert chosen == ("D-dimer",)
    assert fallback is False
    empty, used_fallback = select_features(
        pd.Series(0.0, index=list(CANDIDATES)), CANDIDATES, threshold=0.70, ineligible=("Hypertension",)
    )
    assert empty == ("Pre_PainScore",)
    assert used_fallback is True


def test_screening_uses_training_rows_only_and_keeps_the_exclusion_rule(monkeypatch):
    frame = make_demo_frame(160, seed=4)
    frame["Hypertension"] = np.where(frame.event.eq(1), "Yes", "No")
    seen = []

    def wrapped(x, y, features, **kwargs):
        seen.append(np.asarray(x.index, dtype=int).copy())
        return l1_stability(x, y, features, **kwargs)

    monkeypatch.setattr("painpredict.selection.l1_stability", wrapped)
    y = frame.event.to_numpy(dtype=int)
    candidates = ("Pre_PainScore", "D-dimer", "AFP", "Albumin", "Hypertension", "Age")
    rules = (
        SelectionRule("primary", 0.70, ("Hypertension",)),
        SelectionRule("all", 0.70, ()),
    )
    result = selection_inclusive_oof(
        frame,
        y,
        groups=frame.record_id.to_numpy(),
        y_continuous=frame.nrs_24h.to_numpy(dtype=float),
        candidates=candidates,
        rules=rules,
        repeats=1,
        n_boot=8,
        n_jobs=1,
        seed=4,
    )
    splits = list(iter_outer_splits(y, repeats=1, seed=4))
    assert len(seen) == len(splits)
    for (_, _, train, test), observed in zip(splits, seen):
        assert set(observed.tolist()) == set(train.tolist())
        assert set(observed.tolist()).isdisjoint(set(test.tolist()))
    primary = result.folds.loc[result.folds.rule.eq("primary")]
    opened = result.folds.loc[result.folds.rule.eq("all")]
    assert primary.index_overlap.eq(0).all()
    assert len(result.predictions["primary"]) == len(frame)
    assert result.predictions["primary"].probability.between(0, 1).all()
    assert not primary.selected_features.str.contains("Hypertension").any()
    assert opened.selected_features.str.contains("Hypertension").all()


def test_noise_outcome_stays_near_chance_when_selection_is_inside_the_loop():
    frame = make_demo_frame(220, seed=11, signal=False)
    candidates = ("Pre_PainScore", "D-dimer", "AFP", "Albumin", "Age", "WBC")
    result = selection_inclusive_oof(
        frame,
        frame.event.to_numpy(dtype=int),
        groups=frame.record_id.to_numpy(),
        y_continuous=frame.nrs_24h.to_numpy(dtype=float),
        candidates=candidates,
        rules=(SelectionRule("primary", 0.70, ()),),
        repeats=1,
        n_boot=6,
        n_jobs=1,
        seed=11,
    )
    prediction = result.predictions["primary"]
    from sklearn.metrics import roc_auc_score

    auc = roc_auc_score(prediction.event, prediction.probability)
    assert 0.35 < auc < 0.70
