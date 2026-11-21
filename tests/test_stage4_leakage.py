"""Leakage and cohort tests for Stage 4 Track B (scripts/temporal/stage4_data.py)."""

from __future__ import annotations

import pytest

from scripts.temporal.stage4_data import (
    assert_fully_observed,
    build_rows_at_origin,
    build_stacked_rows,
    fit_expected_y1_by_age,
    fit_mean_by_age,
    persistence_predict,
    split_track_b,
    verify_eval_absent_from_train,
    verify_features_origin_truncated,
    verify_labels_match_timeline,
    verify_lookup_train_only,
)

ORIGINS = [2015, 2016, 2017, 2018, 2019]
HORIZONS = [1, 2, 3, 4, 5]
MAX_TY = 2024

# Synthetic papers: train-cohort A (pub 2014), B (pub 2016); eval C (pub 2018), D (pub 2019).
PAPERS = [
    {"id": "A", "year": 2014, "venue": "ICML", "num_authors": 2, "num_references": 10},
    {"id": "B", "year": 2016, "venue": "NeurIPS", "num_authors": 3, "num_references": 5},
    {"id": "C", "year": 2018, "venue": "ICML", "num_authors": 1, "num_references": 8},
    {"id": "D", "year": 2019, "venue": "AAAI", "num_authors": 4, "num_references": 12},
]

TIMELINE = {
    "A": {str(y): 1 for y in range(2014, 2025)},
    "B": {str(y): 2 for y in range(2016, 2025)},
    "C": {str(y): 3 for y in range(2018, 2025)},
    "D": {str(y): 4 for y in range(2019, 2025)},
}

CFG_TB = {
    "origins": ORIGINS,
    "horizons": HORIZONS,
    "max_target_year": MAX_TY,
    "train_max_pub_year": 2017,
    "eval_pub_years": [2018, 2019],
    "eval_origin": 2019,
    "tune_fraction": 0.5,  # with 2 train ids, rounds to 1
    "tune_seed": 20241,
}


def test_fully_observed_assertion():
    assert_fully_observed(ORIGINS, HORIZONS, MAX_TY)
    with pytest.raises(AssertionError, match="fully observed"):
        assert_fully_observed([2020], [5], MAX_TY)  # 2020+5=2025


def test_yk_equals_timeline_bucket():
    rows = build_rows_at_origin(PAPERS, TIMELINE, 2019, HORIZONS, MAX_TY)
    # A exists at 2019; Y3 = count in 2022 = 1
    a = next(r for r in rows if r["paper_id"] == "A")
    assert a["Y1"] == 1 and a["Y5"] == 1
    assert a["count_at_T"] == 1
    assert a["citation_count_through_T"] == sum(1 for y in range(2014, 2020))
    rep = verify_labels_match_timeline(rows, TIMELINE, HORIZONS, MAX_TY)
    assert rep["ok"]


def test_no_paper_after_origin():
    rows = build_rows_at_origin(PAPERS, TIMELINE, 2017, HORIZONS, MAX_TY)
    ids = {r["paper_id"] for r in rows}
    assert ids == {"A", "B"}  # C pub 2018, D pub 2019 absent


def test_cohorts_eval_never_in_train():
    rows = build_stacked_rows(PAPERS, TIMELINE, ORIGINS, HORIZONS, MAX_TY)
    split = split_track_b(rows, CFG_TB)
    train_ids = set(split["train_ids"])
    eval_ids = set(split["eval_ids"])
    assert train_ids == {"A", "B"}
    assert eval_ids == {"C", "D"}
    verify_eval_absent_from_train(split["train_ids"], split["eval_ids"])
    # eval only at origin 2019
    assert all(r["origin"] == 2019 for r in split["eval_rows"])
    # train stacks multiple origins for A (2015..2019) and B (2016..2019)
    assert {r["origin"] for r in split["train_rows"] if r["paper_id"] == "A"} == set(ORIGINS)
    assert min(r["origin"] for r in split["train_rows"] if r["paper_id"] == "B") == 2016


def test_features_ignore_years_after_origin():
    rows = build_rows_at_origin(PAPERS, TIMELINE, 2019, HORIZONS, MAX_TY)
    train_like = [r for r in rows if r["paper_id"] in {"A", "B"}]
    lookup, fb = fit_expected_y1_by_age(train_like)
    venues = sorted({r["venue"] for r in train_like})
    rep = verify_features_origin_truncated(rows, TIMELINE, venues, lookup, fb, use_lags=True)
    assert all(v["features_identical_after_truncation"] for v in rep.values())


def test_mean_by_age_fit_excludes_eval_and_tune():
    rows = build_stacked_rows(PAPERS, TIMELINE, ORIGINS, HORIZONS, MAX_TY)
    split = split_track_b(rows, CFG_TB)
    tables = fit_mean_by_age(split["fit_rows"], HORIZONS)
    fit_ids = {r["paper_id"] for r in split["fit_rows"]}
    verify_lookup_train_only(tables, fit_ids, set(split["eval_ids"]), set(split["tune_ids"]))
    assert not (fit_ids & set(split["eval_ids"]))
    assert not (fit_ids & set(split["tune_ids"]))


def test_persistence_copies_count_at_T():
    rows = build_rows_at_origin(PAPERS, TIMELINE, 2019, HORIZONS, MAX_TY)
    pred = persistence_predict(rows, HORIZONS)
    for i, r in enumerate(rows):
        assert (pred[i] == r["count_at_T"]).all()


def test_label_mismatch_caught():
    rows = build_rows_at_origin(PAPERS, TIMELINE, 2019, HORIZONS, MAX_TY)
    rows[0]["Y1"] = 999
    with pytest.raises(AssertionError, match="label mismatch"):
        verify_labels_match_timeline(rows, TIMELINE, HORIZONS, MAX_TY)
