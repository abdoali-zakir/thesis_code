"""Missing-lag rule and leakage check for scripts/temporal/lag_features.py (synthetic data)."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.temporal.lag_features import (
    LAG_FEATURE_NAMES,
    build_lag_matrix,
    leakage_check,
    truncate_timeline,
)

ORIGIN = 2024
IDX = {n: i for i, n in enumerate(LAG_FEATURE_NAMES)}

TIMELINE = {
    "A": {"2023": 2, "2024": 4, "2025": 9},            # pub 2023: existed at T-1, ratio 2.0
    "B": {"2024": 3, "2025": 5},                       # pub 2024: did not exist at T-1
    "C": {"2021": 1, "2024": 3, "2025": 1},            # pub 2022: existed, 0 cites in 2023 -> ratio NaN
    "D": {"2025": 7},                                  # pub 2020: no history through 2024 at all
    "E": {"2023": 1, "2024": 3, "2025": 2},            # pub 2024 but a 2023 citer year exists (online-first)
}
ROWS = [
    {"paper_id": "A", "year": 2023},
    {"paper_id": "B", "year": 2024},
    {"paper_id": "C", "year": 2022},
    {"paper_id": "D", "year": 2020},
    {"paper_id": "E", "year": 2024},
]


def test_missing_lag_rule():
    X = build_lag_matrix(TIMELINE, ROWS, ORIGIN)
    a, b, c, d, e = X
    assert a[IDX["lag_count_T"]] == 4 and a[IDX["lag_count_Tm1"]] == 2 and a[IDX["lag_ratio"]] == 2.0
    assert a[IDX["lag_tm1_missing"]] == 0 and a[IDX["lag_ratio_missing"]] == 0

    # Published at the origin: T-1 count and ratio are NaN, indicator set, never filled from a cumulative count.
    assert b[IDX["lag_count_T"]] == 3
    assert np.isnan(b[IDX["lag_count_Tm1"]]) and np.isnan(b[IDX["lag_ratio"]])
    assert b[IDX["lag_tm1_missing"]] == 1 and b[IDX["lag_ratio_missing"]] == 1

    # Existed at T-1 with zero cites there: count is 0 (real), ratio undefined (no divide by zero).
    assert c[IDX["lag_count_Tm1"]] == 0 and np.isnan(c[IDX["lag_ratio"]])
    assert c[IDX["lag_tm1_missing"]] == 0 and c[IDX["lag_ratio_missing"]] == 1

    assert d[IDX["lag_count_T"]] == 0 and d[IDX["lag_count_Tm1"]] == 0 and np.isnan(d[IDX["lag_ratio"]])

    # Rule is by publication year, not by whether a T-1 count happens to exist in the timeline.
    assert np.isnan(e[IDX["lag_count_Tm1"]]) and e[IDX["lag_tm1_missing"]] == 1


def test_label_year_never_read():
    full = build_lag_matrix(TIMELINE, ROWS, ORIGIN)
    trunc = build_lag_matrix(truncate_timeline(TIMELINE, ORIGIN), ROWS, ORIGIN)
    np.testing.assert_array_equal(np.nan_to_num(full, nan=-1), np.nan_to_num(trunc, nan=-1))
    # and a timeline with 2025 counts changed must give the same features
    changed = {k: {**v, "2025": 1000} for k, v in TIMELINE.items()}
    np.testing.assert_array_equal(np.nan_to_num(full, nan=-1), np.nan_to_num(build_lag_matrix(changed, ROWS, ORIGIN), nan=-1))


def test_leakage_check_report():
    rep = leakage_check(TIMELINE, ROWS, ORIGIN)
    assert rep["identical_after_truncation"] is True
    assert rep["timeline_has_years_after_origin"] is True   # the raw timeline does contain 2025
    assert rep["n_tm1_missing"] == 2                        # B and E
    assert rep["n_ratio_defined"] == 1                      # only A
    assert rep["n_ratio_missing"] == 4


def test_leakage_check_catches_a_leaky_feature(monkeypatch):
    import scripts.temporal.lag_features as lf

    # Replace year_count with one that peeks at origin+1 for the T count.
    real = lf.year_count
    monkeypatch.setattr(lf, "year_count", lambda tl, pid, y: real(tl, pid, y) + (real(tl, pid, y + 1) if y == ORIGIN else 0))
    with pytest.raises(AssertionError, match="leakage"):
        lf.leakage_check(TIMELINE, ROWS, ORIGIN)
