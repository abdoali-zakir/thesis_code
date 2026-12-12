"""
Timeline lag features at an origin year, with the missing-lag rule and a leakage check.

For paper p with publication year y_p and origin T:
  lag_count_T        cites in calendar year T
  lag_count_Tm1      cites in calendar year T-1; NaN if y_p > T-1 (paper did not exist)
  lag_ratio          lag_count_T / lag_count_Tm1; NaN if lag_count_Tm1 is NaN or 0
  lag_tm1_missing    1 if y_p > T-1 else 0
  lag_ratio_missing  1 if lag_ratio is NaN else 0

Nothing here reads a year greater than T, and nothing here fills a NaN from the
cumulative citation_count_by_2024 feature.
"""

from __future__ import annotations

import numpy as np

LAG_FEATURE_NAMES = [
    "lag_count_T",
    "lag_count_Tm1",
    "lag_ratio",
    "lag_tm1_missing",
    "lag_ratio_missing",
]


def year_count(timeline: dict, pid: str, year: int) -> int:
    years = timeline.get(pid) or {}
    n = years.get(str(year))
    if n is None:
        n = years.get(year)
    return int(n) if n is not None else 0


def lag_row(timeline: dict, pid: str, pub_year: int, origin: int) -> list[float]:
    c_t = float(year_count(timeline, pid, origin))
    existed_tm1 = pub_year <= origin - 1
    if existed_tm1:
        c_tm1 = float(year_count(timeline, pid, origin - 1))
        tm1_missing = 0.0
    else:
        c_tm1 = np.nan
        tm1_missing = 1.0
    if existed_tm1 and c_tm1 > 0:
        ratio = c_t / c_tm1
        ratio_missing = 0.0
    else:
        ratio = np.nan
        ratio_missing = 1.0
    return [c_t, c_tm1, ratio, tm1_missing, ratio_missing]


def build_lag_matrix(timeline: dict, rows: list[dict], origin: int) -> np.ndarray:
    """rows need 'paper_id' and 'year' (publication year)."""
    X = np.empty((len(rows), len(LAG_FEATURE_NAMES)), dtype=np.float64)
    for i, r in enumerate(rows):
        X[i] = lag_row(timeline, r["paper_id"], int(r["year"]), origin)
    return X


def truncate_timeline(timeline: dict, max_year: int) -> dict:
    """Copy of the timeline with every event year > max_year deleted."""
    out = {}
    for pid, years in timeline.items():
        kept = {}
        for y, n in years.items():
            try:
                yi = int(y)
            except (TypeError, ValueError):
                continue
            if yi <= max_year:
                kept[y] = n
        out[pid] = kept
    return out


def leakage_check(timeline: dict, rows: list[dict], origin: int) -> dict:
    """
    Lag features must not change when every timeline year > origin is removed.
    Returns a small report; raises AssertionError on failure.
    """
    full = build_lag_matrix(timeline, rows, origin)
    trunc = build_lag_matrix(truncate_timeline(timeline, origin), rows, origin)
    same = np.array_equal(np.nan_to_num(full, nan=-1.0), np.nan_to_num(trunc, nan=-1.0))
    assert same, "lag features changed after deleting years > origin: leakage"

    tm1_missing = full[:, LAG_FEATURE_NAMES.index("lag_tm1_missing")] == 1.0
    c_tm1 = full[:, LAG_FEATURE_NAMES.index("lag_count_Tm1")]
    ratio = full[:, LAG_FEATURE_NAMES.index("lag_ratio")]
    assert np.isnan(c_tm1[tm1_missing]).all(), "lag_count_Tm1 must be NaN when paper did not exist at T-1"
    assert np.isnan(ratio[tm1_missing]).all(), "lag_ratio must be NaN when paper did not exist at T-1"
    zero_tm1 = (~tm1_missing) & (c_tm1 == 0.0)
    assert np.isnan(ratio[zero_tm1]).all(), "lag_ratio must be NaN when lag_count_Tm1 == 0"
    finite_ratio = ~np.isnan(ratio)
    assert (c_tm1[finite_ratio] > 0).all()

    years_seen = set()
    for r in rows:
        for y in (timeline.get(r["paper_id"]) or {}):
            try:
                years_seen.add(int(y))
            except (TypeError, ValueError):
                pass
    return {
        "n_rows": int(len(rows)),
        "n_tm1_missing": int(tm1_missing.sum()),
        "n_ratio_missing": int(np.isnan(ratio).sum()),
        "n_ratio_defined": int(finite_ratio.sum()),
        "timeline_has_years_after_origin": bool(any(y > origin for y in years_seen)),
        "identical_after_truncation": bool(same),
    }
