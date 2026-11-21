"""
Stage 4 Track B rows: multi-horizon labels and stacked cohorts.

Yk at origin T is the citation count in calendar year T+k (k = 1..5).
With origins 2015..2019, every T+5 <= 2024, so every row is fully observed.
No masked loss and no 2025 targets.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from scripts.temporal.lag_features import (
    LAG_FEATURE_NAMES,
    build_lag_matrix,
    leakage_check as lag_leakage_check,
    truncate_timeline,
    year_count,
)


def load_config(path: Path, root: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for k in ("subset", "timeline", "snapshots_dir"):
        if k in cfg["data"]:
            p = Path(cfg["data"][k])
            cfg["data"][k] = p if p.is_absolute() else root / p
    out = cfg["output"]
    out["dir"] = root / out["dir"] if not Path(out["dir"]).is_absolute() else Path(out["dir"])
    out["results_md"] = (
        root / out["results_md"]
        if not Path(out["results_md"]).is_absolute()
        else Path(out["results_md"])
    )
    return cfg


def ids_hash(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()[:16]


def sample_ids(ids: list[str], fraction: float, seed: int) -> list[str]:
    ids = sorted(ids)
    rng = np.random.default_rng(int(seed))
    k = int(round(fraction * len(ids)))
    pick = rng.choice(len(ids), size=k, replace=False)
    return sorted(ids[i] for i in pick)


def assert_fully_observed(origins: list[int], horizons: list[int], max_target_year: int) -> None:
    """Every origin must have T + max(k) <= max_target_year (no drop, no mask)."""
    for T in origins:
        for k in horizons:
            target = int(T) + int(k)
            assert target <= int(max_target_year), (
                f"origin {T} horizon {k} targets {target} > {max_target_year}; "
                "Stage 4 Track B in this run requires fully observed rows only"
            )


def build_rows_at_origin(
    papers: list[dict],
    timeline: dict,
    origin: int,
    horizons: list[int],
    max_target_year: int,
) -> list[dict]:
    """One row per paper with pub_year <= origin. Labels Yk = count in year origin+k."""
    assert_fully_observed([origin], horizons, max_target_year)
    rows: list[dict] = []
    for p in papers:
        pub = int(p["year"])
        if pub > origin:
            continue
        pid = p["id"]
        labels = {}
        for k in horizons:
            ty = origin + int(k)
            assert ty <= max_target_year
            labels[f"Y{k}"] = year_count(timeline, pid, ty)
        c_through = 0
        years = timeline.get(pid) or {}
        for y_str, n in years.items():
            try:
                y = int(y_str)
            except (TypeError, ValueError):
                continue
            if y <= origin:
                c_through += int(n)
        rows.append(
            {
                "paper_id": pid,
                "year": pub,
                "origin": int(origin),
                "venue": p["venue"],
                "num_authors": int(p["num_authors"]),
                "num_references_this_paper_makes": int(p["num_references"]),
                "paper_age_years": int(origin - pub),
                "citation_count_through_T": int(c_through),
                "count_at_T": year_count(timeline, pid, origin),
                **labels,
            }
        )
    return rows


def build_stacked_rows(
    papers: list[dict],
    timeline: dict,
    origins: list[int],
    horizons: list[int],
    max_target_year: int,
) -> list[dict]:
    assert_fully_observed(origins, horizons, max_target_year)
    out: list[dict] = []
    for T in origins:
        out.extend(build_rows_at_origin(papers, timeline, int(T), horizons, max_target_year))
    return out


def split_track_b(rows: list[dict], cfg_tb: dict) -> dict:
    """
    Train: pub <= train_max_pub_year, all origins where the paper exists.
    Eval: pub in eval_pub_years, origin == eval_origin only; never in any training row.
    Tune: fixed fraction of unique train-cohort paper ids.
    """
    train_max = int(cfg_tb["train_max_pub_year"])
    eval_years = {int(y) for y in cfg_tb["eval_pub_years"]}
    eval_origin = int(cfg_tb["eval_origin"])
    origins = [int(t) for t in cfg_tb["origins"]]

    train_rows = [r for r in rows if r["year"] <= train_max and r["origin"] in origins]
    eval_rows = [r for r in rows if r["year"] in eval_years and r["origin"] == eval_origin]

    train_ids = sorted({r["paper_id"] for r in train_rows})
    eval_ids = sorted({r["paper_id"] for r in eval_rows})
    overlap = set(train_ids) & set(eval_ids)
    assert not overlap, f"eval ids appear in training rows: {len(overlap)} papers"

    tune_ids = sample_ids(train_ids, float(cfg_tb["tune_fraction"]), int(cfg_tb["tune_seed"]))
    tune_set = set(tune_ids)
    fit_rows = [r for r in train_rows if r["paper_id"] not in tune_set]
    tune_rows = [r for r in train_rows if r["paper_id"] in tune_set]

    return {
        "train_rows": train_rows,
        "fit_rows": fit_rows,
        "tune_rows": tune_rows,
        "eval_rows": eval_rows,
        "train_ids": train_ids,
        "tune_ids": tune_ids,
        "eval_ids": eval_ids,
        "train_ids_sha256_16": ids_hash(train_ids),
        "tune_ids_sha256_16": ids_hash(tune_ids),
        "eval_ids_sha256_16": ids_hash(eval_ids),
    }


def fit_mean_by_age(fit_rows: list[dict], horizons: list[int]) -> dict[int, dict]:
    """Per horizon: age -> mean Yk over fit_rows. Also overall mean fallback per horizon."""
    out: dict[int, dict] = {}
    for k in horizons:
        by_age: dict[int, list[float]] = defaultdict(list)
        key = f"Y{k}"
        for r in fit_rows:
            by_age[int(r["paper_age_years"])].append(float(r[key]))
        lookup = {age: float(np.mean(vals)) for age, vals in by_age.items()}
        fallback = float(np.mean([r[key] for r in fit_rows])) if fit_rows else 0.0
        out[int(k)] = {"lookup": lookup, "fallback": fallback, "n_fit": len(fit_rows)}
    return out


def apply_mean_by_age(rows: list[dict], tables: dict[int, dict], horizons: list[int]) -> np.ndarray:
    """Return (n_rows, n_horizons) predictions."""
    pred = np.zeros((len(rows), len(horizons)), dtype=np.float64)
    for j, k in enumerate(horizons):
        tab = tables[int(k)]
        for i, r in enumerate(rows):
            age = int(r["paper_age_years"])
            pred[i, j] = tab["lookup"].get(age, tab["fallback"])
    return pred


def fit_expected_y1_by_age(fit_rows: list[dict]) -> tuple[dict[int, float], float]:
    by_age: dict[int, list[float]] = defaultdict(list)
    for r in fit_rows:
        by_age[int(r["paper_age_years"])].append(float(r["Y1"]))
    lookup = {age: float(np.mean(vals)) for age, vals in by_age.items()}
    fallback = float(np.mean([r["Y1"] for r in fit_rows])) if fit_rows else 0.0
    return lookup, fallback


def build_tabular_matrix(
    rows: list[dict],
    venue_categories: list[str],
    expected_lookup: dict[int, float],
    expected_fallback: float,
) -> tuple[np.ndarray, list[str]]:
    venue_index = {v: i for i, v in enumerate(venue_categories)}
    names = [
        "paper_age_years",
        "citation_count_through_T",
        "num_authors",
        "num_references_this_paper_makes",
        "expected_Y1_by_age",
        *[f"venue__{v}" for v in venue_categories],
    ]
    X = np.zeros((len(rows), len(names)), dtype=np.float64)
    for i, r in enumerate(rows):
        X[i, 0] = r["paper_age_years"]
        X[i, 1] = r["citation_count_through_T"]
        X[i, 2] = r["num_authors"]
        X[i, 3] = r["num_references_this_paper_makes"]
        age = int(r["paper_age_years"])
        X[i, 4] = expected_lookup.get(age, expected_fallback)
        vi = venue_index.get(r["venue"])
        if vi is not None:
            X[i, 5 + vi] = 1.0
    return X, names


def build_feature_matrix(
    rows: list[dict],
    timeline: dict,
    venue_categories: list[str],
    expected_lookup: dict[int, float],
    expected_fallback: float,
    use_lags: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """Features at each row's own origin; lag block uses only years <= that origin."""
    X_tab, tab_names = build_tabular_matrix(rows, venue_categories, expected_lookup, expected_fallback)
    if not use_lags:
        return X_tab, tab_names
    # Rows may mix origins; build lag per-origin groups then stitch.
    X_lag = np.empty((len(rows), len(LAG_FEATURE_NAMES)), dtype=np.float64)
    by_origin: dict[int, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_origin[int(r["origin"])].append(i)
    for origin, idxs in by_origin.items():
        sub = [rows[i] for i in idxs]
        block = build_lag_matrix(timeline, sub, origin)
        for j, i in enumerate(idxs):
            X_lag[i] = block[j]
    return np.hstack([X_tab, X_lag]), tab_names + list(LAG_FEATURE_NAMES)


def labels_matrix(rows: list[dict], horizons: list[int]) -> np.ndarray:
    Y = np.empty((len(rows), len(horizons)), dtype=np.float64)
    for j, k in enumerate(horizons):
        key = f"Y{k}"
        for i, r in enumerate(rows):
            Y[i, j] = float(r[key])
    return Y


def persistence_predict(rows: list[dict], horizons: list[int]) -> np.ndarray:
    """Ŷk = citation count in calendar year T (same value for every horizon)."""
    base = np.array([float(r["count_at_T"]) for r in rows], dtype=np.float64)
    return np.repeat(base[:, None], len(horizons), axis=1)


def verify_labels_match_timeline(
    rows: list[dict], timeline: dict, horizons: list[int], max_target_year: int
) -> dict:
    """Yk must equal the timeline bucket for year T+k; no target after max_target_year."""
    n_checked = 0
    for r in rows:
        T = int(r["origin"])
        for k in horizons:
            ty = T + int(k)
            assert ty <= max_target_year, f"target year {ty} > {max_target_year}"
            expected = year_count(timeline, r["paper_id"], ty)
            got = int(r[f"Y{k}"])
            assert got == expected, (
                f"label mismatch {r['paper_id']} T={T} k={k}: row={got} timeline={expected}"
            )
            n_checked += 1
    return {"n_rows": len(rows), "n_label_checks": n_checked, "ok": True}


def verify_features_origin_truncated(
    rows: list[dict],
    timeline: dict,
    venue_categories: list[str],
    expected_lookup: dict[int, float],
    expected_fallback: float,
    use_lags: bool = True,
) -> dict:
    """Features at each origin must be identical after deleting timeline years > that origin."""
    reports = {}
    by_origin: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_origin[int(r["origin"])].append(r)
    for origin, sub in sorted(by_origin.items()):
        X_full, _ = build_feature_matrix(
            sub, timeline, venue_categories, expected_lookup, expected_fallback, use_lags=use_lags
        )
        trunc = truncate_timeline(timeline, origin)
        X_trunc, _ = build_feature_matrix(
            sub, trunc, venue_categories, expected_lookup, expected_fallback, use_lags=use_lags
        )
        same = np.array_equal(np.nan_to_num(X_full, nan=-1.0), np.nan_to_num(X_trunc, nan=-1.0))
        assert same, f"features changed after truncating timeline > {origin}: leakage"
        lag_rep = lag_leakage_check(timeline, sub, origin) if use_lags else {"identical_after_truncation": True}
        reports[str(origin)] = {
            "n_rows": len(sub),
            "features_identical_after_truncation": bool(same),
            "lag": lag_rep,
        }
    return reports


def verify_eval_absent_from_train(train_ids: list[str], eval_ids: list[str]) -> dict:
    overlap = set(train_ids) & set(eval_ids)
    assert not overlap, f"eval ids in train: {len(overlap)}"
    return {"n_train_ids": len(train_ids), "n_eval_ids": len(eval_ids), "n_overlap": 0, "ok": True}


def verify_lookup_train_only(
    tables: dict[int, dict], fit_ids: set[str], eval_ids: set[str], tune_ids: set[str]
) -> dict:
    """Sanity: fit set used for lookups must exclude eval and tune ids."""
    assert not (fit_ids & eval_ids), "lookup fit ids overlap eval"
    assert not (fit_ids & tune_ids), "lookup fit ids overlap tune"
    return {
        "n_fit_ids": len(fit_ids),
        "horizons": sorted(tables.keys()),
        "ok": True,
    }
