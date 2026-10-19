#!/usr/bin/env python3
"""
Train citation-GROWTH baselines using true (full-DBLP) citation timelines.

Features as-of end-2024; label = true cites by 2025 − true cites by 2024.
Train: paper year <= 2022. Validate: year in {2023, 2024}.

Stages:
  A) Naive RandomForestRegressor on raw growth
  B) Binary will_gain_citation classifier (RF / LightGBM)
  C) Growth-magnitude regressor on growth > 0 rows only (LGBM / RF)
  +) statsmodels Negative Binomial count model on raw growth

Usage:
  python scripts/04_train_baseline.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "data" / "subset.jsonl"
DEFAULT_TIMELINE = ROOT / "data" / "true_citation_timeline.json"
MODEL_DIR = ROOT / "models"
MODEL_PATH_A = MODEL_DIR / "baseline_rf.pkl"
MODEL_PATH_B = MODEL_DIR / "baseline_stageB_classifier.pkl"
MODEL_PATH_C = MODEL_DIR / "baseline_stageC_regressor.pkl"
PRED_PATH = MODEL_DIR / "predictions_vs_actual.csv"

FEATURE_AS_OF_YEAR = 2024
LABEL_END_YEAR = 2025
TRAIN_MAX_YEAR = 2022
VAL_YEARS = {2023, 2024}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--timeline", type=Path, default=DEFAULT_TIMELINE)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-estimators", type=int, default=200)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Shared helpers (also used by scripts/04b_diagnose_baseline.py)
# ---------------------------------------------------------------------------


def venue_string(rec: dict) -> str:
    v = rec.get("venue")
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        for key in ("raw", "name"):
            if isinstance(v.get(key), str) and v[key].strip():
                return v[key]
    return ""


def normalize_venue(venue: str) -> str:
    """Collapse case variants of the same venue into one category."""
    return venue.strip().lower()


def ref_list(rec: dict) -> list:
    refs = rec.get("references")
    return refs if isinstance(refs, list) else []


def iter_jsonl(path: Path, desc: str):
    file_size = path.stat().st_size
    with path.open("rb") as f, tqdm(
        total=file_size,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        desc=desc,
    ) as pbar:
        for raw in f:
            pbar.update(len(raw))
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            yield json.loads(line)


def load_papers(path: Path) -> list[dict]:
    """Load lightweight per-paper records needed for features/labels."""
    papers: list[dict] = []
    for rec in iter_jsonl(path, "Loading subset"):
        pid = rec.get("id")
        year = rec.get("year")
        if not isinstance(pid, str) or not pid:
            continue
        if not isinstance(year, int):
            continue
        authors = rec.get("authors") or []
        papers.append(
            {
                "id": pid,
                "year": year,
                "venue": normalize_venue(venue_string(rec)),
                "num_authors": len(authors) if isinstance(authors, list) else 0,
                "num_references": len(ref_list(rec)),
                "references": [
                    r for r in ref_list(rec) if isinstance(r, str) and r
                ],
            }
        )
    return papers


def derive_citation_counts(
    papers: list[dict],
) -> tuple[dict[str, int], dict[str, int]]:
    """
    Legacy core-only citation counts (kept for 04b_diagnose_baseline.py).
    Prefer load_timeline_counts() for training.
    """
    by_2024: dict[str, int] = defaultdict(int)
    by_2025: dict[str, int] = defaultdict(int)

    for paper in tqdm(papers, desc="Deriving citation counts (core-only)"):
        y = paper["year"]
        for ref in paper["references"]:
            if y <= FEATURE_AS_OF_YEAR:
                by_2024[ref] += 1
            if y <= LABEL_END_YEAR:
                by_2025[ref] += 1

    return dict(by_2024), dict(by_2025)


def load_timeline(path: Path) -> dict[str, dict[str, int]]:
    print(f"Loading timeline: {path}")
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    # Ensure int counts
    out: dict[str, dict[str, int]] = {}
    for pid, years in raw.items():
        out[pid] = {str(y): int(n) for y, n in years.items()}
    print(f"  {len(out):,} core papers in timeline")
    return out


def timeline_count_by_year(
    timeline: dict[str, dict[str, int]], pid: str, max_year: int
) -> int:
    years = timeline.get(pid) or {}
    total = 0
    for y_str, n in years.items():
        try:
            y = int(y_str)
        except ValueError:
            continue
        if y <= max_year:
            total += int(n)
    return total


def build_dataset_from_timeline(
    papers: list[dict],
    timeline: dict[str, dict[str, int]],
) -> list[dict]:
    """One row per paper with year <= 2024; cites from true timeline."""
    rows: list[dict] = []
    for p in papers:
        if p["year"] > FEATURE_AS_OF_YEAR:
            continue
        c24 = timeline_count_by_year(timeline, p["id"], FEATURE_AS_OF_YEAR)
        c25 = timeline_count_by_year(timeline, p["id"], LABEL_END_YEAR)
        rows.append(
            {
                "paper_id": p["id"],
                "year": p["year"],
                "venue": p["venue"],
                "paper_age_years": FEATURE_AS_OF_YEAR - p["year"],
                "citation_count_by_2024": c24,
                "num_authors": p["num_authors"],
                "num_references_this_paper_makes": p["num_references"],
                "actual_growth": c25 - c24,
            }
        )
    return rows


def build_dataset(
    papers: list[dict],
    cites_2024: dict[str, int],
    cites_2025: dict[str, int],
) -> list[dict]:
    """Legacy builder (core-only counts) — used by 04b_diagnose_baseline.py."""
    rows: list[dict] = []
    for p in papers:
        if p["year"] > FEATURE_AS_OF_YEAR:
            continue
        c24 = cites_2024.get(p["id"], 0)
        c25 = cites_2025.get(p["id"], 0)
        rows.append(
            {
                "paper_id": p["id"],
                "year": p["year"],
                "venue": p["venue"],
                "paper_age_years": FEATURE_AS_OF_YEAR - p["year"],
                "citation_count_by_2024": c24,
                "num_authors": p["num_authors"],
                "num_references_this_paper_makes": p["num_references"],
                "actual_growth": c25 - c24,
            }
        )
    return rows


def split_train_val(
    rows: list[dict],
) -> tuple[list[dict], list[dict]]:
    train = [r for r in rows if r["year"] <= TRAIN_MAX_YEAR]
    val = [r for r in rows if r["year"] in VAL_YEARS]
    return train, val


def build_expected_growth_lookup(train_rows: list[dict]) -> tuple[dict[int, float], float]:
    """
    Mean growth by paper_age_years, TRAIN ONLY.
    Returns (age -> mean_growth, overall_train_mean).
    """
    by_age: dict[int, list[float]] = defaultdict(list)
    for r in train_rows:
        by_age[int(r["paper_age_years"])].append(float(r["actual_growth"]))
    lookup = {age: float(np.mean(vals)) for age, vals in by_age.items()}
    overall = float(np.mean([r["actual_growth"] for r in train_rows]))
    return lookup, overall


def apply_expected_growth(
    rows: list[dict],
    lookup: dict[int, float],
    fallback: float,
) -> None:
    for r in rows:
        age = int(r["paper_age_years"])
        r["expected_growth_for_age"] = lookup.get(age, fallback)


def build_feature_matrix(
    rows: list[dict],
    venue_categories: list[str],
) -> tuple[np.ndarray, list[str]]:
    """
    Venue encoding: ONE-HOT (not target encoding).

    With only a handful of venues, one-hot is simple, leak-free, and
    gives directly interpretable per-venue importances. Venue strings
    are case-normalized first so "Neurocomputing" / "NEUROCOMPUTING"
    share one column.
    """
    venue_index = {v: i for i, v in enumerate(venue_categories)}

    feature_names = [
        "paper_age_years",
        "citation_count_by_2024",
        "num_authors",
        "num_references_this_paper_makes",
        "expected_growth_for_age",
        *[f"venue__{v}" for v in venue_categories],
    ]

    X = np.zeros((len(rows), len(feature_names)), dtype=np.float64)
    for i, row in enumerate(rows):
        X[i, 0] = row["paper_age_years"]
        X[i, 1] = row["citation_count_by_2024"]
        X[i, 2] = row["num_authors"]
        X[i, 3] = row["num_references_this_paper_makes"]
        X[i, 4] = row["expected_growth_for_age"]
        vi = venue_index.get(row["venue"])
        if vi is not None:
            X[i, 5 + vi] = 1.0
    return X, feature_names


# ---------------------------------------------------------------------------
# Optional backends
# ---------------------------------------------------------------------------


def try_import_lightgbm():
    try:
        import lightgbm as lgb  # noqa: WPS451

        return lgb
    except ImportError:
        print(
            "WARNING: lightgbm not available — falling back to "
            "RandomForest for Stages B/C. Install with: pip install lightgbm",
            file=sys.stderr,
        )
        return None


def try_import_statsmodels():
    try:
        import statsmodels.api as sm  # noqa: WPS451

        return sm
    except ImportError:
        print(
            "WARNING: statsmodels not available — skipping Negative Binomial. "
            "Install with: pip install statsmodels",
            file=sys.stderr,
        )
        return None


def print_importances(name: str, model, feature_names: list[str]) -> None:
    if not hasattr(model, "feature_importances_"):
        print(f"\n=== Feature importances ({name}) ===\n  (not available)")
        return
    importances = model.feature_importances_
    order = np.argsort(importances)[::-1]
    print(f"\n=== Feature importances ({name}) ===")
    for idx in order:
        print(f"  {feature_names[idx]:<42} {importances[idx]:.4f}")


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


def stage_a_naive_rf(
    X_train, y_train, X_val, y_val, n_estimators: int, seed: int
):
    rf = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=seed,
        n_jobs=-1,
        min_samples_leaf=2,
    )
    rf.fit(X_train, y_train)
    pred = rf.predict(X_val)
    mae = mean_absolute_error(y_val, pred)
    r2 = r2_score(y_val, pred)
    return rf, pred, {"mae": mae, "r2": r2}


def stage_b_classifier(
    X_train, y_train_bin, X_val, y_val_bin, n_estimators: int, seed: int, lgb
):
    candidates = []

    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=seed,
        n_jobs=-1,
        class_weight="balanced",
        min_samples_leaf=2,
    )
    rf.fit(X_train, y_train_bin)
    rf_prob = rf.predict_proba(X_val)[:, 1]
    rf_pred = (rf_prob >= 0.5).astype(int)
    rf_metrics = {
        "name": "RandomForestClassifier",
        "auc": roc_auc_score(y_val_bin, rf_prob) if y_val_bin.max() > y_val_bin.min() else float("nan"),
        "precision": precision_score(y_val_bin, rf_pred, zero_division=0),
        "recall": recall_score(y_val_bin, rf_pred, zero_division=0),
        "f1": f1_score(y_val_bin, rf_pred, zero_division=0),
    }
    candidates.append((rf, rf_prob, rf_pred, rf_metrics))

    if lgb is not None:
        clf = lgb.LGBMClassifier(
            n_estimators=n_estimators,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
            class_weight="balanced",
        )
        clf.fit(X_train, y_train_bin)
        prob = clf.predict_proba(X_val)[:, 1]
        pred = (prob >= 0.5).astype(int)
        metrics = {
            "name": "LGBMClassifier",
            "auc": roc_auc_score(y_val_bin, prob) if y_val_bin.max() > y_val_bin.min() else float("nan"),
            "precision": precision_score(y_val_bin, pred, zero_division=0),
            "recall": recall_score(y_val_bin, pred, zero_division=0),
            "f1": f1_score(y_val_bin, pred, zero_division=0),
        }
        candidates.append((clf, prob, pred, metrics))

    # Winner = highest AUC (then F1)
    best = max(
        candidates,
        key=lambda c: (
            c[3]["auc"] if c[3]["auc"] == c[3]["auc"] else -1.0,
            c[3]["f1"],
        ),
    )
    return best, candidates


def stage_c_magnitude(
    X_train, y_train, X_val, y_val, n_estimators: int, seed: int, lgb
):
    train_mask = y_train > 0
    val_mask = y_val > 0
    empty = {
        "mae": float("nan"),
        "r2": float("nan"),
        "name": "n/a",
    }
    if train_mask.sum() == 0 or val_mask.sum() == 0:
        print(
            "WARNING: Stage C skipped — no growth>0 rows in train or val.",
            file=sys.stderr,
        )
        return None, None, None, empty

    X_tr, y_tr = X_train[train_mask], y_train[train_mask]
    X_va, y_va = X_val[val_mask], y_val[val_mask]

    candidates = []

    if lgb is not None:
        reg = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        reg.fit(X_tr, y_tr)
        pred = reg.predict(X_va)
        metrics = {
            "name": "LGBMRegressor",
            "mae": mean_absolute_error(y_va, pred),
            "r2": r2_score(y_va, pred),
        }
        candidates.append((reg, pred, val_mask, metrics))
        print(
            f"  LGBMRegressor             MAE={metrics['mae']:.4f}  "
            f"R^2={metrics['r2']:.4f}"
        )

    rf = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=seed,
        n_jobs=-1,
        min_samples_leaf=2,
    )
    rf.fit(X_tr, y_tr)
    pred = rf.predict(X_va)
    metrics = {
        "name": "RandomForestRegressor",
        "mae": mean_absolute_error(y_va, pred),
        "r2": r2_score(y_va, pred),
    }
    candidates.append((rf, pred, val_mask, metrics))
    print(
        f"  RandomForestRegressor     MAE={metrics['mae']:.4f}  "
        f"R^2={metrics['r2']:.4f}"
    )

    # Lowest MAE wins; ties prefer LightGBM (listed first when present).
    best = min(candidates, key=lambda c: (c[3]["mae"], 0 if "LGBM" in c[3]["name"] else 1))
    return best


def stage_negbin(X_train, y_train, X_val, y_val, sm):
    if sm is None:
        return None, None, {"mae": float("nan"), "pseudo_r2": float("nan")}

    from statsmodels.discrete.discrete_model import NegativeBinomial

    X_tr = sm.add_constant(X_train, has_constant="add")
    X_va = sm.add_constant(X_val, has_constant="add")

    # Count-like target; clip negatives just in case
    y_tr = np.clip(y_train, 0, None)
    y_va = np.clip(y_val, 0, None)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = NegativeBinomial(y_tr, X_tr)
            result = model.fit(disp=False, maxiter=200, method="bfgs")
        pred = np.asarray(result.predict(X_va), dtype=np.float64)
        mae = mean_absolute_error(y_va, pred)
        pseudo = float(getattr(result, "prsquared", float("nan")))
        return result, pred, {"mae": mae, "pseudo_r2": pseudo}
    except Exception as exc:  # noqa: BLE001
        print(
            f"WARNING: NegativeBinomial fit failed ({exc}); trying GLM NB.",
            file=sys.stderr,
        )
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                glm = sm.GLM(y_tr, X_tr, family=sm.families.NegativeBinomial())
                result = glm.fit(maxiter=200)
            pred = np.asarray(result.predict(X_va), dtype=np.float64)
            mae = mean_absolute_error(y_va, pred)
            try:
                pseudo = float(1.0 - result.llf / result.llnull)
            except Exception:  # noqa: BLE001
                pseudo = float("nan")
            return result, pred, {"mae": mae, "pseudo_r2": pseudo}
        except Exception as exc2:  # noqa: BLE001
            print(
                f"WARNING: GLM NegativeBinomial also failed ({exc2}).",
                file=sys.stderr,
            )
            return None, None, {"mae": float("nan"), "pseudo_r2": float("nan")}


def main() -> int:
    args = parse_args()
    if not args.input.is_file():
        print(f"ERROR: input not found: {args.input}", file=sys.stderr)
        return 1
    if not args.timeline.is_file():
        print(
            f"ERROR: timeline not found: {args.timeline}\n"
            "Run scripts/06_true_citation_counts.py first.",
            file=sys.stderr,
        )
        return 1

    lgb = try_import_lightgbm()
    sm = try_import_statsmodels()

    print(f"Input:    {args.input}")
    print(f"Timeline: {args.timeline}")

    papers = load_papers(args.input)
    timeline = load_timeline(args.timeline)
    rows = build_dataset_from_timeline(papers, timeline)
    train_rows, val_rows = split_train_val(rows)

    print(
        f"Eligible (year ≤ {FEATURE_AS_OF_YEAR}): {len(rows):,} | "
        f"train (year ≤ {TRAIN_MAX_YEAR}): {len(train_rows):,} | "
        f"val (year in {sorted(VAL_YEARS)}): {len(val_rows):,}"
    )
    if not train_rows or not val_rows:
        print("ERROR: empty train or validation split.", file=sys.stderr)
        return 1

    age_lookup, train_mean_growth = build_expected_growth_lookup(train_rows)
    apply_expected_growth(train_rows, age_lookup, train_mean_growth)
    apply_expected_growth(val_rows, age_lookup, train_mean_growth)
    print(
        f"expected_growth_for_age: {len(age_lookup)} age bins from train; "
        f"fallback mean growth = {train_mean_growth:.4f}"
    )

    venue_categories = sorted({r["venue"] for r in rows if r["venue"]})
    print(f"Venue one-hot categories ({len(venue_categories)}): {venue_categories}")

    X_train, feature_names = build_feature_matrix(train_rows, venue_categories)
    X_val, _ = build_feature_matrix(val_rows, venue_categories)
    y_train = np.array([r["actual_growth"] for r in train_rows], dtype=np.float64)
    y_val = np.array([r["actual_growth"] for r in val_rows], dtype=np.float64)
    y_train_bin = (y_train > 0).astype(int)
    y_val_bin = (y_val > 0).astype(int)

    print(
        f"\nLabel sanity — train growth>0: {y_train_bin.mean():.1%} | "
        f"val growth>0: {y_val_bin.mean():.1%} | "
        f"train mean growth: {y_train.mean():.3f} | val mean: {y_val.mean():.3f}"
    )

    # --- Stage A -------------------------------------------------------------
    print("\n--- Stage A: naive RandomForestRegressor (raw growth) ---")
    model_a, pred_a, metrics_a = stage_a_naive_rf(
        X_train, y_train, X_val, y_val, args.n_estimators, args.seed
    )
    print(f"  MAE={metrics_a['mae']:.4f}  R^2={metrics_a['r2']:.4f}")

    # --- Stage B -------------------------------------------------------------
    print("\n--- Stage B: will_gain_citation classifier ---")
    best_b, all_b = stage_b_classifier(
        X_train, y_train_bin, X_val, y_val_bin, args.n_estimators, args.seed, lgb
    )
    model_b, prob_b, pred_b, metrics_b = best_b
    for _, _, _, m in all_b:
        print(
            f"  {m['name']:<24} AUC={m['auc']:.4f}  "
            f"P={m['precision']:.4f}  R={m['recall']:.4f}  F1={m['f1']:.4f}"
        )
    print(f"  → selected: {metrics_b['name']}")

    # --- Stage C -------------------------------------------------------------
    print("\n--- Stage C: growth-magnitude regressor (growth > 0 only) ---")
    print(
        f"  (fit on growth>0: n_train={int((y_train > 0).sum()):,}, "
        f"n_val={int((y_val > 0).sum()):,})"
    )
    model_c, _pred_c_nz, _val_mask_c, metrics_c = stage_c_magnitude(
        X_train, y_train, X_val, y_val, args.n_estimators, args.seed, lgb
    )
    if model_c is None:
        pred_c_full = np.zeros_like(y_val, dtype=np.float64)
    else:
        # CSV: magnitude only where Stage B predicts will_gain=1; else 0.
        pred_c_full = np.where(pred_b == 1, model_c.predict(X_val), 0.0)
        print(f"  → selected: {metrics_c['name']}")

    # --- Negative Binomial ---------------------------------------------------
    print("\n--- Negative Binomial (count model) ---")
    nb_result, pred_nb, metrics_nb = stage_negbin(
        X_train, y_train, X_val, y_val, sm
    )
    if pred_nb is None:
        pred_nb = np.full_like(y_val, np.nan)
        print("  (skipped)")
    else:
        print(
            f"  MAE={metrics_nb['mae']:.4f}  "
            f"pseudo-R^2={metrics_nb['pseudo_r2']:.4f}"
        )

    # --- Feature importances B & C ------------------------------------------
    print_importances(f"Stage B — {metrics_b['name']}", model_b, feature_names)
    if model_c is not None:
        print_importances(f"Stage C — {metrics_c['name']}", model_c, feature_names)

    # --- Final summary table -------------------------------------------------
    print("\n=== Final summary ===")
    print(f"{'model':<42} {'metrics'}")
    print(
        f"{'Stage A: naive baseline (RF reg)':<42} "
        f"MAE={metrics_a['mae']:.4f}  R^2={metrics_a['r2']:.4f}"
    )
    print(
        f"{'Stage B: ' + metrics_b['name']:<42} "
        f"AUC={metrics_b['auc']:.4f}  P={metrics_b['precision']:.4f}  "
        f"R={metrics_b['recall']:.4f}  F1={metrics_b['f1']:.4f}"
    )
    print(
        f"{'Stage C: ' + metrics_c['name'] + ' (growth>0)':<42} "
        f"MAE={metrics_c['mae']:.4f}  R^2={metrics_c['r2']:.4f}"
    )
    print(
        f"{'Negative Binomial (count model)':<42} "
        f"MAE={metrics_nb['mae']:.4f}  pseudo-R^2={metrics_nb['pseudo_r2']:.4f}"
    )

    # --- Persist -------------------------------------------------------------
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "feature_names": feature_names,
        "venue_categories": venue_categories,
        "age_lookup": age_lookup,
        "train_mean_growth": train_mean_growth,
        "feature_as_of_year": FEATURE_AS_OF_YEAR,
        "label_end_year": LABEL_END_YEAR,
        "train_max_year": TRAIN_MAX_YEAR,
        "val_years": sorted(VAL_YEARS),
        "timeline_path": str(args.timeline),
    }
    joblib.dump({"model": model_a, "stage": "A", **meta, "metrics": metrics_a}, MODEL_PATH_A)
    joblib.dump(
        {
            "model": model_b,
            "stage": "B",
            "model_name": metrics_b["name"],
            **meta,
            "metrics": metrics_b,
        },
        MODEL_PATH_B,
    )
    if model_c is not None:
        joblib.dump(
            {
                "model": model_c,
                "stage": "C",
                "model_name": metrics_c["name"],
                **meta,
                "metrics": metrics_c,
            },
            MODEL_PATH_C,
        )
    print(f"\nSaved {MODEL_PATH_A}")
    print(f"Saved {MODEL_PATH_B}")
    if model_c is not None:
        print(f"Saved {MODEL_PATH_C}")

    with PRED_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "paper_id",
                "actual_growth",
                "predicted_growth_stageA",
                "predicted_will_gain_stageB",
                "predicted_prob_stageB",
                "predicted_growth_stageC",
                "predicted_growth_negbinomial",
                "paper_age_years",
            ],
        )
        writer.writeheader()
        for i, row in enumerate(val_rows):
            nb_val = pred_nb[i]
            writer.writerow(
                {
                    "paper_id": row["paper_id"],
                    "actual_growth": row["actual_growth"],
                    "predicted_growth_stageA": float(pred_a[i]),
                    "predicted_will_gain_stageB": int(pred_b[i]),
                    "predicted_prob_stageB": float(prob_b[i]),
                    "predicted_growth_stageC": float(pred_c_full[i]),
                    "predicted_growth_negbinomial": (
                        float(nb_val) if nb_val == nb_val else ""
                    ),
                    "paper_age_years": row["paper_age_years"],
                }
            )
    print(f"Saved predictions → {PRED_PATH} ({len(val_rows):,} val rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
