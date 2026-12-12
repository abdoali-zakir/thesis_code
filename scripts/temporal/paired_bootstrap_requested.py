#!/usr/bin/env python3
"""
Paired bootstrap (resample validation papers) for the requested comparisons:
  tabemb_title_abs vs lag_lightgbm  (both cohorts)
  sage_cites vs lag_lightgbm        (both cohorts)

Uses seed-0 (or single-run) probabilities. Same resample applied to both models.

  ./venv/bin/python scripts/temporal/paired_bootstrap_requested.py --n-boot 2000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from scripts.temporal.paired_bootstrap import fast_auc  # noqa: E402

STYLE = ROOT / "models" / "cdchgn_style"
OUT_JSON = STYLE / "paired_bootstrap_requested.json"
OUT_MD = ROOT / "docs" / "results" / "paired_bootstrap_requested.md"

COHORTS = {
    "track_a": {
        "lag_lightgbm": (STYLE / "lag_lightgbm_predictions.csv", "predicted_prob_lag", "predicted_prob"),
        "tabemb_title_abs": (STYLE / "tabemb_title_abs_predictions.csv", "predicted_prob", "predicted_prob"),
        "sage_cites": (STYLE / "stage1_sage_cites" / "predictions.csv", "predicted_prob", "predicted_prob"),
        "age_map": {0: "age_1y (pub 2024)", 1: "age_2y (pub 2023)"},
    },
    "track_a_mature": {
        "lag_lightgbm": (STYLE / "lag_lightgbm_mature_predictions.csv", "predicted_prob", "predicted_prob"),
        "tabemb_title_abs": (STYLE / "tabemb_title_abs_mature_predictions.csv", "predicted_prob", "predicted_prob"),
        "sage_cites": (STYLE / "stage1_sage_cites_mature" / "predictions.csv", "predicted_prob", "predicted_prob"),
        "age_map": "pub_year",
    },
}
PAIRS = [
    ("tabemb_title_abs", "lag_lightgbm"),
    ("sage_cites", "lag_lightgbm"),
]


def _load(path: Path, col_candidates: tuple[str, ...]) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "seed" in df.columns:
        df = df[df["seed"] == df["seed"].min()].copy()
    col = next(c for c in col_candidates if c in df.columns)
    return df[["paper_id", "actual_growth", "paper_age_years", col]].rename(columns={col: "prob"})


def bootstrap_pair(child: pd.DataFrame, parent: pd.DataFrame, age_map, n_boot: int, seed: int) -> dict:
    merged = child.merge(parent, on="paper_id", suffixes=("_c", "_p"))
    y = (merged["actual_growth_c"].to_numpy() > 0).astype(int)
    sc = merged["prob_c"].to_numpy(float)
    sp = merged["prob_p"].to_numpy(float)
    ages = merged["paper_age_years_c"].to_numpy(int)
    strata = {"all": np.ones(len(merged), bool)}
    if age_map == "pub_year":
        for age in sorted(set(ages.tolist())):
            strata[f"pub {2024 - int(age)}"] = ages == age
    else:
        for a, lab in age_map.items():
            strata[lab] = ages == a
    rng = np.random.default_rng(seed)
    out = {}
    for lab, mask in strata.items():
        idx_pool = np.where(mask)[0]
        if len(idx_pool) < 20 or int(y[mask].min()) == int(y[mask].max()):
            continue
        point = float(roc_auc_score(y[mask], sc[mask]) - roc_auc_score(y[mask], sp[mask]))
        diffs = np.empty(n_boot)
        for b in range(n_boot):
            idx = rng.choice(idx_pool, size=len(idx_pool), replace=True)
            diffs[b] = fast_auc(y[idx], sc[idx]) - fast_auc(y[idx], sp[idx])
        out[lab] = {
            "delta_auc": point,
            "boot_se": float(np.std(diffs, ddof=1)),
            "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            "p_delta_le_0": float(np.mean(diffs <= 0)),
            "n": int(mask.sum()),
            "n_boot": n_boot,
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    results = {}
    lines = [
        "# Paired bootstrap (requested): title_abs vs lag; sage_cites vs lag",
        "",
        f"Resample validation papers ({args.n_boot} draws, seed {args.seed}). "
        "Seed-0 / single-run probabilities. Difference = child − parent.",
        "",
        "| cohort | comparison | stratum | delta AUC | 95% CI | P(Δ≤0) |",
        "|---|---|---|---:|---|---:|",
    ]
    for cohort, spec in COHORTS.items():
        frames = {}
        for name in ("lag_lightgbm", "tabemb_title_abs", "sage_cites"):
            path, *cols = spec[name]
            if not path.is_file():
                print(f"skip {cohort}/{name}: missing {path}")
                continue
            # lag track_a uses predicted_prob_lag; others predicted_prob
            frames[name] = _load(path, (cols[0], cols[1] if len(cols) > 1 else cols[0], "predicted_prob", "predicted_prob_lag"))
        results[cohort] = {}
        for child, parent in PAIRS:
            if child not in frames or parent not in frames:
                continue
            cell = bootstrap_pair(frames[child], frames[parent], spec["age_map"], args.n_boot, args.seed)
            results[cohort][f"{child} - {parent}"] = cell
            for lab, r in cell.items():
                lo, hi = r["ci95"]
                lines.append(
                    f"| {cohort} | {child} - {parent} | {lab} | {r['delta_auc']:+.4f} | "
                    f"[{lo:+.4f}, {hi:+.4f}] | {r['p_delta_le_0']:.3f} |"
                )
            print(f"{cohort} {child}-{parent}: all {cell['all']['delta_auc']:+.4f} {cell['all']['ci95']}")
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"n_boot": args.n_boot, "seed": args.seed, "results": results}, indent=2), encoding="utf-8")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_MD}\nWrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
