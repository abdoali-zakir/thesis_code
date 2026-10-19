#!/usr/bin/env python3
"""
Paired bootstrap over validation papers for AUC differences between Track A models.

Resample the 12,885 validation ids with replacement (same resample applied to every model),
recompute AUC per model on the resample, and take the difference. Reports the point estimate,
the bootstrap standard error, a percentile 95% CI, and the share of resamples where the
difference is <= 0. Also reported per age stratum (1y = published 2024, 2y = published 2023).

Models compared (all on identical ids, from saved prediction CSVs):
  baseline_stageBC   models/predictions_vs_actual.csv            predicted_prob_stageB
  gnn                models/gnn_predictions_vs_actual.csv        predicted_prob_gnn
  lag_lightgbm       models/cdchgn_style/lag_lightgbm_predictions.csv  predicted_prob_lag   (seed 0)
  lag_lightgbm_nolag models/cdchgn_style/lag_lightgbm_nolag_predictions.csv predicted_prob_nolag (seed 0)

The bootstrap captures validation-sample variance only. Seed-to-seed variance of the
LightGBM models (std ~0.004 AUC across 5 seeds) is a separate source and is reported in
docs/results/lag_lightgbm.md; Thesis B models are single runs.

Usage:
  python scripts/temporal/paired_bootstrap.py --n-boot 2000 --seed 0
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

MODELS = {
    "baseline_stageBC": (ROOT / "models" / "predictions_vs_actual.csv", "predicted_prob_stageB"),
    "gnn": (ROOT / "models" / "gnn_predictions_vs_actual.csv", "predicted_prob_gnn"),
    "lag_lightgbm": (ROOT / "models" / "cdchgn_style" / "lag_lightgbm_predictions.csv", "predicted_prob_lag"),
    "lag_lightgbm_nolag": (ROOT / "models" / "cdchgn_style" / "lag_lightgbm_nolag_predictions.csv", "predicted_prob_nolag"),
}
AGE_LABEL = {0: "age_1y (pub 2024)", 1: "age_2y (pub 2023)"}


def fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    """Rank-based AUC (Mann-Whitney), ties handled by average rank. Same value as sklearn."""
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    s_sorted = s[order]
    # average ranks for ties
    i = 0
    n = len(s)
    while i < n:
        j = i
        while j + 1 < n and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    n_pos = y.sum()
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def load_aligned() -> tuple[pd.DataFrame, list[str]]:
    base = None
    names = []
    for name, (path, col) in MODELS.items():
        if not path.is_file():
            print(f"  skip {name}: {path} missing")
            continue
        df = pd.read_csv(path, usecols=["paper_id", "actual_growth", col, "paper_age_years"]).rename(columns={col: name})
        if base is None:
            base = df
        else:
            assert set(df.paper_id) == set(base.paper_id), f"{name}: id set differs"
            m = base.merge(df[["paper_id", "actual_growth", name]], on="paper_id", suffixes=("", "_x"))
            assert (m["actual_growth"] == m["actual_growth_x"]).all(), f"{name}: labels differ"
            base = m.drop(columns=["actual_growth_x"])
        names.append(name)
    return base, names


def bootstrap(df: pd.DataFrame, names: list[str], n_boot: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    y = (df["actual_growth"].to_numpy() > 0).astype(int)
    S = {n: df[n].to_numpy(dtype=np.float64) for n in names}
    ages = df["paper_age_years"].to_numpy()
    strata = {"all": np.ones(len(df), dtype=bool)}
    for a, lab in AGE_LABEL.items():
        strata[lab] = ages == a

    out = {}
    for stratum, mask in strata.items():
        idx_pool = np.where(mask)[0]
        point = {n: float(roc_auc_score(y[mask], S[n][mask])) for n in names}
        boots = {n: np.empty(n_boot) for n in names}
        for b in range(n_boot):
            idx = rng.choice(idx_pool, size=len(idx_pool), replace=True)
            yb = y[idx]
            for n in names:
                boots[n][b] = fast_auc(yb, S[n][idx])
        pairs = {}
        for a, b_ in itertools.combinations(names, 2):
            d = boots[a] - boots[b_]
            pairs[f"{a} - {b_}"] = {
                "delta_auc": point[a] - point[b_],
                "boot_se": float(np.nanstd(d, ddof=1)),
                "ci95": [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))],
                "p_delta_le_0": float(np.mean(d <= 0)),
                "p_delta_ge_0": float(np.mean(d >= 0)),
            }
        out[stratum] = {
            "n": int(mask.sum()),
            "auc": point,
            "auc_boot_se": {n: float(np.nanstd(boots[n], ddof=1)) for n in names},
            "pairs": pairs,
        }
    return out


def fmt(res: dict, n_boot: int) -> str:
    lines = [f"Paired bootstrap over validation papers, {n_boot} resamples, same resample for every model.\n"]
    for stratum, r in res.items():
        lines.append(f"### {stratum} (n = {r['n']})\n")
        lines.append("| model | AUC | bootstrap SE |\n|---|---:|---:|")
        for n, v in r["auc"].items():
            lines.append(f"| {n} | {v:.4f} | {r['auc_boot_se'][n]:.4f} |")
        lines.append("\n| difference | delta AUC | SE | 95% CI | P(delta <= 0) |\n|---|---:|---:|---|---:|")
        for k, p in r["pairs"].items():
            lo, hi = p["ci95"]
            star = "" if lo <= 0 <= hi else " *"
            lines.append(f"| {k} | {p['delta_auc']:+.4f} | {p['boot_se']:.4f} | [{lo:+.4f}, {hi:+.4f}]{star} | {p['p_delta_le_0']:.3f} |")
        lines.append("")
    lines.append("`*` = 95% CI excludes 0. Differences are first-minus-second. Validation-sample variance only; "
                 "LightGBM seed variance is not included (Thesis B models are single runs).")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-json", type=Path, default=ROOT / "models" / "cdchgn_style" / "paired_bootstrap_auc.json")
    ap.add_argument("--out-md", type=Path, default=ROOT / "docs" / "results" / "paired_bootstrap_auc.md")
    args = ap.parse_args()

    df, names = load_aligned()
    print(f"{len(df):,} validation ids aligned across {names}")
    # sanity: rank AUC equals sklearn on the full set
    y = (df["actual_growth"].to_numpy() > 0).astype(int)
    for n in names:
        assert abs(fast_auc(y, df[n].to_numpy(float)) - roc_auc_score(y, df[n])) < 1e-10
    res = bootstrap(df, names, args.n_boot, args.seed)
    text = fmt(res, args.n_boot)
    print("\n" + text)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({"n_boot": args.n_boot, "seed": args.seed, "models": {n: str(MODELS[n][0].relative_to(ROOT)) for n in names}, "results": res}, indent=2))
    args.out_md.write_text("# Paired bootstrap: AUC differences on Track A validation\n\n" + text + "\n")
    print(f"\nSaved {args.out_json}\nSaved {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
