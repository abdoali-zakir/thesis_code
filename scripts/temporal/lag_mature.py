#!/usr/bin/env python3
"""
Lag LightGBM on the mature-cohort holdout (slice 4 step 4).

Same origin 2024 features and 2025 label as scripts/temporal/lag_lightgbm.py. The validation
set is the fixed 15% holdout of papers published 2018-2021 from configs/cdchgn_style/stage1.yaml
(same sampler as scripts/temporal/cohorts.py, so the ids match the GNN runs). Those papers, and
the fixed 10% tuning slice, are excluded from training and from the age-lookup fit. The tuning
slice is not used to fit LightGBM (there is no checkpoint); it is held out so the training rows
match the GNN.

    ./venv/bin/python scripts/temporal/lag_mature.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from scripts.temporal import cohorts  # noqa: E402
from scripts.temporal import snapshots as snap  # noqa: E402
from scripts.temporal.lag_features import LAG_FEATURE_NAMES, build_lag_matrix, leakage_check  # noqa: E402
from scripts.temporal.lag_lightgbm import (  # noqa: E402
    fit_two_stage,
    fmt_summary,
    import_thesis_b,
    load_config,
    stratified,
    summarize,
)

OUT_DIR = ROOT / "models" / "cdchgn_style"
MD_PATH = ROOT / "docs" / "results" / "lag_lightgbm_mature.md"


def main() -> int:
    lag_cfg = load_config(ROOT / "configs" / "cdchgn_style" / "lag_lightgbm.yaml")
    stage = snap.load_config(ROOT / "configs" / "cdchgn_style" / "stage1.yaml")
    ccfg = stage["cohorts"]
    mc = ccfg["track_a_mature"]
    tb = import_thesis_b()
    origin, label_year = tb.FEATURE_AS_OF_YEAR, tb.LABEL_END_YEAR
    assert origin == 2024 and label_year == 2025

    papers = tb.load_papers(lag_cfg["data"]["subset"])
    timeline = tb.load_timeline(lag_cfg["data"]["timeline"])
    rows = tb.build_dataset_from_timeline(papers, timeline)
    by_id = {r["paper_id"]: r for r in rows}

    hold_years = [int(y) for y in mc["holdout_pub_years"]]
    eligible = [r["paper_id"] for r in rows if r["year"] in hold_years]
    holdout = set(cohorts._sample(eligible, float(mc["holdout_fraction"]), int(mc["holdout_seed"])))
    train_pool = [r["paper_id"] for r in rows if r["year"] <= tb.TRAIN_MAX_YEAR and r["paper_id"] not in holdout]
    tune = set(cohorts._sample(train_pool, float(ccfg["tune_fraction"]), int(ccfg["tune_seed"])))
    train_rows = [by_id[i] for i in train_pool if i not in tune]
    val_rows = [by_id[i] for i in sorted(holdout)]
    assert not ({r["paper_id"] for r in train_rows} & holdout)
    assert not ({r["paper_id"] for r in train_rows} & tune)
    print(f"mature: train {len(train_rows):,} | tune held out {len(tune):,} | val {len(val_rows):,} of {len(eligible):,} eligible")

    age_lookup, fallback = tb.build_expected_growth_lookup(train_rows)
    tb.apply_expected_growth(train_rows, age_lookup, fallback)
    tb.apply_expected_growth(val_rows, age_lookup, fallback)
    # the lookup must not see holdout or tuning labels
    fit_ids = {r["paper_id"] for r in train_rows}
    assert not (fit_ids & holdout) and not (fit_ids & tune)

    venues = sorted({r["venue"] for r in rows if r["venue"]})
    X_tr_tab, tab_names = tb.build_feature_matrix(train_rows, venues)
    X_va_tab, _ = tb.build_feature_matrix(val_rows, venues)
    X_tr_lag = build_lag_matrix(timeline, train_rows, origin)
    X_va_lag = build_lag_matrix(timeline, val_rows, origin)
    leak = {"train": leakage_check(timeline, train_rows, origin), "val": leakage_check(timeline, val_rows, origin)}
    assert leak["train"]["identical_after_truncation"] and leak["val"]["identical_after_truncation"]
    for r in val_rows:
        assert r["actual_growth"] == snap.year_count(timeline, r["paper_id"], label_year)
    print("leakage check:", {k: v["identical_after_truncation"] for k, v in leak.items()})

    X_tr = np.hstack([X_tr_tab, X_tr_lag])
    X_va = np.hstack([X_va_tab, X_va_lag])
    y_tr = np.array([r["actual_growth"] for r in train_rows], dtype=np.float64)
    y_va = np.array([r["actual_growth"] for r in val_rows], dtype=np.float64)
    ages_va = np.array([origin - r["year"] for r in val_rows], dtype=int)
    strata = {origin - y: f"pub {y}" for y in hold_years}
    seeds = [int(s) for s in lag_cfg["seeds"]]
    per_seed, frames = [], []
    pids = [r["paper_id"] for r in val_rows]
    for seed in seeds:
        _, _, prob, wg, growth = fit_two_stage(X_tr, y_tr, X_va, lag_cfg["model"], seed)
        res = stratified(y_va, prob, growth, ages_va, strata)
        per_seed.append(res)
        frames.append(pd.DataFrame({"paper_id": pids, "seed": seed, "actual_growth": y_va,
                                    "predicted_will_gain": wg, "predicted_prob": prob,
                                    "predicted_growth": growth, "paper_age_years": ages_va}))
        print(f"seed {seed}: AUC all={res['all']['auc']:.4f} " + " ".join(f"{lab}={res[lab]['auc']:.4f}" for lab in strata.values()))

    summ = summarize(per_seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_df = pd.concat(frames, ignore_index=True)
    all_df[all_df.seed == seeds[0]].drop(columns=["seed"]).to_csv(OUT_DIR / "lag_lightgbm_mature_predictions.csv", index=False)
    all_df.to_csv(OUT_DIR / "lag_lightgbm_mature_predictions_all_seeds.csv", index=False)
    metrics = {"cohort": "track_a_mature", "origin": origin, "label_year": label_year,
               "n_train": len(train_rows), "n_tune_held_out": len(tune), "n_val": len(val_rows),
               "n_eligible": len(eligible), "holdout_seed": mc["holdout_seed"], "tune_seed": ccfg["tune_seed"],
               "holdout_sha256_16": cohorts._ids_hash(sorted(holdout)), "tune_sha256_16": cohorts._ids_hash(sorted(tune)),
               "leakage_check": leak, "seeds": seeds, "per_seed": per_seed, "summary": summ,
               "note": "tuning slice excluded from training so the rows match the GNN; it is not used to select anything here"}
    (OUT_DIR / "lag_lightgbm_mature_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    md = [f"# Lag LightGBM, mature cohort (origin {origin}, label {label_year})", "",
          f"Train {len(train_rows):,} (pub ≤ 2022, minus the {len(holdout):,} holdout and the {len(tune):,} tuning-slice papers). "
          f"Val {len(val_rows):,} of {len(eligible):,} papers published {hold_years[0]}–{hold_years[-1]} "
          f"(seed {mc['holdout_seed']}, sha256/16 `{metrics['holdout_sha256_16']}`). Seeds {seeds}.", "",
          "Leakage: lag matrices identical after deleting timeline years > 2024 "
          f"(train {leak['train']['identical_after_truncation']}, val {leak['val']['identical_after_truncation']}). "
          "Age lookup fit on the training rows only. Every validation label equals the 2025 timeline bucket.", "",
          fmt_summary("Lag LightGBM", summ), ""]
    MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    MD_PATH.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n{fmt_summary('Lag LightGBM', summ)}")
    print(f"Saved {OUT_DIR / 'lag_lightgbm_mature_predictions_all_seeds.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
