#!/usr/bin/env python3
"""
Lag LightGBM baseline for Track A (docs/cdchgn_plan.md, weeks 1-2, CORE, no GPU).

Thesis B tabular features (built with the unmodified helpers in scripts/04_train_baseline.py)
plus timeline lag features at origin 2024: cites in 2024, cites in 2023, their ratio, and
missing indicators (scripts/temporal/lag_features.py). Two-stage like Thesis B: a classifier
for will_gain (primary metric AUC) and a regressor for magnitude on growth > 0 rows.

Five seeds. Results stratified by paper age (1y = published 2024, 2y = published 2023).
The same seeds are run without the lag block so the lag lift is visible. Thesis B
baseline and GNN probabilities are scored on the same validation ids for reference.

Usage:
  python scripts/temporal/lag_lightgbm.py --config configs/cdchgn_style/lag_lightgbm.yaml
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score, mean_absolute_error, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from scripts.temporal.lag_features import LAG_FEATURE_NAMES, build_lag_matrix, leakage_check  # noqa: E402
from scripts.temporal.metrics import (  # noqa: E402
    THESIS_B_CSVS,
    mean_absolute_log_error,
    root_mean_squared_log_error,
)


def import_thesis_b():
    """Import scripts/04_train_baseline.py read-only (name starts with a digit)."""
    path = ROOT / "scripts" / "04_train_baseline.py"
    spec = importlib.util.spec_from_file_location("thesis_b_baseline", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for k in ("subset", "timeline"):
        cfg["data"][k] = ROOT / cfg["data"][k]
    cfg["output"]["dir"] = ROOT / cfg["output"]["dir"]
    cfg["output"]["results_md"] = ROOT / cfg["output"]["results_md"]
    return cfg


def lgb_params(block: dict, seed: int) -> dict:
    p = {
        "n_estimators": block["n_estimators"],
        "learning_rate": block.get("learning_rate", 0.1),
        "num_leaves": block.get("num_leaves", 31),
        "feature_fraction": block.get("feature_fraction", 1.0),
        "bagging_fraction": block.get("bagging_fraction", 1.0),
        "bagging_freq": block.get("bagging_freq", 0),
        "random_state": seed,
        "bagging_seed": seed,
        "feature_fraction_seed": seed,
        "n_jobs": 2,   # this laptop has 6 GB RAM; -1 (one thread per core) swaps and does not finish
        "verbose": -1,
    }
    if block.get("class_weight"):
        p["class_weight"] = block["class_weight"]
    return p


def classification_block(y_bin: np.ndarray, prob: np.ndarray) -> dict:
    if y_bin.max() == y_bin.min():
        return {"n": int(len(y_bin)), "auc": float("nan"), "f1_at_0.5": float("nan"), "pos_rate": float(y_bin.mean())}
    return {
        "n": int(len(y_bin)),
        "auc": float(roc_auc_score(y_bin, prob)),
        "f1_at_0.5": float(f1_score(y_bin, (prob >= 0.5).astype(int), zero_division=0)),
        "pos_rate": float(y_bin.mean()),
    }


def regression_block(y: np.ndarray, pred: np.ndarray) -> dict:
    return {
        "mae": float(mean_absolute_error(y, pred)),
        "rmsle": root_mean_squared_log_error(pred, y),
        "male": mean_absolute_log_error(pred, y),
    }


def stratified(y: np.ndarray, prob: np.ndarray, pred: np.ndarray, ages: np.ndarray, strata: dict) -> dict:
    y_bin = (y > 0).astype(int)
    out = {"all": {**classification_block(y_bin, prob), **regression_block(y, pred)}}
    for age, label in strata.items():
        m = ages == int(age)
        if m.sum() == 0:
            continue
        out[label] = {**classification_block(y_bin[m], prob[m]), **regression_block(y[m], pred[m])}
    return out


def fit_two_stage(X_tr, y_tr, X_va, cfg_model: dict, seed: int):
    import lightgbm as lgb

    y_tr_bin = (y_tr > 0).astype(int)
    clf = lgb.LGBMClassifier(**lgb_params(cfg_model["classifier"], seed))
    clf.fit(X_tr, y_tr_bin)
    prob = clf.predict_proba(X_va)[:, 1]
    will_gain = (prob >= 0.5).astype(int)

    reg = lgb.LGBMRegressor(**lgb_params(cfg_model["regressor"], seed))
    reg.fit(X_tr[y_tr > 0], y_tr[y_tr > 0])
    growth = np.where(will_gain == 1, np.clip(reg.predict(X_va), 0.0, None), 0.0)
    return clf, reg, prob, will_gain, growth


def summarize(per_seed: list[dict]) -> dict:
    """mean and std over seeds for each stratum/metric."""
    out = {}
    for stratum in per_seed[0]:
        out[stratum] = {}
        for metric in per_seed[0][stratum]:
            vals = np.array([s[stratum][metric] for s in per_seed], dtype=np.float64)
            out[stratum][metric] = {"mean": float(np.nanmean(vals)), "std": float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0}
    return out


def fmt_summary(title: str, summ: dict, metrics=("auc", "f1_at_0.5", "mae", "rmsle", "male")) -> str:
    lines = [f"### {title}", "", "| stratum | n | " + " | ".join(metrics) + " |", "|---|---:|" + "---:|" * len(metrics)]
    for stratum, d in summ.items():
        cells = [f"{d[m]['mean']:.4f} ± {d[m]['std']:.4f}" if m in d else "-" for m in metrics]
        lines.append(f"| {stratum} | {int(d['n']['mean'])} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def fmt_reference(title: str, ref: dict, metrics=("auc", "f1_at_0.5", "mae", "rmsle", "male")) -> str:
    lines = [f"### {title}", "", "| stratum | n | " + " | ".join(metrics) + " |", "|---|---:|" + "---:|" * len(metrics)]
    for stratum, d in ref.items():
        lines.append(f"| {stratum} | {d['n']} | " + " | ".join(f"{d[m]:.4f}" for m in metrics) + " |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "cdchgn_style" / "lag_lightgbm.yaml")
    args = ap.parse_args()
    args.config = args.config.resolve()
    cfg = load_config(args.config)

    tb = import_thesis_b()
    sp = cfg["split"]
    origin, label_year = int(sp["origin"]), int(sp["label_year"])
    # The Thesis B helpers hard-code FEATURE_AS_OF_YEAR / LABEL_END_YEAR. Refuse to run
    # with a config that silently disagrees with the helpers we reuse.
    assert origin == tb.FEATURE_AS_OF_YEAR and label_year == tb.LABEL_END_YEAR, (
        f"config origin/label {origin}/{label_year} differ from 04_train_baseline.py "
        f"{tb.FEATURE_AS_OF_YEAR}/{tb.LABEL_END_YEAR}; lag baseline only defined for Track A"
    )
    assert int(sp["train_max_pub_year"]) == tb.TRAIN_MAX_YEAR and set(sp["val_pub_years"]) == tb.VAL_YEARS

    print(f"Config: {args.config}")
    papers = tb.load_papers(cfg["data"]["subset"])
    timeline = tb.load_timeline(cfg["data"]["timeline"])
    rows = tb.build_dataset_from_timeline(papers, timeline)
    train_rows, val_rows = tb.split_train_val(rows)
    print(f"train (pub <= {sp['train_max_pub_year']}): {len(train_rows):,} | val (pub in {sorted(sp['val_pub_years'])}): {len(val_rows):,}")

    age_lookup, fallback = tb.build_expected_growth_lookup(train_rows)
    tb.apply_expected_growth(train_rows, age_lookup, fallback)
    tb.apply_expected_growth(val_rows, age_lookup, fallback)
    venues = sorted({r["venue"] for r in rows if r["venue"]})
    X_tr_tab, tab_names = tb.build_feature_matrix(train_rows, venues)
    X_va_tab, _ = tb.build_feature_matrix(val_rows, venues)

    # --- lag block + leakage check --------------------------------------------------------
    X_tr_lag = build_lag_matrix(timeline, train_rows, origin)
    X_va_lag = build_lag_matrix(timeline, val_rows, origin)
    leak = {}
    if cfg["leakage_check"]["enabled"]:
        leak = {"train": leakage_check(timeline, train_rows, origin), "val": leakage_check(timeline, val_rows, origin)}
        print("Leakage check (lag features identical after deleting timeline years > origin):")
        for k, v in leak.items():
            print(f"  {k}: {v}")
        assert leak["train"]["identical_after_truncation"] and leak["val"]["identical_after_truncation"]
        # Sanity on the missing rule for the young cohort: every 2024 paper is missing at T-1.
        n_pub_origin = sum(1 for r in val_rows if r["year"] == origin)
        assert leak["val"]["n_tm1_missing"] == n_pub_origin, (leak["val"]["n_tm1_missing"], n_pub_origin)

    X_tr = np.hstack([X_tr_tab, X_tr_lag])
    X_va = np.hstack([X_va_tab, X_va_lag])
    feature_names = tab_names + LAG_FEATURE_NAMES
    y_tr = np.array([r["actual_growth"] for r in train_rows], dtype=np.float64)
    y_va = np.array([r["actual_growth"] for r in val_rows], dtype=np.float64)
    ages_va = np.array([r["paper_age_years"] for r in val_rows], dtype=int)
    strata = {int(k): v for k, v in cfg["report"]["age_strata"].items()}

    # Correlation note: how redundant is lag_count_T with the cumulative count on this cohort?
    c_cum = X_va_tab[:, tab_names.index("citation_count_by_2024")]
    c_t = X_va_lag[:, LAG_FEATURE_NAMES.index("lag_count_T")]
    corr = {}
    for age, label in strata.items():
        m = ages_va == age
        corr[label] = float(np.corrcoef(c_cum[m], c_t[m])[0, 1]) if m.sum() > 1 else float("nan")
    corr["all"] = float(np.corrcoef(c_cum, c_t)[0, 1])
    print("corr(citation_count_by_2024, lag_count_T) on val:", {k: round(v, 4) for k, v in corr.items()})

    # --- seeds ----------------------------------------------------------------------------
    seeds = [int(s) for s in cfg["seeds"]]
    per_seed, per_seed_nolag, importances = [], [], []
    frames, frames_nolag = [], []
    pids = [r["paper_id"] for r in val_rows]
    for seed in seeds:
        clf, reg, prob, wg, growth = fit_two_stage(X_tr, y_tr, X_va, cfg["model"], seed)
        res = stratified(y_va, prob, growth, ages_va, strata)
        per_seed.append(res)
        importances.append(clf.feature_importances_.astype(float))
        frames.append(pd.DataFrame({"paper_id": pids, "seed": seed, "actual_growth": y_va,
                                    "predicted_will_gain_lag": wg, "predicted_prob_lag": prob,
                                    "predicted_growth_lag": growth, "paper_age_years": ages_va}))
        print(f"seed {seed}: AUC all={res['all']['auc']:.4f} " + " ".join(f"{lab}={res[lab]['auc']:.4f}" for lab in strata.values() if lab in res))
        if cfg.get("ablation_without_lags"):
            _, _, prob2, wg2, growth2 = fit_two_stage(X_tr_tab, y_tr, X_va_tab, cfg["model"], seed)
            per_seed_nolag.append(stratified(y_va, prob2, growth2, ages_va, strata))
            frames_nolag.append(pd.DataFrame({"paper_id": pids, "seed": seed, "actual_growth": y_va,
                                              "predicted_will_gain_nolag": wg2, "predicted_prob_nolag": prob2,
                                              "predicted_growth_nolag": growth2, "paper_age_years": ages_va}))

    summ = summarize(per_seed)
    summ_nolag = summarize(per_seed_nolag) if per_seed_nolag else None
    paired = None
    if summ_nolag:
        d = np.array([per_seed[i]["all"]["auc"] - per_seed_nolag[i]["all"]["auc"] for i in range(len(seeds))])
        paired = {"mean_delta_auc": float(d.mean()), "std_delta_auc": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
                  "accept_mean_gt_std": bool(d.mean() > (d.std(ddof=1) if len(d) > 1 else 0.0))}
        for age, label in strata.items():
            dd = np.array([per_seed[i][label]["auc"] - per_seed_nolag[i][label]["auc"] for i in range(len(seeds))])
            paired[label] = {"mean_delta_auc": float(dd.mean()), "std_delta_auc": float(dd.std(ddof=1)) if len(dd) > 1 else 0.0}

    imp = np.mean(importances, axis=0)
    imp_table = sorted(zip(feature_names, imp), key=lambda t: -t[1])

    # --- Thesis B reference on the same ids ----------------------------------------------
    reference = {}
    if cfg["report"].get("compare_thesis_b"):
        val_ids = [r["paper_id"] for r in val_rows]
        ref_cols = {"baseline_stageBC": ("predicted_prob_stageB", "predicted_growth_stageC"),
                    "gnn": ("predicted_prob_gnn", "predicted_growth_gnn")}
        for name, (path, _) in THESIS_B_CSVS.items():
            if not Path(path).is_file():
                continue
            df = pd.read_csv(path).set_index("paper_id")
            if set(df.index) != set(val_ids):
                print(f"  reference {name}: id set differs from this run; skipped")
                continue
            df = df.loc[val_ids]
            assert np.allclose(df["actual_growth"].to_numpy(dtype=float), y_va), f"{name}: labels differ"
            pc, gc = ref_cols[name]
            reference[name] = stratified(y_va, df[pc].to_numpy(float), np.clip(df[gc].to_numpy(float), 0, None), ages_va, strata)

    # --- outputs --------------------------------------------------------------------------
    out_dir = cfg["output"]["dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_csv = out_dir / cfg["output"]["predictions_csv"]
    all_lag = pd.concat(frames, ignore_index=True)
    all_lag[all_lag.seed == seeds[0]].drop(columns=["seed"]).to_csv(pred_csv, index=False)
    all_seeds_csv = pred_csv.with_name(pred_csv.stem + "_all_seeds.csv")
    all_lag.to_csv(all_seeds_csv, index=False)
    if frames_nolag and cfg["output"].get("ablation_predictions_csv"):
        abl = out_dir / cfg["output"]["ablation_predictions_csv"]
        all_nolag = pd.concat(frames_nolag, ignore_index=True)
        all_nolag[all_nolag.seed == seeds[0]].drop(columns=["seed"]).to_csv(abl, index=False)
        all_nolag.to_csv(abl.with_name(abl.stem + "_all_seeds.csv"), index=False)

    metrics = {
        "config": str(args.config.relative_to(ROOT)) if args.config.is_relative_to(ROOT) else str(args.config),
        "origin": origin, "label_year": label_year,
        "n_train": len(train_rows), "n_val": len(val_rows),
        "feature_names": feature_names,
        "leakage_check": leak,
        "corr_citation_count_by_2024_vs_lag_count_T_val": corr,
        "seeds": seeds,
        "per_seed": per_seed,
        "summary": summ,
        "ablation_without_lags": {"per_seed": per_seed_nolag, "summary": summ_nolag} if summ_nolag else None,
        "paired_lag_minus_nolag": paired,
        "feature_importance_mean_split_count": [{"feature": f, "importance": float(v)} for f, v in imp_table],
        "thesis_b_reference_same_ids": reference,
    }
    (out_dir / cfg["output"]["metrics_json"]).write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    md = [f"# Lag LightGBM baseline (Track A, origin {origin}, label {label_year})\n",
          f"Config `{metrics['config']}`. Train {len(train_rows):,} papers (pub <= {sp['train_max_pub_year']}), "
          f"val {len(val_rows):,} (pub in {sorted(sp['val_pub_years'])}). Seeds {seeds}. "
          "Primary metric AUC. Values are mean ± std over seeds.\n",
          "Leakage check: lag matrices identical after deleting every timeline year > origin "
          f"(train {leak.get('train', {}).get('identical_after_truncation')}, val {leak.get('val', {}).get('identical_after_truncation')}). "
          f"Val rows missing at T-1 (published {origin}): {leak.get('val', {}).get('n_tm1_missing')}; "
          f"val rows with undefined ratio: {leak.get('val', {}).get('n_ratio_missing')}.\n",
          "corr(citation_count_by_2024, lag_count_T) on val: " + ", ".join(f"{k} {v:.3f}" for k, v in corr.items()) + "\n",
          fmt_summary("Lag LightGBM (tabular + lags)", summ)]
    if summ_nolag:
        md += ["", fmt_summary("Ablation: same seeds, tabular only (no lag block)", summ_nolag), "",
               f"Paired AUC delta (lag minus no-lag) over seeds: all {paired['mean_delta_auc']:+.4f} ± {paired['std_delta_auc']:.4f} "
               f"(accept if mean > std: {paired['accept_mean_gt_std']}); " +
               "; ".join(f"{lab} {paired[lab]['mean_delta_auc']:+.4f} ± {paired[lab]['std_delta_auc']:.4f}" for lab in strata.values())]
    for name, ref in reference.items():
        md += ["", fmt_reference(f"Thesis B reference on the same ids: {name} (single run)", ref)]
    md += ["", "### Classifier feature importance (mean split count over seeds)", "", "| feature | importance |", "|---|---:|"]
    md += [f"| {f} | {v:.1f} |" for f, v in imp_table]
    cfg["output"]["results_md"].parent.mkdir(parents=True, exist_ok=True)
    cfg["output"]["results_md"].write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n" + "\n".join(md))
    print(f"\nSaved {pred_csv}\nSaved {out_dir / cfg['output']['metrics_json']}\nSaved {cfg['output']['results_md']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
