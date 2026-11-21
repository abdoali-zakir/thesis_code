#!/usr/bin/env python3
"""
Stage 4 Track B baselines (no GNN).

Horizons Y1..Y5 at origins 2015..2019; every T+5 <= 2024 (fully observed).
Train: pub <= 2017 stacked over origins. Eval: pub in {2018,2019} at origin 2019 only.
Baselines: persistence, mean-by-age (train-only), multi-output lag LightGBM (5 regressors × 5 seeds).

  ./venv/bin/python scripts/temporal/stage4_baselines.py
  ./venv/bin/python scripts/temporal/stage4_baselines.py --config configs/cdchgn_style/stage4_baselines.yaml
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from scripts.temporal.metrics import mean_absolute_log_error, root_mean_squared_log_error  # noqa: E402
from scripts.temporal.stage4_data import (  # noqa: E402
    apply_mean_by_age,
    build_feature_matrix,
    build_stacked_rows,
    fit_expected_y1_by_age,
    fit_mean_by_age,
    labels_matrix,
    load_config,
    persistence_predict,
    split_track_b,
    verify_eval_absent_from_train,
    verify_features_origin_truncated,
    verify_labels_match_timeline,
    verify_lookup_train_only,
)


def import_thesis_b():
    path = ROOT / "scripts" / "04_train_baseline.py"
    spec = importlib.util.spec_from_file_location("thesis_b_baseline", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def lgb_params(block: dict, seed: int) -> dict:
    # LightGBM 4.x: random_state alone does not set bagging_seed / feature_fraction_seed
    # on the booster; set all three so five seeds actually vary bagging and column subsample.
    return {
        "n_estimators": block["n_estimators"],
        "learning_rate": block.get("learning_rate", 0.1),
        "num_leaves": block.get("num_leaves", 31),
        "feature_fraction": block.get("feature_fraction", 1.0),
        "bagging_fraction": block.get("bagging_fraction", 1.0),
        "bagging_freq": block.get("bagging_freq", 0),
        "random_state": seed,
        "bagging_seed": seed,
        "feature_fraction_seed": seed,
        "n_jobs": 2,
        "verbose": -1,
    }


def score_horizons(y_true: np.ndarray, y_pred: np.ndarray, horizons: list[int]) -> dict:
    """Per-horizon and overall MALE/RMSLE. Overall flattens all horizons."""
    out: dict = {}
    for j, k in enumerate(horizons):
        out[f"Y{k}"] = {
            "n": int(len(y_true)),
            "male": mean_absolute_log_error(y_pred[:, j], y_true[:, j]),
            "rmsle": root_mean_squared_log_error(y_pred[:, j], y_true[:, j]),
        }
    flat_t = y_true.reshape(-1)
    flat_p = y_pred.reshape(-1)
    out["overall"] = {
        "n": int(flat_t.size),
        "male": mean_absolute_log_error(flat_p, flat_t),
        "rmsle": root_mean_squared_log_error(flat_p, flat_t),
    }
    return out


def fit_multi_output_lgbm(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_va: np.ndarray,
    horizons: list[int],
    reg_cfg: dict,
    seed: int,
) -> np.ndarray:
    import lightgbm as lgb

    pred = np.zeros((X_va.shape[0], len(horizons)), dtype=np.float64)
    for j, _k in enumerate(horizons):
        head_seed = int(seed + j * 17)
        reg = lgb.LGBMRegressor(**lgb_params(reg_cfg, head_seed))
        reg.fit(X_tr, Y_tr[:, j])
        pred[:, j] = np.clip(reg.predict(X_va), 0.0, None)
    return pred


def run_leakage_suite(
    split: dict,
    timeline: dict,
    horizons: list[int],
    max_target_year: int,
    venue_categories: list[str],
    expected_lookup: dict,
    expected_fallback: float,
    mean_tables: dict,
    use_lags: bool,
) -> dict:
    """Raise AssertionError on any failure; return a serialisable report on success."""
    report: dict = {"passed": False}
    try:
        report["labels_fit"] = verify_labels_match_timeline(
            split["fit_rows"], timeline, horizons, max_target_year
        )
        report["labels_eval"] = verify_labels_match_timeline(
            split["eval_rows"], timeline, horizons, max_target_year
        )
        report["eval_absent"] = verify_eval_absent_from_train(split["train_ids"], split["eval_ids"])
        # also: no eval id in any training row (already enforced) and no tune/eval in lookup fit
        fit_ids = {r["paper_id"] for r in split["fit_rows"]}
        report["lookup_train_only"] = verify_lookup_train_only(
            mean_tables, fit_ids, set(split["eval_ids"]), set(split["tune_ids"])
        )
        # features: check fit + eval rows (covers all origins used)
        check_rows = split["fit_rows"] + split["eval_rows"]
        report["features_origin_truncated"] = verify_features_origin_truncated(
            check_rows,
            timeline,
            venue_categories,
            expected_lookup,
            expected_fallback,
            use_lags=use_lags,
        )
        # no target year after max
        for r in check_rows:
            for k in horizons:
                assert int(r["origin"]) + int(k) <= max_target_year
        report["no_target_after_max"] = {"max_target_year": max_target_year, "ok": True}
        report["passed"] = True
    except AssertionError as e:
        report["passed"] = False
        report["error"] = str(e)
        report["traceback"] = traceback.format_exc()
        raise
    return report


def write_predictions_csv(
    path: Path,
    rows: list[dict],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    horizons: list[int],
    seed: int | None = None,
) -> None:
    recs = []
    for i, r in enumerate(rows):
        base = {
            "paper_id": r["paper_id"],
            "year": r["year"],
            "origin": r["origin"],
            "paper_age_years": r["paper_age_years"],
        }
        if seed is not None:
            base["seed"] = seed
        for j, k in enumerate(horizons):
            base[f"Y{k}"] = float(y_true[i, j])
            base[f"pred_Y{k}"] = float(y_pred[i, j])
        recs.append(base)
    pd.DataFrame(recs).to_csv(path, index=False)


def fmt_block(name: str, scores: dict, horizons: list[int]) -> str:
    lines = [f"### {name}", "", "| set | n | MALE | RMSLE |", "|---|---:|---:|---:|"]
    for k in horizons:
        s = scores[f"Y{k}"]
        lines.append(f"| Y{k} | {s['n']} | {s['male']:.6f} | {s['rmsle']:.6f} |")
    o = scores["overall"]
    lines.append(f"| overall | {o['n']} | {o['male']:.6f} | {o['rmsle']:.6f} |")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "cdchgn_style" / "stage4_baselines.yaml",
    )
    args = ap.parse_args()
    t0 = time.time()
    cfg = load_config(args.config, ROOT)
    tb = cfg["track_b"]
    horizons = [int(k) for k in tb["horizons"]]
    origins = [int(t) for t in tb["origins"]]
    max_ty = int(tb["max_target_year"])
    seeds = [int(s) for s in cfg["seeds"]]
    out_dir = cfg["output"]["dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    thesis_b = import_thesis_b()
    print("Loading papers and timeline…")
    papers = thesis_b.load_papers(cfg["data"]["subset"])
    timeline = thesis_b.load_timeline(cfg["data"]["timeline"])

    print(f"Building stacked rows origins={origins} horizons={horizons}…")
    rows = build_stacked_rows(papers, timeline, origins, horizons, max_ty)
    split = split_track_b(rows, tb)
    print(
        f"train rows {len(split['train_rows']):,} ({len(split['train_ids']):,} ids) | "
        f"fit {len(split['fit_rows']):,} | tune ids {len(split['tune_ids']):,} | "
        f"eval rows {len(split['eval_rows']):,} ({len(split['eval_ids']):,} ids)"
    )

    fit_ids = {r["paper_id"] for r in split["fit_rows"]}
    mean_tables = fit_mean_by_age(split["fit_rows"], horizons)
    expected_lookup, expected_fallback = fit_expected_y1_by_age(split["fit_rows"])
    # venue categories from train-cohort papers only (scaler/lookup hygiene)
    venue_categories = sorted({r["venue"] for r in split["train_rows"] if r["venue"]})

    use_lags = bool(cfg["features"].get("lags", True))
    print("Running leakage suite…")
    try:
        leak = run_leakage_suite(
            split,
            timeline,
            horizons,
            max_ty,
            venue_categories,
            expected_lookup,
            expected_fallback,
            mean_tables,
            use_lags=use_lags,
        )
    except AssertionError as e:
        fail_path = out_dir / "leakage_failure.json"
        fail_path.write_text(
            json.dumps({"passed": False, "error": str(e), "traceback": traceback.format_exc()}, indent=2),
            encoding="utf-8",
        )
        md = cfg["output"]["results_md"]
        md.parent.mkdir(parents=True, exist_ok=True)
        md.write_text(
            f"# Stage 4 Track B baselines\n\n**STOPPED: leakage test failed.**\n\n`{e}`\n",
            encoding="utf-8",
        )
        print(f"LEAKAGE FAILED: {e}", file=sys.stderr)
        print(f"Wrote {fail_path} and {md}", file=sys.stderr)
        return 1
    print("Leakage suite passed.")

    Y_eval = labels_matrix(split["eval_rows"], horizons)
    Y_fit = labels_matrix(split["fit_rows"], horizons)
    results: dict = {
        "name": cfg["name"],
        "track": "B",
        "origins": origins,
        "horizons": horizons,
        "max_target_year": max_ty,
        "train_max_pub_year": int(tb["train_max_pub_year"]),
        "eval_pub_years": [int(y) for y in tb["eval_pub_years"]],
        "eval_origin": int(tb["eval_origin"]),
        "tune_fraction": float(tb["tune_fraction"]),
        "tune_seed": int(tb["tune_seed"]),
        "n_train_rows": len(split["train_rows"]),
        "n_fit_rows": len(split["fit_rows"]),
        "n_tune_ids": len(split["tune_ids"]),
        "n_eval_rows": len(split["eval_rows"]),
        "train_ids_sha256_16": split["train_ids_sha256_16"],
        "tune_ids_sha256_16": split["tune_ids_sha256_16"],
        "eval_ids_sha256_16": split["eval_ids_sha256_16"],
        "primary_metric": cfg.get("primary_metric", "rmsle"),
        "leakage_check": leak,
        "baselines": {},
    }

    # --- persistence ---
    if cfg["baselines"].get("persistence", True):
        pred_p = persistence_predict(split["eval_rows"], horizons)
        scores_p = score_horizons(Y_eval, pred_p, horizons)
        write_predictions_csv(out_dir / "persistence_predictions.csv", split["eval_rows"], Y_eval, pred_p, horizons)
        (out_dir / "persistence_metrics.json").write_text(
            json.dumps({"baseline": "persistence", "scores": scores_p}, indent=2), encoding="utf-8"
        )
        results["baselines"]["persistence"] = scores_p
        print(
            f"persistence overall RMSLE={scores_p['overall']['rmsle']:.6f} "
            f"MALE={scores_p['overall']['male']:.6f}"
        )

    # --- mean-by-age ---
    if cfg["baselines"].get("mean_by_age", True):
        pred_m = apply_mean_by_age(split["eval_rows"], mean_tables, horizons)
        scores_m = score_horizons(Y_eval, pred_m, horizons)
        write_predictions_csv(out_dir / "mean_by_age_predictions.csv", split["eval_rows"], Y_eval, pred_m, horizons)
        # serialise lookups compactly
        lookup_ser = {
            str(k): {
                "fallback": v["fallback"],
                "n_fit": v["n_fit"],
                "n_ages": len(v["lookup"]),
            }
            for k, v in mean_tables.items()
        }
        (out_dir / "mean_by_age_metrics.json").write_text(
            json.dumps({"baseline": "mean_by_age", "scores": scores_m, "lookup": lookup_ser}, indent=2),
            encoding="utf-8",
        )
        results["baselines"]["mean_by_age"] = scores_m
        print(
            f"mean_by_age overall RMSLE={scores_m['overall']['rmsle']:.6f} "
            f"MALE={scores_m['overall']['male']:.6f}"
        )

    # --- lag LightGBM (five regressors, five seeds) ---
    if cfg["baselines"].get("lag_lightgbm", True):
        X_fit, feat_names = build_feature_matrix(
            split["fit_rows"],
            timeline,
            venue_categories,
            expected_lookup,
            expected_fallback,
            use_lags=use_lags,
        )
        X_eval, _ = build_feature_matrix(
            split["eval_rows"],
            timeline,
            venue_categories,
            expected_lookup,
            expected_fallback,
            use_lags=use_lags,
        )
        per_seed = []
        frames = []
        for seed in seeds:
            print(f"LightGBM seed {seed}…")
            pred = fit_multi_output_lgbm(
                X_fit, Y_fit, X_eval, horizons, cfg["model"]["regressor"], seed
            )
            scores = score_horizons(Y_eval, pred, horizons)
            per_seed.append({"seed": seed, "scores": scores})
            write_predictions_csv(
                out_dir / f"lag_lightgbm_predictions_seed{seed}.csv",
                split["eval_rows"],
                Y_eval,
                pred,
                horizons,
                seed=seed,
            )
            # accumulate all-seeds frame
            for i, r in enumerate(split["eval_rows"]):
                rec = {
                    "paper_id": r["paper_id"],
                    "year": r["year"],
                    "origin": r["origin"],
                    "paper_age_years": r["paper_age_years"],
                    "seed": seed,
                }
                for j, k in enumerate(horizons):
                    rec[f"Y{k}"] = float(Y_eval[i, j])
                    rec[f"pred_Y{k}"] = float(pred[i, j])
                frames.append(rec)
            print(
                f"  seed {seed} overall RMSLE={scores['overall']['rmsle']:.6f} "
                f"MALE={scores['overall']['male']:.6f}"
            )

        # mean ± std over seeds for overall / per horizon
        def agg(key_path: list[str]) -> dict:
            vals = []
            for ps in per_seed:
                d = ps["scores"]
                for kp in key_path:
                    d = d[kp]
                vals.append(float(d))
            arr = np.asarray(vals, dtype=np.float64)
            return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0)), "per_seed": vals}

        summary = {
            "overall": {"male": agg(["overall", "male"]), "rmsle": agg(["overall", "rmsle"])},
        }
        for k in horizons:
            summary[f"Y{k}"] = {
                "male": agg([f"Y{k}", "male"]),
                "rmsle": agg([f"Y{k}", "rmsle"]),
            }

        pd.DataFrame(frames).to_csv(out_dir / "lag_lightgbm_predictions_all_seeds.csv", index=False)
        # seed 0 also as canonical predictions_all_seeds sibling
        seed0 = next(ps for ps in per_seed if ps["seed"] == seeds[0])
        (out_dir / "lag_lightgbm_metrics.json").write_text(
            json.dumps(
                {
                    "baseline": "lag_lightgbm",
                    "seeds": seeds,
                    "n_features": len(feat_names),
                    "feature_names": feat_names,
                    "per_seed": per_seed,
                    "summary": summary,
                    "scores_seed0": seed0["scores"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        results["baselines"]["lag_lightgbm"] = {
            "summary": summary,
            "scores_seed0": seed0["scores"],
            "n_features": len(feat_names),
        }
        print(
            f"lag_lightgbm overall RMSLE={summary['overall']['rmsle']['mean']:.6f} "
            f"± {summary['overall']['rmsle']['std']:.6f}"
        )

    # top-level metrics + runtime
    try:
        import torch

        torch_build = torch.__version__
    except ImportError:
        torch_build = "not_installed"
    runtime = {
        "seconds": round(time.time() - t0, 2),
        "device": "cpu",
        "torch_build": torch_build,
        "note": "Stage 4 Track B baselines; no GNN, CPU LightGBM only",
    }
    results["runtime"] = runtime
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / "runtime.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")

    # results markdown
    md_lines = [
        "# Stage 4 Track B baselines",
        "",
        "No GNN in this run. Primary metric: **RMSLE** (MALE reported alongside).",
        "",
        f"- Origins: {origins}; horizons k={horizons}; assert T+k ≤ {max_ty} for every row (fully observed).",
        f"- Train: pub ≤ {tb['train_max_pub_year']}, stacked over origins where the paper exists "
        f"({len(split['train_rows']):,} rows / {len(split['train_ids']):,} ids; "
        f"fit {len(split['fit_rows']):,} after holding out tune).",
        f"- Tune: {tb['tune_fraction']:.0%} of train-cohort ids, seed {tb['tune_seed']} "
        f"(sha256/16 `{split['tune_ids_sha256_16']}`).",
        f"- Eval: pub ∈ {list(tb['eval_pub_years'])} at origin {tb['eval_origin']} only "
        f"({len(split['eval_rows']):,} rows / {len(split['eval_ids']):,} ids; "
        f"sha256/16 `{split['eval_ids_sha256_16']}`). Eval ids absent from all training rows.",
        "",
        "## Leakage",
        "",
        "Passed: Yk equals the timeline bucket for year T+k; no target year after 2024; "
        "eval ids absent from training; features at each origin identical after truncating "
        "timeline years > origin; mean-by-age / expected_Y1 lookups fit on train (fit) ids only.",
        "",
        "## Scores on eval cohort",
        "",
    ]
    if "persistence" in results["baselines"]:
        md_lines.append(fmt_block("Persistence (count in year T)", results["baselines"]["persistence"], horizons))
    if "mean_by_age" in results["baselines"]:
        md_lines.append(fmt_block("Mean-by-age (train-only, one lookup per horizon)", results["baselines"]["mean_by_age"], horizons))
    if "lag_lightgbm" in results["baselines"]:
        lg = results["baselines"]["lag_lightgbm"]
        md_lines.append("### Multi-output lag LightGBM (five regressors, five seeds)")
        md_lines.append("")
        md_lines.append(
            f"Features: Thesis B tabular at origin T plus lag block ({lg['n_features']} columns). "
            f"Seeds {seeds}. Table shows seed-0 scores; mean±std overall RMSLE = "
            f"{lg['summary']['overall']['rmsle']['mean']:.6f} ± {lg['summary']['overall']['rmsle']['std']:.6f}."
        )
        md_lines.append("")
        md_lines.append(fmt_block("Lag LightGBM (seed 0)", lg["scores_seed0"], horizons))
        md_lines.append("| set | RMSLE mean±std | MALE mean±std |")
        md_lines.append("|---|---|---|")
        for label in [f"Y{k}" for k in horizons] + ["overall"]:
            s = lg["summary"][label]
            md_lines.append(
                f"| {label} | {s['rmsle']['mean']:.6f} ± {s['rmsle']['std']:.6f} | "
                f"{s['male']['mean']:.6f} ± {s['male']['std']:.6f} |"
            )
        md_lines.append("")

    md_lines.extend(
        [
            "## Artefacts",
            "",
            f"- `{out_dir.relative_to(ROOT)}/metrics.json`",
            f"- `{out_dir.relative_to(ROOT)}/persistence_metrics.json`",
            f"- `{out_dir.relative_to(ROOT)}/mean_by_age_metrics.json`",
            f"- `{out_dir.relative_to(ROOT)}/lag_lightgbm_metrics.json`",
            f"- `{out_dir.relative_to(ROOT)}/lag_lightgbm_predictions_all_seeds.csv`",
            "",
        ]
    )
    md_path = cfg["output"]["results_md"]
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir / 'metrics.json'} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
