#!/usr/bin/env python3
"""
Tabular embedding / cluster blocks on top of lag LightGBM.

Blocks: keyword (MiniLM→KMeans 20+50→16-d), trajectory (norm cites/year→KMeans 8+16→16-d),
both, title+abstract (MiniLM 256 tok→PCA 32), plus zero-column controls.

Fit clusterers/PCA on train-cohort only. Five seeds, Track A + mature. Parent: lag_lightgbm.

  ./venv-cuda/bin/python scripts/temporal/tabular_embed_probe.py
  ./venv-cuda/bin/python scripts/temporal/tabular_embed_probe.py --blocks keyword zeros_keyword
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from scripts.temporal import cohorts  # noqa: E402
from scripts.temporal import snapshots as snap  # noqa: E402
from scripts.temporal.embed_blocks import (  # noqa: E402
    BlockName,
    build_block,
    prepare_caches,
)
from scripts.temporal.lag_features import LAG_FEATURE_NAMES, build_lag_matrix  # noqa: E402
from scripts.temporal.lag_lightgbm import (  # noqa: E402
    fit_two_stage,
    import_thesis_b,
    load_config,
    stratified,
    summarize,
)
from scripts.temporal.train import paired  # noqa: E402

STYLE = ROOT / "models" / "cdchgn_style"
DEFAULT_BLOCKS: list[BlockName] = [
    "zeros_keyword",
    "keyword",
    "zeros_trajectory",
    "trajectory",
    "zeros_both",
    "both",
    "zeros_title_abs",
    "title_abs",
]


def track_a_pack(tb, lag_cfg, rows, timeline):
    origin = tb.FEATURE_AS_OF_YEAR
    train_rows, val_rows = tb.split_train_val(rows)
    lookup, fallback = tb.build_expected_growth_lookup(train_rows)
    tb.apply_expected_growth(train_rows, lookup, fallback)
    tb.apply_expected_growth(val_rows, lookup, fallback)
    venues = sorted({r["venue"] for r in rows if r["venue"]})
    X_tr, _ = tb.build_feature_matrix(train_rows, venues)
    X_va, _ = tb.build_feature_matrix(val_rows, venues)
    X_tr = np.hstack([X_tr, build_lag_matrix(timeline, train_rows, origin)])
    X_va = np.hstack([X_va, build_lag_matrix(timeline, val_rows, origin)])
    return {
        "name": "track_a",
        "origin": origin,
        "train_rows": train_rows,
        "val_rows": val_rows,
        "X_tr": X_tr,
        "X_va": X_va,
        "y_tr": np.array([r["actual_growth"] for r in train_rows], dtype=np.float64),
        "y_va": np.array([r["actual_growth"] for r in val_rows], dtype=np.float64),
        "ages": np.array([r["paper_age_years"] for r in val_rows], dtype=int),
        "strata": {int(k): v for k, v in lag_cfg["report"]["age_strata"].items()},
        "parent_metrics": STYLE / "lag_lightgbm_metrics.json",
    }


def mature_pack(tb, lag_cfg, rows, timeline):
    origin = tb.FEATURE_AS_OF_YEAR
    stage = snap.load_config(ROOT / "configs" / "cdchgn_style" / "stage1.yaml")
    ccfg = stage["cohorts"]
    mc = ccfg["track_a_mature"]
    by_id = {r["paper_id"]: r for r in rows}
    hold_years = [int(y) for y in mc["holdout_pub_years"]]
    eligible = [r["paper_id"] for r in rows if r["year"] in hold_years]
    holdout = set(cohorts._sample(eligible, float(mc["holdout_fraction"]), int(mc["holdout_seed"])))
    train_pool = [r["paper_id"] for r in rows if r["year"] <= tb.TRAIN_MAX_YEAR and r["paper_id"] not in holdout]
    tune = set(cohorts._sample(train_pool, float(ccfg["tune_fraction"]), int(ccfg["tune_seed"])))
    train_rows = [by_id[i] for i in train_pool if i not in tune]
    val_rows = [by_id[i] for i in sorted(holdout)]
    lookup, fallback = tb.build_expected_growth_lookup(train_rows)
    tb.apply_expected_growth(train_rows, lookup, fallback)
    tb.apply_expected_growth(val_rows, lookup, fallback)
    venues = sorted({r["venue"] for r in rows if r["venue"]})
    X_tr, _ = tb.build_feature_matrix(train_rows, venues)
    X_va, _ = tb.build_feature_matrix(val_rows, venues)
    X_tr = np.hstack([X_tr, build_lag_matrix(timeline, train_rows, origin)])
    X_va = np.hstack([X_va, build_lag_matrix(timeline, val_rows, origin)])
    return {
        "name": "track_a_mature",
        "origin": origin,
        "train_rows": train_rows,
        "val_rows": val_rows,
        "X_tr": X_tr,
        "X_va": X_va,
        "y_tr": np.array([r["actual_growth"] for r in train_rows], dtype=np.float64),
        "y_va": np.array([r["actual_growth"] for r in val_rows], dtype=np.float64),
        "ages": np.array([origin - r["year"] for r in val_rows], dtype=int),
        "strata": {origin - y: f"pub {y}" for y in hold_years},
        "parent_metrics": STYLE / "lag_lightgbm_mature_metrics.json",
    }


def run_block(pack, block: BlockName, timeline, kw_emb, title_emb, model_cfg, seeds) -> dict:
    tr_ids = [r["paper_id"] for r in pack["train_rows"]]
    va_ids = [r["paper_id"] for r in pack["val_rows"]]
    ids = tr_ids + va_ids
    years = [int(r["year"]) for r in pack["train_rows"]] + [int(r["year"]) for r in pack["val_rows"]]
    train_mask = np.array([True] * len(tr_ids) + [False] * len(va_ids))
    X_extra, names, stats = build_block(
        block,
        ids=ids,
        years=years,
        train_mask=train_mask,
        origin=pack["origin"],
        timeline=timeline,
        kw_emb=kw_emb,
        title_emb=title_emb,
        seed=0,
    )
    n_tr = len(tr_ids)
    X_tr = np.hstack([pack["X_tr"], X_extra[:n_tr]])
    X_va = np.hstack([pack["X_va"], X_extra[n_tr:]])
    per_seed, frames = [], []
    t0 = time.time()
    for seed in seeds:
        _, _, prob, wg, growth = fit_two_stage(X_tr, pack["y_tr"], X_va, model_cfg, seed)
        res = stratified(pack["y_va"], prob, growth, pack["ages"], pack["strata"])
        per_seed.append({"seed": seed, **res})
        frames.append(pd.DataFrame({
            "paper_id": va_ids, "seed": seed, "actual_growth": pack["y_va"],
            "predicted_will_gain": wg, "predicted_prob": prob,
            "predicted_growth": growth, "paper_age_years": pack["ages"],
        }))
        print(f"  {pack['name']} {block} seed {seed}: AUC {res['all']['auc']:.4f}")
    parent = json.loads(pack["parent_metrics"].read_text(encoding="utf-8"))
    # strip seed keys for paired helper if present
    child_for_pair = [{k: v for k, v in s.items() if k != "seed"} for s in per_seed]
    comparison = paired(child_for_pair, parent["per_seed"])
    comparison["parent"] = "lag_lightgbm"
    elapsed = time.time() - t0
    return {
        "per_seed": per_seed,
        "summary": summarize(child_for_pair),
        "paired_vs_parent": comparison,
        "frames": frames,
        "feature_names_extra": names,
        "block_stats": stats,
        "runtime": {"train_eval_seconds": elapsed, "n_extra": len(names)},
    }


def write_outputs(payload: dict) -> None:
    STYLE.mkdir(parents=True, exist_ok=True)
    (STYLE / "tabular_embed_probe_metrics.json").write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
    lines = [
        "# Tabular embedding / cluster probe",
        "",
        "Blocks on lag LightGBM. Clusterers and PCA fit on train-cohort only. "
        "Keyword: MiniLM → KMeans k=20 and 50 → 16-d cluster embeddings. "
        "Trajectory: L1-normalised citations per year since publication up to T → KMeans k=8 and 16 → 16-d. "
        "Title+abstract: MiniLM (256 tokens) → PCA 32 → train-cohort standardise. "
        "Zero-column controls match each block width. Seeds 0–4. Primary AUC. Parent: lag_lightgbm.",
        "",
    ]
    for cohort, blocks in payload["cohorts"].items():
        lines += [f"## {cohort}", ""]
        for block, rec in blocks.items():
            s = rec["summary"]["all"]
            cell = rec["paired_vs_parent"]["all/auc"]
            flag = ""
            if abs(cell["mean_delta"]) > 0.05:
                flag = " **SUSPECT (>0.05) — run sanity ladder before recording as science**"
            lines.append(
                f"- **{block}**: AUC {s['auc']['mean']:.4f} ± {s['auc']['std']:.4f}, "
                f"RMSLE {s['rmsle']['mean']:.4f} ± {s['rmsle']['std']:.4f}, "
                f"ΔAUC {cell['mean_delta']:+.4f} ± {cell['std_delta']:.4f}, "
                f"accept={cell['accept']}{flag}"
            )
        lines.append("")
    path = ROOT / "docs" / "results" / "tabular_embed_probe.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blocks", nargs="*", default=None, help="Subset of blocks to run")
    ap.add_argument("--cohorts", nargs="*", default=["track_a", "track_a_mature"])
    args = ap.parse_args()
    blocks: list[BlockName] = list(args.blocks) if args.blocks else list(DEFAULT_BLOCKS)  # type: ignore[arg-type]

    t_start = time.time()
    lag_cfg = load_config(ROOT / "configs" / "cdchgn_style" / "lag_lightgbm.yaml")
    tb = import_thesis_b()
    papers = tb.load_papers(lag_cfg["data"]["subset"])
    timeline = tb.load_timeline(lag_cfg["data"]["timeline"])
    rows = tb.build_dataset_from_timeline(papers, timeline)
    ids_all = [r["paper_id"] for r in rows]
    print(f"preparing embedding caches for {len(ids_all):,} papers…")
    kw_emb, title_emb, cache_meta = prepare_caches(ROOT / lag_cfg["data"]["subset"], ids_all)
    print("cache meta", cache_meta)

    import copy
    packs = []
    if "track_a" in args.cohorts:
        packs.append(track_a_pack(tb, lag_cfg, copy.deepcopy(rows), timeline))
    if "track_a_mature" in args.cohorts:
        packs.append(mature_pack(tb, lag_cfg, copy.deepcopy(rows), timeline))

    seeds = [int(s) for s in lag_cfg["seeds"]]
    cohorts_out: dict = {}
    for pack in packs:
        cohorts_out[pack["name"]] = {}
        for block in blocks:
            print(f"\n===== {pack['name']} / {block} =====")
            rec = run_block(pack, block, timeline, kw_emb, title_emb, lag_cfg["model"], seeds)
            tag = f"tabemb_{block}" + ("" if pack["name"] == "track_a" else "_mature")
            frames = pd.concat(rec["frames"], ignore_index=True)
            frames[frames.seed == seeds[0]].drop(columns=["seed"]).to_csv(STYLE / f"{tag}_predictions.csv", index=False)
            frames.to_csv(STYLE / f"{tag}_predictions_all_seeds.csv", index=False)
            (STYLE / f"{tag}_metrics.json").write_text(
                json.dumps({
                    "variant": tag, "block": block, "cohort": pack["name"], "seeds": seeds,
                    "summary": rec["summary"], "per_seed": rec["per_seed"],
                    "paired_vs_parent": rec["paired_vs_parent"],
                    "block_stats": rec["block_stats"], "feature_names_extra": rec["feature_names_extra"],
                }, indent=2, default=float),
                encoding="utf-8",
            )
            (STYLE / f"{tag}_runtime.json").write_text(json.dumps(rec["runtime"], indent=2), encoding="utf-8")
            cohorts_out[pack["name"]][block] = {
                "summary": rec["summary"],
                "paired_vs_parent": rec["paired_vs_parent"],
                "block_stats": rec["block_stats"],
                "runtime": rec["runtime"],
            }
            delta = abs(rec["paired_vs_parent"]["all/auc"]["mean_delta"])
            if delta > 0.05 and not str(block).startswith("zeros_"):
                print(f"WARNING: |ΔAUC|={delta:.4f} > 0.05 vs parent — sanity ladder required (rule k)")

    payload = {
        "model": "lag_lightgbm + embed blocks",
        "parent": "lag_lightgbm",
        "seeds": seeds,
        "blocks": blocks,
        "cache": cache_meta,
        "elapsed_s": round(time.time() - t_start, 1),
        "cohorts": cohorts_out,
    }
    write_outputs(payload)
    print(f"done in {time.time() - t_start:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
