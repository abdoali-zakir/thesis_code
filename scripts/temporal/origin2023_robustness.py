#!/usr/bin/env python3
"""
Origin-2023 robustness: predict the 2024 citation bucket for papers that exist at
origin 2023. Train cohort = pub ≤ 2021; report the pub-2023 cohort separately from
the train cohort. Does not fit on 2024 labels of scored papers.

Models: lag LightGBM, no-lag LightGBM, lag+title_abs, sage_cites, and best-per-stage
GNNs (single_clean, stage2a_sage_cites, decay α=0.1, emb_title_sage, gat_recency_control).

  ./venv/bin/python scripts/temporal/origin2023_robustness.py --tabular-only
  ./venv-cuda/bin/python scripts/temporal/origin2023_robustness.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from scripts.temporal.embed_blocks import build_block, prepare_caches  # noqa: E402
from scripts.temporal.lag_features import build_lag_matrix, leakage_check, year_count  # noqa: E402
from scripts.temporal.lag_lightgbm import (  # noqa: E402
    fit_two_stage,
    import_thesis_b,
    load_config,
)
from scripts.temporal.metrics import mean_absolute_log_error, root_mean_squared_log_error  # noqa: E402
from sklearn.metrics import f1_score, mean_absolute_error, roc_auc_score  # noqa: E402

OUT = ROOT / "models" / "cdchgn_style" / "origin2023"
MD = ROOT / "docs" / "results" / "origin2023_robustness.md"
ORIGIN, LABEL = 2023, 2024
TRAIN_MAX = 2021
SEEDS = [0, 1, 2, 3, 4]

# Best / kept variant from each stage (primary protocol).
GNN_VARIANTS = [
    ("sage_cites", "stage1 paper–paper"),
    ("single_clean", "stage1 hetero"),
    ("stage2a_sage_cites", "stage2a"),
    ("decay", "stage3 weighted-mean"),  # needs --alpha 0.1
    ("emb_title_sage", "embed GNN"),
    ("gat_recency_control", "recency GAT control"),
]


def build_rows_at_origin(papers, timeline, origin: int, label_year: int):
    rows = []
    for p in papers:
        if p["year"] > origin:
            continue
        pid = p["id"]
        c_through = 0
        for y_str, n in (timeline.get(pid) or {}).items():
            try:
                y = int(y_str)
            except ValueError:
                continue
            if y <= origin:
                c_through += int(n)
        y_lab = year_count(timeline, pid, label_year)
        rows.append({
            "paper_id": pid,
            "year": int(p["year"]),
            "venue": p["venue"],
            "num_authors": int(p["num_authors"]),
            "num_references_this_paper_makes": int(p["num_references"]),
            "paper_age_years": int(origin - p["year"]),
            "citation_count_by_2024": int(c_through),  # Thesis B column name; value is through origin
            "actual_growth": float(y_lab),
        })
    return rows


def classification_block(y_bin, prob):
    if y_bin.max() == y_bin.min():
        return {"n": int(len(y_bin)), "auc": float("nan"), "f1_at_0.5": float("nan"), "pos_rate": float(y_bin.mean())}
    return {
        "n": int(len(y_bin)),
        "auc": float(roc_auc_score(y_bin, prob)),
        "f1_at_0.5": float(f1_score(y_bin, (prob >= 0.5).astype(int), zero_division=0)),
        "pos_rate": float(y_bin.mean()),
    }


def regression_block(y, pred):
    return {
        "mae": float(mean_absolute_error(y, pred)),
        "rmsle": root_mean_squared_log_error(pred, y),
        "male": mean_absolute_log_error(pred, y),
    }


def score_split(y, prob, growth, mask_name, mask):
    if mask.sum() == 0:
        return None
    y_bin = (y[mask] > 0).astype(int)
    return {**classification_block(y_bin, prob[mask]), **regression_block(y[mask], growth[mask]), "mask": mask_name}


def summarize_seeds(per_seed: list[dict]) -> dict:
    out = {}
    for stratum in per_seed[0]:
        if per_seed[0][stratum] is None:
            continue
        out[stratum] = {}
        for metric in per_seed[0][stratum]:
            if metric == "mask":
                continue
            vals = np.array([s[stratum][metric] for s in per_seed if s[stratum] is not None], dtype=float)
            out[stratum][metric] = {"mean": float(np.nanmean(vals)), "std": float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0}
    return out


def run_tabular(args) -> dict:
    tb = import_thesis_b()
    lag_cfg = load_config(ROOT / "configs" / "cdchgn_style" / "lag_lightgbm.yaml")
    papers = tb.load_papers(lag_cfg["data"]["subset"])
    timeline = tb.load_timeline(lag_cfg["data"]["timeline"])
    rows = build_rows_at_origin(papers, timeline, ORIGIN, LABEL)
    train_rows = [r for r in rows if r["year"] <= TRAIN_MAX]
    # score set: all papers at origin; report trains / pub2022 / pub2023
    score_rows = rows
    lookup, fallback = tb.build_expected_growth_lookup(train_rows)
    tb.apply_expected_growth(train_rows, lookup, fallback)
    tb.apply_expected_growth(score_rows, lookup, fallback)
    venues = sorted({r["venue"] for r in rows if r["venue"]})
    X_tr_tab, _ = tb.build_feature_matrix(train_rows, venues)
    X_sc_tab, _ = tb.build_feature_matrix(score_rows, venues)
    X_tr_lag = build_lag_matrix(timeline, train_rows, ORIGIN)
    X_sc_lag = build_lag_matrix(timeline, score_rows, ORIGIN)
    leak = leakage_check(timeline, train_rows + score_rows, ORIGIN)
    assert leak["identical_after_truncation"]
    y_tr = np.array([r["actual_growth"] for r in train_rows], float)
    y_sc = np.array([r["actual_growth"] for r in score_rows], float)
    years = np.array([r["year"] for r in score_rows], int)
    masks = {
        "all": np.ones(len(score_rows), bool),
        "train_cohort": years <= TRAIN_MAX,
        "pub_2022": years == 2022,
        "pub_2023": years == 2023,
    }

    train_ids = [r["paper_id"] for r in train_rows]
    score_ids = [r["paper_id"] for r in score_rows]
    ids_all = train_ids + score_ids
    years_all = [int(r["year"]) for r in train_rows] + [int(r["year"]) for r in score_rows]
    train_mask_block = np.array([True] * len(train_ids) + [False] * len(score_ids))
    print("preparing title_abs embedding caches…", flush=True)
    _, title_emb, cache_meta = prepare_caches(ROOT / lag_cfg["data"]["subset"], sorted(set(ids_all)))
    print("cache meta", cache_meta, flush=True)
    X_extra, _, block_stats = build_block(
        "title_abs",
        ids=ids_all,
        years=years_all,
        train_mask=train_mask_block,
        origin=ORIGIN,
        timeline=timeline,
        title_emb=title_emb,
        seed=0,
    )
    Xb_tr, Xb_va = X_extra[: len(train_ids)], X_extra[len(train_ids) :]
    print(f"title_abs block dim={Xb_tr.shape[1]} stats={block_stats}", flush=True)

    results = {}
    for name, use_lag, use_title in [
        ("lag_lightgbm", True, False),
        ("nolag_lightgbm", False, False),
        ("lag_title_abs", True, True),
    ]:
        per_seed = []
        frames = []
        for seed in SEEDS:
            Xtr = X_tr_tab.copy()
            Xsc = X_sc_tab.copy()
            if use_lag:
                Xtr = np.hstack([Xtr, X_tr_lag])
                Xsc = np.hstack([Xsc, X_sc_lag])
            if use_title:
                Xtr = np.hstack([Xtr, Xb_tr])
                Xsc = np.hstack([Xsc, Xb_va])
            _, _, prob, wg, growth = fit_two_stage(Xtr, y_tr, Xsc, lag_cfg["model"], seed)
            res = {k: score_split(y_sc, prob, growth, k, m) for k, m in masks.items()}
            per_seed.append(res)
            frames.append(pd.DataFrame({
                "paper_id": [r["paper_id"] for r in score_rows],
                "year": years, "seed": seed,
                "actual_growth": y_sc, "predicted_prob": prob,
                "predicted_will_gain": wg, "predicted_growth": growth,
            }))
            print(f"  {name} seed {seed}: all AUC={res['all']['auc']:.4f} pub2023 AUC={res['pub_2023']['auc']:.4f}", flush=True)
        results[name] = {
            "summary": summarize_seeds(per_seed),
            "seeds": SEEDS,
            "n_train": len(train_rows),
            "n_score": len(score_rows),
            "n_pub_2023": int(masks["pub_2023"].sum()),
            "n_train_cohort_scored": int(masks["train_cohort"].sum()),
        }
        OUT.mkdir(parents=True, exist_ok=True)
        pd.concat(frames, ignore_index=True).to_csv(OUT / f"{name}_predictions_all_seeds.csv", index=False)
        (OUT / f"{name}_metrics.json").write_text(json.dumps(results[name], indent=2), encoding="utf-8")
    results["leakage"] = leak
    return results


def run_gnn(device: str, python: str) -> dict:
    """Train listed variants on snapshot 2023 via a temporary config overlay."""
    base = yaml.safe_load((ROOT / "configs" / "cdchgn_style" / "stage1.yaml").read_text())
    # clone variants with snapshots [2023] and unique names
    overlay = dict(base)
    overlay["name"] = "origin2023"
    overlay["snapshots"] = dict(base["snapshots"])
    overlay["snapshots"]["years"] = [2023]
    overlay["variants"] = {}
    mapping = {}
    for vname, stage in GNN_VARIANTS:
        src = base["variants"][vname]
        nv = dict(src)
        nv["snapshots"] = [2023]
        # strip parents that won't exist at origin2023 dirs
        nv.pop("parents", None)
        nv.pop("parent", None)
        tag = f"o2023_{vname}"
        overlay["variants"][tag] = nv
        mapping[tag] = {"source": vname, "stage": stage, "alpha": 0.1 if vname == "decay" else None}

    cfg_path = ROOT / "configs" / "cdchgn_style" / "origin2023.yaml"
    cfg_path.write_text(yaml.dump(overlay, sort_keys=False), encoding="utf-8")
    out = {}
    for tag, meta in mapping.items():
        log = ROOT / "logs" / f"origin2023_{tag}.log"
        cmd = [python, "-u", str(ROOT / "scripts" / "temporal" / "train.py"),
               "--config", str(cfg_path), "--variant", tag, "--device", device]
        if meta["alpha"] is not None:
            cmd += ["--alpha", str(meta["alpha"])]
        print("RUN", " ".join(cmd), flush=True)
        t0 = time.time()
        with log.open("w") as f:
            rc = subprocess.run(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT).returncode
        # train.py writes to stage1_{tag}
        mpath = ROOT / "models" / "cdchgn_style" / f"stage1_{tag}" / "metrics.json"
        entry = {"source": meta["source"], "stage": meta["stage"], "seconds": time.time() - t0, "returncode": rc, "log": str(log)}
        if mpath.is_file():
            m = json.loads(mpath.read_text())
            # strata: all, age based on T=2023 → age0=pub2023, age1=pub2022
            entry["summary"] = m.get("summary")
            entry["seeds"] = m.get("seeds")
            entry["metrics_path"] = str(mpath.relative_to(ROOT))
            # also copy under OUT
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / f"{meta['source']}_metrics.json").write_text(json.dumps(m, indent=2, default=float), encoding="utf-8")
        else:
            entry["error"] = "metrics.json missing"
        out[meta["source"]] = entry
        print(f"  {meta['source']}: rc={rc} auc={entry.get('summary',{}).get('all',{}).get('auc')}", flush=True)
    return out


def write_md(tab: dict, gnn: dict) -> None:
    lines = [
        "# Origin-2023 robustness (label = 2024 bucket)",
        "",
        "Papers existing at origin 2023 (pub ≤ 2023). Train cohort pub ≤ 2021; "
        "**pub-2023 cohort reported separately** from the train cohort. Features/labels use only "
        "data consistent with origin 2023 (lags truncated; snapshot 2023 for GNNs).",
        "",
        "## Tabular",
        "",
        "| model | AUC all | AUC train-cohort | AUC pub 2023 | RMSLE all |",
        "|---|---|---|---|---|",
    ]
    for name in ("lag_lightgbm", "nolag_lightgbm", "lag_title_abs"):
        if name not in tab:
            continue
        s = tab[name]["summary"]
        def fmt(stratum, metric):
            b = s.get(stratum, {}).get(metric, {})
            return f"{b.get('mean', float('nan')):.4f} ± {b.get('std', 0):.4f}" if b else "—"
        lines.append(
            f"| {name} | {fmt('all','auc')} | {fmt('train_cohort','auc')} | {fmt('pub_2023','auc')} | {fmt('all','rmsle')} |"
        )
    lines += ["", "## GNN (snapshot 2023; Track A masks at T=2023)", "",
              "| model | stage | AUC all | AUC age_1y (pub 2023) | AUC age_2y (pub 2022) |",
              "|---|---|---|---|---|"]
    for src, entry in gnn.items():
        s = (entry.get("summary") or {})
        def fmt(stratum):
            b = s.get(stratum, {}).get("auc", {})
            if not isinstance(b, dict):
                return "—"
            return f"{b.get('mean', float('nan')):.4f} ± {b.get('std', 0):.4f}"
        a1 = fmt("age_1y (pub 2023)")
        a2 = fmt("age_2y (pub 2022)")
        err = entry.get("error") or (f"rc={entry.get('returncode')}" if entry.get("returncode") else "")
        note = f" ({err})" if err and a1 == "—" else ""
        lines.append(f"| {src}{note} | {entry.get('stage','')} | {fmt('all')} | {a1} | {a2} |")
    lines += ["", "Artefacts: `models/cdchgn_style/origin2023/` and `models/cdchgn_style/stage1_o2023_*`.", ""]
    MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {MD}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tabular-only", action="store_true")
    ap.add_argument("--gnn-only", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--python", default=str(ROOT / "venv-cuda" / "bin" / "python"))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tab, gnn = {}, {}
    if not args.gnn_only:
        print("=== tabular origin-2023 ===", flush=True)
        tab = run_tabular(args)
        (OUT / "tabular_metrics.json").write_text(json.dumps(tab, indent=2, default=float), encoding="utf-8")
    if not args.tabular_only:
        print("=== GNN origin-2023 ===", flush=True)
        gnn = run_gnn(args.device, args.python)
        (OUT / "gnn_metrics.json").write_text(json.dumps(gnn, indent=2, default=float), encoding="utf-8")
    # merge for md
    if not tab and (OUT / "tabular_metrics.json").is_file():
        tab = json.loads((OUT / "tabular_metrics.json").read_text())
    if not gnn and (OUT / "gnn_metrics.json").is_file():
        gnn = json.loads((OUT / "gnn_metrics.json").read_text())
    write_md(tab, gnn)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
