#!/usr/bin/env python3
"""
Sensitivity grid (tuning-slice selection only), then 5-seed both-cohort re-runs of winners.

sage_cites: hidden ∈ {32,64,128}, lr ∈ {1e-3,3e-3}, dropout ∈ {0,0.2}
lag LightGBM: num_leaves ∈ {15,31,63}, learning_rate ∈ {0.05,0.1}

Default protocol stays the headline. Wall clock: --hours (default 2).

  ./venv-cuda/bin/python scripts/temporal/sensitivity_grid.py --hours 2 --device cuda
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from scripts.temporal.lag_features import build_lag_matrix, leakage_check  # noqa: E402
from scripts.temporal.lag_lightgbm import fit_two_stage, import_thesis_b, load_config  # noqa: E402
from scripts.temporal import cohorts  # noqa: E402
from scripts.temporal import snapshots as snap  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
import torch  # noqa: E402

OUT = ROOT / "models" / "cdchgn_style" / "sensitivity"
MD = ROOT / "docs" / "results" / "sensitivity.md"
STATUS = ROOT / "docs" / "results" / "sensitivity_status.json"

SAGE_GRID = list(itertools.product([32, 64, 128], [1e-3, 3e-3], [0.0, 0.2]))
LGB_GRID = list(itertools.product([15, 31, 63], [0.05, 0.1]))
DEFAULT_SAGE = (64, 1e-3, 0.0)
DEFAULT_LGB = (31, 0.1)


def tune_auc_sage(hidden, lr, dropout, device, epochs, seed=0) -> dict:
    """One-seed train; return best tuning-slice AUC."""
    cfg = snap.load_config(ROOT / "configs" / "cdchgn_style" / "stage1.yaml")
    tcfg = dict(cfg["training"])
    tcfg["hidden"] = int(hidden)
    tcfg["lr"] = float(lr)
    tcfg["dropout"] = float(dropout)
    tcfg["epochs"] = int(epochs)
    tcfg["selection"] = "tune"
    vcfg = dict(cfg["variants"]["sage_cites"])
    vcfg["dropout"] = float(dropout)
    from scripts.temporal.train import load_variant_data, build_model, sweep_threshold
    from scripts.temporal.models import CITES  # noqa

    device_t = torch.device(device)
    snaps, info, gidx = load_variant_data(cfg, vcfg, device_t, None)
    origin = snaps[-1]
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(vcfg, tcfg, origin["paper"].x.size(1), len(gidx["author_ids"]), len(gidx["paper_ids"])).to(device_t)
    opt = torch.optim.Adam(model.parameters(), lr=float(tcfg["lr"]))
    y = origin["paper"].y
    train_mask = origin["paper"].train_mask
    tune_mask = origin["paper"].tune_mask
    y_nan = torch.isnan(y)
    y_bin = torch.where(y_nan, torch.zeros_like(y), (y > 0).float())
    n_pos = int((train_mask & (y > 0) & ~y_nan).sum())
    n_neg = int((train_mask & (y == 0)).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32, device=device_t)
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    reg_mask = train_mask & (y > 0) & ~y_nan
    y_tune_bin = (y[tune_mask].detach().cpu().numpy() > 0).astype(int)
    best = -1.0
    t0 = time.time()
    for epoch in range(1, int(tcfg["epochs"]) + 1):
        model.train()
        opt.zero_grad()
        logit, reg = model(snaps)
        loss = bce(logit[train_mask], y_bin[train_mask]) + torch.nn.functional.mse_loss(reg[reg_mask], y[reg_mask])
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            logit_e, _ = model(snaps)
            prob = torch.sigmoid(logit_e[tune_mask]).cpu().numpy()
        auc = float(roc_auc_score(y_tune_bin, prob))
        if auc > best:
            best = auc
    return {"tune_auc": best, "seconds": time.time() - t0, "hidden": hidden, "lr": lr, "dropout": dropout, "seed": seed}


def tune_auc_lgb(num_leaves, lr, seed=0) -> dict:
    tb = import_thesis_b()
    lag_cfg = load_config(ROOT / "configs" / "cdchgn_style" / "lag_lightgbm.yaml")
    papers = tb.load_papers(lag_cfg["data"]["subset"])
    timeline = tb.load_timeline(lag_cfg["data"]["timeline"])
    rows = tb.build_dataset_from_timeline(papers, timeline)
    # Track A train; carve tune 10% like cohorts
    train_all = [r for r in rows if r["year"] <= tb.TRAIN_MAX_YEAR]
    ids = sorted({r["paper_id"] for r in train_all})
    stage = snap.load_config(ROOT / "configs" / "cdchgn_style" / "stage1.yaml")
    tune_ids = set(cohorts._sample(ids, float(stage["cohorts"]["tune_fraction"]), int(stage["cohorts"]["tune_seed"])))
    fit_rows = [r for r in train_all if r["paper_id"] not in tune_ids]
    tune_rows = [r for r in train_all if r["paper_id"] in tune_ids]
    lookup, fb = tb.build_expected_growth_lookup(fit_rows)
    tb.apply_expected_growth(fit_rows, lookup, fb)
    tb.apply_expected_growth(tune_rows, lookup, fb)
    venues = sorted({r["venue"] for r in rows if r["venue"]})
    X_tr, _ = tb.build_feature_matrix(fit_rows, venues)
    X_tu, _ = tb.build_feature_matrix(tune_rows, venues)
    origin = tb.FEATURE_AS_OF_YEAR
    X_tr = np.hstack([X_tr, build_lag_matrix(timeline, fit_rows, origin)])
    X_tu = np.hstack([X_tu, build_lag_matrix(timeline, tune_rows, origin)])
    y_tr = np.array([r["actual_growth"] for r in fit_rows], float)
    y_tu = np.array([r["actual_growth"] for r in tune_rows], float)
    model_cfg = {
        "classifier": {**lag_cfg["model"]["classifier"], "num_leaves": int(num_leaves), "learning_rate": float(lr)},
        "regressor": {**lag_cfg["model"]["regressor"], "num_leaves": int(num_leaves), "learning_rate": float(lr)},
    }
    t0 = time.time()
    _, _, prob, _, _ = fit_two_stage(X_tr, y_tr, X_tu, model_cfg, seed)
    auc = float(roc_auc_score((y_tu > 0).astype(int), prob))
    return {"tune_auc": auc, "seconds": time.time() - t0, "num_leaves": num_leaves, "learning_rate": lr, "seed": seed}


def rerun_sage(hidden, lr, dropout, device, python, tag: str) -> dict:
    """Write a one-off variant and train 5 seeds Track A + mature."""
    base = yaml.safe_load((ROOT / "configs" / "cdchgn_style" / "stage1.yaml").read_text())
    overlay = dict(base)
    overlay["training"] = dict(base["training"])
    overlay["training"]["hidden"] = int(hidden)
    overlay["training"]["lr"] = float(lr)
    overlay["training"]["dropout"] = float(dropout)
    overlay["variants"] = {
        f"sage_sens_{tag}": {
            "snapshots": [2024], "shell_nodes": False, "model": "sage_cites",
            "dropout": float(dropout),
            "parents": [{"name": "sage_cites", "role": "exploratory"}],
        },
        f"sage_sens_{tag}_mature": {
            "snapshots": [2024], "shell_nodes": False, "model": "sage_cites",
            "dropout": float(dropout), "cohort": "track_a_mature",
            "parents": [{"name": "sage_cites_mature", "role": "exploratory"}],
        },
    }
    cfg_path = ROOT / "configs" / "cdchgn_style" / f"sensitivity_sage_{tag}.yaml"
    cfg_path.write_text(yaml.dump(overlay, sort_keys=False), encoding="utf-8")
    results = {}
    for v in overlay["variants"]:
        log = ROOT / "logs" / f"sensitivity_{v}.log"
        cmd = [python, "-u", str(ROOT / "scripts" / "temporal" / "train.py"),
               "--config", str(cfg_path), "--variant", v, "--device", device]
        print("RERUN", " ".join(cmd), flush=True)
        with log.open("w") as f:
            rc = subprocess.run(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT).returncode
        mp = ROOT / "models" / "cdchgn_style" / f"stage1_{v}" / "metrics.json"
        results[v] = {"returncode": rc, "metrics": str(mp.relative_to(ROOT)) if mp.is_file() else None}
        if mp.is_file():
            m = json.loads(mp.read_text())
            results[v]["auc"] = m["summary"]["all"]["auc"]
    return results


def rerun_lgb(num_leaves, lr) -> dict:
    """5-seed Track A + mature with overridden leaves/lr; write metrics under sensitivity/."""
    from scripts.temporal.lag_lightgbm import stratified, summarize
    tb = import_thesis_b()
    lag_cfg = load_config(ROOT / "configs" / "cdchgn_style" / "lag_lightgbm.yaml")
    lag_cfg["model"]["classifier"]["num_leaves"] = int(num_leaves)
    lag_cfg["model"]["classifier"]["learning_rate"] = float(lr)
    lag_cfg["model"]["regressor"]["num_leaves"] = int(num_leaves)
    lag_cfg["model"]["regressor"]["learning_rate"] = float(lr)
    papers = tb.load_papers(lag_cfg["data"]["subset"])
    timeline = tb.load_timeline(lag_cfg["data"]["timeline"])
    rows = tb.build_dataset_from_timeline(papers, timeline)
    OUT.mkdir(parents=True, exist_ok=True)
    out = {}

    # Track A
    train_rows, val_rows = tb.split_train_val(rows)
    lookup, fb = tb.build_expected_growth_lookup(train_rows)
    tb.apply_expected_growth(train_rows, lookup, fb)
    tb.apply_expected_growth(val_rows, lookup, fb)
    venues = sorted({r["venue"] for r in rows if r["venue"]})
    X_tr, _ = tb.build_feature_matrix(train_rows, venues)
    X_va, _ = tb.build_feature_matrix(val_rows, venues)
    origin = tb.FEATURE_AS_OF_YEAR
    X_tr = np.hstack([X_tr, build_lag_matrix(timeline, train_rows, origin)])
    X_va = np.hstack([X_va, build_lag_matrix(timeline, val_rows, origin)])
    y_tr = np.array([r["actual_growth"] for r in train_rows], float)
    y_va = np.array([r["actual_growth"] for r in val_rows], float)
    ages = np.array([r["paper_age_years"] for r in val_rows], int)
    strata = {int(k): v for k, v in lag_cfg["report"]["age_strata"].items()}
    per = []
    for seed in [0, 1, 2, 3, 4]:
        _, _, prob, wg, growth = fit_two_stage(X_tr, y_tr, X_va, lag_cfg["model"], seed)
        per.append(stratified(y_va, prob, growth, ages, strata))
    summ = summarize(per)
    payload = {"num_leaves": num_leaves, "learning_rate": lr, "cohort": "track_a",
               "summary": summ, "per_seed": per,
               "default_headline_auc": 0.7330, "note": "sensitivity; headline defaults unchanged"}
    (OUT / f"lag_leaves{num_leaves}_lr{str(lr).replace('.', 'p')}_track_a.json").write_text(
        json.dumps(payload, indent=2, default=float), encoding="utf-8")
    out["track_a"] = {"auc": summ["all"]["auc"], "path": str(OUT / f"lag_leaves{num_leaves}_lr{str(lr).replace('.', 'p')}_track_a.json")}

    # Mature (same holdout as lag_mature.py / stage1 cohorts)
    stage = snap.load_config(ROOT / "configs" / "cdchgn_style" / "stage1.yaml")
    ccfg = stage["cohorts"]
    mc = ccfg["track_a_mature"]
    by_id = {r["paper_id"]: r for r in rows}
    hold_years = [int(y) for y in mc["holdout_pub_years"]]
    eligible = [r["paper_id"] for r in rows if r["year"] in hold_years]
    holdout = set(cohorts._sample(eligible, float(mc["holdout_fraction"]), int(mc["holdout_seed"])))
    train_pool = [r["paper_id"] for r in rows if r["year"] <= tb.TRAIN_MAX_YEAR and r["paper_id"] not in holdout]
    tune = set(cohorts._sample(train_pool, float(ccfg["tune_fraction"]), int(ccfg["tune_seed"])))
    train_m = [by_id[i] for i in train_pool if i not in tune]
    val_m = [by_id[i] for i in sorted(holdout)]
    lookup_m, fb_m = tb.build_expected_growth_lookup(train_m)
    tb.apply_expected_growth(train_m, lookup_m, fb_m)
    tb.apply_expected_growth(val_m, lookup_m, fb_m)
    X_trm, _ = tb.build_feature_matrix(train_m, venues)
    X_vam, _ = tb.build_feature_matrix(val_m, venues)
    X_trm = np.hstack([X_trm, build_lag_matrix(timeline, train_m, origin)])
    X_vam = np.hstack([X_vam, build_lag_matrix(timeline, val_m, origin)])
    y_trm = np.array([r["actual_growth"] for r in train_m], float)
    y_vam = np.array([r["actual_growth"] for r in val_m], float)
    ages_m = np.array([origin - r["year"] for r in val_m], int)
    strata_m = {origin - y: f"pub {y}" for y in hold_years}
    per_m = []
    for seed in [0, 1, 2, 3, 4]:
        _, _, prob, wg, growth = fit_two_stage(X_trm, y_trm, X_vam, lag_cfg["model"], seed)
        per_m.append(stratified(y_vam, prob, growth, ages_m, strata_m))
    summ_m = summarize(per_m)
    payload_m = {"num_leaves": num_leaves, "learning_rate": lr, "cohort": "track_a_mature",
                 "summary": summ_m, "per_seed": per_m}
    (OUT / f"lag_leaves{num_leaves}_lr{str(lr).replace('.', 'p')}_mature.json").write_text(
        json.dumps(payload_m, indent=2, default=float), encoding="utf-8")
    out["track_a_mature"] = {"auc": summ_m["all"]["auc"]}
    return out


def _write_md(lgb_results, sage_results, best_lgb, best_sage, reruns, partial) -> None:
    lines = [
        "# Sensitivity analysis (tuning-slice grid)",
        "",
        "Default protocol remains the headline. This grid scores **tuning-slice AUC only** "
        "to pick alternate configs; winners are re-run for five seeds on both cohorts when "
        "they differ from the default. The tabular baseline is **not** called tuned.",
        "",
        "## lag LightGBM grid",
        "",
        "| num_leaves | learning_rate | tune AUC |",
        "|---:|---:|---:|",
    ]
    for r in sorted(lgb_results, key=lambda x: -x["tune_auc"]):
        mark = " ← default" if (r["num_leaves"], r["learning_rate"]) == DEFAULT_LGB else ""
        win = " ← selected" if best_lgb and r is best_lgb else ""
        lines.append(f"| {r['num_leaves']} | {r['learning_rate']} | {r['tune_auc']:.4f}{mark}{win} |")
    lines += ["", "## sage_cites grid", "",
              "| hidden | lr | dropout | tune AUC |", "|---:|---:|---:|---:|"]
    for r in sorted(sage_results, key=lambda x: -x["tune_auc"]):
        mark = " ← default" if (r["hidden"], r["lr"], r["dropout"]) == DEFAULT_SAGE else ""
        win = " ← selected" if best_sage and r is best_sage else ""
        lines.append(f"| {r['hidden']} | {r['lr']} | {r['dropout']} | {r['tune_auc']:.4f}{mark}{win} |")
    lines += ["", "## Selected re-runs (beside defaults; headline unchanged)", "",
              f"```json\n{json.dumps(reruns, indent=2, default=float)}\n```", ""]
    if partial:
        lines += ["## Partial / skipped", "", f"```json\n{json.dumps(partial, indent=2)}\n```", ""]
    MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {MD}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=2.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--python", default=str(ROOT / "venv-cuda" / "bin" / "python"))
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--skip-lgb", action="store_true")
    ap.add_argument("--skip-sage", action="store_true")
    ap.add_argument("--merge-status", type=Path, default=None,
                    help="Merge prior lgb/sage grid results from this JSON before selecting winners")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    MD.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + args.hours * 3600
    sage_results, lgb_results = [], []
    partial = []
    if args.merge_status and args.merge_status.is_file():
        prev = json.loads(args.merge_status.read_text(encoding="utf-8"))
        lgb_results = list(prev.get("lgb_grid") or [])
        sage_results = list(prev.get("sage_grid") or [])
        print(f"Merged prior grids: lgb={len(lgb_results)} sage={len(sage_results)}", flush=True)

    print(f"Sensitivity grid budget {args.hours}h skip_lgb={args.skip_lgb} skip_sage={args.skip_sage}", flush=True)
    if not args.skip_lgb:
        for leaves, lr in LGB_GRID:
            if time.time() > deadline - 30:
                partial.append({"grid": "lgb", "leaves": leaves, "lr": lr, "reason": "budget"})
                break
            print(f"LGB tune leaves={leaves} lr={lr}", flush=True)
            r = tune_auc_lgb(leaves, lr)
            lgb_results.append(r)
            print(f"  tune_auc={r['tune_auc']:.4f} ({r['seconds']:.1f}s)", flush=True)

    if not args.skip_sage:
        for hidden, lr, drop in SAGE_GRID:
            if time.time() > deadline - 60:
                partial.append({"grid": "sage", "hidden": hidden, "lr": lr, "dropout": drop, "reason": "budget"})
                continue
            print(f"SAGE tune h={hidden} lr={lr} drop={drop}", flush=True)
            try:
                r = tune_auc_sage(hidden, lr, drop, args.device, args.epochs)
                sage_results.append(r)
                print(f"  tune_auc={r['tune_auc']:.4f} ({r['seconds']:.1f}s)", flush=True)
            except Exception as e:
                partial.append({"grid": "sage", "hidden": hidden, "lr": lr, "dropout": drop, "error": str(e)})
                print("  FAIL", e, flush=True)

    best_sage = max(sage_results, key=lambda r: r["tune_auc"]) if sage_results else None
    best_lgb = max(lgb_results, key=lambda r: r["tune_auc"]) if lgb_results else None
    selected = {"sage": best_sage, "lgb": best_lgb, "default_sage": DEFAULT_SAGE, "default_lgb": DEFAULT_LGB}
    reruns = {}

    if best_sage and not args.skip_sage and time.time() < deadline - 120:
        h, lr, d = best_sage["hidden"], best_sage["lr"], best_sage["dropout"]
        if (h, lr, d) != DEFAULT_SAGE:
            tag = f"h{h}_lr{lr}_d{d}".replace(".", "p")
            print(f"Re-run sage winner {tag}", flush=True)
            reruns["sage"] = rerun_sage(h, lr, d, args.device, args.python, tag)
        else:
            reruns["sage"] = {"note": "winner equals default; no re-run"}
    elif best_sage and not args.skip_sage:
        partial.append({"rerun": "sage", "reason": "budget before 5-seed re-run"})

    if best_lgb and not args.skip_lgb and time.time() < deadline - 60:
        leaves, lr = best_lgb["num_leaves"], best_lgb["learning_rate"]
        if (leaves, lr) != DEFAULT_LGB:
            print(f"Re-run lgb winner leaves={leaves} lr={lr}", flush=True)
            try:
                reruns["lgb"] = rerun_lgb(leaves, lr)
            except Exception as e:
                reruns["lgb"] = {"error": str(e)}
                partial.append({"rerun": "lgb", "error": str(e)})
        else:
            reruns["lgb"] = {"note": "winner equals default; no re-run"}
    elif best_lgb and not args.skip_lgb:
        partial.append({"rerun": "lgb", "reason": "budget before 5-seed re-run"})

    status = {
        "budget_hours": args.hours,
        "elapsed_hours": (time.time() - (deadline - args.hours * 3600)) / 3600,
        "sage_grid": sage_results,
        "lgb_grid": lgb_results,
        "selected": selected,
        "reruns": reruns,
        "partial": partial,
        "note": "Sensitivity only; headline defaults unchanged. Do not call the baseline tuned.",
    }
    STATUS.write_text(json.dumps(status, indent=2, default=float), encoding="utf-8")
    (OUT / "sensitivity.json").write_text(json.dumps(status, indent=2, default=float), encoding="utf-8")
    _write_md(lgb_results, sage_results, best_lgb, best_sage, reruns, partial)
    return 0



if __name__ == "__main__":
    raise SystemExit(main())
