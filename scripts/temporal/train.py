#!/usr/bin/env python3
"""
Stage 1 trainer (docs/cdchgn_plan.md). Thesis B protocol, config-driven variants, 5 seeds.

  python scripts/temporal/train.py --config configs/cdchgn_style/stage1.yaml --variant single_clean
  python scripts/temporal/train.py --config configs/cdchgn_style/stage1.yaml --variant pooled --device cuda
  python scripts/temporal/train.py --config configs/cdchgn_style/stage1.yaml --variant pooled --seeds 0 --epochs 2  # smoke

Outputs under models/cdchgn_style/stage1_<variant>/:
  metrics.json     per-seed and mean/std metrics (AUC primary; F1 at the swept threshold; MAE/RMSLE/MALE),
                   stratified by paper age; paired deltas vs the configured parent when present
  predictions.csv  seed 0, buckets.py layout: paper_id, actual_growth, predicted_will_gain,
                   predicted_prob, predicted_growth, paper_age_years
  seed0.pt         seed-0 state dict
  runtime.json     device, per-epoch seconds, peak memory
  oom.json         written if CUDA/CPU runs out of memory (config, hidden, error text); the run then stops
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import f1_score, roc_auc_score
from torch import nn

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from scripts.temporal import snapshots as snap  # noqa: E402
from scripts.temporal.metrics import mean_absolute_log_error, root_mean_squared_log_error  # noqa: E402
from scripts.temporal.models import PooledHeteroSAGE, SingleSnapshotSAGE  # noqa: E402

AGE_LABEL = {0: "age_1y (pub 2024)", 1: "age_2y (pub 2023)"}


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------


def load_variant_data(cfg: dict, variant: dict, device: torch.device) -> tuple[list, dict, dict]:
    gidx = snap.load_global_index(cfg)
    snaps, info = [], {}
    papers = None
    for T in variant["snapshots"]:
        data, sc = snap.load_snapshot(cfg, int(T))
        if variant.get("shell_nodes"):
            if papers is None:
                papers, _, _, _ = snap.load_raw(cfg)
            data, shell_info = snap.add_shell_nodes(data, sc, papers, gidx)
            info[f"shell_{T}"] = shell_info
        info[f"snapshot_{T}"] = {k: sc[k] for k in ("n_papers", "n_authors", "n_cites", "n_writes", "n_train", "n_val")}
        snaps.append(data.to(device))
    return snaps, info, gidx


# ---------------------------------------------------------------------------
# evaluation (Thesis B protocol)
# ---------------------------------------------------------------------------


def sweep_threshold(prob: np.ndarray, y_bin: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.05, 0.95 + 1e-9, 0.05):
        f1 = f1_score(y_bin, (prob >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def evaluate(prob: np.ndarray, reg: np.ndarray, y: np.ndarray, ages: np.ndarray, thr: float) -> dict:
    y_bin = (y > 0).astype(int)
    will_gain = (prob >= thr).astype(int)
    growth = np.where(will_gain == 1, np.clip(reg, 0.0, None), 0.0)
    out = {}
    for lab, m in [("all", np.ones_like(y_bin, dtype=bool))] + [(v, ages == k) for k, v in AGE_LABEL.items()]:
        if m.sum() == 0:
            continue
        out[lab] = {
            "n": int(m.sum()),
            "auc": float(roc_auc_score(y_bin[m], prob[m])) if y_bin[m].min() != y_bin[m].max() else float("nan"),
            "f1_at_thr": float(f1_score(y_bin[m], will_gain[m], zero_division=0)),
            "mae": float(np.abs(growth[m] - y[m]).mean()),
            "rmsle": root_mean_squared_log_error(growth[m], y[m]),
            "male": mean_absolute_log_error(growth[m], y[m]),
        }
    out["threshold"] = thr
    return out, will_gain, growth


# ---------------------------------------------------------------------------
# one seed
# ---------------------------------------------------------------------------


def run_seed(seed: int, snaps: list, gidx: dict, vcfg: dict, tcfg: dict, device: torch.device, log_every: int = 10) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    origin = snaps[-1]
    in_dim = origin["paper"].x.size(1)
    n_auth, n_pap = len(gidx["author_ids"]), len(gidx["paper_ids"])
    if vcfg["model"] == "single":
        model = SingleSnapshotSAGE(in_dim, n_auth, tcfg["hidden"], tcfg["author_dim"])
    else:
        model = PooledHeteroSAGE(in_dim, n_auth, n_pap, tcfg["hidden"], tcfg["author_dim"])
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(tcfg["lr"]))

    y = origin["paper"].y
    train_mask, val_mask = origin["paper"].train_mask, origin["paper"].val_mask
    y_nan = torch.isnan(y)
    y_bin = torch.where(y_nan, torch.zeros_like(y), (y > 0).float())
    n_pos = int((train_mask & (y > 0) & ~y_nan).sum())
    n_neg = int((train_mask & (y == 0)).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32, device=device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    reg_mask = train_mask & (y > 0) & ~y_nan

    y_val = y[val_mask].cpu().numpy()
    best_auc, best_epoch, best_state = -1.0, 0, None
    epoch_times = []
    t0 = time.perf_counter()
    for epoch in range(1, int(tcfg["epochs"]) + 1):
        te = time.perf_counter()
        model.train()
        opt.zero_grad()
        logit, reg = model(snaps)
        loss = bce(logit[train_mask], y_bin[train_mask]) + nn.functional.mse_loss(reg[reg_mask], y[reg_mask])
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            logit_e, _ = model(snaps)
            prob_v = torch.sigmoid(logit_e[val_mask]).cpu().numpy()
        auc = float(roc_auc_score((y_val > 0).astype(int), prob_v))
        if device.type == "cuda":
            torch.cuda.synchronize()
        epoch_times.append(time.perf_counter() - te)
        if auc > best_auc:
            best_auc, best_epoch = auc, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch % log_every == 0 or epoch == 1:
            print(f"  seed {seed} epoch {epoch:3d} loss {loss.item():.4f} val_auc {auc:.4f} ({epoch_times[-1]:.1f}s/epoch)", flush=True)
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logit, reg = model(snaps)
    prob = torch.sigmoid(logit[val_mask]).cpu().numpy()
    regv = reg[val_mask].cpu().numpy()
    ages = (int(vcfg["snapshots"][-1]) - origin["paper"].year[val_mask]).cpu().numpy().astype(int)
    thr = sweep_threshold(prob, (y_val > 0).astype(int))
    metrics, will_gain, growth = evaluate(prob, regv, y_val, ages, thr)
    metrics.update({"seed": seed, "best_epoch": best_epoch, "best_val_auc_during_training": best_auc,
                    "train_seconds": time.perf_counter() - t0, "mean_epoch_seconds": float(np.mean(epoch_times))})
    peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None
    return {"metrics": metrics, "prob": prob, "will_gain": will_gain, "growth": growth, "y": y_val, "ages": ages,
            "state": best_state, "peak_mem_mib": peak, "epoch_times": epoch_times,
            "val_global_idx": origin["paper"].global_idx[val_mask].cpu().numpy()}


def summarize(per_seed: list[dict]) -> dict:
    out = {}
    for stratum in [k for k in per_seed[0] if isinstance(per_seed[0][k], dict)]:
        out[stratum] = {}
        for metric in ("auc", "f1_at_thr", "mae", "rmsle", "male", "n"):
            vals = np.array([s[stratum][metric] for s in per_seed], dtype=float)
            out[stratum][metric] = {"mean": float(np.nanmean(vals)), "std": float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0}
    return out


def paired(child: list[dict], parent: list[dict]) -> dict:
    out = {}
    for stratum in [k for k in child[0] if isinstance(child[0][k], dict)]:
        for metric, sign in (("auc", 1.0), ("rmsle", -1.0)):
            d = np.array([c[stratum][metric] - p[stratum][metric] for c, p in zip(child, parent)])
            out[f"{stratum}/{metric}"] = {"mean_delta": float(d.mean()), "std_delta": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
                                          "per_seed": d.tolist(), "accept": bool(sign * d.mean() > (d.std(ddof=1) if len(d) > 1 else 0.0))}
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "cdchgn_style" / "stage1.yaml")
    ap.add_argument("--variant", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--tag", default="", help="suffix for the output dir (e.g. device name)")
    args = ap.parse_args()

    cfg = snap.load_config(args.config)
    tcfg = dict(cfg["training"])
    if args.epochs:
        tcfg["epochs"] = args.epochs
    vcfg = cfg["variants"][args.variant]
    dev_name = args.device or tcfg.get("device", "auto")
    if dev_name == "auto":
        dev_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(dev_name)
    seeds = args.seeds if args.seeds is not None else [int(s) for s in tcfg["seeds"]]
    out_dir = ROOT / cfg["output"]["dir"] / f"stage1_{args.variant}{('_' + args.tag) if args.tag else ''}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"variant {args.variant}: {vcfg}  device {device}  seeds {seeds}  epochs {tcfg['epochs']}  hidden {tcfg['hidden']}")

    snaps, info, gidx = load_variant_data(cfg, vcfg, device)
    for k, v in info.items():
        print(f"  {k}: {v}")

    per_seed, results = [], []
    try:
        for seed in seeds:
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            r = run_seed(seed, snaps, gidx, vcfg, tcfg, device)
            per_seed.append(r["metrics"])
            results.append(r)
            m = r["metrics"]
            print(f"seed {seed}: AUC all {m['all']['auc']:.4f} | " + " | ".join(f"{lab} {m[lab]['auc']:.4f}" for lab in AGE_LABEL.values() if lab in m)
                  + f" | RMSLE {m['all']['rmsle']:.4f} | best epoch {m['best_epoch']} | {m['train_seconds']:.0f}s"
                  + (f" | peak {r['peak_mem_mib']:.0f} MiB" if r["peak_mem_mib"] else ""), flush=True)
    except (torch.cuda.OutOfMemoryError, RuntimeError, MemoryError) as e:
        if "out of memory" not in str(e).lower() and not isinstance(e, (torch.cuda.OutOfMemoryError, MemoryError)):
            raise
        oom = {"variant": args.variant, "config": vcfg, "hidden": tcfg["hidden"], "author_dim": tcfg["author_dim"],
               "batch_mode": "full-batch", "device": str(device), "error": str(e), "traceback": traceback.format_exc()[-2000:],
               "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        (out_dir / "oom.json").write_text(json.dumps(oom, indent=2))
        print(f"OOM recorded in {out_dir / 'oom.json'}: {str(e)[:200]}")
        return 3

    summ = summarize(per_seed)
    ref, tol = float(tcfg["thesis_b_reference_auc"]), float(tcfg["reproduction_tolerance"])
    auc_mean, auc_std = summ["all"]["auc"]["mean"], summ["all"]["auc"]["std"]
    repro = {"reference_auc": ref, "tolerance": tol, "mean_auc": auc_mean, "std_auc": auc_std,
             "gap_mean_minus_ref": auc_mean - ref, "within_tolerance_mean": abs(auc_mean - ref) <= tol,
             "within_tolerance_or_seed_spread": abs(auc_mean - ref) <= max(tol, auc_std)}

    out = {"variant": args.variant, "variant_config": vcfg, "training": tcfg, "device": str(device), "seeds": seeds,
           "data": info, "per_seed": per_seed, "summary": summ, "reproduction_check": repro,
           "selection_note": "checkpoint (best val AUC) and will_gain threshold (val F1 sweep) chosen on the validation cohort, as in Thesis B",
           "feature_names": json.loads((snap.snapshot_dir(cfg, int(vcfg["snapshots"][-1])) / "sidecar.json").read_text())["feature_names"]}
    parent = vcfg.get("parent")
    if parent:
        pf = ROOT / cfg["output"]["dir"] / f"stage1_{parent}" / "metrics.json"
        if pf.is_file():
            pm = json.loads(pf.read_text())
            if pm["seeds"] == seeds:
                out["paired_vs_parent"] = {"parent": parent, **paired(per_seed, pm["per_seed"])}
            else:
                out["paired_vs_parent"] = {"parent": parent, "error": f"seed lists differ: {pm['seeds']} vs {seeds}"}
        else:
            out["paired_vs_parent"] = {"parent": parent, "error": "parent metrics.json not found"}
    (out_dir / "metrics.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")

    r0 = results[0]
    pids = [gidx["paper_ids"][i] for i in r0["val_global_idx"].tolist()]
    pd.DataFrame({"paper_id": pids, "actual_growth": r0["y"], "predicted_will_gain": r0["will_gain"],
                  "predicted_prob": r0["prob"], "predicted_growth": r0["growth"], "paper_age_years": r0["ages"]}
                 ).to_csv(out_dir / "predictions.csv", index=False)
    torch.save({"state_dict": r0["state"], "variant": args.variant, "training": tcfg, "seed": seeds[0]}, out_dir / "seed0.pt")
    (out_dir / "runtime.json").write_text(json.dumps({
        "device": str(device), "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch": torch.__version__, "threads": torch.get_num_threads(),
        "mean_epoch_seconds": float(np.mean([t for r in results for t in r["epoch_times"]])),
        "seconds_per_seed": [m["train_seconds"] for m in per_seed],
        "peak_mem_mib": [r["peak_mem_mib"] for r in results],
    }, indent=2))

    print(f"\n{args.variant}: AUC {auc_mean:.4f} ± {auc_std:.4f} (ref {ref}, gap {auc_mean - ref:+.4f}, tol {tol}, "
          f"within tolerance: {repro['within_tolerance_mean']})")
    for lab in AGE_LABEL.values():
        if lab in summ:
            print(f"  {lab}: AUC {summ[lab]['auc']['mean']:.4f} ± {summ[lab]['auc']['std']:.4f}  RMSLE {summ[lab]['rmsle']['mean']:.4f} ± {summ[lab]['rmsle']['std']:.4f}")
    if "paired_vs_parent" in out and "error" not in out["paired_vs_parent"]:
        for k, v in out["paired_vs_parent"].items():
            if isinstance(v, dict):
                print(f"  paired vs {parent} {k}: {v['mean_delta']:+.4f} ± {v['std_delta']:.4f} accept={v['accept']}")
    print(f"Saved {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
