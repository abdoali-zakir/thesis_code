#!/usr/bin/env python3
"""
Stage 1 / Stage 3 trainer (docs/cdchgn_plan.md). Thesis B settings, config-driven variants, 5 seeds.

  python scripts/temporal/train.py --variant single_clean
  python scripts/temporal/train.py --variant pooled --device cuda
  python scripts/temporal/train.py --variant decay --alpha 0.5            # Stage 3, fixed alpha
  python scripts/temporal/train.py --variant pooled --seeds 0 --epochs 2  # smoke

Selection protocol (training.selection in the config):
  val   Thesis B: checkpoint = best validation-cohort AUC, threshold = validation F1 sweep
  tune  checkpoint and threshold chosen on the cohort's fixed 10% tuning slice (cohorts.py); the
        validation cohort is scored once after training
Cohort (variant.cohort, default track_a): track_a | track_a_mature (cohorts.py).

Outputs under models/cdchgn_style/stage1_<variant>[_<tag>]/:
  metrics.json               per-seed and mean/std metrics (AUC primary; F1 at the swept threshold;
                             MAE/RMSLE/MALE), stratified (Track A: paper age; mature: pub year);
                             paired deltas vs the configured parent when present; cohort + selection info
  predictions.csv            seed 0, buckets.py layout: paper_id, actual_growth, predicted_will_gain,
                             predicted_prob, predicted_growth, paper_age_years
  predictions_all_seeds.csv  same columns plus `seed`, every seed
  seed0.pt                   seed-0 state dict
  runtime.json               device, per-epoch seconds, peak memory
  oom.json                   written if CUDA/CPU runs out of memory (config, hidden, error text); the run then stops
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
from sklearn.metrics import f1_score, roc_auc_score
from torch import nn

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from scripts.temporal import cohorts  # noqa: E402
from scripts.temporal import snapshots as snap  # noqa: E402
from scripts.temporal.metrics import mean_absolute_log_error, root_mean_squared_log_error  # noqa: E402
from scripts.temporal.models import (  # noqa: E402
    CITES,
    ConcatPooledSAGE,
    PaperGATv2,
    PaperGCN,
    PaperRecencyGAT,
    PaperSAGE,
    PooledHeteroSAGE,
    SingleSnapshotSAGE,
)
from scripts.temporal.stage2a_features import apply_stage2a_features  # noqa: E402
from scripts.temporal.embed_blocks import apply_embed_block_to_graph  # noqa: E402

AGE_LABEL = {0: "age_1y (pub 2024)", 1: "age_2y (pub 2023)"}   # Track A labels, kept for buckets.py


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------


def add_decay_weights(data, alpha: float, T: int) -> dict:
    """Stage 3: w_ij = exp(-alpha * (T - pub year of the citing paper)); age clipped at 0."""
    src = data[CITES].edge_index[0]
    age = (T - data["paper"].year[src]).clamp(min=0).float()
    data[CITES].edge_weight = torch.exp(-alpha * age)
    return {"alpha": alpha, "n_edges": int(src.numel()), "mean_age": float(age.mean()) if src.numel() else 0.0,
            "mean_weight": float(data[CITES].edge_weight.mean()) if src.numel() else 0.0}


def attach_cite_ages(data, T: int) -> dict:
    """Age = T − citing paper publication year (edge_index[0] = citer). Used by recency GAT."""
    src = data[CITES].edge_index[0]
    age = (int(T) - data["paper"].year[src]).clamp(min=0).float()
    data[CITES].age = age
    return {"n_edges": int(src.numel()), "mean_age": float(age.mean()) if src.numel() else 0.0,
            "max_age": float(age.max()) if src.numel() else 0.0}


def load_variant_data(cfg: dict, variant: dict, device: torch.device, alpha: float | None) -> tuple[list, dict, dict]:
    gidx = snap.load_global_index(cfg)
    cohort = variant.get("cohort", "track_a")
    snaps, info = [], {}
    papers = None
    years = [int(T) for T in variant["snapshots"]]
    for T in years:
        data, sc = snap.load_snapshot(cfg, T)
        if variant.get("shell_nodes"):
            if papers is None:
                papers, _, _, _ = snap.load_raw(cfg)
            data, shell_info = snap.add_shell_nodes(data, sc, papers, gidx)
            info[f"shell_{T}"] = shell_info
        info[f"snapshot_{T}"] = {k: sc[k] for k in ("n_papers", "n_authors", "n_cites", "n_writes", "n_train", "n_val")}
        if T == years[-1]:
            info["cohort"] = cohorts.apply_cohort(data, sc, gidx, cohort, cfg["cohorts"], ROOT)
            info["strata"] = cohorts.strata_for(cohort, T, data)
            info["feature_names"] = list(sc["feature_names"])
            if variant.get("stage2a_features"):
                Tm1 = T - 1
                data_Tm1, sc_Tm1 = snap.load_snapshot(cfg, Tm1)
                mode = variant.get("stage2a_mode", "full")
                names, st2a_stats = apply_stage2a_features(
                    data, data_Tm1, info["feature_names"],
                    train_mask=data["paper"].train_mask,
                    mode=mode,
                )
                info["feature_names"] = names
                info["stage2a"] = {
                    "T": T,
                    "T_minus_1": Tm1,
                    "mode": mode,
                    "n_extra": len(info["feature_names"]) - len(sc["feature_names"]),
                    "prev_snapshot_n_papers": sc_Tm1["n_papers"],
                    "scale_stats": st2a_stats,
                }
            if variant.get("embed_block"):
                block = variant["embed_block"]
                n_before = data["paper"].x.size(1)
                names, emb_stats = apply_embed_block_to_graph(
                    data, gidx, block, origin=T, cfg=cfg,
                    train_mask=data["paper"].train_mask,
                )
                info["feature_names"] = list(info["feature_names"]) + names
                info["embed_block"] = {
                    "block": block,
                    "n_extra": data["paper"].x.size(1) - n_before,
                    "scale_stats": emb_stats,
                }
            if variant.get("cites_decay"):
                assert alpha is not None, "variant has cites_decay: pass --alpha"
                info["decay"] = add_decay_weights(data, float(alpha), T)
        if str(variant.get("model", "")).startswith("gat_recency"):
            info.setdefault("cite_ages", {})
            info["cite_ages"][str(T)] = attach_cite_ages(data, T)
        snaps.append(data.to(device))
    return snaps, info, gidx


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------


def sweep_threshold(prob: np.ndarray, y_bin: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.05, 0.95 + 1e-9, 0.05):
        f1 = f1_score(y_bin, (prob >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def evaluate(prob: np.ndarray, reg: np.ndarray, y: np.ndarray, ages: np.ndarray, thr: float, strata: dict[int, str]) -> tuple[dict, np.ndarray, np.ndarray]:
    y_bin = (y > 0).astype(int)
    will_gain = (prob >= thr).astype(int)
    growth = np.where(will_gain == 1, np.clip(reg, 0.0, None), 0.0)
    out = {}
    for lab, m in [("all", np.ones_like(y_bin, dtype=bool))] + [(v, ages == k) for k, v in strata.items()]:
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


def build_model(vcfg: dict, tcfg: dict, in_dim: int, n_auth: int, n_pap: int) -> nn.Module:
    kind = vcfg["model"]
    if kind == "single":
        return SingleSnapshotSAGE(in_dim, n_auth, tcfg["hidden"], tcfg["author_dim"], cites_weighted=bool(vcfg.get("cites_decay")))
    if kind == "pooled":
        return PooledHeteroSAGE(in_dim, n_auth, n_pap, tcfg["hidden"], tcfg["author_dim"])
    if kind == "concat":
        return ConcatPooledSAGE(in_dim, n_auth, n_pap, tcfg["hidden"], tcfg["author_dim"])
    if kind == "gcn":
        return PaperGCN(in_dim, tcfg["hidden"])
    if kind == "sage_cites":
        return PaperSAGE(in_dim, tcfg["hidden"], dropout=float(tcfg.get("dropout", vcfg.get("dropout", 0.0))))
    if kind == "gat":
        return PaperGATv2(in_dim, tcfg["hidden"], heads=int(tcfg.get("gat_heads", 4)))
    if kind.startswith("gat_recency"):
        mode = vcfg.get("time_mode") or {
            "gat_recency_control": "none",
            "gat_recency_alpha": "alpha_bias",
            "gat_recency_t2v": "time2vec",
        }.get(kind, "none")
        return PaperRecencyGAT(
            in_dim,
            tcfg["hidden"],
            heads=int(tcfg.get("gat_heads", 4)),
            time_mode=mode,
            t2v_dim=int(vcfg.get("t2v_dim", tcfg.get("t2v_dim", 8))),
            alpha_init=float(vcfg.get("alpha_init", 0.1)),
            fix_alpha=vcfg.get("fix_alpha", None),
        )
    raise ValueError(kind)


def _parent_specs(vcfg: dict) -> list[dict]:
    """Normalise parent / parents config into [{name, role, dir?}]."""
    if "parents" in vcfg:
        out = []
        for p in vcfg["parents"]:
            if isinstance(p, str):
                out.append({"name": p, "role": "primary"})
            else:
                out.append({"name": p["name"], "role": p.get("role", "primary"), "dir": p.get("dir")})
        return out
    if vcfg.get("parent"):
        return [{"name": vcfg["parent"], "role": vcfg.get("comparison_role", "primary")}]
    return []


def attach_paired(out: dict, cfg: dict, vcfg: dict, per_seed: list, seeds: list, tcfg: dict, parent_dir_override: str | None) -> None:
    specs = _parent_specs(vcfg)
    if not specs:
        return
    paired_block = {}
    for i, spec in enumerate(specs):
        name = spec["name"]
        pdir = parent_dir_override if (parent_dir_override and i == 0) else (spec.get("dir") or f"stage1_{name}")
        pf = ROOT / cfg["output"]["dir"] / pdir / "metrics.json"
        key = "paired_vs_parent" if i == 0 else f"paired_vs_{name}"
        entry = {"parent": pdir, "comparison_role": spec["role"]}
        if not pf.is_file():
            entry["error"] = "parent metrics.json not found"
            paired_block[key] = entry
            if i == 0:
                out["paired_vs_parent"] = entry
            else:
                out[key] = entry
            continue
        pm = json.loads(pf.read_text())
        if pm["seeds"] == seeds and pm.get("cohort", "track_a") == out["cohort"] and pm.get("selection", "val") == tcfg["selection"]:
            entry.update(paired(per_seed, pm["per_seed"]))
        else:
            entry["error"] = (
                f"parent seeds/cohort/selection differ: {pm['seeds']}/{pm.get('cohort')}/{pm.get('selection')} "
                f"vs {seeds}/{out['cohort']}/{tcfg['selection']}"
            )
        if i == 0:
            out["paired_vs_parent"] = entry
        else:
            out[key] = entry
        paired_block[key] = entry
    out["comparisons"] = [
        {"parent": s["name"], "role": s["role"]} for s in specs
    ]


def run_seed(seed: int, snaps: list, gidx: dict, vcfg: dict, tcfg: dict, strata: dict[int, str], device: torch.device, log_every: int = 10) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    origin = snaps[-1]
    T = int(vcfg["snapshots"][-1])
    model = build_model(vcfg, tcfg, origin["paper"].x.size(1), len(gidx["author_ids"]), len(gidx["paper_ids"])).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(tcfg["lr"]))

    y = origin["paper"].y
    train_mask, val_mask = origin["paper"].train_mask, origin["paper"].val_mask
    sel_mask = origin["paper"].tune_mask if tcfg["selection"] == "tune" else val_mask
    y_nan = torch.isnan(y)
    y_bin = torch.where(y_nan, torch.zeros_like(y), (y > 0).float())
    n_pos = int((train_mask & (y > 0) & ~y_nan).sum())
    n_neg = int((train_mask & (y == 0)).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32, device=device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    reg_mask = train_mask & (y > 0) & ~y_nan

    y_sel_bin = (y[sel_mask].cpu().numpy() > 0).astype(int)
    y_val = y[val_mask].cpu().numpy()
    best_auc, best_epoch, best_state = -1.0, 0, None
    epoch_times, curve = [], []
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
            prob_sel = torch.sigmoid(logit_e[sel_mask]).cpu().numpy()
            prob_val = torch.sigmoid(logit_e[val_mask]).cpu().numpy()
        auc_sel = float(roc_auc_score(y_sel_bin, prob_sel))
        auc_val = float(roc_auc_score((y_val > 0).astype(int), prob_val))   # logged only; never used for selection under `tune`
        curve.append({"epoch": epoch, "loss": float(loss.item()), "auc_selection": auc_sel, "auc_val": auc_val})
        if device.type == "cuda":
            torch.cuda.synchronize()
        epoch_times.append(time.perf_counter() - te)
        if auc_sel > best_auc:
            best_auc, best_epoch = auc_sel, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch % log_every == 0 or epoch == 1:
            print(f"  seed {seed} epoch {epoch:3d} loss {loss.item():.4f} sel_auc {auc_sel:.4f} val_auc {auc_val:.4f} ({epoch_times[-1]:.1f}s/epoch)", flush=True)
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logit, reg = model(snaps)
    prob_sel = torch.sigmoid(logit[sel_mask]).cpu().numpy()
    thr = sweep_threshold(prob_sel, y_sel_bin)
    prob = torch.sigmoid(logit[val_mask]).cpu().numpy()
    regv = reg[val_mask].cpu().numpy()
    ages = (T - origin["paper"].year[val_mask]).cpu().numpy().astype(int)
    metrics, will_gain, growth = evaluate(prob, regv, y_val, ages, thr, strata)
    best_val_epoch = max(curve, key=lambda c: c["auc_val"])
    metrics.update({"seed": seed, "best_epoch": best_epoch, "selection_auc_at_best": best_auc,
                    "val_auc_best_epoch_oracle": best_val_epoch["auc_val"], "val_oracle_epoch": best_val_epoch["epoch"],
                    "train_seconds": time.perf_counter() - t0, "mean_epoch_seconds": float(np.mean(epoch_times))})
    peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None
    return {"metrics": metrics, "prob": prob, "will_gain": will_gain, "growth": growth, "y": y_val, "ages": ages,
            "state": best_state, "peak_mem_mib": peak, "epoch_times": epoch_times, "curve": curve,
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
    for stratum in [k for k in child[0] if isinstance(child[0][k], dict) and k in parent[0]]:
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
    ap.add_argument("--selection", choices=["tune", "val"], default=None, help="override training.selection")
    ap.add_argument("--alpha", type=float, default=None, help="Stage 3 decay rate for variants with cites_decay")
    ap.add_argument("--tag", default="", help="suffix for the output dir (e.g. device name)")
    ap.add_argument("--parent-dir", default=None, help="override the parent run directory name (default stage1_<parent>)")
    args = ap.parse_args()

    cfg = snap.load_config(args.config)
    tcfg = dict(cfg["training"])
    if args.epochs:
        tcfg["epochs"] = args.epochs
    if args.selection:
        tcfg["selection"] = args.selection
    tcfg.setdefault("selection", "val")
    vcfg = cfg["variants"][args.variant]
    dev_name = args.device or tcfg.get("device", "auto")
    if dev_name == "auto":
        dev_name = "cuda" if torch.cuda.is_available() else "cpu"
    if str(dev_name).startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit(
            f"Requested device {dev_name!r} but torch.cuda.is_available() is False "
            f"(torch {torch.__version__}). Fail fast per GROUND_RULES (l)/(n): "
            "run outside the Cursor sandbox with a CUDA build."
        )
    device = torch.device(dev_name)
    seeds = args.seeds if args.seeds is not None else [int(s) for s in tcfg["seeds"]]
    out_dir = ROOT / cfg["output"]["dir"] / f"stage1_{args.variant}{('_' + args.tag) if args.tag else ''}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"variant {args.variant}: {vcfg}  device {device}  torch {torch.__version__}  "
          f"cuda_available {torch.cuda.is_available()}  seeds {seeds}  epochs {tcfg['epochs']}  "
          f"hidden {tcfg['hidden']}  selection {tcfg['selection']}"
          + (f"  alpha {args.alpha}" if args.alpha is not None else ""))

    snaps, info, gidx = load_variant_data(cfg, vcfg, device, args.alpha)
    strata = info.pop("strata")
    for k, v in info.items():
        if k != "feature_names":
            print(f"  {k}: {v}")

    per_seed, results = [], []
    try:
        for seed in seeds:
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            r = run_seed(seed, snaps, gidx, vcfg, tcfg, strata, device)
            per_seed.append(r["metrics"])
            results.append(r)
            m = r["metrics"]
            print(f"seed {seed}: AUC all {m['all']['auc']:.4f} | " + " | ".join(f"{lab} {m[lab]['auc']:.4f}" for lab in strata.values() if lab in m)
                  + f" | RMSLE {m['all']['rmsle']:.4f} | best epoch {m['best_epoch']} (val-oracle {m['val_oracle_epoch']}: {m['val_auc_best_epoch_oracle']:.4f})"
                  + f" | {m['train_seconds']:.0f}s" + (f" | peak {r['peak_mem_mib']:.0f} MiB" if r["peak_mem_mib"] else ""), flush=True)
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
             "within_tolerance_or_seed_spread": abs(auc_mean - ref) <= max(tol, auc_std),
             "applies": vcfg.get("cohort", "track_a") == "track_a"}
    sel_note = ("checkpoint (best AUC) and will_gain threshold (F1 sweep) chosen on the fixed tuning slice carved from the training "
                "papers; validation cohort scored once" if tcfg["selection"] == "tune" else
                "checkpoint (best val AUC) and will_gain threshold (val F1 sweep) chosen on the validation cohort, as in Thesis B")

    out = {"variant": args.variant, "variant_config": vcfg, "training": tcfg, "selection": tcfg["selection"], "selection_note": sel_note,
           "cohort": vcfg.get("cohort", "track_a"), "alpha": args.alpha, "device": str(device), "seeds": seeds,
           "data": info, "strata": strata, "per_seed": per_seed, "summary": summ, "reproduction_check": repro,
           "selection_curve_seed0": results[0]["curve"],
           "feature_names": info["feature_names"]}
    attach_paired(out, cfg, vcfg, per_seed, seeds, tcfg, args.parent_dir)
    (out_dir / "metrics.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")

    frames = []
    for seed, r in zip(seeds, results):
        pids = [gidx["paper_ids"][i] for i in r["val_global_idx"].tolist()]
        frames.append(pd.DataFrame({"paper_id": pids, "seed": seed, "actual_growth": r["y"], "predicted_will_gain": r["will_gain"],
                                    "predicted_prob": r["prob"], "predicted_growth": r["growth"], "paper_age_years": r["ages"]}))
    frames[0].drop(columns=["seed"]).to_csv(out_dir / "predictions.csv", index=False)
    pd.concat(frames, ignore_index=True).to_csv(out_dir / "predictions_all_seeds.csv", index=False)
    torch.save({"state_dict": results[0]["state"], "variant": args.variant, "training": tcfg, "seed": seeds[0], "alpha": args.alpha}, out_dir / "seed0.pt")
    (out_dir / "runtime.json").write_text(json.dumps({
        "device": str(device), "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch": torch.__version__, "threads": torch.get_num_threads(),
        "mean_epoch_seconds": float(np.mean([t for r in results for t in r["epoch_times"]])),
        "seconds_per_seed": [m["train_seconds"] for m in per_seed],
        "peak_mem_mib": [r["peak_mem_mib"] for r in results],
    }, indent=2))

    print(f"\n{args.variant} [{out['cohort']}, selection={tcfg['selection']}]: AUC {auc_mean:.4f} ± {auc_std:.4f}"
          + (f" (ref {ref}, gap {auc_mean - ref:+.4f}, tol {tol}, within tolerance: {repro['within_tolerance_mean']})" if repro["applies"] else ""))
    for lab in strata.values():
        if lab in summ:
            print(f"  {lab}: AUC {summ[lab]['auc']['mean']:.4f} ± {summ[lab]['auc']['std']:.4f}  RMSLE {summ[lab]['rmsle']['mean']:.4f} ± {summ[lab]['rmsle']['std']:.4f}")
    for key, block in list(out.items()):
        if not key.startswith("paired_vs_") or not isinstance(block, dict):
            continue
        if "error" in block:
            print(f"  {key}: {block['error']}")
            continue
        role = block.get("comparison_role", "")
        for k, v in block.items():
            if isinstance(v, dict) and "accept" in v:
                print(f"  {key} ({role}) {k}: {v['mean_delta']:+.4f} ± {v['std_delta']:.4f} accept={v['accept']}")
    print(f"Saved {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
