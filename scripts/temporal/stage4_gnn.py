#!/usr/bin/env python3
"""
Stage 4 Track B five-horizon sage_cites GNN (no author nodes).

Predicts log1p(Y1)..log1p(Y5) with MSE on stacked origins 2015–2019. Checkpoints on the
tuning-slice overall RMSLE. Eval = Track B papers at origin 2019. Parent = multi-output lag
LightGBM. Primary metric RMSLE (lower better).

  ./venv-cuda/bin/python scripts/temporal/stage4_gnn.py --device cuda --seeds 0
  ./venv-cuda/bin/python scripts/temporal/stage4_gnn.py --device cuda --seeds 0 1 2 3 4
  ./venv-cuda/bin/python scripts/temporal/stage4_gnn.py --variant pooled --device cuda --seeds 0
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
from torch import nn

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from scripts.temporal import snapshots as snap  # noqa: E402
from scripts.temporal.lag_features import year_count  # noqa: E402
from scripts.temporal.metrics import mean_absolute_log_error, root_mean_squared_log_error  # noqa: E402
from scripts.temporal.models import MultiHorizonPaperSAGE, MultiHorizonPooledPaperSAGE  # noqa: E402
from scripts.temporal.stage4_data import (  # noqa: E402
    assert_fully_observed,
    ids_hash,
    sample_ids,
)

LOOKUP_FEATURE = "expected_growth_for_age"
AGE_FEATURE = "paper_age_years"


def load_cfg(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # snapshots.load_config shape
    scfg = {
        "data": {
            "subset": ROOT / cfg["data"]["subset"],
            "timeline": ROOT / cfg["data"]["timeline"],
        },
        "snapshots": {
            "years": cfg["snapshots"]["years"],
            "out_dir": ROOT / cfg["snapshots"]["out_dir"],
            "train_max_pub_offset": cfg["snapshots"].get("train_max_pub_offset", 2),
            "val_pub_offsets": cfg["snapshots"].get("val_pub_offsets", [1, 0]),
        },
    }
    cfg["_snap"] = scfg
    cfg["output"]["dir"] = ROOT / cfg["output"]["dir"]
    cfg["output"]["results_md"] = ROOT / cfg["output"]["results_md"]
    parent_m = Path(cfg["parent"]["metrics"])
    cfg["parent"]["metrics"] = parent_m if parent_m.is_absolute() else ROOT / parent_m
    ta = Path(cfg["track_a_y1_reference"]["metrics"])
    cfg["track_a_y1_reference"]["metrics"] = ta if ta.is_absolute() else ROOT / ta
    return cfg


def attach_y_multi(data, gidx: dict, timeline: dict, T: int, horizons: list[int]) -> None:
    gids = data["paper"].global_idx.cpu().numpy()
    Y = torch.zeros((len(gids), len(horizons)), dtype=torch.float32)
    for i, g in enumerate(gids):
        pid = gidx["paper_ids"][int(g)]
        for j, k in enumerate(horizons):
            Y[i, j] = float(year_count(timeline, pid, int(T) + int(k)))
    data["paper"].y_multi = Y


def refit_lookup_y1(data, sc: dict, train_mask: torch.Tensor) -> dict:
    names = sc["feature_names"]
    j_look, j_age = names.index(LOOKUP_FEATURE), names.index(AGE_FEATURE)
    y1 = data["paper"].y_multi[:, 0]
    ages = data["paper"].x[:, j_age].round().long()
    tm = train_mask
    fallback = float(y1[tm].mean()) if int(tm.sum()) else 0.0
    lookup = {}
    for a in torch.unique(ages[tm]).tolist():
        lookup[int(a)] = float(y1[tm & (ages == a)].mean())
    new = torch.full_like(data["paper"].x[:, j_look], fallback)
    for a, v in lookup.items():
        new[ages == a] = v
    data["paper"].x[:, j_look] = new
    return {"fallback": fallback, "n_fit": int(tm.sum()), "n_ages": len(lookup)}


def resolve_tune_ids(data_2019, gidx: dict, tb: dict) -> tuple[list[str], list[str]]:
    years = data_2019["paper"].year.cpu().numpy()
    gids = data_2019["paper"].global_idx.cpu().numpy()
    train_max = int(tb["train_max_pub_year"])
    train_ids = sorted(
        gidx["paper_ids"][int(g)] for g, y in zip(gids, years) if int(y) <= train_max
    )
    tune_ids = sample_ids(train_ids, float(tb["tune_fraction"]), int(tb["tune_seed"]))
    return train_ids, tune_ids


def apply_track_b_masks(
    data, gidx: dict, tb: dict, T: int, tune_set: set[str]
) -> dict:
    years = data["paper"].year
    gids = data["paper"].global_idx.cpu().numpy()
    pids = [gidx["paper_ids"][int(g)] for g in gids]
    train_max = int(tb["train_max_pub_year"])
    eval_years = {int(y) for y in tb["eval_pub_years"]}
    eval_origin = int(tb["eval_origin"])

    train_cohort = years <= train_max
    is_tune = torch.tensor([p in tune_set for p in pids], dtype=torch.bool)
    train = train_cohort & ~is_tune
    tune = train_cohort & is_tune
    if T == eval_origin:
        val = torch.tensor([int(y) in eval_years for y in years.tolist()], dtype=torch.bool)
    else:
        val = torch.zeros_like(train)

    assert not (train & tune).any()
    assert not (train & val).any()
    assert not (tune & val).any()
    # eval ids must never be train at any origin
    if T == eval_origin:
        eval_ids = {pids[i] for i, m in enumerate(val.tolist()) if m}
        train_ids_here = {pids[i] for i, m in enumerate(train_cohort.tolist()) if m}
        assert not (eval_ids & train_ids_here)

    data["paper"].train_mask = train
    data["paper"].tune_mask = tune
    data["paper"].val_mask = val
    return {
        "T": T,
        "n_train": int(train.sum()),
        "n_tune": int(tune.sum()),
        "n_val": int(val.sum()),
    }


def load_track_b_snaps(cfg: dict, device: torch.device, pooled: bool) -> tuple[list, dict, dict]:
    scfg = cfg["_snap"]
    tb = cfg["track_b"]
    horizons = [int(k) for k in tb["horizons"]]
    origins = [int(t) for t in tb["origins"]]
    assert_fully_observed(origins, horizons, int(tb["max_target_year"]))

    print("Loading timeline…", flush=True)
    bl = snap._import("thesis_b_baseline", "scripts/04_train_baseline.py")
    timeline = bl.load_timeline(scfg["data"]["timeline"])
    gidx = snap.load_global_index(scfg)

    # tune ids from origin-2019 paper set
    data_e, sc_e = snap.load_snapshot(scfg, int(tb["eval_origin"]))
    train_ids, tune_ids = resolve_tune_ids(data_e, gidx, tb)
    tune_set = set(tune_ids)
    print(
        f"Track B train ids {len(train_ids):,} | tune {len(tune_ids):,} "
        f"(seed {tb['tune_seed']}, sha {ids_hash(tune_ids)})",
        flush=True,
    )

    snaps = []
    info = {
        "tune_ids_sha256_16": ids_hash(tune_ids),
        "train_ids_sha256_16": ids_hash(train_ids),
        "n_tune_ids": len(tune_ids),
        "n_train_ids": len(train_ids),
        "origins": origins,
        "horizons": horizons,
        "per_origin": {},
        "lookup_refit": {},
    }
    for T in origins:
        data, sc = snap.load_snapshot(scfg, T)
        attach_y_multi(data, gidx, timeline, T, horizons)
        mask_info = apply_track_b_masks(data, gidx, tb, T, tune_set)
        look = refit_lookup_y1(data, sc, data["paper"].train_mask)
        info["per_origin"][str(T)] = mask_info
        info["lookup_refit"][str(T)] = look
        if T == origins[0]:
            info["feature_names"] = list(sc["feature_names"])
        snaps.append(data.to(device))
        print(f"  origin {T}: train {mask_info['n_train']:,} tune {mask_info['n_tune']:,} val {mask_info['n_val']:,}", flush=True)

    # leakage: labels match timeline on eval origin
    eval_snap = snaps[-1]
    y_multi = eval_snap["paper"].y_multi.cpu()
    gids = eval_snap["paper"].global_idx.cpu().numpy()
    T = int(tb["eval_origin"])
    for i in range(len(gids)):
        pid = gidx["paper_ids"][int(gids[i])]
        for j, k in enumerate(horizons):
            assert int(y_multi[i, j].item()) == year_count(timeline, pid, T + k)

    info["pooled"] = pooled
    info["timeline_n"] = len(timeline)
    return snaps, info, gidx


def decode_counts(log1p_pred: torch.Tensor) -> torch.Tensor:
    return torch.clamp(torch.expm1(log1p_pred), min=0.0)


def score_matrix(y_true: np.ndarray, y_pred: np.ndarray, horizons: list[int]) -> dict:
    out = {}
    for j, k in enumerate(horizons):
        out[f"Y{k}"] = {
            "n": int(len(y_true)),
            "male": mean_absolute_log_error(y_pred[:, j], y_true[:, j]),
            "rmsle": root_mean_squared_log_error(y_pred[:, j], y_true[:, j]),
        }
    flat_t, flat_p = y_true.reshape(-1), y_pred.reshape(-1)
    out["overall"] = {
        "n": int(flat_t.size),
        "male": mean_absolute_log_error(flat_p, flat_t),
        "rmsle": root_mean_squared_log_error(flat_p, flat_t),
    }
    return out


def tune_rmsle(model, snaps, horizons, device, pooled: bool) -> float:
    """Overall RMSLE on the tuning slice across all origins (stacked)."""
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        if pooled:
            # pooled head is defined on the origin snapshot's global ids; score tune at each
            # origin by encoding the prefix snaps[:i+1] ending at that origin.
            for i, snap in enumerate(snaps):
                mask = snap["paper"].tune_mask
                if int(mask.sum()) == 0:
                    continue
                pred = decode_counts(model(snaps[: i + 1]))
                ys.append(snap["paper"].y_multi[mask].cpu().numpy())
                ps.append(pred[mask].cpu().numpy())
        else:
            for snap in snaps:
                mask = snap["paper"].tune_mask
                if int(mask.sum()) == 0:
                    continue
                pred = decode_counts(model([snap]))
                ys.append(snap["paper"].y_multi[mask].cpu().numpy())
                ps.append(pred[mask].cpu().numpy())
    if not ys:
        return float("inf")
    y = np.concatenate(ys, axis=0)
    p = np.concatenate(ps, axis=0)
    return root_mean_squared_log_error(p.reshape(-1), y.reshape(-1))


def run_seed(
    seed: int,
    snaps: list,
    gidx: dict,
    cfg: dict,
    device: torch.device,
    pooled: bool,
    log_every: int = 10,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()

    tcfg = cfg["training"]
    horizons = [int(k) for k in cfg["track_b"]["horizons"]]
    in_dim = snaps[0]["paper"].x.size(1)
    if pooled:
        model = MultiHorizonPooledPaperSAGE(
            in_dim, len(gidx["paper_ids"]), int(tcfg["hidden"]), len(horizons)
        ).to(device)
    else:
        model = MultiHorizonPaperSAGE(in_dim, int(tcfg["hidden"]), len(horizons)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(tcfg["lr"]))

    best_rmsle, best_epoch, best_state = float("inf"), 0, None
    epoch_times, curve = [], []
    t0 = time.perf_counter()
    for epoch in range(1, int(tcfg["epochs"]) + 1):
        te = time.perf_counter()
        model.train()
        opt.zero_grad()
        loss_acc = 0.0
        n_terms = 0
        if pooled:
            # one forward over all snaps; loss only on origin train mask (and optionally
            # intermediate origins via per-prefix — keep simple: loss on each prefix end).
            for i, snap in enumerate(snaps):
                mask = snap["paper"].train_mask
                if int(mask.sum()) == 0:
                    continue
                pred = model(snaps[: i + 1])
                y = snap["paper"].y_multi
                loss = nn.functional.mse_loss(pred[mask], torch.log1p(y[mask]))
                loss.backward()
                loss_acc += float(loss.item())
                n_terms += 1
        else:
            for snap in snaps:
                mask = snap["paper"].train_mask
                if int(mask.sum()) == 0:
                    continue
                pred = model([snap])
                y = snap["paper"].y_multi
                loss = nn.functional.mse_loss(pred[mask], torch.log1p(y[mask]))
                loss.backward()
                loss_acc += float(loss.item())
                n_terms += 1
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        epoch_times.append(time.perf_counter() - te)
        mean_loss = loss_acc / max(n_terms, 1)
        tr = tune_rmsle(model, snaps, horizons, device, pooled)
        curve.append({"epoch": epoch, "loss": mean_loss, "tune_rmsle": tr})
        if tr < best_rmsle:
            best_rmsle, best_epoch = tr, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch % log_every == 0 or epoch == 1:
            print(
                f"  seed {seed} epoch {epoch:3d} loss {mean_loss:.4f} "
                f"tune_rmsle {tr:.4f} ({epoch_times[-1]:.2f}s/epoch)",
                flush=True,
            )

    model.load_state_dict(best_state)
    model.eval()
    origin = snaps[-1]
    val_mask = origin["paper"].val_mask
    with torch.no_grad():
        if pooled:
            pred_log = model(snaps)
        else:
            pred_log = model([origin])
        pred = decode_counts(pred_log)
    y_val = origin["paper"].y_multi[val_mask].cpu().numpy()
    p_val = pred[val_mask].cpu().numpy()
    scores = score_matrix(y_val, p_val, horizons)
    ages = (
        int(cfg["track_b"]["eval_origin"]) - origin["paper"].year[val_mask]
    ).cpu().numpy().astype(int)
    gidx_val = origin["paper"].global_idx[val_mask].cpu().numpy()
    train_seconds = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None
    return {
        "seed": seed,
        "scores": scores,
        "best_epoch": best_epoch,
        "best_tune_rmsle": best_rmsle,
        "train_seconds": train_seconds,
        "mean_epoch_seconds": float(np.mean(epoch_times)),
        "epoch_times": epoch_times,
        "curve": curve,
        "y": y_val,
        "pred": p_val,
        "ages": ages,
        "val_global_idx": gidx_val,
        "state": best_state,
        "peak_mem_mib": peak,
        "pred_log1p_mean": float(pred_log[val_mask].mean().cpu()),
        "pred_count_mean": float(p_val.mean()),
        "true_count_mean": float(y_val.mean()),
    }


def paired_rmsle(child_per_seed: list[dict], parent_per_seed_rmsle: list[float], horizons: list[int]) -> dict:
    """Accept if mean(parent - child) > std (lower RMSLE is better)."""
    out = {}
    for key in [f"Y{k}" for k in horizons] + ["overall"]:
        if key == "overall":
            c = np.array([s["scores"]["overall"]["rmsle"] for s in child_per_seed], dtype=float)
            # parent overall per seed
            p = np.asarray(parent_per_seed_rmsle, dtype=float)
        else:
            c = np.array([s["scores"][key]["rmsle"] for s in child_per_seed], dtype=float)
            # parent file has per_seed[].scores.Yk.rmsle
            p = None  # filled by caller for overall mainly; optional per horizon below
            continue
        d = p - c  # positive => child better
        std = float(d.std(ddof=1)) if len(d) > 1 else 0.0
        out[key] = {
            "mean_delta_parent_minus_child": float(d.mean()),
            "std_delta": std,
            "per_seed": d.tolist(),
            "accept": bool(d.mean() > std),
        }
    return out


def paired_from_parent_metrics(child_results: list[dict], parent_metrics: dict, horizons: list[int]) -> dict:
    out = {}
    parent_seeds = parent_metrics["per_seed"]
    for key in [f"Y{k}" for k in horizons] + ["overall"]:
        c = np.array([r["scores"][key]["rmsle"] for r in child_results], dtype=float)
        if key == "overall":
            p = np.array([ps["scores"]["overall"]["rmsle"] for ps in parent_seeds], dtype=float)
        else:
            p = np.array([ps["scores"][key]["rmsle"] for ps in parent_seeds], dtype=float)
        if len(p) != len(c):
            out[key] = {"error": f"seed count mismatch parent {len(p)} vs child {len(c)}"}
            continue
        d = p - c
        std = float(d.std(ddof=1)) if len(d) > 1 else 0.0
        out[key] = {
            "mean_delta_parent_minus_child": float(d.mean()),
            "std_delta": std,
            "per_seed": d.tolist(),
            "accept": bool(float(d.mean()) > std),
            "child_mean": float(c.mean()),
            "parent_mean": float(p.mean()),
        }
    return out


def persistence_eval(snaps, horizons) -> dict:
    origin = snaps[-1]
    mask = origin["paper"].val_mask
    # count at T from cites_year_T tensor if present, else from feature / y not available
    if hasattr(origin["paper"], "cites_year_T"):
        base = origin["paper"].cites_year_T[mask].cpu().numpy().astype(float)
    else:
        # fall back: use first lag-less approach — citation feature is cumulative; prefer tensor
        raise RuntimeError("cites_year_T missing on snapshot; needed for persistence sanity")
    y = origin["paper"].y_multi[mask].cpu().numpy()
    pred = np.repeat(base[:, None], len(horizons), axis=1)
    return score_matrix(y, pred, horizons)


def write_partial_docs(cfg: dict, out_dir: Path, status: dict) -> None:
    md = cfg["output"]["results_md"]
    md.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Stage 4 Track B GNN",
        "",
        f"**Status:** {status.get('status', 'in_progress')}",
        "",
        json.dumps(status, indent=2, default=float),
        "",
    ]
    md.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "cdchgn_style" / "stage4_gnn.yaml")
    ap.add_argument("--variant", choices=["stacked", "pooled"], default="stacked")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--log-every", type=int, default=10)
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    tcfg = dict(cfg["training"])
    if args.epochs:
        tcfg["epochs"] = args.epochs
    cfg["training"] = tcfg
    pooled = bool(cfg["variants"][args.variant]["pooled"])

    dev_name = args.device or tcfg.get("device", "auto")
    if dev_name == "auto":
        dev_name = "cuda" if torch.cuda.is_available() else "cpu"
    if str(dev_name).startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit(
            f"Requested device {dev_name!r} but torch.cuda.is_available() is False "
            f"(torch {torch.__version__}). Fail fast per GROUND_RULES (l)/(n)."
        )
    device = torch.device(dev_name)
    seeds = args.seeds if args.seeds is not None else [int(s) for s in tcfg["seeds"]]
    if args.variant == "stacked":
        out_dir = Path(cfg["output"]["dir"])
        results_md = Path(cfg["output"]["results_md"])
    else:
        out_dir = Path(cfg["output"]["dir"]).parent / "stage4_gnn_pooled"
        results_md = ROOT / "docs" / "results" / "stage4_gnn_pooled.md"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg["output"]["results_md"] = results_md

    print(
        f"stage4_gnn variant={args.variant} device={device} torch={torch.__version__} "
        f"cuda={torch.cuda.is_available()} seeds={seeds} epochs={tcfg['epochs']} "
        f"hidden={tcfg['hidden']} selection={tcfg['selection']}",
        flush=True,
    )
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}", flush=True)

    try:
        snaps, info, gidx = load_track_b_snaps(cfg, device, pooled)
    except Exception as e:
        oom_like = "out of memory" in str(e).lower()
        payload = {
            "variant": args.variant,
            "error": str(e),
            "traceback": traceback.format_exc()[-2000:],
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        (out_dir / ("oom.json" if oom_like else "load_error.json")).write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        raise

    parent_metrics = json.loads(cfg["parent"]["metrics"].read_text(encoding="utf-8"))
    horizons = [int(k) for k in cfg["track_b"]["horizons"]]
    results = []
    per_seed_meta = []

    # resume support: load existing seed results
    existing = out_dir / "metrics_partial.json"
    done_seeds = set()
    if existing.is_file():
        prev = json.loads(existing.read_text())
        for r in prev.get("results_compact", []):
            done_seeds.add(int(r["seed"]))
            per_seed_meta.append(r)

    try:
        for seed in seeds:
            if seed in done_seeds:
                print(f"seed {seed}: already done, skipping", flush=True)
                continue
            print(f"=== seed {seed} ===", flush=True)
            r = run_seed(seed, snaps, gidx, cfg, device, pooled, log_every=args.log_every)
            results.append(r)
            compact = {
                "seed": seed,
                "scores": r["scores"],
                "best_epoch": r["best_epoch"],
                "best_tune_rmsle": r["best_tune_rmsle"],
                "train_seconds": r["train_seconds"],
                "mean_epoch_seconds": r["mean_epoch_seconds"],
                "peak_mem_mib": r["peak_mem_mib"],
                "pred_log1p_mean": r["pred_log1p_mean"],
                "pred_count_mean": r["pred_count_mean"],
                "true_count_mean": r["true_count_mean"],
            }
            per_seed_meta.append(compact)
            print(
                f"seed {seed}: overall RMSLE {r['scores']['overall']['rmsle']:.4f} "
                f"MALE {r['scores']['overall']['male']:.4f} | best epoch {r['best_epoch']} "
                f"| {r['train_seconds']:.0f}s"
                + (f" | peak {r['peak_mem_mib']:.0f} MiB" if r["peak_mem_mib"] else ""),
                flush=True,
            )

            # persist after each seed
            (out_dir / "metrics_partial.json").write_text(
                json.dumps(
                    {
                        "variant": args.variant,
                        "device": str(device),
                        "torch": torch.__version__,
                        "results_compact": per_seed_meta,
                        "data": {k: v for k, v in info.items() if k != "feature_names"},
                    },
                    indent=2,
                    default=float,
                ),
                encoding="utf-8",
            )
            torch.save(
                {"state_dict": r["state"], "seed": seed, "variant": args.variant},
                out_dir / f"seed{seed}.pt",
            )
            # predictions for this seed
            pids = [gidx["paper_ids"][int(i)] for i in r["val_global_idx"].tolist()]
            rows = []
            for i, pid in enumerate(pids):
                rec = {
                    "paper_id": pid,
                    "seed": seed,
                    "origin": int(cfg["track_b"]["eval_origin"]),
                    "paper_age_years": int(r["ages"][i]),
                }
                for j, k in enumerate(horizons):
                    rec[f"Y{k}"] = float(r["y"][i, j])
                    rec[f"pred_Y{k}"] = float(r["pred"][i, j])
                rows.append(rec)
            pd.DataFrame(rows).to_csv(out_dir / f"predictions_seed{seed}.csv", index=False)

            # after seed 0: project total runtime
            if seed == seeds[0] or (seed == 0 and len(per_seed_meta) == 1):
                proj = float(r["train_seconds"]) * 5
                max_h = float(tcfg.get("max_projected_hours", 6))
                print(
                    f"Seed-0 runtime {r['train_seconds']:.1f}s; "
                    f"projected 5-seed {proj/3600:.2f}h (limit {max_h}h)",
                    flush=True,
                )
                if proj > max_h * 3600 and set(seeds) != {0} and len(seeds) > 1:
                    status = {
                        "status": "stopped_runtime_projection",
                        "seed0_seconds": r["train_seconds"],
                        "projected_hours": proj / 3600,
                        "limit_hours": max_h,
                    }
                    write_partial_docs(cfg, out_dir, status)
                    (out_dir / "runtime_projection_stop.json").write_text(
                        json.dumps(status, indent=2), encoding="utf-8"
                    )
                    print("STOP: projected runtime exceeds limit", flush=True)
                    return 2

    except (torch.cuda.OutOfMemoryError, MemoryError) as e:
        oom = {
            "variant": args.variant,
            "config": cfg["variants"][args.variant],
            "hidden": tcfg["hidden"],
            "device": str(device),
            "error": str(e),
            "traceback": traceback.format_exc()[-2000:],
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        (out_dir / "oom.json").write_text(json.dumps(oom, indent=2), encoding="utf-8")
        print(f"OOM recorded: {e}", flush=True)
        return 3
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            oom = {
                "variant": args.variant,
                "config": cfg["variants"][args.variant],
                "hidden": tcfg["hidden"],
                "device": str(device),
                "error": str(e),
                "traceback": traceback.format_exc()[-2000:],
                "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            (out_dir / "oom.json").write_text(json.dumps(oom, indent=2), encoding="utf-8")
            print(f"OOM recorded: {e}", flush=True)
            return 3
        raise

    # reload all seed predictions for final metrics if we skipped some
    if len(results) < len(per_seed_meta):
        # build scores-only list from compact
        child_for_pair = per_seed_meta
    else:
        child_for_pair = [{"seed": r["seed"], "scores": r["scores"]} for r in results]

    # summarize
    def agg(key: str, metric: str) -> dict:
        vals = np.array([ps["scores"][key][metric] for ps in per_seed_meta], dtype=float)
        return {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "per_seed": vals.tolist(),
        }

    summary = {
        k: {"male": agg(k, "male"), "rmsle": agg(k, "rmsle")}
        for k in [f"Y{h}" for h in horizons] + ["overall"]
    }
    paired = paired_from_parent_metrics(
        [{"scores": ps["scores"]} for ps in per_seed_meta], parent_metrics, horizons
    )

    # sanity if |delta| > 0.2 vs parent overall
    gnn_mean = summary["overall"]["rmsle"]["mean"]
    parent_mean = float(parent_metrics["summary"]["overall"]["rmsle"]["mean"])
    abs_delta = abs(gnn_mean - parent_mean)
    sanity = {"triggered": abs_delta > float(cfg["sanity"]["rmsle_abs_delta_trigger"]), "abs_delta": abs_delta}
    validity = "ok"
    if sanity["triggered"]:
        print(f"SANITY: |ΔRMSLE|={abs_delta:.4f} > 0.2 — running persistence/scale checks", flush=True)
        pers = persistence_eval(snaps, horizons)
        scale = {
            "pred_count_mean_per_seed": [ps.get("pred_count_mean") for ps in per_seed_meta],
            "true_count_mean_per_seed": [ps.get("true_count_mean") for ps in per_seed_meta],
            "pred_log1p_mean_per_seed": [ps.get("pred_log1p_mean") for ps in per_seed_meta],
            "persistence_overall_rmsle": pers["overall"]["rmsle"],
            "gnn_overall_rmsle": gnn_mean,
            "parent_overall_rmsle": parent_mean,
        }
        # Heuristic: if preds near 0 or wildly off vs persistence and parent, mark invalid
        pred_means = [ps.get("pred_count_mean") for ps in per_seed_meta if ps.get("pred_count_mean") is not None]
        true_means = [ps.get("true_count_mean") for ps in per_seed_meta if ps.get("true_count_mean") is not None]
        bug = False
        if pred_means and true_means:
            ratio = float(np.mean(pred_means)) / max(float(np.mean(true_means)), 1e-9)
            if ratio < 0.05 or ratio > 20:
                bug = True
                scale["bug_reason"] = f"prediction scale ratio vs true mean = {ratio:.4f}"
        if gnn_mean > pers["overall"]["rmsle"] + 0.15 and gnn_mean > parent_mean + 0.2:
            bug = True
            scale["bug_reason"] = scale.get("bug_reason", "") + " | worse than persistence by >0.15 and parent by >0.2"
        sanity["checks"] = scale
        if bug:
            validity = "invalid"
            sanity["label"] = "invalid"
        else:
            sanity["label"] = "large_delta_but_scale_ok"

    # Track A Y1 reference (existing model)
    track_a = {"model": cfg["track_a_y1_reference"]["model"], "note": cfg["track_a_y1_reference"]["note"]}
    ta_path = cfg["track_a_y1_reference"]["metrics"]
    if ta_path.is_file():
        ta = json.loads(ta_path.read_text())
        track_a["summary_all"] = ta.get("summary", {}).get("all")
        track_a["seeds"] = ta.get("seeds")

    runtime = {
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "seconds_per_seed": [ps["train_seconds"] for ps in per_seed_meta],
        "mean_epoch_seconds": float(np.mean([ps["mean_epoch_seconds"] for ps in per_seed_meta])),
        "peak_mem_mib": [ps.get("peak_mem_mib") for ps in per_seed_meta],
        "variant": args.variant,
    }
    (out_dir / "runtime.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")

    # merge prediction CSVs
    frames = []
    for seed in [ps["seed"] for ps in per_seed_meta]:
        f = out_dir / f"predictions_seed{seed}.csv"
        if f.is_file():
            frames.append(pd.read_csv(f))
    if frames:
        all_df = pd.concat(frames, ignore_index=True)
        all_df.to_csv(out_dir / "predictions_all_seeds.csv", index=False)
        all_df[all_df.seed == per_seed_meta[0]["seed"]].drop(columns=["seed"]).to_csv(
            out_dir / "predictions.csv", index=False
        )

    out = {
        "name": cfg["name"],
        "variant": args.variant,
        "validity": validity,
        "track": "B",
        "device": str(device),
        "torch": torch.__version__,
        "seeds": [ps["seed"] for ps in per_seed_meta],
        "training": tcfg,
        "selection": tcfg["selection"],
        "data": info,
        "per_seed": per_seed_meta,
        "summary": summary,
        "paired_vs_parent": {
            "parent": cfg["parent"]["name"],
            "comparison_role": cfg["parent"]["role"],
            "primary_metric": cfg["parent"]["primary_metric"],
            **paired,
        },
        "sanity": sanity,
        "track_a_y1_reference": track_a,
        "runtime": runtime,
    }
    (out_dir / "metrics.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")

    # copy tracked metrics
    tracked = ROOT / "docs" / "results" / f"stage4_gnn{'_pooled' if pooled else ''}_metrics.json"
    tracked.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")

    # results md
    md_lines = [
        "# Stage 4 Track B GNN (five-horizon sage_cites)",
        "",
        f"Validity: **{validity}**. Device `{device}` / torch `{torch.__version__}`. "
        f"Variant `{args.variant}`. Parent: multi-output lag LightGBM (primary RMSLE).",
        "",
        f"- Origins {info['origins']}; horizons {horizons}; fully observed (T+5 ≤ 2024).",
        f"- Train pub ≤ {cfg['track_b']['train_max_pub_year']} stacked over origins; "
        f"tune {cfg['track_b']['tune_fraction']:.0%} ids seed {cfg['track_b']['tune_seed']} "
        f"(sha `{info['tune_ids_sha256_16']}`).",
        f"- Eval pub ∈ {cfg['track_b']['eval_pub_years']} at origin {cfg['track_b']['eval_origin']}.",
        f"- Loss: MSE on log1p(Yk); checkpoint = best tuning-slice overall RMSLE.",
        "",
        "## Track B scores (eval cohort)",
        "",
        "| set | RMSLE mean±std | MALE mean±std |",
        "|---|---|---|",
    ]
    for key in [f"Y{k}" for k in horizons] + ["overall"]:
        s = summary[key]
        md_lines.append(
            f"| {key} | {s['rmsle']['mean']:.6f} ± {s['rmsle']['std']:.6f} | "
            f"{s['male']['mean']:.6f} ± {s['male']['std']:.6f} |"
        )
    md_lines += ["", "## Paired vs lag LightGBM (RMSLE; accept if mean(parent−child) > std)", ""]
    for key, block in paired.items():
        if "error" in block:
            md_lines.append(f"- {key}: {block['error']}")
        else:
            md_lines.append(
                f"- {key}: Δ {block['mean_delta_parent_minus_child']:+.6f} ± {block['std_delta']:.6f} "
                f"accept={block['accept']} (child {block['child_mean']:.6f}, parent {block['parent_mean']:.6f})"
            )
    md_lines += ["", "## Track A Y1 (existing model; separate cohort)", ""]
    if track_a.get("summary_all"):
        sa = track_a["summary_all"]
        md_lines.append(
            f"- `{track_a['model']}` Track A: AUC {sa['auc']['mean']:.4f} ± {sa['auc']['std']:.4f}, "
            f"RMSLE {sa['rmsle']['mean']:.4f} ± {sa['rmsle']['std']:.4f}, "
            f"MALE {sa['male']['mean']:.4f} ± {sa['male']['std']:.4f}."
        )
        md_lines.append(f"  {track_a['note']}")
    if sanity.get("triggered"):
        md_lines += ["", "## Sanity (|ΔRMSLE| vs parent > 0.2)", "", f"```json\n{json.dumps(sanity, indent=2)}\n```", ""]
    md_lines += [
        "",
        "## Runtime",
        "",
        f"Seconds per seed: {runtime['seconds_per_seed']}. Peak MiB: {runtime['peak_mem_mib']}.",
        "",
        f"Artefacts: `{out_dir.relative_to(ROOT)}/`.",
        "",
    ]
    cfg["output"]["results_md"].write_text("\n".join(md_lines), encoding="utf-8")
    if pooled:
        # also write pooled-specific md path if different
        pass
    print(f"Wrote {out_dir / 'metrics.json'} and {cfg['output']['results_md']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
