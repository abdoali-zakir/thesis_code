"""
Collect Stage 1 runs (models/cdchgn_style/stage1_*/metrics.json, runtime.json, oom.json) into
docs/results/stage1.md. Pure reporting: reads what scripts/temporal/train.py wrote, no training.

    ./venv/bin/python scripts/temporal/stage1_report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.temporal import snapshots as snap  # noqa: E402
from scripts.temporal.buckets import AGE_LABEL  # noqa: E402


def fmt(ms: dict, nd: int = 4) -> str:
    return f"{ms['mean']:.{nd}f} ± {ms['std']:.{nd}f}"


def load_runs(out_root: Path) -> list[dict]:
    runs = []
    for d in sorted(out_root.glob("stage1_*")):
        if not d.is_dir():
            continue
        run = {"name": d.name[len("stage1_"):], "dir": d}
        for f in ("metrics", "runtime", "oom"):
            p = d / f"{f}.json"
            if p.is_file():
                run[f] = json.loads(p.read_text(encoding="utf-8"))
        runs.append(run)
    return runs


def main() -> int:
    cfg = snap.load_config(ROOT / "configs" / "cdchgn_style" / "stage1.yaml")
    out_root = ROOT / cfg["output"]["dir"]
    md_path = ROOT / cfg["output"]["results_md"]
    runs = load_runs(out_root)
    tcfg = cfg["training"]
    ref, tol = float(tcfg["thesis_b_reference_auc"]), float(tcfg["reproduction_tolerance"])

    L: list[str] = []
    L += ["# Stage 1: Hetero GraphSAGE on snapshots (CDCHGN-style, Thesis C slice 3)", ""]
    L += [f"Protocol: Thesis B settings (hidden {tcfg['hidden']}, author_dim {tcfg['author_dim']}, Adam lr {tcfg['lr']}, "
          f"{tcfg['epochs']} epochs, full-batch, BCE(pos_weight)+masked MSE, best-val-AUC checkpoint, will_gain threshold from "
          f"val F1 sweep). Seeds {tcfg['seeds']}. No tuning. Reference Thesis B GNN AUC {ref} (single run, seed 42), tolerance {tol}.",
          "", "Cohort: origin 2024, label = citations received in calendar 2025, val = papers published 2023/2024 (12,885).",
          "Selection caveat (as in Thesis B): checkpoint and threshold are chosen on the same validation cohort that is scored.", ""]

    # --- summary table
    L += ["## AUC / RMSLE per variant (mean ± std over seeds)", ""]
    L += ["| run | device | snapshots | shell nodes | AUC all | AUC age_1y (pub 2024) | AUC age_2y (pub 2023) | RMSLE all | gap vs 0.726 | within tol |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        m = r.get("metrics")
        if not m:
            continue
        s, rc = m["summary"], m["reproduction_check"]
        a1, a2 = AGE_LABEL[0], AGE_LABEL[1]
        L.append(f"| {r['name']} | {m['device']} | {m['variant_config']['snapshots']} | {m['variant_config'].get('shell_nodes', False)} | "
                 f"{fmt(s['all']['auc'])} | {fmt(s[a1]['auc']) if a1 in s else ''} | {fmt(s[a2]['auc']) if a2 in s else ''} | "
                 f"{fmt(s['all']['rmsle'])} | {rc['gap_mean_minus_ref']:+.4f} | {'yes' if rc['within_tolerance_mean'] else 'no'} |")
    L.append("")

    # --- per-seed
    L += ["## Per-seed AUC (all / age_1y / age_2y), RMSLE, best epoch", ""]
    for r in runs:
        m = r.get("metrics")
        if not m:
            continue
        L += [f"### {r['name']}", "", "| seed | AUC all | AUC age_1y | AUC age_2y | RMSLE | MALE | best epoch | train s |", "|---|---|---|---|---|---|---|---|"]
        for ps in m["per_seed"]:
            a1, a2 = AGE_LABEL[0], AGE_LABEL[1]
            L.append(f"| {ps['seed']} | {ps['all']['auc']:.4f} | {ps[a1]['auc']:.4f} | {ps[a2]['auc']:.4f} | {ps['all']['rmsle']:.4f} | "
                     f"{ps['all']['male']:.4f} | {ps['best_epoch']} | {ps['train_seconds']:.0f} |")
        L.append("")

    # --- reproduction / shell effect
    by = {r["name"]: r for r in runs}
    if "single_compat" in by and "single_clean" in by and "metrics" in by["single_compat"] and "metrics" in by["single_clean"]:
        c, k = by["single_compat"]["metrics"], by["single_clean"]["metrics"]
        ca, ka = c["summary"]["all"]["auc"], k["summary"]["all"]["auc"]
        gap_c, gap_k = c["reproduction_check"]["gap_mean_minus_ref"], k["reproduction_check"]["gap_mean_minus_ref"]
        shell = c["data"].get("shell_2024", {})
        L += ["## Step 3: reproduction on snapshot 2024", ""]
        L += [f"- (a) `single_compat` (Thesis B graph: + {shell.get('shell_papers', '?'):,} papers published after 2024 as zero-feature shell nodes, "
              f"+{shell.get('shell_authors_added', '?'):,} authors, +{shell.get('shell_writes_edges', '?'):,} writes edges, "
              f"+{shell.get('cites_edges_into_shell', '?')} cites edges): AUC **{fmt(ca)}**, gap {gap_c:+.4f} vs {ref}; "
              f"within {tol}: **{'yes' if abs(gap_c) <= tol else 'no'}**; within max(tol, seed std): "
              f"{'yes' if abs(gap_c) <= max(tol, ca['std']) else 'no'}.",
              f"- (b) `single_clean` (snapshot only, no post-2024 nodes): AUC **{fmt(ka)}**, gap {gap_k:+.4f} vs {ref}; "
              f"within {tol}: **{'yes' if abs(gap_k) <= tol else 'no'}**.",
              f"- Estimated shell effect = (a) − (b) = **{ca['mean'] - ka['mean']:+.4f}** AUC (per-seed deltas: "
              + ", ".join(f"{a['all']['auc'] - b['all']['auc']:+.4f}" for a, b in zip(c["per_seed"], k["per_seed"])) + ").",
              f"- Thesis B's 0.7263 is a single seed-42 run; its best seed here (seed {max(c['per_seed'], key=lambda p: p['all']['auc'])['seed']}, "
              f"AUC {max(p['all']['auc'] for p in c['per_seed']):.4f}) reaches it, the 5-seed mean does not. Node ordering differs from "
              f"scripts/05 (snapshot order + appended shell nodes, global author ids), so the seed-42 RNG stream is not reproducible bit-for-bit.", ""]

    # --- pooled vs single
    for r in runs:
        m = r.get("metrics")
        if not m or "paired_vs_parent" not in m:
            continue
        pv = m["paired_vs_parent"]
        L += [f"## Paired comparison: {r['name']} vs {pv['parent']}", ""]
        if "error" in pv:
            L += [f"Not available: {pv['error']} (runs tagged `_cuda` are single-seed timing runs, not comparisons).", ""]
            continue
        acc = [k for k, v in pv.items() if isinstance(v, dict) and v["accept"]]
        verdict = ("accepted on: " + ", ".join(acc)) if acc else "**not accepted on any stratum/metric**"
        L += [f"Step 4 outcome: mean-pooling shared-SAGE states over snapshots {m['variant_config']['snapshots']} is {verdict}. "
              f"All-cohort AUC Δ {pv['all/auc']['mean_delta']:+.4f} ± {pv['all/auc']['std_delta']:.4f}; the pooled model is also "
              f"less stable across seeds (AUC std {m['summary']['all']['auc']['std']:.4f} vs parent). Recorded as-is, no tuning.", ""]
        L += ["Acceptance rule: mean of paired seed deltas exceeds their std (AUC higher is better, RMSLE lower is better).", "",
              "| stratum / metric | mean Δ | std Δ | per-seed Δ | accept |", "|---|---|---|---|---|"]
        for key, v in pv.items():
            if isinstance(v, dict):
                L.append(f"| {key} | {v['mean_delta']:+.4f} | {v['std_delta']:.4f} | {', '.join(f'{d:+.4f}' for d in v['per_seed'])} | "
                         f"{'**yes**' if v['accept'] else 'no'} |")
        L.append("")

    # --- runtime / OOM
    L += ["## Runtime and memory", "", "| run | device | torch | threads | s/epoch | s/seed | peak CUDA MiB |", "|---|---|---|---|---|---|---|"]
    for r in runs:
        rt = r.get("runtime")
        if not rt:
            continue
        peak = [p for p in rt.get("peak_mem_mib", []) if p]
        L.append(f"| {r['name']} | {rt['device_name']} | {rt['torch']} | {rt['threads']} | {rt['mean_epoch_seconds']:.2f} | "
                 f"{', '.join(f'{s:.0f}' for s in rt['seconds_per_seed'])} | {max(peak):.0f} |" if peak else
                 f"| {r['name']} | {rt['device_name']} | {rt['torch']} | {rt['threads']} | {rt['mean_epoch_seconds']:.2f} | "
                 f"{', '.join(f'{s:.0f}' for s in rt['seconds_per_seed'])} | - |")
    L.append("")
    ooms = [r for r in runs if "oom" in r]
    L += ["### OOM records", ""]
    if ooms:
        for r in ooms:
            o = r["oom"]
            L += [f"- `{r['name']}` on {o['device']} (hidden {o['hidden']}, {o['batch_mode']}, config {o['config']}): `{o['error'][:300]}`"]
    else:
        L += ["None recorded (every run finished full-batch)."]
    L.append("")

    # --- step 5: bucket / slice tables on the seed-0 predictions (from scripts/temporal/buckets.py)
    bpath, spath = out_root / "buckets_track_a.csv", out_root / "buckets_track_a_slices.csv"
    if bpath.is_file() and spath.is_file():
        import pandas as pd
        b, s = pd.read_csv(bpath), pd.read_csv(spath)
        cols = [c for c in ("gnn", "stage1_single_compat", "stage1_single_clean", "stage1_pooled", "lag_lightgbm") if c in set(b["model"])]
        L += ["## Step 5: history buckets and slices on seed-0 predictions (RMSLE, all ages)", "",
              "Full tables for every model: `docs/results/buckets_track_a.md`. Stage 1 CSVs hold the seed-0 model only; seed 0 is the "
              "worst-RMSLE seed for both single variants (0.5604 / 0.5527 vs 5-seed means 0.5414 / 0.5326), so the rows below "
              "understate the Stage 1 regressors relative to the 5-seed summary above.", ""]
        for title, df in (("history bucket", b[b["age_stratum"].str.startswith("all")].pivot(index="bucket", columns="model", values="rmsle")),
                          ("2025 growth tier (outcome-conditioned)", s[s["age_stratum"].str.startswith("all") & (s["family"] == "growth_tier_2025")]
                           .pivot(index="slice", columns="model", values="rmsle"))):
            L += [f"| {title} | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
            for idx, row in df[cols].iterrows():
                L.append(f"| {idx} | " + " | ".join(f"{row[c]:.4f}" for c in cols) + " |")
            L.append("")

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(L), encoding="utf-8")
    print(f"Wrote {md_path.relative_to(ROOT)} ({len(runs)} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
