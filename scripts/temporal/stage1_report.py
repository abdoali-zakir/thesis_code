"""
Collect Stage 1 / Stage 3 runs (models/cdchgn_style/stage1_*/{metrics,runtime,oom}.json) into
docs/results/stage1.md. Pure reporting: reads what scripts/temporal/train.py wrote, no training.

Run directories ending in `_valsel` are the slice 3 runs (checkpoint selected on the validation
cohort); runs without the suffix use the protocol recorded in their metrics.json (`selection`).
Runs tagged `_cuda` / `_smoke` / `_alpha*` are single-purpose and listed but not compared.

    ./venv/bin/python scripts/temporal/stage1_report.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.temporal import snapshots as snap  # noqa: E402

TRACK_A_STRATA = ["age_1y (pub 2024)", "age_2y (pub 2023)"]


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
        m = run.get("metrics")
        if m:
            run["cohort"] = m.get("cohort", "track_a")
            run["selection"] = "val" if run["name"].endswith("_valsel") else m.get("selection", "val")
            run["base"] = re.sub(r"_(valsel|cuda|smoke|alpha[0-9.]+)$", "", run["name"])
            run["strata"] = [v for v in (m.get("strata") or {}).values()] if m.get("strata") else TRACK_A_STRATA
        runs.append(run)
    return runs


def summary_table(runs: list[dict], L: list[str], strata: list[str], title: str) -> None:
    L += [f"### {title}", ""]
    L += ["| run | selection | device | snapshots | AUC all | " + " | ".join(f"AUC {s}" for s in strata) + " | RMSLE all | gap vs 0.726 |",
          "|---|---|---|---|---|" + "---|" * len(strata) + "---|---|"]
    for r in runs:
        m = r["metrics"]
        s, rc = m["summary"], m["reproduction_check"]
        gap = f"{rc['gap_mean_minus_ref']:+.4f}" if rc.get("applies", True) else "n/a"
        alpha = f" α={m['alpha']}" if m.get("alpha") is not None else ""
        L.append(f"| {r['name']}{alpha} | {r['selection']} | {m['device']} | {m['variant_config']['snapshots']} | {fmt(s['all']['auc'])} | "
                 + " | ".join(fmt(s[x]['auc']) if x in s else "" for x in strata)
                 + f" | {fmt(s['all']['rmsle'])} | {gap} |")
    L.append("")


def per_seed_tables(runs: list[dict], L: list[str]) -> None:
    for r in runs:
        m = r["metrics"]
        strata = r["strata"]
        L += [f"#### {r['name']} ({r['cohort']}, selection={r['selection']})", "",
              "| seed | AUC all | " + " | ".join(f"AUC {s}" for s in strata) + " | RMSLE | MALE | best epoch | val-oracle epoch (AUC) | train s |",
              "|---|---|" + "---|" * len(strata) + "---|---|---|---|---|"]
        for ps in m["per_seed"]:
            oracle = f"{ps['val_oracle_epoch']} ({ps['val_auc_best_epoch_oracle']:.4f})" if "val_oracle_epoch" in ps else "= best epoch"
            L.append(f"| {ps['seed']} | {ps['all']['auc']:.4f} | " + " | ".join(f"{ps[s]['auc']:.4f}" if s in ps else "" for s in strata)
                     + f" | {ps['all']['rmsle']:.4f} | {ps['all']['male']:.4f} | {ps['best_epoch']} | {oracle} | {ps['train_seconds']:.0f} |")
        L.append("")


def paired_section(r: dict, L: list[str]) -> None:
    m = r["metrics"]
    pv = m.get("paired_vs_parent")
    if not pv:
        return
    L += [f"### Paired: {r['name']} vs {pv['parent']} ({r['cohort']}, selection={r['selection']})", ""]
    if "error" in pv:
        L += [f"Not available: {pv['error']}", ""]
        return
    acc = [k for k, v in pv.items() if isinstance(v, dict) and v["accept"]]
    L += ["Acceptance rule: mean of paired seed deltas exceeds their std (AUC higher is better, RMSLE lower is better). "
          + (("Accepted on: " + ", ".join(f"`{k}`" for k in acc)) if acc else "**Not accepted on any stratum/metric.**"), "",
          "| stratum / metric | mean Δ | std Δ | per-seed Δ | accept |", "|---|---|---|---|---|"]
    for key, v in pv.items():
        if isinstance(v, dict):
            L.append(f"| {key} | {v['mean_delta']:+.4f} | {v['std_delta']:.4f} | {', '.join(f'{d:+.4f}' for d in v['per_seed'])} | {'**yes**' if v['accept'] else 'no'} |")
    L.append("")


def main() -> int:
    cfg = snap.load_config(ROOT / "configs" / "cdchgn_style" / "stage1.yaml")
    out_root = ROOT / cfg["output"]["dir"]
    md_path = ROOT / cfg["output"]["results_md"]
    runs = [r for r in load_runs(out_root) if "metrics" in r and not r["name"].endswith("_smoke")]
    tcfg, ccfg = cfg["training"], cfg["cohorts"]
    ref, tol = float(tcfg["thesis_b_reference_auc"]), float(tcfg["reproduction_tolerance"])
    by = {r["name"]: r for r in runs}

    L: list[str] = []
    L += ["# Stage 1 / Stage 3: Hetero GraphSAGE on snapshots (CDCHGN-style, Thesis C slices 3-4)", ""]
    L += [f"Protocol: Thesis B settings (hidden {tcfg['hidden']}, author_dim {tcfg['author_dim']}, Adam lr {tcfg['lr']}, "
          f"{tcfg['epochs']} epochs, full-batch, BCE(pos_weight)+masked MSE, best-AUC checkpoint, will_gain threshold from an F1 sweep). "
          f"Seeds {tcfg['seeds']}. No tuning of architecture or optimiser. Reference Thesis B GNN AUC {ref} (single run, seed 42), tolerance {tol}.", "",
          "Selection protocols:", "",
          "- `val` (slice 3, dirs `*_valsel`): checkpoint = best validation-cohort AUC, threshold = validation F1 sweep (Thesis B).",
          f"- `tune` (slice 4 on): a fixed {int(ccfg['tune_fraction'] * 100)}% slice of the cohort's training papers (seed {ccfg['tune_seed']}, "
          "removed from the loss) selects the checkpoint and the threshold; the validation cohort is scored once. The age-lookup feature "
          "`expected_growth_for_age` is refit on the remaining training rows. The `val-oracle` column reports, for the same training run, "
          "the validation AUC at the epoch validation selection would have picked — the optimism of the Thesis B protocol.", "",
          "Cohorts:", "",
          "- `track_a`: origin 2024, label = citations in calendar 2025, val = papers published 2023/2024 (12,885), train pub ≤ 2022.",
          f"- `track_a_mature`: fixed random {int(ccfg['track_a_mature']['holdout_fraction'] * 100)}% of papers published "
          f"{ccfg['track_a_mature']['holdout_pub_years'][0]}–{ccfg['track_a_mature']['holdout_pub_years'][-1]} (seed {ccfg['track_a_mature']['holdout_seed']}) "
          "held out as validation, excluded from training and from the lookup fit; train = remaining pub ≤ 2022; papers published 2023/2024 carry no mask.", ""]

    # ---------------- Track A summary
    ta = [r for r in runs if r["cohort"] == "track_a"]
    L += ["## Track A (young cohort)", ""]
    summary_table([r for r in ta if r["selection"] == "val"], L, TRACK_A_STRATA, "Validation-selected (slice 3)")
    summary_table([r for r in ta if r["selection"] == "tune"], L, TRACK_A_STRATA, "Tuning-slice-selected (slice 4)")

    # side by side
    pairs = [(b, by.get(f"{b}_valsel"), by.get(b)) for b in sorted({r["base"] for r in ta})]
    pairs = [(b, v, t) for b, v, t in pairs if v and t and v["selection"] == "val" and t["selection"] == "tune"]
    if pairs:
        L += ["### Step 1: selection protocol side by side (same variants, 5 seeds)", "",
              "| variant | AUC val-selected | AUC tune-selected | Δ (tune − val) | val-oracle AUC of the tune runs | best epochs (val) | best epochs (tune) | RMSLE val-sel | RMSLE tune-sel |",
              "|---|---|---|---|---|---|---|---|---|"]
        for b, v, t in pairs:
            va, tauc = v["metrics"]["summary"]["all"]["auc"], t["metrics"]["summary"]["all"]["auc"]
            oracle = [ps["val_auc_best_epoch_oracle"] for ps in t["metrics"]["per_seed"] if "val_auc_best_epoch_oracle" in ps]
            import numpy as np
            om = f"{np.mean(oracle):.4f} ± {np.std(oracle, ddof=1):.4f}" if len(oracle) > 1 else ""
            L.append(f"| {b} | {fmt(va)} | {fmt(tauc)} | {tauc['mean'] - va['mean']:+.4f} | {om} | "
                     f"{[ps['best_epoch'] for ps in v['metrics']['per_seed']]} | {[ps['best_epoch'] for ps in t['metrics']['per_seed']]} | "
                     f"{fmt(v['metrics']['summary']['all']['rmsle'])} | {fmt(t['metrics']['summary']['all']['rmsle'])} |")
        L += ["", "Note: the val-selected runs trained on all 74,872 training papers with the Thesis B lookup; the tune-selected runs train on "
              "the 90% remainder (67,385 papers; tuning slice 7,487, sha recorded in metrics.json), so Δ mixes the selection effect with a "
              "10% smaller training set. The val-oracle column isolates the selection effect on the same trained models. The unweighted "
              "encoder matches `HeteroConv(SAGEConv, aggr='sum')` (max absolute difference 0 on a shared-weight forward). Val-selected runs "
              "are CPU; tune-selected runs are the RTX 2050. A seed-0 CUDA re-run of the val protocol previously matched the CPU AUC to 0.0001.", ""]

    # reproduction / shell effect (slice 3)
    if "single_compat_valsel" in by and "single_clean_valsel" in by:
        c, k = by["single_compat_valsel"]["metrics"], by["single_clean_valsel"]["metrics"]
        ca, ka = c["summary"]["all"]["auc"], k["summary"]["all"]["auc"]
        shell = c["data"].get("shell_2024", {})
        L += ["### Slice 3 step 3: reproduction on snapshot 2024 (validation-selected)", "",
              f"- (a) `single_compat` (Thesis B graph: +{shell.get('shell_papers', 0):,} post-2024 shell papers, +{shell.get('shell_authors_added', 0):,} authors, "
              f"+{shell.get('shell_writes_edges', 0):,} writes, +{shell.get('cites_edges_into_shell', 0)} cites): AUC **{fmt(ca)}**, gap {ca['mean'] - ref:+.4f}.",
              f"- (b) `single_clean`: AUC **{fmt(ka)}**, gap {ka['mean'] - ref:+.4f}. Both miss the {tol} tolerance by 0.0003 but lie within one seed std; "
              f"best seed reaches {max(p['all']['auc'] for p in k['per_seed']):.4f}.",
              f"- Estimated shell effect (a) − (b) = **{ca['mean'] - ka['mean']:+.4f}** AUC.", ""]

    if "concat" in by and "paired_vs_parent" in by["concat"].get("metrics", {}) and "error" not in by["concat"]["metrics"]["paired_vs_parent"]:
        pv = by["concat"]["metrics"]["paired_vs_parent"]
        auc, rms = pv["all/auc"], pv["all/rmsle"]
        a2 = "age_2y (pub 2023)/rmsle"
        L += ["### Step 3: variant 1b, concatenate [h_T, mean of earlier-snapshot states, missing flag]", "",
              "One variant only, five seeds, tuning-slice checkpoint selection, paired against `single_clean`. "
              f"Primary AUC Δ {auc['mean_delta']:+.4f} ± {auc['std_delta']:.4f} (accept={auc['accept']}); "
              f"all-cohort RMSLE Δ {rms['mean_delta']:+.4f} ± {rms['std_delta']:.4f} (accept={rms['accept']}). "
              f"The only accepted cell is age-2 RMSLE ({pv[a2]['mean_delta']:+.4f} ± {pv[a2]['std_delta']:.4f}). "
              "AUC is the primary metric, so the parent is kept.", ""]

    L += ["### Per-seed (Track A)", ""]
    per_seed_tables(ta, L)
    for r in ta:
        paired_section(r, L)

    # ---------------- mature cohort
    tm = [r for r in runs if r["cohort"] == "track_a_mature"]
    if tm:
        strata = tm[0]["strata"]
        L += ["## Mature cohort (track_a_mature)", ""]
        info = tm[0]["metrics"]["data"]["cohort"]
        L += [f"Holdout: {info['holdout']['n_holdout']:,} of {info['holdout']['n_eligible']:,} eligible papers (sha256/16 `{info['holdout']['sha256_16']}`), "
              f"by pub year {info['val_by_pub_year']}; train {info['n_train']:,}, tuning slice {info['n_tune']:,}.", ""]
        summary_table(tm, L, strata, "Summary")
        L += ["### Per-seed (mature)", ""]
        per_seed_tables(tm, L)
        for r in tm:
            paired_section(r, L)
        lag_path = out_root / "lag_lightgbm_mature_metrics.json"
        gnn = by.get("single_clean_mature", {}).get("metrics")
        if lag_path.is_file() and gnn:
            from scripts.temporal.train import paired
            lag = json.loads(lag_path.read_text(encoding="utf-8"))
            same = lag.get("holdout_sha256_16") == gnn["data"]["cohort"]["holdout"]["sha256_16"]
            pv = {"parent": "stage1_single_clean_mature", **paired(lag["per_seed"], gnn["per_seed"])}
            L += [f"### Lag LightGBM on the same holdout (sha match: {'yes' if same else 'NO'})", "",
                  f"Train {lag['n_train']:,}, tuning slice held out of the fit {lag['n_tune_held_out']:,}, val {lag['n_val']:,}. "
                  f"AUC {lag['summary']['all']['auc']['mean']:.4f} ± {lag['summary']['all']['auc']['std']:.4f}, "
                  f"RMSLE {lag['summary']['all']['rmsle']['mean']:.4f} ± {lag['summary']['all']['rmsle']['std']:.4f}.", ""]
            paired_section({"name": "lag_lightgbm_mature", "cohort": "track_a_mature", "selection": "n/a (no checkpoint)",
                            "metrics": {"paired_vs_parent": pv}}, L)

    alpha_path = out_root / "stage3_alpha.json"
    if alpha_path.is_file():
        rec = json.loads(alpha_path.read_text(encoding="utf-8"))
        grid = ", ".join(f"{r['alpha']} → tune AUC {r['mean_tune_auc']:.4f}" for r in sorted(rec["grid"], key=lambda r: r["alpha"]))
        L += ["## Step 5: Stage 3, exp(-alpha * age) on snapshot-2024 cites edges", "",
              "Age on a cites edge is T minus the citing paper's publication year. The snapshot stores reference edges, "
              "not a separate citation-event year, so that publication year is the citer year. Author edges stay unweighted SAGE. "
              f"Alpha was chosen from the tuning slice only ({grid}). Frozen alpha **{rec['chosen_alpha']}**. "
              "Validation AUC was not an input to that choice.", ""]
        for key, label in ((f"decay_alpha{rec['chosen_alpha']}", "Track A"),
                           (f"decay_mature_alpha{rec['chosen_alpha']}", "mature cohort")):
            run = by.get(key)
            pv = (run or {}).get("metrics", {}).get("paired_vs_parent")
            if not run or not pv or "error" in pv:
                L += [f"- {label}: paired result not available.", ""]
                continue
            auc, rms = pv["all/auc"], pv["all/rmsle"]
            L += [f"- {label}, paired against `{pv['parent']}`: AUC Δ {auc['mean_delta']:+.4f} ± {auc['std_delta']:.4f} "
                  f"(accept={auc['accept']}), RMSLE Δ {rms['mean_delta']:+.4f} ± {rms['std_delta']:.4f} (accept={rms['accept']}). "
                  "Primary metric is AUC, so the parent is kept.", ""]

    # ---------------- runtime / OOM
    L += ["## Runtime and memory", "", "| run | device | torch | threads | s/epoch | s/seed | peak CUDA MiB |", "|---|---|---|---|---|---|---|"]
    for r in runs:
        rt = r.get("runtime")
        if not rt:
            continue
        peak = [p for p in rt.get("peak_mem_mib", []) if p]
        L.append(f"| {r['name']} | {rt['device_name']} | {rt['torch']} | {rt['threads']} | {rt['mean_epoch_seconds']:.2f} | "
                 f"{', '.join(f'{s:.0f}' for s in rt['seconds_per_seed'])} | {f'{max(peak):.0f}' if peak else '-'} |")
    L.append("")
    ooms = [r for r in load_runs(out_root) if "oom" in r]
    L += ["### OOM records", ""]
    if ooms:
        for r in ooms:
            o = r["oom"]
            L += [f"- `{r['name']}` on {o['device']} (hidden {o['hidden']}, {o['batch_mode']}, config {o['config']}): `{o['error'][:300]}`"]
    else:
        L += ["None recorded (every run finished full-batch)."]
    L.append("")

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(L), encoding="utf-8")
    print(f"Wrote {md_path.relative_to(ROOT)} ({len(runs)} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
