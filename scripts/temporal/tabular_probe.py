#!/usr/bin/env python3
"""
Stage 2a tabular probe: does degree centrality or T-limited author information add AUC on top of
the lag LightGBM? Runs on CPU from the snapshot-2024 tensors. See configs/cdchgn_style/stage2a_probe.yaml.

  python scripts/temporal/tabular_probe.py --config configs/cdchgn_style/stage2a_probe.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from scripts.temporal import snapshots as snap  # noqa: E402
from scripts.temporal.lag_features import LAG_FEATURE_NAMES, build_lag_matrix  # noqa: E402
from scripts.temporal.lag_lightgbm import fit_two_stage, stratified, summarize, fmt_summary  # noqa: E402

DEGREE_NAMES = ["core_in_deg_T", "core_in_deg_over_count", "core_in_deg_ratio_missing"]
AUTHOR_NAMES = ["auth_n_papers_mean", "auth_n_papers_max", "auth_cites_mean", "auth_cites_max",
                "auth_core_indeg_mean", "auth_n_coauthors_mean"]


def degree_block(data, count_col: np.ndarray) -> np.ndarray:
    deg = data["paper"].core_in_deg_T.numpy().astype(np.float64)
    ratio = np.full_like(deg, np.nan)
    ok = count_col > 0
    ratio[ok] = deg[ok] / count_col[ok]
    return np.column_stack([deg, ratio, (~ok).astype(np.float64)])


def author_block(data, count_col: np.ndarray) -> np.ndarray:
    """T-limited author aggregates from the snapshot's writes edges, focal paper excluded."""
    w = data["author", "writes", "paper"].edge_index.numpy()
    a, p = w[0], w[1]
    n_auth = int(data["author"].num_nodes)
    n_pap = int(data["paper"].x.size(0))
    deg = data["paper"].core_in_deg_T.numpy().astype(np.float64)

    auth_n = np.bincount(a, minlength=n_auth).astype(np.float64)
    auth_cites = np.bincount(a, weights=count_col[p], minlength=n_auth)
    auth_indeg = np.bincount(a, weights=deg[p], minlength=n_auth)
    # distinct co-authors per author: sum over their papers of (n_authors_on_paper - 1), de-duplicated
    pap_n_auth = np.bincount(p, minlength=n_pap).astype(np.float64)
    coauth_pairs = {}
    for ai, pi in zip(a.tolist(), p.tolist()):
        coauth_pairs.setdefault(pi, []).append(ai)
    auth_coauthors = np.zeros(n_auth, dtype=np.float64)
    seen: list[set] = [set() for _ in range(n_auth)]
    for pi, authors in coauth_pairs.items():
        for ai in authors:
            seen[ai].update(authors)
    for ai in range(n_auth):
        seen[ai].discard(ai)
        auth_coauthors[ai] = len(seen[ai])

    # per paper: aggregate over its authors, excluding the focal paper's own contribution
    other_n = auth_n[a] - 1.0
    other_cites = auth_cites[a] - count_col[p]
    other_indeg = auth_indeg[a] - deg[p]
    coauth = auth_coauthors[a]

    def agg(vals, how):
        if how == "mean":
            out = np.full(n_pap, np.nan)
            s = np.bincount(p, weights=vals, minlength=n_pap)
            m = pap_n_auth > 0
            out[m] = s[m] / pap_n_auth[m]
            return out
        tmp = np.full(n_pap, -np.inf)
        np.maximum.at(tmp, p, vals)
        return np.where(np.isfinite(tmp), tmp, np.nan)   # NaN for papers with no author record

    X = np.column_stack([
        agg(other_n, "mean"), agg(other_n, "max"),
        agg(other_cites, "mean"), agg(other_cites, "max"),
        agg(other_indeg, "mean"), agg(coauth, "mean"),
    ])
    return X


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "cdchgn_style" / "stage2a_probe.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    scfg = snap.load_config(ROOT / cfg["snapshot_config"])
    T = int(cfg["T"])
    data, sc = snap.load_snapshot(scfg, T)
    gidx = snap.load_global_index(scfg)
    pids = [gidx["paper_ids"][i] for i in data["paper"].global_idx.tolist()]
    years = data["paper"].year.numpy()
    fn = sc["feature_names"]
    count_name = "citation_count_through_T" if "citation_count_through_T" in fn else "citation_count_by_2024"
    X_tab = data["paper"].x.numpy().astype(np.float64)
    count_col = X_tab[:, fn.index(count_name)]
    y = data["paper"].y.numpy().astype(np.float64)
    tr = data["paper"].train_mask.numpy()
    va = data["paper"].val_mask.numpy()
    ages = (T - years).astype(int)
    strata = {int(k): v for k, v in cfg["report"]["age_strata"].items()}

    timeline = json.loads(scfg["data"]["timeline"].read_text())
    X_lag = build_lag_matrix(timeline, [{"paper_id": p, "year": int(yv)} for p, yv in zip(pids, years)], T)
    X_deg = degree_block(data, count_col)
    X_auth = author_block(data, count_col)

    # correlation gate on the validation cohort and overall
    gate = {}
    for name, col in [("core_in_deg_T", X_deg[:, 0]), ("core_in_deg_over_count", X_deg[:, 1])] + [(n, X_auth[:, i]) for i, n in enumerate(AUTHOR_NAMES)]:
        g = {}
        for lab, m in [("all", np.ones_like(va)), ("val", va), ("val age_1y", va & (ages == 0)), ("val age_2y", va & (ages == 1))]:
            mm = m & ~np.isnan(col)
            g[lab] = float(np.corrcoef(col[mm], count_col[mm])[0, 1]) if mm.sum() > 2 and col[mm].std() > 0 else float("nan")
        gate[name] = g
    print("corr with citation count through T (gate %.1f):" % cfg["correlation_gate"])
    for k, g in gate.items():
        print(f"  {k:28s} " + "  ".join(f"{lab}={v:+.3f}" for lab, v in g.items()))
    blocked = [k for k, g in gate.items() if abs(g["all"]) > cfg["correlation_gate"]]

    blocks = {
        "parent_lag": (np.hstack([X_tab, X_lag]), fn + LAG_FEATURE_NAMES),
        "degree": (np.hstack([X_tab, X_lag, X_deg]), fn + LAG_FEATURE_NAMES + DEGREE_NAMES),
        "author": (np.hstack([X_tab, X_lag, X_auth]), fn + LAG_FEATURE_NAMES + AUTHOR_NAMES),
        "degree_author": (np.hstack([X_tab, X_lag, X_deg, X_auth]), fn + LAG_FEATURE_NAMES + DEGREE_NAMES + AUTHOR_NAMES),
    }
    seeds = [int(s) for s in cfg["seeds"]]
    val_pids = [p for p, m in zip(pids, va) if m]
    results, preds_all, importances = {}, {}, {}
    for variant in cfg["variants"]:
        X, names = blocks[variant]
        per_seed, imps, frames = [], [], []
        for seed in seeds:
            clf, _, prob, wg, growth = fit_two_stage(X[tr], y[tr], X[va], cfg["model"], seed)
            per_seed.append(stratified(y[va], prob, growth, ages[va], strata))
            imps.append(clf.feature_importances_.astype(float))
            frames.append(pd.DataFrame({"paper_id": val_pids, "seed": seed, "actual_growth": y[va],
                                        "predicted_will_gain": wg, "predicted_prob": prob,
                                        "predicted_growth": growth, "paper_age_years": ages[va]}))
        preds_all[variant] = frames
        results[variant] = {"per_seed": per_seed, "summary": summarize(per_seed), "feature_names": names}
        importances[variant] = sorted(zip(names, np.mean(imps, axis=0)), key=lambda t: -t[1])
        print(f"{variant:14s} AUC " + " ".join(f"{s}={results[variant]['summary'][s]['auc']['mean']:.4f}±{results[variant]['summary'][s]['auc']['std']:.4f}" for s in results[variant]["summary"]))

    # paired vs parent
    parent = results["parent_lag"]["per_seed"]
    paired = {}
    for variant in cfg["variants"]:
        if variant == "parent_lag":
            continue
        child = results[variant]["per_seed"]
        paired[variant] = {}
        for stratum in parent[0]:
            for metric in ("auc", "rmsle"):
                d = np.array([child[i][stratum][metric] - parent[i][stratum][metric] for i in range(len(seeds))])
                sign = 1.0 if metric == "auc" else -1.0   # improvement direction
                paired[variant][f"{stratum}/{metric}"] = {
                    "mean_delta": float(d.mean()), "std_delta": float(d.std(ddof=1)),
                    "per_seed": d.tolist(),
                    "accept": bool(sign * d.mean() > d.std(ddof=1)),
                }

    # outputs
    out_dir = ROOT / cfg["output"]["dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    for variant, frames in preds_all.items():
        all_df = pd.concat(frames, ignore_index=True)
        stem = f"{cfg['output']['predictions_csv_prefix']}{variant}_predictions"
        all_df[all_df.seed == seeds[0]].drop(columns=["seed"]).to_csv(out_dir / f"{stem}.csv", index=False)
        all_df.to_csv(out_dir / f"{stem}_all_seeds.csv", index=False)

    md = [f"# Stage 2a tabular probe (snapshot {T}, CPU)\n",
          f"Parent = lag LightGBM rebuilt from snapshot tensors. Seeds {seeds}. Primary metric AUC; accept a child if "
          "mean paired delta > std of the five paired deltas.\n",
          "## Correlation gate (vs citation count through T)\n",
          "| feature | all | val | val age_1y | val age_2y |\n|---|---:|---:|---:|---:|"]
    md += [f"| {k} | " + " | ".join(f"{v:+.3f}" for v in g.values()) + " |" for k, g in gate.items()]
    md.append(f"\nFeatures above the {cfg['correlation_gate']} gate (|corr| on all papers): {blocked or 'none'}.\n")
    for variant in cfg["variants"]:
        md += ["", fmt_summary(variant, results[variant]["summary"])]
    md += ["", "## Paired deltas vs parent_lag (child minus parent)\n",
           "| child | stratum/metric | mean delta | std | per seed | accept |\n|---|---|---:|---:|---|---|"]
    for variant, pr in paired.items():
        for key, v in pr.items():
            md.append(f"| {variant} | {key} | {v['mean_delta']:+.4f} | {v['std_delta']:.4f} | {', '.join(f'{x:+.4f}' for x in v['per_seed'])} | {'YES' if v['accept'] else 'no'} |")
    md += ["", "## Classifier feature importance, degree_author (mean split count)\n", "| feature | importance |\n|---|---:|"]
    md += [f"| {f} | {v:.1f} |" for f, v in importances["degree_author"]]
    decision_auc = {v: paired[v]["all/auc"]["accept"] for v in paired}
    md += ["", "## Decision\n",
           f"Accepted on all-ages AUC: {[v for v, ok in decision_auc.items() if ok] or 'none'}. "
           + ("Stage 2a degree features go into the GNN." if decision_auc.get("degree") or decision_auc.get("degree_author")
              else "Degree centrality is recorded as a null at the tabular level; Stage 2a in the GNN is not run on this evidence.")]
    text = "\n".join(md) + "\n"
    print("\n" + text)
    (ROOT / cfg["output"]["results_md"]).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / cfg["output"]["results_md"]).write_text(text, encoding="utf-8")
    (out_dir / cfg["output"]["metrics_json"]).write_text(json.dumps({
        "config": str(args.config), "T": T, "seeds": seeds, "correlation_gate": gate, "blocked_by_gate": blocked,
        "results": results, "paired_vs_parent": paired,
        "importance_degree_author": [{"feature": f, "importance": float(v)} for f, v in importances["degree_author"]],
    }, indent=2, default=float), encoding="utf-8")
    print(f"Saved {ROOT / cfg['output']['results_md']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
