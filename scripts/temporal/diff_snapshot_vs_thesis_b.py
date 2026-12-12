#!/usr/bin/env python3
"""
Diff snapshot 2024 (scripts/07_build_snapshots.py) against the Thesis B graph built by the
unmodified scripts/05_train_gnn.py helpers. Run before any Stage 1 training.

Compares, on the common paper set: node sets, edge sets, every feature column, labels, masks,
the author set, and the source of citation_count_by_2024. Writes a markdown report.

Usage:
  python scripts/temporal/diff_snapshot_vs_thesis_b.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from scripts.temporal import snapshots as snap  # noqa: E402


def _import(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def edge_set(ei: torch.Tensor, src_ids: list[str], dst_ids: list[str]) -> set[tuple[str, str]]:
    s, d = ei[0].tolist(), ei[1].tolist()
    return {(src_ids[a], dst_ids[b]) for a, b in zip(s, d)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "cdchgn_style" / "stage1.yaml")
    ap.add_argument("--T", type=int, default=2024)
    ap.add_argument("--out-md", type=Path, default=ROOT / "docs" / "results" / "diff_snapshot2024_vs_thesis_b.md")
    args = ap.parse_args()
    cfg = snap.load_config(args.config)
    T = args.T

    # --- Thesis B graph (05 helpers, unmodified) --------------------------------------
    bl = _import("thesis_b_baseline", "scripts/04_train_baseline.py")
    g5 = _import("thesis_b_gnn", "scripts/05_train_gnn.py")
    papers = g5.load_papers_with_authors(cfg["data"]["subset"], bl)
    timeline = bl.load_timeline(cfg["data"]["timeline"])
    b_data, b_y, b_years, b_pids, b_meta = g5.build_graph_and_features(papers, timeline, bl)
    b_aids = b_meta["author_ids"]

    # --- snapshot ---------------------------------------------------------------------
    s_data, sc = snap.load_snapshot(cfg, T)
    gidx = snap.load_global_index(cfg)
    s_pids = [gidx["paper_ids"][i] for i in s_data["paper"].global_idx.tolist()]
    s_aids = [gidx["author_ids"][i] for i in s_data["author"].global_idx.tolist()]
    fn_b, fn_s = b_meta["feature_names"], sc["feature_names"]

    L = []
    L.append(f"# Snapshot {T} vs Thesis B graph (scripts/05_train_gnn.py)\n")
    L.append("Both built from the same data/subset.jsonl and data/true_citation_timeline.json in one process.\n")

    # --- node sets ---------------------------------------------------------------------
    B, S = set(b_pids), set(s_pids)
    only_b, only_s = B - S, S - B
    yrs_only_b = {}
    year_of = dict(zip(b_pids, b_years.tolist()))
    for p in only_b:
        yrs_only_b[year_of[p]] = yrs_only_b.get(year_of[p], 0) + 1
    L.append("## Paper nodes\n")
    L.append(f"| | Thesis B | snapshot {T} |\n|---|---:|---:|")
    L.append(f"| papers | {len(B):,} | {len(S):,} |")
    L.append(f"| only in Thesis B | {len(only_b):,} (publication years: {dict(sorted(yrs_only_b.items()))}) | |")
    L.append(f"| only in snapshot | | {len(only_s):,} |")
    L.append(f"\nThesis B keeps every paper in the subset as a node, including those published after {T}. "
             f"Those {len(only_b):,} papers have an all-zero feature row and NaN label in Thesis B, send no cites edges "
             f"(citer year filter), but DO connect to authors through writes edges. The snapshot excludes them entirely.\n")

    # --- author nodes -------------------------------------------------------------------
    BA, SA = set(b_aids), set(s_aids)
    L.append("## Author nodes\n")
    L.append(f"| | Thesis B | snapshot {T} |\n|---|---:|---:|")
    L.append(f"| authors | {len(BA):,} | {len(SA):,} |")
    L.append(f"| only in Thesis B | {len(BA - SA):,} (authors whose only subset papers are published after {T}) | |")
    L.append(f"| only in snapshot | | {len(SA - BA):,} |\n")

    # --- edges --------------------------------------------------------------------------
    b_c = edge_set(b_data["paper", "cites", "paper"].edge_index, b_pids, b_pids)
    s_c = edge_set(s_data["paper", "cites", "paper"].edge_index, s_pids, s_pids)
    b_w = edge_set(b_data["author", "writes", "paper"].edge_index, b_aids, b_pids)
    s_w = edge_set(s_data["author", "writes", "paper"].edge_index, s_aids, s_pids)
    cites_only_b = b_c - s_c
    cited_after = sum(1 for (a, b) in cites_only_b if year_of[b] > T)
    w_only_b = b_w - s_w
    w_only_b_after = sum(1 for (a, p) in w_only_b if year_of[p] > T)
    L.append("## Edges\n")
    L.append(f"| edge type | Thesis B | snapshot {T} | only Thesis B | only snapshot |\n|---|---:|---:|---:|---:|")
    L.append(f"| paper cites paper | {len(b_c):,} | {len(s_c):,} | {len(cites_only_b):,} | {len(s_c - b_c):,} |")
    L.append(f"| author writes paper | {len(b_w):,} | {len(s_w):,} | {len(w_only_b):,} | {len(s_w - b_w):,} |")
    L.append(f"\nCites edges only in Thesis B: {len(cites_only_b):,}, of which {cited_after:,} point to a paper published after {T} "
             f"(Thesis B filters the citer year only; the snapshot requires both endpoints <= {T}). "
             f"Writes edges only in Thesis B: {len(w_only_b):,}, of which {w_only_b_after:,} attach a paper published after {T}.\n")
    # duplicates
    b_ei = b_data["paper", "cites", "paper"].edge_index
    L.append(f"Duplicate cites edges: Thesis B {b_ei.size(1) - len(b_c):,}, snapshot {s_data['paper', 'cites', 'paper'].edge_index.size(1) - len(s_c):,}.\n")

    # --- features on common papers --------------------------------------------------------
    common = sorted(B & S)
    bi = {p: i for i, p in enumerate(b_pids)}
    si = {p: i for i, p in enumerate(s_pids)}
    ib = np.array([bi[p] for p in common])
    is_ = np.array([si[p] for p in common])
    Xb = b_data["paper"].x.numpy()[ib]
    Xs = s_data["paper"].x.numpy()[is_]
    L.append("## Feature columns on the common papers\n")
    L.append(f"Columns identical and in the same order after the sidecar name map {sc.get('thesis_b_column_map')}: "
             f"**{fn_b == snap.to_thesis_b_names(fn_s)}**. Thesis B: {fn_b}; snapshot: {fn_s}\n")
    L.append("| column | n differing rows | max abs diff | note |\n|---|---:|---:|---|")
    notes = {
        "citation_count_by_2024": f"both: cumulative count of timeline events with year <= {T}, full-DBLP citers (not core in-degree)",
        "expected_growth_for_age": f"both: mean {T + 1} bucket by age, fit on train cohort (pub <= {T - 2})",
        "num_references_this_paper_makes": "both: all reference ids in the record (not core-only; see core_out_refs_T below)",
    }
    for j, name in enumerate(fn_b):
        d = np.abs(Xb[:, j] - Xs[:, j])
        L.append(f"| {name} | {int((d > 1e-6).sum()):,} | {float(d.max()):.3g} | {notes.get(name, '')} |")

    # --- label and masks -------------------------------------------------------------------
    yb = b_y[ib]
    ys = s_data["paper"].y.numpy()[is_]
    nan_b = np.isnan(yb)
    L.append("\n## Labels and masks on the common papers\n")
    L.append(f"- Thesis B labels NaN on {int(nan_b.sum()):,} common papers (all should be 0 since common papers are <= {T}); "
             f"max |label diff| on the rest: {float(np.abs(yb[~nan_b] - ys[~nan_b]).max()):.3g}")
    for m in ("train_mask", "val_mask"):
        mb = b_data["paper"][m].numpy()[ib]
        ms = s_data["paper"][m].numpy()[is_]
        L.append(f"- {m}: Thesis B {int(mb.sum()):,}, snapshot {int(ms.sum()):,}, disagreements {int((mb != ms).sum()):,}")

    # --- source of citation_count_by_2024 vs core in-degree ------------------------------------
    j = fn_s.index(snap.SNAPSHOT_FROM_THESIS_B["citation_count_by_2024"])
    cum = Xs[:, j]
    indeg = s_data["paper"].core_in_deg_T.numpy()[is_]
    yrs_c = s_data["paper"].year.numpy()[is_]
    L.append("\n## Source of `citation_count_by_2024`\n")
    L.append(f"Both graphs take it from the timeline (full-DBLP citers through {T}), not from the core graph. "
             "The snapshot additionally stores core in-degree from its own cites edges:\n")
    L.append("| slice | n | mean timeline count | mean core in-degree | corr | rows where they are equal |\n|---|---:|---:|---:|---:|---:|")
    for lab, m in (("all", np.ones_like(cum, dtype=bool)), (f"pub {T}", yrs_c == T), (f"pub {T - 1}", yrs_c == T - 1), (f"pub <= {T - 2}", yrs_c <= T - 2)):
        c = float(np.corrcoef(cum[m], indeg[m])[0, 1]) if m.sum() > 1 and cum[m].std() > 0 and indeg[m].std() > 0 else float("nan")
        L.append(f"| {lab} | {int(m.sum()):,} | {cum[m].mean():.3f} | {indeg[m].mean():.3f} | {c:.3f} | {int((cum[m] == indeg[m]).sum()):,} |")
    # young-cohort claim from the plan: does delta in-degree == citation_count_by_2024 for 2024 papers?
    m24 = yrs_c == T
    cy = s_data["paper"].cites_year_T.numpy()[is_]
    L.append(f"\nFor papers published {T}: timeline count through {T} equals the single-year {T} bucket on "
             f"{int((cum[m24] == cy[m24]).sum()):,} of {int(m24.sum()):,} rows (the rest have citer years before publication); "
             f"it equals core in-degree on {int((cum[m24] == indeg[m24]).sum()):,} rows. "
             "So 'delta degree for a 2024 paper equals citation_count_by_2024' holds only if degree means the full-DBLP timeline count, not core in-degree.\n")

    # --- extra tensors --------------------------------------------------------------------
    L.append("## Only in the snapshot\n")
    L.append("`paper.cites_year_T`, `paper.core_in_deg_T`, `paper.core_out_refs_T`, `paper.lookup_fit_mask`, `paper.global_idx`, "
             "`author.global_idx`. None are in `paper.x`, so Stage 1 inputs stay Thesis B's 10 columns.\n")

    # --- verdict --------------------------------------------------------------------------
    feat_same = all(np.abs(Xb[:, j] - Xs[:, j]).max() <= 1e-6 for j in range(len(fn_b)))
    L.append("## Summary\n")
    L.append(f"- Feature matrix on common papers identical: **{feat_same}**")
    L.append(f"- Labels identical on common papers: **{bool(np.abs(yb[~nan_b] - ys[~nan_b]).max() <= 1e-6) and int(nan_b.sum()) == 0}**")
    L.append(f"- Masks identical: **{all(int((b_data['paper'][m].numpy()[ib] != s_data['paper'][m].numpy()[is_]).sum()) == 0 for m in ('train_mask', 'val_mask'))}**")
    L.append(f"- Structural differences: {len(only_b):,} post-{T} paper nodes, {len(BA - SA):,} authors, {len(w_only_b):,} writes edges and "
             f"{len(cites_only_b):,} cites edges exist only in Thesis B. The GraphSAGE reproduction on snapshot {T} therefore runs on a graph "
             f"without post-{T} papers and their author links; any AUC gap beyond the 0.005 tolerance must be read with that in mind.")
    text = "\n".join(L) + "\n"
    print(text)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(text, encoding="utf-8")
    print(f"Saved {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
