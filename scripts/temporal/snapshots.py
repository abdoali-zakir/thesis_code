"""
Yearly graph snapshots for Thesis C (docs/cdchgn_plan.md, Stage 1).

Snapshot T (one directory under data/snapshots/<T>/):
  graph.pt       PyG HeteroData
                   paper.x               Thesis B feature matrix evaluated at T; Thesis B's
                                         citation_count_by_2024 is named citation_count_through_T
                   paper.y               label = citation count in calendar year T+1
                   paper.year            publication year
                   paper.train_mask      pub year <= T - 2
                   paper.val_mask        pub year in {T-1, T}
                   paper.lookup_fit_mask ids used to fit expected_growth_for_age (== train_mask)
                   paper.global_idx      index into the global paper list (sidecar paper_ids file)
                   paper.cites_year_T    single-year bucket at T
                   paper.core_in_deg_T   in-degree from this snapshot's cites edges
                   paper.core_out_refs_T out-references to core papers with pub year <= T
                   author.global_idx     index into the global author list
                   (author, writes, paper), (paper, written_by, author), (paper, cites, paper)
  sidecar.json   counts, feature names, venue categories, age lookup, cohort rule, source hashes

Global node ordering lives in data/snapshots/global_index.json so a paper or author keeps one id
across snapshots (needed for pooled multi-snapshot models and shared author embeddings).

Only data/subset.jsonl and data/true_citation_timeline.json are read. Neo4j is never touched.
Helpers from scripts/04_train_baseline.py and scripts/05_train_gnn.py are imported unmodified.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch_geometric.data import HeteroData

ROOT = Path(__file__).resolve().parent.parent.parent

EXTRA_TENSORS = ["cites_year_T", "core_in_deg_T", "core_out_refs_T"]

# Snapshot column names differ from Thesis B only where the Thesis B name hard-codes the origin year.
# The reproduction script maps back with THESIS_B_FROM_SNAPSHOT when it needs Thesis B names.
SNAPSHOT_FROM_THESIS_B = {"citation_count_by_2024": "citation_count_through_T"}
THESIS_B_FROM_SNAPSHOT = {v: k for k, v in SNAPSHOT_FROM_THESIS_B.items()}


def to_snapshot_names(names: list[str]) -> list[str]:
    return [SNAPSHOT_FROM_THESIS_B.get(n, n) for n in names]


def to_thesis_b_names(names: list[str]) -> list[str]:
    return [THESIS_B_FROM_SNAPSHOT.get(n, n) for n in names]


def _import(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_config(path: Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["data"]["subset"] = ROOT / cfg["data"]["subset"]
    cfg["data"]["timeline"] = ROOT / cfg["data"]["timeline"]
    cfg["snapshots"]["out_dir"] = ROOT / cfg["snapshots"]["out_dir"]
    return cfg


def file_fingerprint(path: Path) -> dict:
    st = path.stat()
    h = hashlib.md5()
    with path.open("rb") as f:
        h.update(f.read(1 << 20))  # first MiB; full hash of a 200 MB file every build is wasteful
    return {"path": str(path), "size": st.st_size, "mtime": int(st.st_mtime), "md5_first_mib": h.hexdigest()}


# ---------------------------------------------------------------------------
# Raw data
# ---------------------------------------------------------------------------


def load_raw(cfg: dict):
    """papers (with author ids, via 05 helper), timeline (via 04 helper), modules."""
    bl = _import("thesis_b_baseline", "scripts/04_train_baseline.py")
    g5 = _import("thesis_b_gnn", "scripts/05_train_gnn.py")
    papers = g5.load_papers_with_authors(cfg["data"]["subset"], bl)
    if cfg.get("debug", {}).get("enabled"):
        papers = papers[: int(cfg["debug"]["n_papers"])]
    timeline = bl.load_timeline(cfg["data"]["timeline"])
    return papers, timeline, bl, g5


def year_count(timeline: dict, pid: str, year: int) -> int:
    years = timeline.get(pid) or {}
    n = years.get(str(year))
    return int(n) if n is not None else 0


def count_through(timeline: dict, pid: str, max_year: int) -> int:
    total = 0
    for y, n in (timeline.get(pid) or {}).items():
        try:
            if int(y) <= max_year:
                total += int(n)
        except (TypeError, ValueError):
            continue
    return total


# ---------------------------------------------------------------------------
# Global index
# ---------------------------------------------------------------------------


def build_global_index(papers: list[dict]) -> dict:
    paper_ids = [p["id"] for p in papers]
    author_index: dict[str, int] = {}
    for p in papers:
        for aid in p["author_ids"]:
            if aid not in author_index:
                author_index[aid] = len(author_index)
    author_ids = [None] * len(author_index)
    for aid, i in author_index.items():
        author_ids[i] = aid
    return {"paper_ids": paper_ids, "author_ids": author_ids}


# ---------------------------------------------------------------------------
# One snapshot
# ---------------------------------------------------------------------------


def build_snapshot(T: int, papers: list[dict], timeline: dict, bl, cfg: dict, gidx: dict) -> tuple[HeteroData, dict]:
    sp = cfg["snapshots"]
    train_max = T - int(sp["train_max_pub_offset"])
    val_years = {T - int(o) for o in sp["val_pub_offsets"]}
    paper_gpos = {pid: i for i, pid in enumerate(gidx["paper_ids"])}
    author_gpos = {aid: i for i, aid in enumerate(gidx["author_ids"])}

    # --- node set: papers with pub year <= T, in global order --------------------------
    kept = [p for p in papers if p["year"] <= T]
    local = {p["id"]: i for i, p in enumerate(kept)}
    n = len(kept)
    years = np.array([p["year"] for p in kept], dtype=np.int64)

    # --- rows in the Thesis B layout, evaluated at T -----------------------------------
    rows = []
    for p in kept:
        rows.append({
            "paper_id": p["id"],
            "year": p["year"],
            "venue": p["venue"],
            "paper_age_years": T - p["year"],
            # row key must match what bl.build_feature_matrix (unmodified Thesis B) reads; renamed below
            "citation_count_by_2024": count_through(timeline, p["id"], T),
            "num_authors": p["num_authors"],
            "num_references_this_paper_makes": p["num_references"],
            "actual_growth": year_count(timeline, p["id"], T + 1),
        })
    train_rows = [r for r in rows if r["year"] <= train_max]
    val_rows = [r for r in rows if r["year"] in val_years]
    age_lookup, fallback = bl.build_expected_growth_lookup(train_rows)
    bl.apply_expected_growth(rows, age_lookup, fallback)
    venue_categories = sorted({p["venue"] for p in papers if p["venue"]})   # global list, not time-dependent
    X, feature_names = bl.build_feature_matrix(rows, venue_categories)
    feature_names = to_snapshot_names(feature_names)

    y = np.array([r["actual_growth"] for r in rows], dtype=np.float32)
    train_mask = years <= train_max
    val_mask = np.isin(years, sorted(val_years))

    # --- edges -----------------------------------------------------------------------
    cites_src, cites_dst = [], []
    dropped_cited_after_T = 0
    core_out_refs = np.zeros(n, dtype=np.int64)
    for p in kept:                                   # citer pub year <= T by construction
        s = local[p["id"]]
        for ref in p["references"]:
            d = local.get(ref)
            if d is None:
                if ref in paper_gpos:                # core paper, but pub year > T
                    dropped_cited_after_T += 1
                continue
            if d == s:
                continue
            cites_src.append(s)
            cites_dst.append(d)
            core_out_refs[s] += 1
    core_in_deg = np.bincount(np.array(cites_dst, dtype=np.int64), minlength=n) if cites_dst else np.zeros(n, dtype=np.int64)

    author_local: dict[str, int] = {}
    w_src, w_dst = [], []
    for p in kept:
        for aid in p["author_ids"]:
            if aid not in author_local:
                author_local[aid] = len(author_local)
            w_src.append(author_local[aid])
            w_dst.append(local[p["id"]])
    author_global = np.array([author_gpos[a] for a in author_local], dtype=np.int64)

    cites_year_T = np.array([year_count(timeline, p["id"], T) for p in kept], dtype=np.int64)

    data = HeteroData()
    data["paper"].x = torch.from_numpy(X.astype(np.float32))
    data["paper"].y = torch.from_numpy(y)
    data["paper"].year = torch.from_numpy(years)
    data["paper"].train_mask = torch.from_numpy(train_mask)
    data["paper"].val_mask = torch.from_numpy(val_mask)
    data["paper"].lookup_fit_mask = torch.from_numpy(train_mask.copy())
    data["paper"].global_idx = torch.tensor([paper_gpos[p["id"]] for p in kept], dtype=torch.long)
    data["paper"].cites_year_T = torch.from_numpy(cites_year_T)
    data["paper"].core_in_deg_T = torch.from_numpy(core_in_deg.astype(np.int64))
    data["paper"].core_out_refs_T = torch.from_numpy(core_out_refs)
    data["author"].num_nodes = len(author_local)
    data["author"].global_idx = torch.from_numpy(author_global)
    data["author", "writes", "paper"].edge_index = torch.tensor([w_src, w_dst], dtype=torch.long)
    data["paper", "written_by", "author"].edge_index = torch.tensor([w_dst, w_src], dtype=torch.long)
    data["paper", "cites", "paper"].edge_index = torch.tensor([cites_src, cites_dst], dtype=torch.long)

    sidecar = {
        "T": T,
        "label_year": T + 1,
        "label_definition": "citation count in calendar year T+1 (single-year bucket) from true_citation_timeline.json",
        "cohort_rule": {"train_pub_year_max": train_max, "val_pub_years": sorted(val_years)},
        "n_papers": n,
        "n_authors": len(author_local),
        "n_cites": len(cites_src),
        "n_writes": len(w_src),
        "n_train": int(train_mask.sum()),
        "n_val": int(val_mask.sum()),
        "n_val_by_pub_year": {int(yv): int((years == yv).sum()) for yv in sorted(val_years)},
        "dropped_refs_to_core_papers_published_after_T": dropped_cited_after_T,
        "feature_names": feature_names,
        "feature_notes": {
            "citation_count_through_T": f"cumulative timeline citations with year <= {T}; Thesis B calls this column citation_count_by_2024 (see thesis_b_column_map)",
            "paper_age_years": f"{T} - publication year",
            "expected_growth_for_age": f"mean {T + 1} bucket by age over lookup_fit_mask papers only (train cohort)",
            "num_references_this_paper_makes": "all reference ids in the record (Thesis B definition); core_out_refs_T is the core-only count",
        },
        "thesis_b_column_map": SNAPSHOT_FROM_THESIS_B,
        "extra_tensors": EXTRA_TENSORS,
        "venue_categories": venue_categories,
        "age_lookup": {str(k): v for k, v in sorted(age_lookup.items())},
        "age_lookup_fallback": fallback,
        "age_lookup_fit": {"n_ids": int(train_mask.sum()), "rule": f"pub year <= {train_max}", "mask_tensor": "paper.lookup_fit_mask"},
        "sources": {"subset": file_fingerprint(cfg["data"]["subset"]), "timeline": file_fingerprint(cfg["data"]["timeline"])},
        "debug": bool(cfg.get("debug", {}).get("enabled")),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    return data, sidecar


# ---------------------------------------------------------------------------
# Build all / load
# ---------------------------------------------------------------------------


def snapshot_dir(cfg: dict, T: int) -> Path:
    return cfg["snapshots"]["out_dir"] / str(T)


def build_all(cfg: dict, years: list[int] | None = None, force: bool = False) -> list[dict]:
    out_dir = cfg["snapshots"]["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    years = years or ([int(y) for y in cfg["debug"]["years"]] if cfg.get("debug", {}).get("enabled") else [int(y) for y in cfg["snapshots"]["years"]])
    papers, timeline, bl, _ = load_raw(cfg)
    gidx = build_global_index(papers)
    (out_dir / "global_index.json").write_text(json.dumps(gidx), encoding="utf-8")
    sidecars = []
    for T in years:
        d = snapshot_dir(cfg, T)
        if d.joinpath("graph.pt").is_file() and d.joinpath("sidecar.json").is_file() and not force:
            print(f"snapshot {T}: cached at {d}")
            sidecars.append(json.loads(d.joinpath("sidecar.json").read_text()))
            continue
        t0 = time.perf_counter()
        data, sc = build_snapshot(T, papers, timeline, bl, cfg, gidx)
        d.mkdir(parents=True, exist_ok=True)
        torch.save(data, d / "graph.pt")
        d.joinpath("sidecar.json").write_text(json.dumps(sc, indent=2), encoding="utf-8")
        print(f"snapshot {T}: {sc['n_papers']:,} papers, {sc['n_authors']:,} authors, {sc['n_cites']:,} cites, "
              f"{sc['n_writes']:,} writes, train {sc['n_train']:,}, val {sc['n_val']:,} "
              f"({time.perf_counter() - t0:.1f}s) -> {d}")
        sidecars.append(sc)
    return sidecars


def load_snapshot(cfg: dict, T: int) -> tuple[HeteroData, dict]:
    d = snapshot_dir(cfg, T)
    data = torch.load(d / "graph.pt", weights_only=False)
    sc = json.loads(d.joinpath("sidecar.json").read_text(encoding="utf-8"))
    return data, sc


def load_global_index(cfg: dict) -> dict:
    return json.loads((cfg["snapshots"]["out_dir"] / "global_index.json").read_text(encoding="utf-8"))


def add_shell_nodes(data: HeteroData, sc: dict, papers: list[dict], gidx: dict) -> tuple[HeteroData, dict]:
    """
    Thesis B compatibility: append papers published after T exactly as scripts/05_train_gnn.py keeps
    them. Zero feature row, NaN label, no mask membership, no outgoing cites edges (citer-year filter),
    but incoming cites edges from papers <= T and writes edges to their authors (adding authors that
    have no paper <= T). Used only by the Stage 1 "compat" reproduction variant.
    """
    T = sc["T"]
    paper_gpos = {pid: i for i, pid in enumerate(gidx["paper_ids"])}
    author_gpos = {aid: i for i, aid in enumerate(gidx["author_ids"])}
    existing_local = {int(g): i for i, g in enumerate(data["paper"].global_idx.tolist())}
    # papers absent from the global index (debug builds use a subset) are skipped
    shell = [p for p in papers if p["year"] > T and p["id"] in paper_gpos]
    n0 = data["paper"].x.size(0)
    for k, p in enumerate(shell):
        existing_local[paper_gpos[p["id"]]] = n0 + k
    n_shell = len(shell)
    feat_dim = data["paper"].x.size(1)

    def cat(t, extra):
        return torch.cat([t, extra], dim=0)

    data["paper"].x = cat(data["paper"].x, torch.zeros(n_shell, feat_dim))
    data["paper"].y = cat(data["paper"].y, torch.full((n_shell,), float("nan")))
    data["paper"].year = cat(data["paper"].year, torch.tensor([p["year"] for p in shell], dtype=torch.long))
    for m in ("train_mask", "val_mask", "lookup_fit_mask"):
        data["paper"][m] = cat(data["paper"][m], torch.zeros(n_shell, dtype=torch.bool))
    data["paper"].global_idx = cat(data["paper"].global_idx, torch.tensor([paper_gpos[p["id"]] for p in shell], dtype=torch.long))
    for name in EXTRA_TENSORS:
        data["paper"][name] = cat(data["paper"][name], torch.zeros(n_shell, dtype=torch.long))

    # authors: existing local ids first, new ones appended
    author_local = {int(g): i for i, g in enumerate(data["author"].global_idx.tolist())}
    new_authors = []
    w_src, w_dst = [], []
    for p in shell:
        pl = existing_local[paper_gpos[p["id"]]]
        for aid in p["author_ids"]:
            if aid not in author_gpos:
                continue
            g = author_gpos[aid]
            if g not in author_local:
                author_local[g] = len(author_local)
                new_authors.append(g)
            w_src.append(author_local[g])
            w_dst.append(pl)
    data["author"].global_idx = cat(data["author"].global_idx, torch.tensor(new_authors, dtype=torch.long))
    data["author"].num_nodes = len(author_local)
    w = data["author", "writes", "paper"].edge_index
    w_new = torch.tensor([w_src, w_dst], dtype=torch.long).reshape(2, -1)
    data["author", "writes", "paper"].edge_index = torch.cat([w, w_new], dim=1)
    data["paper", "written_by", "author"].edge_index = torch.cat([w.flip(0), w_new.flip(0)], dim=1)

    # cites edges from papers <= T to shell papers (Thesis B kept these; the snapshot dropped them)
    shell_ids = {p["id"] for p in shell}
    c_src, c_dst = [], []
    for p in papers:
        if p["year"] > T or p["id"] not in paper_gpos:
            continue
        s = existing_local[paper_gpos[p["id"]]]
        for ref in p["references"]:
            if ref in shell_ids:
                c_src.append(s)
                c_dst.append(existing_local[paper_gpos[ref]])
    c = data["paper", "cites", "paper"].edge_index
    c_new = torch.tensor([c_src, c_dst], dtype=torch.long).reshape(2, -1)
    data["paper", "cites", "paper"].edge_index = torch.cat([c, c_new], dim=1)

    info = {"shell_papers": n_shell, "shell_authors_added": len(new_authors), "shell_writes_edges": len(w_src),
            "cites_edges_into_shell": len(c_src), "n_papers": int(data["paper"].x.size(0)), "n_authors": int(data["author"].num_nodes)}
    return data, info
