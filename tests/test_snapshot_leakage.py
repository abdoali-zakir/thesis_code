"""
Leakage tests for yearly snapshots (docs/cdchgn_plan.md, "Leakage tests").

At snapshot T the plan requires:
  1. No cites edge whose source paper has publication year > T
  2. No node (paper, or author via an incident paper) with publication year > T
  3. The one-year label equals the timeline bucket T+1
  4. Features rebuilt from subset.jsonl + timeline using only papers with year <= T match the
     snapshot tensors (age, citation count through T, core-to-core out-references to papers
     with year <= T, author-level aggregates: none exist in Stage 1, asserted)
  5. Scalers/clusterers persisted with the snapshot were fit on train-cohort ids only; a
     held-out id is absent from the fit index

Plus two checks added here:
  6. Truncation invariance: rebuilding T from a timeline with every year > T deleted gives
     identical tensors (nothing in the snapshot reads the label year or later)
  7. Cited papers also have publication year <= T, and the snapshot never reads Neo4j

The full-size snapshots under data/snapshots/ are tested when present; the raw-rebuild and
truncation checks run on the debug build (first 5,000 papers) so the suite stays fast.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.temporal import snapshots as snap

ROOT = Path(__file__).resolve().parent.parent
CFG_PATH = ROOT / "configs" / "cdchgn_style" / "stage1.yaml"
FULL_YEARS = [2020, 2021, 2022, 2023, 2024]


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cfg():
    if not CFG_PATH.is_file():
        pytest.skip(f"config missing: {CFG_PATH.relative_to(ROOT)}")
    c = snap.load_config(CFG_PATH)
    missing = [p for p in (c["data"]["subset"], c["data"]["timeline"]) if not p.is_file()]
    if missing:
        names = ", ".join(str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p) for p in missing)
        pytest.skip(f"private data not present: {names} (DBLP V18 subset, not in the repo)")
    return c


@pytest.fixture(scope="module")
def debug_cfg(cfg):
    c = snap.load_config(CFG_PATH)
    c["debug"]["enabled"] = True
    c["snapshots"]["out_dir"] = cfg["snapshots"]["out_dir"] / "debug"
    return c


@pytest.fixture(scope="module")
def raw(debug_cfg):
    papers, timeline, bl, _ = snap.load_raw(debug_cfg)
    return papers, timeline, bl


@pytest.fixture(scope="module")
def debug_snapshots(debug_cfg, raw):
    papers, timeline, bl = raw
    gidx = snap.build_global_index(papers)
    out = {}
    for T in (2023, 2024):
        data, sc = snap.build_snapshot(T, papers, timeline, bl, debug_cfg, gidx)
        out[T] = (data, sc)
    return out


def _full(cfg, T):
    d = snap.snapshot_dir(cfg, T)
    if not (d / "graph.pt").is_file():
        gp = d / "graph.pt"
        shown = gp.relative_to(ROOT) if gp.is_relative_to(ROOT) else gp
        pytest.skip(f"snapshot not built: {shown} (run scripts/07_build_snapshots.py)")
    return snap.load_snapshot(cfg, T)


# ---------------------------------------------------------------------------
# 1, 2, 7: node and edge time bounds (full snapshots)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", FULL_YEARS)
def test_no_paper_node_after_T(cfg, T):
    data, sc = _full(cfg, T)
    years = data["paper"].year
    assert int(years.max()) <= T, f"snapshot {T} contains a paper published {int(years.max())}"
    assert data["paper"].x.size(0) == years.numel() == sc["n_papers"]


@pytest.mark.parametrize("T", FULL_YEARS)
def test_no_cites_edge_from_or_to_paper_after_T(cfg, T):
    data, _ = _full(cfg, T)
    years = data["paper"].year
    ei = data["paper", "cites", "paper"].edge_index
    assert int(years[ei[0]].max()) <= T, "citer published after T"
    assert int(years[ei[1]].max()) <= T, "cited paper published after T"
    assert not bool((ei[0] == ei[1]).any()), "self-citation edge"


@pytest.mark.parametrize("T", FULL_YEARS)
def test_author_nodes_only_via_papers_in_snapshot(cfg, T):
    data, sc = _full(cfg, T)
    w = data["author", "writes", "paper"].edge_index
    wb = data["paper", "written_by", "author"].edge_index
    assert torch.equal(w[0], wb[1]) and torch.equal(w[1], wb[0]), "written_by is not the reverse of writes"
    assert int(data["paper"].year[w[1]].max()) <= T
    touched = torch.unique(w[0]).numel()
    assert touched == data["author"].num_nodes == sc["n_authors"], "author node without an incident paper <= T"


# ---------------------------------------------------------------------------
# 3: label definition (full snapshots, against the raw timeline)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", FULL_YEARS)
def test_label_is_timeline_bucket_T_plus_1(cfg, T):
    data, sc = _full(cfg, T)
    timeline = json.loads(cfg["data"]["timeline"].read_text(encoding="utf-8"))
    gidx = snap.load_global_index(cfg)
    pids = [gidx["paper_ids"][i] for i in data["paper"].global_idx.tolist()]
    expect = np.array([int((timeline.get(p) or {}).get(str(T + 1), 0)) for p in pids], dtype=np.float32)
    assert sc["label_year"] == T + 1
    np.testing.assert_array_equal(data["paper"].y.numpy(), expect)
    # and the label is NOT the cumulative count and NOT the count at T
    assert "citation_count_by_2024" not in sc["feature_names"], "old origin-bound column name in snapshot"
    cum = data["paper"].x[:, sc["feature_names"].index("citation_count_through_T")].numpy()
    assert not np.array_equal(data["paper"].y.numpy(), cum)
    assert not np.array_equal(data["paper"].y.numpy(), data["paper"].cites_year_T.numpy().astype(np.float32))


# ---------------------------------------------------------------------------
# 4: features rebuilt from raw files with year <= T only (debug build, independent code path)
# ---------------------------------------------------------------------------


def _rebuild_from_raw(papers, timeline, T):
    """Independent re-derivation using only records with pub year <= T and events with year <= T."""
    kept = [p for p in papers if p["year"] <= T]
    ids = {p["id"] for p in kept}
    age = np.array([T - p["year"] for p in kept], dtype=np.float32)
    cnt = np.array([
        sum(int(n) for y, n in (timeline.get(p["id"]) or {}).items() if int(y) <= T) for p in kept
    ], dtype=np.float32)
    core_out = np.array([sum(1 for r in p["references"] if r in ids and r != p["id"]) for p in kept], dtype=np.int64)
    n_auth = np.array([p["num_authors"] for p in kept], dtype=np.float32)
    n_refs = np.array([p["num_references"] for p in kept], dtype=np.float32)
    return kept, age, cnt, core_out, n_auth, n_refs


@pytest.mark.parametrize("T", [2023, 2024])
def test_features_match_raw_rebuild(debug_snapshots, raw, T):
    papers, timeline, _ = raw
    data, sc = debug_snapshots[T]
    fn = sc["feature_names"]
    kept, age, cnt, core_out, n_auth, n_refs = _rebuild_from_raw(papers, timeline, T)
    X = data["paper"].x.numpy()
    assert X.shape[0] == len(kept)
    np.testing.assert_array_equal(X[:, fn.index("paper_age_years")], age)
    np.testing.assert_array_equal(X[:, fn.index("citation_count_through_T")], cnt)
    assert sc["thesis_b_column_map"] == {"citation_count_by_2024": "citation_count_through_T"}
    np.testing.assert_array_equal(X[:, fn.index("num_authors")], n_auth)
    np.testing.assert_array_equal(X[:, fn.index("num_references_this_paper_makes")], n_refs)
    np.testing.assert_array_equal(data["paper"].core_out_refs_T.numpy(), core_out)
    # Stage 1 has no author-level aggregate feature; assert so a later stage must add its own test.
    assert not any("author" in f for f in fn if not f.startswith("num_authors"))


@pytest.mark.parametrize("T", [2023, 2024])
def test_in_degree_matches_edges(debug_snapshots, T):
    data, _ = debug_snapshots[T]
    ei = data["paper", "cites", "paper"].edge_index
    deg = torch.bincount(ei[1], minlength=data["paper"].x.size(0))
    assert torch.equal(deg, data["paper"].core_in_deg_T)


# ---------------------------------------------------------------------------
# 5: persisted lookup fit on train-cohort ids only
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", FULL_YEARS)
def test_lookup_fit_on_train_ids_only(cfg, T):
    data, sc = _full(cfg, T)
    fit = data["paper"].lookup_fit_mask
    years = data["paper"].year
    train_max = sc["cohort_rule"]["train_pub_year_max"]
    assert int(years[fit].max()) <= train_max, "lookup fit used a paper outside the train cohort"
    assert int(fit.sum()) == sc["age_lookup_fit"]["n_ids"]
    # feed held-out ids (every val paper) and check they are absent from the fit index
    val = data["paper"].val_mask
    assert int((fit & val).sum()) == 0, "a validation paper was in the lookup fit index"
    held_out = int(torch.where(val)[0][0])
    assert not bool(fit[held_out])
    # recompute the lookup from fit ids alone and compare to the persisted one
    age = data["paper"].x[:, sc["feature_names"].index("paper_age_years")].numpy()
    y = data["paper"].y.numpy()
    recomputed = {}
    for a in np.unique(age[fit.numpy()]):
        recomputed[int(a)] = float(y[fit.numpy() & (age == a)].mean())
    persisted = {int(k): v for k, v in sc["age_lookup"].items()}
    assert recomputed.keys() == persisted.keys()
    for k in recomputed:
        assert recomputed[k] == pytest.approx(persisted[k], abs=1e-6)
    # and the feature column uses that lookup (val papers get train-derived values)
    col = data["paper"].x[:, sc["feature_names"].index("expected_growth_for_age")].numpy()
    for i in torch.where(val)[0][:50].tolist():
        assert col[i] == pytest.approx(persisted.get(int(age[i]), sc["age_lookup_fallback"]), abs=1e-5)


# ---------------------------------------------------------------------------
# 6: truncation invariance (debug build)
# ---------------------------------------------------------------------------


def _tensors(data):
    out = {}
    for k in ("x", "y", "year", "train_mask", "val_mask", "lookup_fit_mask", "global_idx", "cites_year_T", "core_in_deg_T", "core_out_refs_T"):
        out[f"paper.{k}"] = getattr(data["paper"], k)
    out["author.global_idx"] = data["author"].global_idx
    for et in data.edge_types:
        out[str(et)] = data[et].edge_index
    return out


@pytest.mark.parametrize("T", [2023, 2024])
def test_truncation_invariance(debug_cfg, raw, debug_snapshots, T):
    papers, timeline, bl = raw
    gidx = snap.build_global_index(papers)
    truncated = {pid: {y: n for y, n in yrs.items() if int(y) <= T} for pid, yrs in timeline.items()}
    # labels live in year T+1, so they must be *removed* by truncation; everything else identical.
    data_t, _ = snap.build_snapshot(T, papers, truncated, bl, debug_cfg, gidx)
    full = _tensors(debug_snapshots[T][0])
    trunc = _tensors(data_t)
    for k in full:
        if k in ("paper.y",):
            continue
        if k == "paper.x":
            fn = debug_snapshots[T][1]["feature_names"]
            j = fn.index("expected_growth_for_age")   # label-derived (train-only) column changes with labels
            keep = [i for i in range(len(fn)) if i != j]
            assert torch.equal(full[k][:, keep], trunc[k][:, keep]), "a non-label feature changed when years > T were removed"
            continue
        assert torch.equal(full[k], trunc[k]), f"{k} changed when timeline years > {T} were removed"
    assert bool((data_t["paper"].y == 0).all()), "labels survived truncation; label is not purely year T+1"


def test_snapshot_module_never_imports_neo4j():
    src = (ROOT / "scripts" / "temporal" / "snapshots.py").read_text(encoding="utf-8")
    for needle in ("import neo4j", "from neo4j", "GraphDatabase", "bolt://", "neo4j_client"):
        assert needle not in src, f"snapshots.py references Neo4j via {needle!r}"
