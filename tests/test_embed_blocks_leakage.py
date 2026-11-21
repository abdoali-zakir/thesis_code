"""
Leakage tests for embed / cluster blocks (docs/GROUND_RULES.md i–k).

- Clusterers and PCA fit on train-cohort ids only.
- Trajectory never reads citation years > origin T.
- Zero-column control width matches the real block.
- After scaling, |z| ≤ 20.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.temporal.embed_blocks import (
    ABS_SCALE_CAP,
    KEYWORD_KS,
    TITLE_PCA_DIM,
    TRAJ_KS,
    EMB_DIM,
    block_width,
    build_block,
    build_keyword_block,
    build_title_abs_block,
    build_trajectory_block,
    trajectory_matrix,
)

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def tiny():
    rng = np.random.RandomState(0)
    ids = [f"p{i}" for i in range(120)]
    years = [2018 + (i % 5) for i in range(120)]
    origin = 2024
    # fake MiniLM-sized embeddings
    emb = {i: rng.randn(32).astype(np.float32) for i in ids}
    timeline = {}
    for i, y in zip(ids, years):
        timeline[i] = {str(t): int(rng.randint(0, 5)) for t in range(y, origin + 3)}  # includes > origin
    train_mask = np.array([True] * 80 + [False] * 40)
    return {
        "ids": ids, "years": years, "origin": origin, "emb": emb,
        "timeline": timeline, "train_mask": train_mask,
    }


def test_zero_widths_match_real_blocks():
    assert block_width("zeros_keyword") == block_width("keyword") == len(KEYWORD_KS) * EMB_DIM
    assert block_width("zeros_trajectory") == block_width("trajectory") == len(TRAJ_KS) * EMB_DIM
    assert block_width("zeros_both") == block_width("both")
    assert block_width("zeros_title_abs") == block_width("title_abs") == TITLE_PCA_DIM


def test_trajectory_ignores_years_after_origin(tiny):
    ids, years, origin = tiny["ids"], tiny["years"], tiny["origin"]
    X0 = trajectory_matrix(tiny["timeline"], ids, years, origin)
    # mutate post-origin years heavily
    tl2 = copy.deepcopy(tiny["timeline"])
    for pid in ids:
        for t in range(origin + 1, origin + 5):
            tl2[pid][str(t)] = 9999
    X1 = trajectory_matrix(tl2, ids, years, origin)
    assert np.allclose(X0, X1)


def test_keyword_clusterer_insensitive_to_val_embeddings(tiny):
    """Changing validation-row embeddings must not change train-row cluster features."""
    ids, train_mask, emb = tiny["ids"], tiny["train_mask"], tiny["emb"]
    X0, names, _ = build_keyword_block(emb, ids, train_mask, seed=0)
    emb2 = {k: v.copy() for k, v in emb.items()}
    for i, keep in enumerate(train_mask):
        if not keep:
            emb2[ids[i]] = emb2[ids[i]] + 10.0
    X1, _, _ = build_keyword_block(emb2, ids, train_mask, seed=0)
    tr = train_mask.astype(bool)
    assert np.allclose(X0[tr], X1[tr], atol=1e-6)
    # validation rows may change
    assert names and X0.shape[1] == len(KEYWORD_KS) * EMB_DIM


def test_title_pca_fit_on_train_only(tiny):
    ids, train_mask, emb = tiny["ids"], tiny["train_mask"], tiny["emb"]
    X0, _, stats0 = build_title_abs_block(emb, ids, train_mask, pca_dim=8, seed=0)
    emb2 = {k: v.copy() for k, v in emb.items()}
    for i, keep in enumerate(train_mask):
        if not keep:
            emb2[ids[i]] = emb2[ids[i]] + 5.0
    X1, _, _ = build_title_abs_block(emb2, ids, train_mask, pca_dim=8, seed=0)
    tr = train_mask.astype(bool)
    assert np.allclose(X0[tr], X1[tr], atol=1e-5)
    assert stats0["max_abs_after_scale"] <= ABS_SCALE_CAP + 1e-6


def test_trajectory_cluster_train_stable(tiny):
    ids, years, origin = tiny["ids"], tiny["years"], tiny["origin"]
    train_mask = tiny["train_mask"]
    X0, _, _ = build_trajectory_block(tiny["timeline"], ids, years, origin, train_mask, seed=0)
    tl2 = copy.deepcopy(tiny["timeline"])
    for i, keep in enumerate(train_mask):
        if not keep:
            for t in range(years[i], origin + 1):
                tl2[ids[i]][str(t)] = 100
    X1, _, _ = build_trajectory_block(tl2, ids, years, origin, train_mask, seed=0)
    tr = train_mask.astype(bool)
    assert np.allclose(X0[tr], X1[tr], atol=1e-5)


def test_scaled_abs_cap_and_zeros(tiny):
    ids, train_mask, emb = tiny["ids"], tiny["train_mask"], tiny["emb"]
    X, names, stats = build_keyword_block(emb, ids, train_mask, seed=0)
    assert stats["max_abs_after_scale"] <= ABS_SCALE_CAP + 1e-6
    Z, znames, zstats = build_block(
        "zeros_keyword",
        ids=ids, years=tiny["years"], train_mask=train_mask,
        origin=tiny["origin"], kw_emb=emb, seed=0,
    )
    assert Z.shape == X.shape
    assert np.allclose(Z, 0.0)
    assert zstats.get("standardised") is False


def test_both_width(tiny):
    X, names, _ = build_block(
        "both",
        ids=tiny["ids"], years=tiny["years"], train_mask=tiny["train_mask"],
        origin=tiny["origin"], timeline=tiny["timeline"], kw_emb=tiny["emb"], seed=0,
    )
    assert X.shape[1] == block_width("both") == len(names)
