"""
Leakage tests for Stage 2a GNN features: the T-1 half of the degree delta must come only from
snapshot T-1. Author aggregates and log1p(degree) use snapshot T only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.temporal import snapshots as snap
from scripts.temporal.stage2a_features import STAGE2A_NAMES, build_stage2a_matrix

ROOT = Path(__file__).resolve().parent.parent
CFG_PATH = ROOT / "configs" / "cdchgn_style" / "stage1.yaml"
T = 2024
Tm1 = 2023


@pytest.fixture(scope="module")
def cfg():
    if not CFG_PATH.is_file():
        pytest.skip("stage1.yaml missing")
    c = snap.load_config(CFG_PATH)
    if not (c["snapshots"]["out_dir"] / str(T) / "graph.pt").is_file():
        pytest.skip("snapshot 2024 missing")
    if not (c["snapshots"]["out_dir"] / str(Tm1) / "graph.pt").is_file():
        pytest.skip("snapshot 2023 missing")
    return c


@pytest.fixture(scope="module")
def snaps(cfg):
    data_T, sc_T = snap.load_snapshot(cfg, T)
    data_Tm1, sc_Tm1 = snap.load_snapshot(cfg, Tm1)
    return data_T, sc_T, data_Tm1, sc_Tm1


def test_delta_matches_t_minus_1_core_in_deg(snaps):
    data_T, sc_T, data_Tm1, _ = snaps
    X, names = build_stage2a_matrix(data_T, data_Tm1, sc_T["feature_names"])
    assert names == STAGE2A_NAMES
    i_delta = names.index("delta_core_in_deg_T")
    i_miss = names.index("delta_core_in_deg_missing")
    deg_T = data_T["paper"].core_in_deg_T.numpy().astype(np.float64)
    prev = {int(g): float(d) for g, d in zip(data_Tm1["paper"].global_idx.tolist(),
                                             data_Tm1["paper"].core_in_deg_T.tolist())}
    for i, g in enumerate(data_T["paper"].global_idx.tolist()):
        if int(g) in prev:
            assert X[i, i_miss] == 0.0
            assert abs(X[i, i_delta] - (deg_T[i] - prev[int(g)])) < 1e-9
        else:
            assert X[i, i_miss] == 1.0
            assert np.isnan(X[i, i_delta])


def test_t_minus_1_degree_unaffected_by_mutating_T(snaps):
    """Changing snapshot-T degrees must not change which T-1 values enter the delta."""
    data_T, sc_T, data_Tm1, _ = snaps
    X0, names = build_stage2a_matrix(data_T, data_Tm1, sc_T["feature_names"])
    i_miss = names.index("delta_core_in_deg_missing")
    # Mutate T degrees (clone)
    data_T2 = data_T.clone()
    data_T2["paper"].core_in_deg_T = data_T2["paper"].core_in_deg_T + 5
    X1, _ = build_stage2a_matrix(data_T2, data_Tm1, sc_T["feature_names"])
    # Missing mask identical (membership at T-1 unchanged)
    assert np.array_equal(X0[:, i_miss], X1[:, i_miss])
    # For non-missing rows, delta shifts by exactly +5 (only deg_T changed)
    i_delta = names.index("delta_core_in_deg_T")
    m = X0[:, i_miss] == 0
    assert np.allclose(X1[m, i_delta] - X0[m, i_delta], 5.0)


def test_mutating_Tm1_changes_only_delta_not_log_or_author(snaps):
    data_T, sc_T, data_Tm1, _ = snaps
    X0, names = build_stage2a_matrix(data_T, data_Tm1, sc_T["feature_names"])
    data_prev = data_Tm1.clone()
    data_prev["paper"].core_in_deg_T = data_prev["paper"].core_in_deg_T + 3
    X1, _ = build_stage2a_matrix(data_T, data_prev, sc_T["feature_names"])
    i_log = names.index("log1p_core_in_deg_T")
    i_delta = names.index("delta_core_in_deg_T")
    i_miss = names.index("delta_core_in_deg_missing")
    assert np.allclose(X0[:, i_log], X1[:, i_log])
    # author cols (index 3+) unchanged
    assert np.allclose(np.nan_to_num(X0[:, 3:]), np.nan_to_num(X1[:, 3:]), equal_nan=True)
    m = X0[:, i_miss] == 0
    assert np.allclose(X0[m, i_delta] - X1[m, i_delta], 3.0)


def test_apply_fills_nan_for_gnn(snaps, cfg):
    from scripts.temporal.stage2a_features import apply_stage2a_features

    data_T, sc_T, data_Tm1, _ = snaps
    data = data_T.clone()
    names = apply_stage2a_features(data, data_Tm1, sc_T["feature_names"])
    assert data["paper"].x.size(1) == len(sc_T["feature_names"]) + len(STAGE2A_NAMES)
    assert not torch.isnan(data["paper"].x).any()
    assert names[-len(STAGE2A_NAMES):] == STAGE2A_NAMES
