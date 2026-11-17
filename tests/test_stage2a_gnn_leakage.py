"""
Leakage tests for Stage 2a GNN features: the T-1 half of the degree delta must come only from
snapshot T-1. Author aggregates and log1p(degree) use snapshot T only.

Also: train-cohort standardisation, |z|<=20, and zero-column control width.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.temporal import cohorts
from scripts.temporal import snapshots as snap
from scripts.temporal.stage2a_features import (
    ABS_SCALE_CAP,
    STAGE2A_NAMES,
    apply_stage2a_features,
    build_stage2a_matrix,
    prepare_stage2a_block,
)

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
    data_T, sc_T, data_Tm1, _ = snaps
    X0, names = build_stage2a_matrix(data_T, data_Tm1, sc_T["feature_names"])
    i_miss = names.index("delta_core_in_deg_missing")
    data_T2 = data_T.clone()
    data_T2["paper"].core_in_deg_T = data_T2["paper"].core_in_deg_T + 5
    X1, _ = build_stage2a_matrix(data_T2, data_Tm1, sc_T["feature_names"])
    assert np.array_equal(X0[:, i_miss], X1[:, i_miss])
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
    # author + auth_missing (from index 3) unchanged
    assert np.allclose(np.nan_to_num(X0[:, 3:]), np.nan_to_num(X1[:, 3:]), equal_nan=True)
    m = X0[:, i_miss] == 0
    assert np.allclose(X0[m, i_delta] - X1[m, i_delta], 3.0)


def test_apply_standardises_and_fills_nan(snaps, cfg):
    data_T, sc_T, data_Tm1, _ = snaps
    data = data_T.clone()
    gidx = snap.load_global_index(cfg)
    cohorts.apply_cohort(data, sc_T, gidx, "track_a", cfg["cohorts"], ROOT)
    names, stats = apply_stage2a_features(
        data, data_Tm1, sc_T["feature_names"], train_mask=data["paper"].train_mask, mode="full"
    )
    assert data["paper"].x.size(1) == len(sc_T["feature_names"]) + len(STAGE2A_NAMES)
    assert not torch.isnan(data["paper"].x).any()
    assert names[-len(STAGE2A_NAMES):] == STAGE2A_NAMES
    assert stats["standardised"] is True
    assert stats["max_abs_after_scale"] <= ABS_SCALE_CAP + 1e-6


def test_scaled_features_within_abs_20(snaps, cfg):
    data_T, sc_T, data_Tm1, _ = snaps
    gidx = snap.load_global_index(cfg)
    data = data_T.clone()
    cohorts.apply_cohort(data, sc_T, gidx, "track_a", cfg["cohorts"], ROOT)
    X_raw, names = build_stage2a_matrix(data, data_Tm1, sc_T["feature_names"])
    train = data["paper"].train_mask.numpy()
    X, _, stats = prepare_stage2a_block(X_raw, names, train, mode="full")
    assert np.max(np.abs(X)) <= ABS_SCALE_CAP + 1e-6
    assert stats["max_abs_after_scale"] <= ABS_SCALE_CAP + 1e-6


def test_zero_column_control_same_width(snaps, cfg):
    """Zero-filled block has the same width as the full Stage 2a block."""
    data_T, sc_T, data_Tm1, _ = snaps
    gidx = snap.load_global_index(cfg)
    data = data_T.clone()
    cohorts.apply_cohort(data, sc_T, gidx, "track_a", cfg["cohorts"], ROOT)
    base_dim = data["paper"].x.size(1)
    data_z = data.clone()
    names_z, stats_z = apply_stage2a_features(
        data_z, data_Tm1, sc_T["feature_names"], train_mask=data_z["paper"].train_mask, mode="zeros"
    )
    data_f = data.clone()
    names_f, _ = apply_stage2a_features(
        data_f, data_Tm1, sc_T["feature_names"], train_mask=data_f["paper"].train_mask, mode="full"
    )
    assert data_z["paper"].x.size(1) == data_f["paper"].x.size(1)
    assert data_z["paper"].x.size(1) - base_dim == len(STAGE2A_NAMES)
    extra = data_z["paper"].x[:, base_dim:]
    assert torch.all(extra == 0)
    assert stats_z["standardised"] is False
