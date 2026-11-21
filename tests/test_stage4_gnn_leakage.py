"""Leakage / cohort checks for Stage 4 Track B GNN data prep."""

from __future__ import annotations

import torch
from torch_geometric.data import HeteroData

from scripts.temporal.lag_features import year_count
from scripts.temporal.stage4_data import assert_fully_observed, sample_ids
from scripts.temporal.stage4_gnn import (
    apply_track_b_masks,
    attach_y_multi,
    decode_counts,
    refit_lookup_y1,
)


TB = {
    "train_max_pub_year": 2017,
    "eval_pub_years": [2018, 2019],
    "eval_origin": 2019,
    "tune_fraction": 0.5,
    "tune_seed": 20241,
}


def _toy_graph():
    """Four papers: A/B train-cohort, C/D eval-cohort."""
    data = HeteroData()
    data["paper"].x = torch.tensor(
        [
            [5.0, 1.0],  # age, expected placeholder
            [3.0, 1.0],
            [1.0, 1.0],
            [0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    data["paper"].year = torch.tensor([2014, 2016, 2018, 2019], dtype=torch.long)
    data["paper"].global_idx = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    data["paper", "cites", "paper"].edge_index = torch.tensor([[0], [1]], dtype=torch.long)
    gidx = {"paper_ids": ["A", "B", "C", "D"]}
    timeline = {
        "A": {str(y): 1 for y in range(2014, 2025)},
        "B": {str(y): 2 for y in range(2016, 2025)},
        "C": {str(y): 3 for y in range(2018, 2025)},
        "D": {str(y): 4 for y in range(2019, 2025)},
    }
    sc = {"feature_names": ["paper_age_years", "expected_growth_for_age"], "T": 2019}
    return data, gidx, timeline, sc


def test_fully_observed_origins():
    assert_fully_observed([2015, 2019], [1, 2, 3, 4, 5], 2024)


def test_y_multi_matches_timeline():
    data, gidx, timeline, sc = _toy_graph()
    attach_y_multi(data, gidx, timeline, 2019, [1, 2, 3, 4, 5])
    assert data["paper"].y_multi.shape == (4, 5)
    assert data["paper"].y_multi[0, 0].item() == year_count(timeline, "A", 2020)
    assert data["paper"].y_multi[2, 4].item() == year_count(timeline, "C", 2024)


def test_eval_never_in_train_masks():
    data, gidx, timeline, sc = _toy_graph()
    attach_y_multi(data, gidx, timeline, 2019, [1, 2, 3, 4, 5])
    train_ids = ["A", "B"]
    tune = set(sample_ids(train_ids, 0.5, 20241))
    apply_track_b_masks(data, gidx, TB, 2019, tune)
    pids = gidx["paper_ids"]
    train_pids = {pids[i] for i, m in enumerate(data["paper"].train_mask.tolist()) if m}
    tune_pids = {pids[i] for i, m in enumerate(data["paper"].tune_mask.tolist()) if m}
    val_pids = {pids[i] for i, m in enumerate(data["paper"].val_mask.tolist()) if m}
    assert val_pids == {"C", "D"}
    assert not (val_pids & train_pids) and not (val_pids & tune_pids)
    assert train_pids | tune_pids == {"A", "B"}


def test_lookup_fit_on_train_only():
    data, gidx, timeline, sc = _toy_graph()
    attach_y_multi(data, gidx, timeline, 2019, [1, 2, 3, 4, 5])
    tune = set(sample_ids(["A", "B"], 0.5, 20241))
    apply_track_b_masks(data, gidx, TB, 2019, tune)
    info = refit_lookup_y1(data, sc, data["paper"].train_mask)
    assert info["n_fit"] == int(data["paper"].train_mask.sum())
    assert info["n_fit"] >= 1


def test_no_val_mask_before_eval_origin():
    data, gidx, timeline, sc = _toy_graph()
    # only A,B exist conceptually at 2017 — keep all four nodes but year filter in masks
    attach_y_multi(data, gidx, timeline, 2017, [1, 2, 3, 4, 5])
    tune = set()
    apply_track_b_masks(data, gidx, TB, 2017, tune)
    assert int(data["paper"].val_mask.sum()) == 0


def test_decode_counts_nonnegative():
    x = torch.tensor([[-1.0, 0.0, 1.0]])
    y = decode_counts(x)
    assert (y >= 0).all()
    assert abs(y[0, 2].item() - (torch.e - 1)) < 1e-5
