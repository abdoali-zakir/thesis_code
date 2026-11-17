"""
Stage 2a features concatenated onto paper.x for GNN runs.

Columns (in order):
  log1p_core_in_deg_T
  delta_core_in_deg_T          deg(T) - deg(T-1); NaN when the paper is absent at T-1
  delta_core_in_deg_missing    1 when absent at T-1, else 0
  + T-limited author aggregates from tabular_probe.author_block (snapshot T only)

The T-1 degree used in the delta is taken only from snapshot T-1 tensors (global_idx alignment).
Before the GNN linear layer, NaNs are replaced with 0; the missing indicator carries the signal.
"""

from __future__ import annotations

import numpy as np
import torch
from torch_geometric.data import HeteroData

from scripts.temporal.tabular_probe import AUTHOR_NAMES, author_block

STAGE2A_NAMES = (
    ["log1p_core_in_deg_T", "delta_core_in_deg_T", "delta_core_in_deg_missing"] + AUTHOR_NAMES
)


def _deg_by_global(data: HeteroData) -> dict[int, float]:
    g = data["paper"].global_idx.numpy()
    d = data["paper"].core_in_deg_T.numpy().astype(np.float64)
    return {int(gi): float(di) for gi, di in zip(g, d)}


def build_stage2a_matrix(data_T: HeteroData, data_Tm1: HeteroData, feature_names: list[str]) -> tuple[np.ndarray, list[str]]:
    """Return (n_papers_T, n_features) float64 matrix with NaNs where delta is undefined."""
    fn = list(feature_names)
    count_name = "citation_count_through_T" if "citation_count_through_T" in fn else "citation_count_by_2024"
    X_tab = data_T["paper"].x.numpy().astype(np.float64)
    count_col = X_tab[:, fn.index(count_name)]

    deg_T = data_T["paper"].core_in_deg_T.numpy().astype(np.float64)
    deg_prev = _deg_by_global(data_Tm1)
    g_T = data_T["paper"].global_idx.numpy()

    delta = np.full_like(deg_T, np.nan)
    missing = np.ones_like(deg_T)
    for i, gi in enumerate(g_T):
        if int(gi) in deg_prev:
            delta[i] = deg_T[i] - deg_prev[int(gi)]
            missing[i] = 0.0

    log_deg = np.log1p(deg_T)
    auth = author_block(data_T, count_col)
    X = np.column_stack([log_deg, delta, missing, auth])
    return X, list(STAGE2A_NAMES)


def apply_stage2a_features(data_T: HeteroData, data_Tm1: HeteroData, feature_names: list[str]) -> list[str]:
    """Concatenate Stage 2a columns onto data_T['paper'].x (in place). NaN → 0 for the tensor."""
    X, names = build_stage2a_matrix(data_T, data_Tm1, feature_names)
    X_filled = np.nan_to_num(X, nan=0.0)
    extra = torch.from_numpy(X_filled.astype(np.float32))
    data_T["paper"].x = torch.cat([data_T["paper"].x, extra.to(data_T["paper"].x.device)], dim=1)
    return list(feature_names) + names
