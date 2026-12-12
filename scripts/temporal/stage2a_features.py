"""
Stage 2a features concatenated onto paper.x for GNN runs.

Columns (full block, in order):
  log1p_core_in_deg_T
  delta_core_in_deg_T          deg(T) - deg(T-1); NaN when the paper is absent at T-1
  delta_core_in_deg_missing    1 when absent at T-1, else 0
  + T-limited author aggregates from tabular_probe.author_block (snapshot T only)
  + auth_missing               1 when any author aggregate is NaN

Protocol (docs/GROUND_RULES.md i–k):
  * heavy-tailed counts get log1p first
  * every added column is standardised with train-cohort mean/std only
  * NaN → explicit fill (0 after standardisation prep) with indicator columns
  * after scaling, absolute values must not exceed 20
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch
from torch_geometric.data import HeteroData

from scripts.temporal.tabular_probe import AUTHOR_NAMES, author_block

Mode = Literal["full", "zeros", "noise", "log_deg", "delta", "author"]

STAGE2A_CORE = ["log1p_core_in_deg_T", "delta_core_in_deg_T", "delta_core_in_deg_missing"]
STAGE2A_NAMES = STAGE2A_CORE + AUTHOR_NAMES + ["auth_missing"]
LOG1P_AUTHOR = {
    "auth_n_papers_mean",
    "auth_n_papers_max",
    "auth_cites_mean",
    "auth_cites_max",
    "auth_core_indeg_mean",
    "auth_n_coauthors_mean",
}
ABS_SCALE_CAP = 20.0


def _deg_by_global(data: HeteroData) -> dict[int, float]:
    g = data["paper"].global_idx.numpy()
    d = data["paper"].core_in_deg_T.numpy().astype(np.float64)
    return {int(gi): float(di) for gi, di in zip(g, d)}


def build_stage2a_matrix(data_T: HeteroData, data_Tm1: HeteroData, feature_names: list[str]) -> tuple[np.ndarray, list[str]]:
    """Raw matrix (n_papers_T, n_features) with NaNs where undefined. No standardisation."""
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
    auth = author_block(data_T, count_col).astype(np.float64)
    auth_missing = np.isnan(auth).any(axis=1).astype(np.float64)
    X = np.column_stack([log_deg, delta, missing, auth, auth_missing])
    return X, list(STAGE2A_NAMES)


def _select_columns(X: np.ndarray, names: list[str], mode: Mode) -> tuple[np.ndarray, list[str]]:
    if mode == "full":
        return X, names
    if mode == "zeros":
        return np.zeros_like(X), [f"zero_{n}" for n in names]
    if mode == "noise":
        # one standard-normal column (caller seeds numpy)
        return np.random.randn(X.shape[0], 1).astype(np.float64), ["random_noise"]
    if mode == "log_deg":
        idx = [names.index("log1p_core_in_deg_T")]
        return X[:, idx], [names[i] for i in idx]
    if mode == "delta":
        idx = [names.index("delta_core_in_deg_T"), names.index("delta_core_in_deg_missing")]
        return X[:, idx], [names[i] for i in idx]
    if mode == "author":
        idx = [names.index(n) for n in AUTHOR_NAMES] + [names.index("auth_missing")]
        return X[:, idx], [names[i] for i in idx]
    raise ValueError(mode)


def prepare_stage2a_block(
    X_raw: np.ndarray,
    names: list[str],
    train_mask: np.ndarray,
    mode: Mode = "full",
    *,
    seed: int | None = None,
) -> tuple[np.ndarray, list[str], dict]:
    """
    log1p heavy-tailed counts, train-cohort standardise, NaN fill with indicator already present.
    Returns (X_scaled float64, names, stats dict).
    """
    if seed is not None:
        np.random.seed(seed)
    X, names = _select_columns(X_raw, names, mode)
    if mode == "zeros":
        return X.astype(np.float64), names, {"mode": mode, "standardised": False}

    X = X.astype(np.float64).copy()
    # log1p heavy-tailed author counts (delta stays raw until scale; log_deg already log1p)
    for j, n in enumerate(names):
        if n in LOG1P_AUTHOR:
            # only transform finite non-negative values
            m = np.isfinite(X[:, j])
            X[m, j] = np.log1p(np.clip(X[m, j], 0, None))

    stats: dict = {"mode": mode, "standardised": True, "columns": {}}
    train = train_mask.astype(bool)
    out = np.zeros_like(X)
    for j, n in enumerate(names):
        col = X[:, j]
        miss = ~np.isfinite(col)
        # fill NaN with 0 before computing train moments on observed rows
        observed = train & ~miss
        if observed.sum() < 2 or (not miss.all() and np.nanstd(col[observed]) < 1e-12):
            mu, sigma = 0.0, 1.0
        else:
            mu = float(np.mean(col[observed]))
            sigma = float(np.std(col[observed]))
            if sigma < 1e-12:
                sigma = 1.0
        filled = np.where(miss, mu, col)  # impute missing with train mean before z-score
        z = (filled - mu) / sigma
        # missing rows: after using mu, z=0; indicators keep the signal
        if n.endswith("_missing") or n == "auth_missing":
            # keep binary indicators as z-scored 0/1
            pass
        z = np.clip(z, -ABS_SCALE_CAP, ABS_SCALE_CAP)
        out[:, j] = z
        stats["columns"][n] = {
            "train_mean": mu,
            "train_std": sigma,
            "train_nan_share": float(miss[train].mean()) if train.any() else 0.0,
            "max_abs_after_scale": float(np.max(np.abs(z))),
        }
    max_abs = float(np.max(np.abs(out))) if out.size else 0.0
    stats["max_abs_after_scale"] = max_abs
    stats["clipped_to"] = ABS_SCALE_CAP
    if max_abs > ABS_SCALE_CAP + 1e-6:
        raise ValueError(f"scaled Stage 2a feature exceeds |{ABS_SCALE_CAP}| after clip: max_abs={max_abs}")
    return out, names, stats


def apply_stage2a_features(
    data_T: HeteroData,
    data_Tm1: HeteroData,
    feature_names: list[str],
    train_mask: torch.Tensor | np.ndarray | None = None,
    mode: Mode = "full",
    seed: int | None = None,
) -> tuple[list[str], dict]:
    """Concatenate prepared Stage 2a columns onto data_T['paper'].x (in place)."""
    X_raw, raw_names = build_stage2a_matrix(data_T, data_Tm1, feature_names)
    if train_mask is None:
        if hasattr(data_T["paper"], "train_mask"):
            tm = data_T["paper"].train_mask
            train_mask = tm.cpu().numpy() if torch.is_tensor(tm) else np.asarray(tm)
        else:
            train_mask = np.ones(X_raw.shape[0], dtype=bool)
    elif torch.is_tensor(train_mask):
        train_mask = train_mask.cpu().numpy()

    X, names, stats = prepare_stage2a_block(X_raw, raw_names, np.asarray(train_mask), mode=mode, seed=seed)
    extra = torch.from_numpy(X.astype(np.float32))
    data_T["paper"].x = torch.cat([data_T["paper"].x, extra.to(data_T["paper"].x.device)], dim=1)
    return list(feature_names) + names, stats
