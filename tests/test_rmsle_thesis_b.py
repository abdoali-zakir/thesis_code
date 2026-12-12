"""
Reproduce the Thesis B RMSLE figures with the copied CDCHGN definition.

Known values (log1p RMSLE over all validation rows, predictions clipped at 0):
  baseline  models/predictions_vs_actual.csv      predicted_growth_stageC  0.525
  GraphSAGE models/gnn_predictions_vs_actual.csv  predicted_growth_gnn     0.512

Tolerance is 0.001 absolute, matching the rounded figures that were reported.
If this test fails, the metric definition or the row subset has drifted from
the saved CSVs. Reconcile that before reporting any new result (docs/cdchgn_plan.md,
"Metrics and buckets in weeks 1-2").
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scripts.temporal.metrics import (
    THESIS_B_CSVS,
    mean_absolute_log_error,
    root_mean_squared_log_error,
    score_csv,
)

EXPECTED_RMSLE = {"baseline_stageBC": 0.525, "gnn": 0.512}
TOL = 0.001
EXPECTED_ROWS = 12_885  # Track A validation cohort (publication year 2023 or 2024)


@pytest.mark.parametrize("model", sorted(EXPECTED_RMSLE))
def test_rmsle_reproduces_thesis_b(model: str) -> None:
    csv_path, pred_col = THESIS_B_CSVS[model]
    if not Path(csv_path).is_file():
        pytest.skip(f"{csv_path} not present")
    r = score_csv(Path(csv_path), pred_col)
    assert r["n_dropped_nan"] == 0, f"{model}: {r['n_dropped_nan']} NaN rows were dropped"
    assert r["n"] == EXPECTED_ROWS, f"{model}: scored {r['n']} rows, expected {EXPECTED_ROWS}"
    diff = r["rmsle"] - EXPECTED_RMSLE[model]
    assert abs(diff) <= TOL, (
        f"{model}: RMSLE {r['rmsle']:.4f} vs expected {EXPECTED_RMSLE[model]:.3f} "
        f"(diff {diff:+.4f}, tol {TOL}). Reconcile metric or subset before reporting."
    )


def test_same_validation_ids() -> None:
    import pandas as pd

    b_path, _ = THESIS_B_CSVS["baseline_stageBC"]
    g_path, _ = THESIS_B_CSVS["gnn"]
    if not (Path(b_path).is_file() and Path(g_path).is_file()):
        pytest.skip("Thesis B CSVs not present")
    b = pd.read_csv(b_path, usecols=["paper_id", "actual_growth"])
    g = pd.read_csv(g_path, usecols=["paper_id", "actual_growth"])
    assert len(b) == len(g) == EXPECTED_ROWS
    assert set(b.paper_id) == set(g.paper_id), "baseline and GNN score different ids"
    m = b.merge(g, on="paper_id", suffixes=("_b", "_g"))
    assert (m.actual_growth_b == m.actual_growth_g).all(), "labels differ between CSVs"


def test_definition_matches_cdchgn_formula() -> None:
    rng = np.random.default_rng(0)
    pred = rng.uniform(0, 50, size=1000)
    true = rng.integers(0, 50, size=1000).astype(float)
    # Verbatim CDCHGN formulas (DGNI/DGNI.py lines 356-360) with no clipping.
    ref_male = np.mean(np.abs(np.log1p(pred) - np.log1p(true)))
    ref_rmsle = np.sqrt(np.mean((np.log1p(pred) - np.log1p(true)) ** 2))
    assert mean_absolute_log_error(pred, true) == pytest.approx(ref_male, abs=1e-12)
    assert root_mean_squared_log_error(pred, true) == pytest.approx(ref_rmsle, abs=1e-12)


def test_negative_predictions_are_clipped_not_nan() -> None:
    v = root_mean_squared_log_error([-3.0, -0.5], [0.0, 0.0])
    assert v == 0.0
    assert not np.isnan(mean_absolute_log_error([-1.0], [2.0]))
