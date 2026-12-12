#!/usr/bin/env python3
"""
MALE and RMSLE, copied from CDCHGN.

Source (not modified, not imported): DGNI/DGNI.py in the CDCHGN code,
upstream https://github.com/GudonKing/DHGNN

    def mean_absolute_log_error(y_pred, y_true):            # line 356
        return np.mean(np.abs(np.log1p(y_pred) - np.log1p(y_true)))

    def root_mean_squared_log_error(y_pred, y_true):        # line 359
        return np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2))

Only one thing is added here: predictions are clipped at 0 before log1p so a
negative regression output cannot produce NaN. Targets are citation counts
and are never negative.

Usage as a script (scores the Thesis B CSVs):
  python scripts/temporal/metrics.py
  python scripts/temporal/metrics.py --csv models/predictions_vs_actual.csv --pred-col predicted_growth_stageC
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
MODEL_DIR = ROOT / "models"

# Thesis B CSVs and the prediction column each model is scored on.
# These are the same columns backend/data_store.py uses for the demo metrics.
THESIS_B_CSVS = {
    "baseline_stageBC": (MODEL_DIR / "predictions_vs_actual.csv", "predicted_growth_stageC"),
    "gnn": (MODEL_DIR / "gnn_predictions_vs_actual.csv", "predicted_growth_gnn"),
}


def _prep(y_pred, y_true) -> tuple[np.ndarray, np.ndarray]:
    y_pred = np.asarray(y_pred, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)
    if y_pred.shape != y_true.shape:
        raise ValueError(f"shape mismatch: pred {y_pred.shape} vs true {y_true.shape}")
    if y_pred.size == 0:
        raise ValueError("empty input")
    if np.isnan(y_pred).any() or np.isnan(y_true).any():
        raise ValueError("NaN in input; drop or fill before scoring")
    return np.clip(y_pred, 0.0, None), y_true


def mean_absolute_log_error(y_pred, y_true) -> float:
    """MALE = mean |log1p(pred) - log1p(true)|, pred clipped at 0."""
    p, t = _prep(y_pred, y_true)
    return float(np.mean(np.abs(np.log1p(p) - np.log1p(t))))


def root_mean_squared_log_error(y_pred, y_true) -> float:
    """RMSLE = sqrt(mean (log1p(pred) - log1p(true))^2), pred clipped at 0."""
    p, t = _prep(y_pred, y_true)
    return float(np.sqrt(np.mean((np.log1p(p) - np.log1p(t)) ** 2)))


# Short aliases used elsewhere in scripts/temporal.
male = mean_absolute_log_error
rmsle = root_mean_squared_log_error


def score_csv(csv_path: Path, pred_col: str, true_col: str = "actual_growth") -> dict:
    """Score one predictions CSV over all rows (no non-zero filter)."""
    import pandas as pd

    df = pd.read_csv(csv_path)
    if pred_col not in df.columns:
        raise KeyError(f"{csv_path}: no column {pred_col!r}; have {list(df.columns)}")
    pred = pd.to_numeric(df[pred_col], errors="coerce")
    true = pd.to_numeric(df[true_col], errors="coerce")
    keep = pred.notna() & true.notna()
    return {
        "csv": str(csv_path),
        "pred_col": pred_col,
        "n": int(keep.sum()),
        "n_dropped_nan": int((~keep).sum()),
        "male": mean_absolute_log_error(pred[keep].to_numpy(), true[keep].to_numpy()),
        "rmsle": root_mean_squared_log_error(pred[keep].to_numpy(), true[keep].to_numpy()),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", type=Path, help="score one CSV instead of the Thesis B pair")
    p.add_argument("--pred-col", type=str, default="predicted_growth_stageC")
    p.add_argument("--true-col", type=str, default="actual_growth")
    args = p.parse_args()

    jobs = (
        {"custom": (args.csv, args.pred_col)}
        if args.csv is not None
        else THESIS_B_CSVS
    )
    rc = 0
    print(f"{'model':<18} {'n':>6} {'MALE':>8} {'RMSLE':>8}  pred_col")
    for name, (path, col) in jobs.items():
        if not Path(path).is_file():
            print(f"{name:<18} missing: {path}", file=sys.stderr)
            rc = 1
            continue
        r = score_csv(Path(path), col, args.true_col)
        print(f"{name:<18} {r['n']:>6} {r['male']:>8.4f} {r['rmsle']:>8.4f}  {col}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
