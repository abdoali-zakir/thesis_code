"""Bucket tables aggregate MAE/RMSLE across seeds."""

import pandas as pd
import pytest

from scripts.temporal.buckets import across_seeds


def test_across_seeds_mean_and_std():
    df = pd.DataFrame({
        "seed": [0, 0, 1, 1],
        "pred": [1.0, 0.0, 3.0, 0.0],
        "actual_growth": [1.0, 0.0, 1.0, 0.0],
    })
    m = across_seeds(df)
    assert m["n"] == 2 and m["n_seeds"] == 2
    assert m["mae"] == pytest.approx(0.5)
    assert m["mae_std"] == pytest.approx(0.70710678118, rel=1e-6)
    assert m["mean_actual"] == pytest.approx(0.5)


def test_single_frame_has_zero_std():
    df = pd.DataFrame({"pred": [1.0, 0.0], "actual_growth": [1.0, 0.0]})
    m = across_seeds(df)
    assert m["n_seeds"] == 1 and m["mae_std"] == 0.0 and m["mae"] == 0.0


def test_seeds_must_cover_the_same_rows():
    df = pd.DataFrame({"seed": [0, 1, 1], "pred": [0, 0, 0], "actual_growth": [0, 0, 0]})
    with pytest.raises(ValueError):
        across_seeds(df)
