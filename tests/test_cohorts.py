"""Cohort masks for slice 4. The tuning slice and the mature holdout must stay out of the loss and out of the age-lookup fit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.temporal import cohorts, snapshots as snap

ROOT = Path(__file__).resolve().parent.parent
CFG = ROOT / "configs" / "cdchgn_style" / "stage1.yaml"


def test_sample_is_a_function_of_the_sorted_ids_and_the_seed():
    ids = [f"p{i}" for i in range(100)]
    a = cohorts._sample(list(reversed(ids)), 0.15, 18212)
    b = cohorts._sample(ids, 0.15, 18212)
    c = cohorts._sample(ids, 0.15, 18213)
    assert a == b and a != c
    assert len(a) == 15
    assert a == sorted(a)


def test_track_a_and_mature_masks_are_disjoint_and_lookup_excludes_them():
    cfg = snap.load_config(CFG)
    if not snap.snapshot_dir(cfg, 2024).joinpath("graph.pt").is_file():
        pytest.skip("snapshot 2024 not built")
    gidx = snap.load_global_index(cfg)
    timeline = json.loads(cfg["data"]["timeline"].read_text())
    data, sc = snap.load_snapshot(cfg, 2024)
    y_before = data["paper"].y.clone()
    info = cohorts.apply_cohort(data, sc, gidx, "track_a_mature", cfg["cohorts"], ROOT)
    train, tune, val = data["paper"].train_mask, data["paper"].tune_mask, data["paper"].val_mask
    assert not (train & tune).any() and not (train & val).any() and not (tune & val).any()
    years = data["paper"].year
    assert set(torch.unique(years[val]).tolist()) <= {2018, 2019, 2020, 2021}
    assert not (train & (years > 2022)).any()
    assert not ((years >= 2023) & (train | tune | val)).any()
    # 15% of eligible, fixed seed
    assert info["holdout"]["n_holdout"] == int(round(0.15 * info["holdout"]["n_eligible"]))
    assert info["n_tune"] == int(round(0.10 * (info["n_train"] + info["n_tune"])))

    names = sc["feature_names"]
    j_age, j_look = names.index("paper_age_years"), names.index("expected_growth_for_age")
    ages = data["paper"].x[:, j_age].round().long()
    y = data["paper"].y
    fit = train & ~torch.isnan(y)
    for a in torch.unique(ages[fit]).tolist():
        m = fit & (ages == a)
        assert torch.allclose(data["paper"].x[ages == a, j_look], y[m].mean().expand(int((ages == a).sum())))
    # holdout and tuning rows do not move the mean: dropping them changes nothing about the stored value
    leaked = (tune | val) & ~torch.isnan(y)
    assert leaked.sum() > 0 and not (fit & leaked).any()

    # label on the holdout is the 2025 timeline bucket, unchanged by the cohort
    pids = np.array(gidx["paper_ids"], dtype=object)[data["paper"].global_idx.numpy()]
    for i in torch.where(val)[0].tolist()[::50]:
        assert y_before[i].item() == snap.year_count(timeline, str(pids[i]), 2025)
    # resolved id list matches the mask and the config seed
    hold = json.loads((ROOT / info["holdout"]["file"]).read_text())
    assert hold["seed"] == cfg["cohorts"]["track_a_mature"]["holdout_seed"]
    assert hold["sha256_16"] == info["holdout"]["sha256_16"]
    assert set(hold["paper_ids"]) == set(pids[val.numpy()])
