"""
Cohort definitions on top of a snapshot (slice 4 of docs/cdchgn_plan.md).

A cohort turns the origin snapshot's node set into three disjoint masks:
  train_mask   rows that enter the loss
  tune_mask    fixed 10% slice carved out of the cohort's training papers; GNN checkpoints and the
               will_gain threshold are selected on it, never on the validation cohort
  val_mask     the papers that are scored

Cohorts
  track_a         Thesis B: train pub <= T-2, val pub in {T-1, T} (snapshot masks as built)
  track_a_mature  fixed random 15% of papers published 2018..2021 held out as validation; train is
                  every pub <= T-2 paper that is not held out. Papers published T-1 / T carry no mask.

Both the holdout and the tuning slice are drawn with numpy's default_rng from seeds stored in
configs/cdchgn_style/stage1.yaml over the SORTED list of eligible paper ids, so they are a pure
function of (config, snapshot). The resolved id lists are written to data/snapshots/cohorts/ and
their sha256 is recorded in every metrics.json so a run can be checked against the config.

`expected_growth_for_age` (Thesis B feature: mean T+1 label by paper age over the training rows) is
refit here on the effective train mask, so neither tuning-slice nor holdout labels enter a feature.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import HeteroData

LOOKUP_FEATURE = "expected_growth_for_age"
AGE_FEATURE = "paper_age_years"


def _ids_hash(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()[:16]


def _sample(ids: list[str], fraction: float, seed: int) -> list[str]:
    ids = sorted(ids)
    rng = np.random.default_rng(int(seed))
    k = int(round(fraction * len(ids)))
    pick = rng.choice(len(ids), size=k, replace=False)
    return sorted(ids[i] for i in pick)


def refit_lookup_feature(data: HeteroData, sc: dict, train_mask: torch.Tensor) -> dict:
    """Overwrite expected_growth_for_age with the mean label by age over train_mask rows only."""
    names = sc["feature_names"]
    j_look, j_age = names.index(LOOKUP_FEATURE), names.index(AGE_FEATURE)
    x, y = data["paper"].x, data["paper"].y
    ages = x[:, j_age].round().long()
    tm = train_mask & ~torch.isnan(y)
    fallback = float(y[tm].mean())
    lookup = {}
    for a in torch.unique(ages[tm]).tolist():
        lookup[int(a)] = float(y[tm & (ages == a)].mean())
    new = torch.full_like(x[:, j_look], fallback)
    for a, v in lookup.items():
        new[ages == a] = v
    data["paper"].x[:, j_look] = new
    return {"age_lookup": {str(k): v for k, v in sorted(lookup.items())}, "fallback": fallback, "n_fit": int(tm.sum())}


def apply_cohort(data: HeteroData, sc: dict, gidx: dict, cohort: str, ccfg: dict, root: Path) -> dict:
    """
    Set data["paper"].train_mask / tune_mask / val_mask in place for `cohort`, refit the lookup
    feature on the resulting train mask, write resolved id lists, return a description dict.
    """
    T = int(sc["T"])
    years = data["paper"].year
    pids = np.array(gidx["paper_ids"], dtype=object)[data["paper"].global_idx.cpu().numpy()]
    out_dir = root / ccfg["dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    info: dict = {"cohort": cohort, "T": T}

    if cohort == "track_a":
        train = data["paper"].train_mask.clone()
        val = data["paper"].val_mask.clone()
        info["rule"] = sc["cohort_rule"]
    elif cohort == "track_a_mature":
        mc = ccfg["track_a_mature"]
        hold_years = [int(v) for v in mc["holdout_pub_years"]]
        eligible = [str(p) for p, yr in zip(pids, years.tolist()) if yr in hold_years]
        holdout = _sample(eligible, float(mc["holdout_fraction"]), int(mc["holdout_seed"]))
        hold_set = set(holdout)
        is_hold = torch.tensor([str(p) in hold_set for p in pids], dtype=torch.bool)
        train = data["paper"].train_mask.clone() & ~is_hold
        val = is_hold
        hpath = out_dir / f"{cohort}_holdout_T{T}.json"
        hpath.write_text(json.dumps({"cohort": cohort, "T": T, "pub_years": hold_years, "fraction": mc["holdout_fraction"],
                                     "seed": mc["holdout_seed"], "n_eligible": len(eligible), "n_holdout": len(holdout),
                                     "sha256_16": _ids_hash(holdout), "paper_ids": holdout}, indent=1), encoding="utf-8")
        info["rule"] = {"holdout_pub_years": hold_years, "holdout_fraction": mc["holdout_fraction"], "holdout_seed": mc["holdout_seed"],
                        "train": f"pub <= {sc['cohort_rule']['train_pub_year_max']} minus holdout"}
        info["holdout"] = {"n_eligible": len(eligible), "n_holdout": len(holdout), "sha256_16": _ids_hash(holdout), "file": str(hpath.relative_to(root))}
    else:
        raise ValueError(f"unknown cohort {cohort}")

    # tuning slice: fixed fraction of the cohort's training papers
    tune_ids = _sample([str(p) for p, m in zip(pids, train.tolist()) if m], float(ccfg["tune_fraction"]), int(ccfg["tune_seed"]))
    tune_set = set(tune_ids)
    tune = torch.tensor([str(p) in tune_set for p in pids], dtype=torch.bool)
    train = train & ~tune
    tpath = out_dir / f"{cohort}_tune_T{T}.json"
    tpath.write_text(json.dumps({"cohort": cohort, "T": T, "fraction": ccfg["tune_fraction"], "seed": ccfg["tune_seed"],
                                 "n_tune": len(tune_ids), "sha256_16": _ids_hash(tune_ids), "paper_ids": tune_ids}, indent=1), encoding="utf-8")

    assert not (train & tune).any() and not (train & val).any() and not (tune & val).any()
    data["paper"].train_mask = train
    data["paper"].tune_mask = tune
    data["paper"].val_mask = val
    info["lookup_refit"] = refit_lookup_feature(data, sc, train)
    info["tune"] = {"fraction": ccfg["tune_fraction"], "seed": ccfg["tune_seed"], "n_tune": len(tune_ids),
                    "sha256_16": _ids_hash(tune_ids), "file": str(tpath.relative_to(root))}
    info["n_train"], info["n_tune"], info["n_val"] = int(train.sum()), int(tune.sum()), int(val.sum())
    info["val_by_pub_year"] = {int(k): int(v) for k, v in zip(*torch.unique(years[val], return_counts=True))}
    return info


def strata_for(cohort: str, T: int, data: HeteroData) -> dict[int, str]:
    """age -> stratum label. Track A keeps the Thesis B labels; the mature cohort is split by pub year."""
    if cohort == "track_a":
        return {0: f"age_1y (pub {T})", 1: f"age_2y (pub {T - 1})"}
    years = sorted(torch.unique(data["paper"].year[data["paper"].val_mask]).tolist())
    return {T - int(yv): f"pub {int(yv)}" for yv in years}
