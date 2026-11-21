#!/usr/bin/env python3
"""Headline table and ablation record for the CDCHGN-style runs.

Reads trainer metrics (5-seed mean, std, paired acceptance) and the Thesis B CSVs.
Adds a paired-bootstrap 95% CI on seed-0 probabilities for the main comparisons.

Writes models/cdchgn_style/ablation.json (gitignored with the rest of models/) and a
tracked copy at docs/results/ablation.json so the demo page has static data, plus
docs/results/headline.md.

    ./venv/bin/python scripts/temporal/headline.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from scripts.temporal.metrics import root_mean_squared_log_error  # noqa: E402
from scripts.temporal.paired_bootstrap import fast_auc  # noqa: E402
from scripts.temporal.train import paired  # noqa: E402

OUT_JSON = ROOT / "models" / "cdchgn_style" / "ablation.json"
OUT_JSON_TRACKED = ROOT / "docs" / "results" / "ablation.json"
OUT_MD = ROOT / "docs" / "results" / "headline.md"
STYLE = ROOT / "models" / "cdchgn_style"
N_BOOT = 2000
BOOT_SEED = 0

# id, metrics path or None, csv, prob column, growth column, stage2a variant or ""
TRACK_A = [
    ("baseline_stageBC", None, ROOT / "models" / "predictions_vs_actual.csv", "predicted_prob_stageB", "predicted_growth_stageC", ""),
    ("gnn", None, ROOT / "models" / "gnn_predictions_vs_actual.csv", "predicted_prob_gnn", "predicted_growth_gnn", ""),
    ("lag_lightgbm", STYLE / "lag_lightgbm_metrics.json", STYLE / "lag_lightgbm_predictions.csv", "predicted_prob_lag", "predicted_growth_lag", ""),
    ("stage1_single_clean", STYLE / "stage1_single_clean" / "metrics.json", STYLE / "stage1_single_clean" / "predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("stage1_pooled", STYLE / "stage1_pooled" / "metrics.json", STYLE / "stage1_pooled" / "predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("stage1_concat", STYLE / "stage1_concat" / "metrics.json", STYLE / "stage1_concat" / "predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("stage3_recency", STYLE / "stage1_decay_alpha0.1" / "metrics.json", STYLE / "stage1_decay_alpha0.1" / "predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("gcn", STYLE / "stage1_gcn" / "metrics.json", STYLE / "stage1_gcn" / "predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("sage_cites", STYLE / "stage1_sage_cites" / "metrics.json", STYLE / "stage1_sage_cites" / "predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("stage2a_degree", STYLE / "stage2a_probe_metrics.json", STYLE / "stage2a_probe_degree_predictions.csv", "predicted_prob", "predicted_growth", "degree"),
    ("stage2a_single", STYLE / "stage1_stage2a_single" / "metrics.json", STYLE / "stage1_stage2a_single" / "predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("stage2a_sage_cites", STYLE / "stage1_stage2a_sage_cites" / "metrics.json", STYLE / "stage1_stage2a_sage_cites" / "predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("gat", STYLE / "stage1_gat" / "metrics.json", STYLE / "stage1_gat" / "predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("tabemb_keyword", STYLE / "tabemb_keyword_metrics.json", STYLE / "tabemb_keyword_predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("tabemb_trajectory", STYLE / "tabemb_trajectory_metrics.json", STYLE / "tabemb_trajectory_predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("tabemb_both", STYLE / "tabemb_both_metrics.json", STYLE / "tabemb_both_predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("tabemb_title_abs", STYLE / "tabemb_title_abs_metrics.json", STYLE / "tabemb_title_abs_predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("emb_kw_sage", STYLE / "stage1_emb_kw_sage" / "metrics.json", STYLE / "stage1_emb_kw_sage" / "predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("emb_traj_sage", STYLE / "stage1_emb_traj_sage" / "metrics.json", STYLE / "stage1_emb_traj_sage" / "predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("emb_both_sage", STYLE / "stage1_emb_both_sage" / "metrics.json", STYLE / "stage1_emb_both_sage" / "predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("emb_title_sage", STYLE / "stage1_emb_title_sage" / "metrics.json", STYLE / "stage1_emb_title_sage" / "predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("gat_recency_control", STYLE / "stage1_gat_recency_control" / "metrics.json", STYLE / "stage1_gat_recency_control" / "predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("gat_recency_alpha", STYLE / "stage1_gat_recency_alpha" / "metrics.json", STYLE / "stage1_gat_recency_alpha" / "predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("gat_recency_t2v", STYLE / "stage1_gat_recency_t2v" / "metrics.json", STYLE / "stage1_gat_recency_t2v" / "predictions.csv", "predicted_prob", "predicted_growth", ""),
]
MATURE = [
    ("lag_lightgbm", STYLE / "lag_lightgbm_mature_metrics.json", STYLE / "lag_lightgbm_mature_predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("stage1_single_clean", STYLE / "stage1_single_clean_mature" / "metrics.json", STYLE / "stage1_single_clean_mature" / "predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("stage1_pooled", STYLE / "stage1_pooled_mature" / "metrics.json", STYLE / "stage1_pooled_mature" / "predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("stage1_concat", STYLE / "stage1_concat_mature" / "metrics.json", STYLE / "stage1_concat_mature" / "predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("stage3_recency", STYLE / "stage1_decay_mature_alpha0.1" / "metrics.json", STYLE / "stage1_decay_mature_alpha0.1" / "predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("gcn", STYLE / "stage1_gcn_mature" / "metrics.json", STYLE / "stage1_gcn_mature" / "predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("sage_cites", STYLE / "stage1_sage_cites_mature" / "metrics.json", STYLE / "stage1_sage_cites_mature" / "predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("stage2a_single", STYLE / "stage1_stage2a_single_mature" / "metrics.json", STYLE / "stage1_stage2a_single_mature" / "predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("stage2a_sage_cites", STYLE / "stage1_stage2a_sage_cites_mature" / "metrics.json", STYLE / "stage1_stage2a_sage_cites_mature" / "predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("gat", STYLE / "stage1_gat_mature" / "metrics.json", STYLE / "stage1_gat_mature" / "predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("tabemb_keyword", STYLE / "tabemb_keyword_mature_metrics.json", STYLE / "tabemb_keyword_mature_predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("tabemb_trajectory", STYLE / "tabemb_trajectory_mature_metrics.json", STYLE / "tabemb_trajectory_mature_predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("tabemb_both", STYLE / "tabemb_both_mature_metrics.json", STYLE / "tabemb_both_mature_predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("tabemb_title_abs", STYLE / "tabemb_title_abs_mature_metrics.json", STYLE / "tabemb_title_abs_mature_predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("emb_kw_sage", STYLE / "stage1_emb_kw_sage_mature" / "metrics.json", STYLE / "stage1_emb_kw_sage_mature" / "predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("emb_traj_sage", STYLE / "stage1_emb_traj_sage_mature" / "metrics.json", STYLE / "stage1_emb_traj_sage_mature" / "predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("emb_both_sage", STYLE / "stage1_emb_both_sage_mature" / "metrics.json", STYLE / "stage1_emb_both_sage_mature" / "predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("emb_title_sage", STYLE / "stage1_emb_title_sage_mature" / "metrics.json", STYLE / "stage1_emb_title_sage_mature" / "predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("gat_recency_control", STYLE / "stage1_gat_recency_control_mature" / "metrics.json", STYLE / "stage1_gat_recency_control_mature" / "predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("gat_recency_alpha", STYLE / "stage1_gat_recency_alpha_mature" / "metrics.json", STYLE / "stage1_gat_recency_alpha_mature" / "predictions.csv", "predicted_prob", "predicted_growth", ""),
    ("gat_recency_t2v", STYLE / "stage1_gat_recency_t2v_mature" / "metrics.json", STYLE / "stage1_gat_recency_t2v_mature" / "predictions.csv", "predicted_prob", "predicted_growth", ""),
]
# (child, parent, role) — role tagged primary/exploratory before the run (GROUND_RULES (c)).
PAIRS = {
    "track_a": [
        ("lag_lightgbm", "gnn", "primary"),
        ("lag_lightgbm", "baseline_stageBC", "primary"),
        ("stage1_single_clean", "gnn", "primary"),
        ("stage1_pooled", "stage1_single_clean", "primary"),
        ("stage1_concat", "stage1_single_clean", "primary"),
        ("stage3_recency", "stage1_single_clean", "primary"),
        ("gcn", "stage1_single_clean", "primary"),
        ("sage_cites", "stage1_single_clean", "primary"),
        ("stage2a_degree", "lag_lightgbm", "exploratory"),
        ("stage2a_single", "stage1_single_clean", "primary"),
        ("stage2a_sage_cites", "sage_cites", "primary"),
        ("gat", "sage_cites", "primary"),
        ("gat", "gcn", "primary"),
        ("tabemb_keyword", "lag_lightgbm", "exploratory"),
        ("tabemb_trajectory", "lag_lightgbm", "exploratory"),
        ("tabemb_both", "lag_lightgbm", "exploratory"),
        ("tabemb_title_abs", "lag_lightgbm", "primary"),
        ("emb_kw_sage", "sage_cites", "primary"),
        ("emb_traj_sage", "sage_cites", "primary"),
        ("emb_both_sage", "sage_cites", "primary"),
        ("emb_title_sage", "sage_cites", "primary"),
        ("gat_recency_alpha", "gat_recency_control", "primary"),
        ("gat_recency_t2v", "gat_recency_control", "primary"),
        ("gat_recency_control", "sage_cites", "exploratory"),
    ],
    "track_a_mature": [
        ("lag_lightgbm", "stage1_single_clean", "exploratory"),
        ("sage_cites", "stage1_single_clean", "primary"),
        ("stage1_pooled", "stage1_single_clean", "primary"),
        ("stage1_concat", "stage1_single_clean", "primary"),
        ("stage3_recency", "stage1_single_clean", "primary"),
        ("gcn", "stage1_single_clean", "primary"),
        ("stage2a_single", "stage1_single_clean", "primary"),
        ("stage2a_sage_cites", "sage_cites", "primary"),
        ("gat", "sage_cites", "primary"),
        ("gat", "gcn", "primary"),
        ("tabemb_keyword", "lag_lightgbm", "exploratory"),
        ("tabemb_trajectory", "lag_lightgbm", "exploratory"),
        ("tabemb_both", "lag_lightgbm", "exploratory"),
        ("tabemb_title_abs", "lag_lightgbm", "primary"),
        ("emb_kw_sage", "sage_cites", "primary"),
        ("emb_traj_sage", "sage_cites", "primary"),
        ("emb_both_sage", "sage_cites", "primary"),
        ("emb_title_sage", "sage_cites", "primary"),
        ("gat_recency_alpha", "gat_recency_control", "primary"),
        ("gat_recency_t2v", "gat_recency_control", "primary"),
        ("gat_recency_control", "sage_cites", "exploratory"),
    ],
}
# Same-device CUDA zero-column controls (docs/results/cuda_ladder.md).
NOISE_FLOOR_AUC = 0.01
NOISE_FLOOR_NOTE = (
    "Same-device CUDA ladder (seeds 0–2): parent seed std ≈ 0.01 AUC; "
    "zero/noise-control mean shifts vs parent ~0.006, inside that floor."
)
AGE = {"age_1y (pub 2024)": 0, "age_2y (pub 2023)": 1}


def outcome_from_delta(mean_delta: float, std_delta: float, *, higher_better: bool) -> str:
    """GROUND_RULES (o). mean_delta is child - parent for AUC; for RMSLE pass parent - child."""
    good = float(mean_delta) if higher_better else float(mean_delta)
    std = float(std_delta)
    if good > std:
        return "improved"
    if good < -std:
        return "worse"
    return "no difference"


def _ms(block: dict, metric: str) -> dict:
    m = block[metric]
    if isinstance(m, dict):
        return {"mean": float(m["mean"]), "std": float(m["std"])}
    return {"mean": float(m), "std": 0.0}


def from_metrics(path: Path, variant: str) -> dict:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if variant:
        summary = raw["results"][variant]["summary"]
        seeds = raw["seeds"]
        cells = dict(raw["paired_vs_parent"][variant])
        cells["parent"] = "lag_lightgbm"
        per_seed = raw["results"][variant]["per_seed"]
    else:
        summary = raw["summary"]
        seeds = raw.get("seeds", [0])
        cells = raw.get("paired_vs_parent")
        per_seed = raw.get("per_seed")
    strata = {}
    for name, block in summary.items():
        if isinstance(block, dict) and "auc" in block:
            strata[name] = {"auc": _ms(block, "auc"), "rmsle": _ms(block, "rmsle")}
    return {"n_seeds": len(seeds) if isinstance(seeds, list) else 1, "strata": strata, "paired": cells, "per_seed": per_seed}


def from_csv(path: Path, prob: str, growth: str) -> dict:
    df = pd.read_csv(path)
    y = df["actual_growth"].to_numpy(dtype=float)
    p = df[prob].to_numpy(dtype=float)
    g = np.clip(df[growth].to_numpy(dtype=float), 0, None)
    ages = df["paper_age_years"].to_numpy(dtype=int)
    yb = (y > 0).astype(int)

    def one(mask):
        return {
            "auc": {"mean": float(roc_auc_score(yb[mask], p[mask])), "std": 0.0},
            "rmsle": {"mean": float(root_mean_squared_log_error(g[mask], y[mask])), "std": 0.0},
        }

    strata = {"all": one(np.ones(len(df), dtype=bool))}
    for lab, age in AGE.items():
        m = ages == age
        if m.any() and yb[m].min() != yb[m].max():
            strata[lab] = one(m)
    return {"n_seeds": 1, "strata": strata, "paired": None, "per_seed": None}


def load_cohort(rows: list, cohort: str) -> dict:
    out = {}
    for mid, metrics, csv, prob, growth, variant in rows:
        if not csv.is_file():
            print(f"  skip {cohort}/{mid}: missing {csv.name}")
            continue
        if metrics and metrics.is_file():
            rec = from_metrics(metrics, variant)
        else:
            rec = from_csv(csv, prob, growth)
        rec["cohort"] = cohort
        rec["csv"] = str(csv.relative_to(ROOT))
        rec["prob_col"] = prob
        out[mid] = rec
    return out


def bootstrap_pairs(models: dict, pairs: list[tuple], cohort: str) -> dict:
    frames = {}
    ids = {m for pair in pairs for m in pair[:2]}
    for mid in ids:
        if mid not in models:
            continue
        df = pd.read_csv(ROOT / models[mid]["csv"], usecols=["paper_id", "actual_growth", "paper_age_years", models[mid]["prob_col"]])
        frames[mid] = df.rename(columns={models[mid]["prob_col"]: "prob"})
    out = {}
    rng = np.random.default_rng(BOOT_SEED)
    for child, parent, *_rest in pairs:
        if child not in frames or parent not in frames:
            continue
        merged = frames[child].merge(frames[parent], on="paper_id", suffixes=("_c", "_p"))
        y = (merged["actual_growth_c"].to_numpy() > 0).astype(int)
        sc = merged["prob_c"].to_numpy(dtype=float)
        sp = merged["prob_p"].to_numpy(dtype=float)
        ages = merged["paper_age_years_c"].to_numpy(dtype=int)
        strata = {"all": np.ones(len(merged), dtype=bool)}
        if cohort == "track_a":
            for lab, age in AGE.items():
                strata[lab] = ages == age
        else:
            for age in sorted({int(a) for a in ages.tolist()}):
                strata[f"pub {2024 - age}"] = ages == age
        cell = {}
        for lab, mask in strata.items():
            idx_pool = np.where(mask)[0]
            if len(idx_pool) < 20 or int(y[mask].min()) == int(y[mask].max()):
                continue
            point = float(roc_auc_score(y[mask], sc[mask]) - roc_auc_score(y[mask], sp[mask]))
            diffs = np.empty(N_BOOT)
            for b in range(N_BOOT):
                idx = rng.choice(idx_pool, size=len(idx_pool), replace=True)
                diffs[b] = fast_auc(y[idx], sc[idx]) - fast_auc(y[idx], sp[idx])
            cell[lab] = {
                "delta_auc": point,
                "boot_se": float(np.std(diffs, ddof=1)),
                "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
                "n_boot": N_BOOT,
                "note": "seed-0 or the single shipped run; resamples papers, not training seeds",
            }
        out[f"{child} - {parent}"] = cell
        print(f"  boot {cohort} {child} - {parent}: {cell['all']['delta_auc']:+.4f} {cell['all']['ci95']}")
    return out


def five_seed_pair(child: dict, parent: dict, parent_id: str) -> dict | None:
    stored = child.get("paired")
    if isinstance(stored, dict) and "all/auc" in stored:
        parent_name = stored.get("parent") or parent_id
        if parent_id in str(parent_name):
            return stored
    if child.get("per_seed") and parent.get("per_seed"):
        cells = paired(child["per_seed"], parent["per_seed"])
        cells["parent"] = parent_id
        return cells
    return None


def fmt(ms: dict) -> str:
    if ms["std"] == 0:
        return f"{ms['mean']:.4f}"
    return f"{ms['mean']:.4f} ± {ms['std']:.4f}"


def main() -> int:
    print("Loading Track A")
    track_a = load_cohort(TRACK_A, "track_a")
    print("Loading mature")
    mature = load_cohort(MATURE, "track_a_mature")
    print(f"Bootstrap, {N_BOOT} resamples")
    boot = {
        "track_a": bootstrap_pairs(track_a, PAIRS["track_a"], "track_a"),
        "track_a_mature": bootstrap_pairs(mature, PAIRS["track_a_mature"], "track_a_mature"),
    }
    cohorts = {"track_a": track_a, "track_a_mature": mature}
    rows = []
    n_comparisons = 0
    n_primary = 0
    n_exploratory = 0
    for cohort, models in cohorts.items():
        for child_id, parent_id, role in PAIRS[cohort]:
            child = models.get(child_id)
            parent = models.get(parent_id)
            if not child:
                continue
            n_comparisons += 1
            if role == "primary":
                n_primary += 1
            else:
                n_exploratory += 1
            rec = five_seed_pair(child, parent or {}, parent_id) if parent else None
            b_all = boot[cohort].get(f"{child_id} - {parent_id}", {}).get("all")
            age1 = (child["strata"].get("age_1y (pub 2024)") or {}).get("auc")
            age2 = (child["strata"].get("age_2y (pub 2023)") or {}).get("auc")
            roadmap_id = 2 if child_id.startswith("stage2a") or child_id.startswith("keyword") else (
                3 if child_id.startswith("stage3") or "recency" in child_id else (1 if child_id in {"gat", "gcn", "sage_cites", "stage1_single_clean", "stage1_pooled", "stage1_concat", "lag_lightgbm"} or child_id.startswith("stage1") or child_id.startswith("emb_") or child_id.startswith("tabemb_") else 1)
            )
            if rec is None:
                rows.append({
                    "stage": child_id, "cohort": cohort, "parent": parent_id, "metric": "auc",
                    "comparison_role": role,
                    "mean_delta": None if not b_all else b_all["delta_auc"], "std_delta": None,
                    "accepted": None,
                    "acceptance": "Thesis B is one shipped run, so this row is the seed-0 bootstrap, not the five-seed test.",
                    "auc_age_1y": age1, "auc_age_2y": age2, "bootstrap_all": b_all, "status": "ran",
                    "roadmap_id": roadmap_id, "display_status": "Built",
                })
                continue
            cell = rec["all/auc"]
            accepted = bool(cell["accept"])
            oc = outcome_from_delta(cell["mean_delta"], cell["std_delta"], higher_better=True)
            rows.append({
                "stage": child_id, "cohort": cohort, "parent": rec.get("parent") or parent_id,
                "metric": "auc", "mean_delta": cell["mean_delta"], "std_delta": cell["std_delta"],
                "accepted": accepted,
                "outcome": oc,
                "comparison_role": role,
                "acceptance": "GROUND_RULES (o): improved / worse / no difference on primary metric",
                "auc_age_1y": age1, "auc_age_2y": age2,
                "auc_by_stratum": {k: v["auc"] for k, v in child["strata"].items()},
                "bootstrap_all": b_all, "status": "ran",
                "roadmap_id": roadmap_id,
                "display_status": {"improved": "Built", "worse": "Tested (worse)", "no difference": "Tested (no difference)"}[oc],
            })

    descoped = [
        {"stage": "keyword clustering", "status": "descoped", "roadmap_id": 2, "display_status": "Descoped",
         "reason": "Plan: starts only after a recorded Stage 3 AUC lift. Stage 3 AUC was not accepted (+0.0097 ± 0.0130 on Track A). A tabular MiniLM+KMeans probe did run separately."},
        {"stage": "recency attention (hetero / author edges)", "status": "descoped", "roadmap_id": 3, "display_status": "Descoped",
         "reason": "Hetero/author-edge learned recency stays descoped. A paper–paper root-skip GATv2 with alpha bias and Time2Vec did run (docs/results/recency_gat.md); primary tests vs control were no difference."},
    ]
    # Stage 4 Track B (RMSLE primary); separate cohort from Track A / mature AUC tables.
    track_b = {}
    s4_parent = ROOT / "docs" / "results" / "stage4_baselines_lag_lightgbm_metrics.json"
    s4_gnn = STYLE / "stage4_gnn" / "metrics.json"
    s4_pooled = STYLE / "stage4_gnn_pooled" / "metrics.json"
    if s4_parent.is_file():
        pm = json.loads(s4_parent.read_text(encoding="utf-8"))
        track_b["lag_lightgbm_multi"] = {
            "n_seeds": len(pm.get("seeds", [0, 1, 2, 3, 4])),
            "summary": pm.get("summary"),
            "role": "parent",
        }
    if s4_gnn.is_file():
        gm = json.loads(s4_gnn.read_text(encoding="utf-8"))
        track_b["stage4_gnn"] = {
            "n_seeds": len(gm.get("seeds", [])),
            "summary": gm.get("summary"),
            "paired_vs_parent": gm.get("paired_vs_parent"),
            "validity": gm.get("validity", "ok"),
            "variant": gm.get("variant", "stacked"),
        }
    if s4_pooled.is_file():
        pm2 = json.loads(s4_pooled.read_text(encoding="utf-8"))
        track_b["stage4_gnn_pooled"] = {
            "n_seeds": len(pm2.get("seeds", [])),
            "summary": pm2.get("summary"),
            "paired_vs_parent": pm2.get("paired_vs_parent"),
            "validity": pm2.get("validity", "ok"),
            "variant": "pooled",
        }
    if track_b:
        for mid in ("stage4_gnn", "stage4_gnn_pooled"):
            if mid not in track_b:
                continue
            pr = (track_b[mid].get("paired_vs_parent") or {}).get("overall") or {}
            mean_d = pr.get("mean_delta_parent_minus_child")
            std_d = pr.get("std_delta")
            oc = (
                pr.get("outcome")
                or (
                    outcome_from_delta(mean_d, std_d, higher_better=True)
                    if mean_d is not None and std_d is not None
                    else None
                )
            )
            n_comparisons += 1
            n_primary += 1
            rows.append({
                "stage": mid,
                "cohort": "track_b",
                "parent": "lag_lightgbm_multi",
                "metric": "rmsle",
                "comparison_role": "primary",
                "mean_delta": mean_d,
                "std_delta": std_d,
                "accepted": pr.get("accept"),
                "outcome": oc,
                "acceptance": "GROUND_RULES (o): Δ = parent_rmsle - child_rmsle; improved if mean > std",
                "status": "ran",
                "roadmap_id": 4,
                "display_status": {
                    "improved": "Built",
                    "worse": "Tested (worse)",
                    "no difference": "Tested (no difference)",
                }.get(oc, "Tested"),
                "validity": track_b[mid].get("validity"),
            })

    payload = {
        "primary_metric": "auc",
        "seeds": [0, 1, 2, 3, 4],
        "bootstrap": {"n": N_BOOT, "seed": BOOT_SEED, "what": "paper resample of seed-0 or single-run probabilities"},
        "models": {c: {k: {"n_seeds": v["n_seeds"], "strata": v["strata"]} for k, v in models.items()} for c, models in cohorts.items()},
        "track_b": track_b,
        "bootstrap_comparisons": boot,
        "rows": rows,
        "n_comparisons": n_comparisons,
        "n_primary_comparisons": n_primary,
        "n_exploratory_comparisons": n_exploratory,
        "noise_floor": {"auc": NOISE_FLOOR_AUC, "source": "docs/results/cuda_ladder.md", "note": NOISE_FLOOR_NOTE},
        "descoped": descoped,
        "note": "CDCHGN-style reimplementation on DBLP V18. Not a reproduction of the CDCHGN paper, and not scored on APS or AMiner. Stage 4 Track B uses primary metric RMSLE.",
    }
    text = json.dumps(payload, indent=2)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(text, encoding="utf-8")
    OUT_JSON_TRACKED.write_text(text, encoding="utf-8")

    def table(models: dict, mature_cohort: bool) -> list[str]:
        if mature_cohort:
            lines = ["| model | seeds | AUC all | RMSLE all | AUC by publication year |", "|---|---:|---|---|---|"]
        else:
            lines = ["| model | seeds | AUC all | RMSLE all | AUC age 1 | AUC age 2 |", "|---|---:|---|---|---|---|"]
        for mid, rec in models.items():
            s = rec["strata"]
            if mature_cohort:
                extra = ", ".join(f"{k} {fmt(v['auc'])}" for k, v in s.items() if k != "all")
                lines.append(f"| {mid} | {rec['n_seeds']} | {fmt(s['all']['auc'])} | {fmt(s['all']['rmsle'])} | {extra} |")
            else:
                a1 = fmt(s["age_1y (pub 2024)"]["auc"]) if "age_1y (pub 2024)" in s else ""
                a2 = fmt(s["age_2y (pub 2023)"]["auc"]) if "age_2y (pub 2023)" in s else ""
                lines.append(f"| {mid} | {rec['n_seeds']} | {fmt(s['all']['auc'])} | {fmt(s['all']['rmsle'])} | {a1} | {a2} |")
        return lines

    lines = [
        "# Headline results (CDCHGN-style, DBLP V18)", "",
        "Not a CDCHGN reproduction. Thesis B models are one shipped run (no ±). Every other model is mean ± std over seeds 0–4. "
        "GNN checkpoints use the fixed 10% tuning slice. Primary metric is AUC. "
        "The bootstrap interval resamples validation papers of the seed-0 (or only) run. It is not the five-seed acceptance test.",
        "",
        "## Track A (val = papers published 2023–2024, label = citations in 2025)", "",
    ]
    lines += table(track_a, False)
    lines += ["", "## Mature holdout (15% of papers published 2018–2021)", ""]
    lines += table(mature, True)
    lines += ["", "## Paired bootstrap 95% CI, seed-0 AUC difference", "",
              "| cohort | comparison | stratum | delta AUC | 95% CI |", "|---|---|---|---:|---|"]
    for cohort, pairs in boot.items():
        for name, cells in pairs.items():
            for lab, cell in cells.items():
                if lab != "all" and cohort != "track_a":
                    continue
                lo, hi = cell["ci95"]
                lines.append(f"| {cohort} | {name} | {lab} | {cell['delta_auc']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    lines += [
        "",
        "## Five-seed paired tests (GROUND_RULES (o): improved / worse / no difference)",
        "",
        f"Total comparisons in this table: **{n_comparisons}** "
        f"({n_primary} primary, {n_exploratory} exploratory). "
        f"Noise floor from same-device zero-column controls: **≈ {NOISE_FLOOR_AUC:.2f} AUC** "
        f"({NOISE_FLOOR_NOTE})",
        "",
        "| cohort | stage | parent | role | metric | delta | outcome |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        if row.get("std_delta") is None or row.get("mean_delta") is None:
            continue
        oc = row.get("outcome")
        if oc is None:
            # AUC rows store child-parent; RMSLE Track B stores parent-child already as mean_delta
            higher = row.get("metric", "auc") == "auc"
            oc = outcome_from_delta(row["mean_delta"], row["std_delta"], higher_better=higher)
        role = row.get("comparison_role", "")
        lines.append(
            f"| {row['cohort']} | {row['stage']} | {row['parent']} | {role} | {row.get('metric','auc')} | "
            f"{row['mean_delta']:+.4f} ± {row['std_delta']:.4f} | {oc} |"
        )
    # Track B Stage 4 (RMSLE); separate from Track A / mature AUC tables.
    if track_b:
        lines += [
            "",
            "## Track B (Stage 4; eval pub 2018–2019 at origin 2019; Y1–Y5; primary RMSLE)",
            "",
            "Separate cohort from Track A. Parent = multi-output lag LightGBM. "
            "GNN predicts log1p counts with MSE; checkpoints on the tuning slice.",
            "",
            "| model | seeds | overall RMSLE | overall MALE | paired vs parent (RMSLE) |",
            "|---|---:|---|---|---|",
        ]
        if "lag_lightgbm_multi" in track_b:
            s = track_b["lag_lightgbm_multi"]["summary"]["overall"]
            lines.append(
                f"| lag_lightgbm_multi | {track_b['lag_lightgbm_multi']['n_seeds']} | "
                f"{s['rmsle']['mean']:.4f} ± {s['rmsle']['std']:.4f} | "
                f"{s['male']['mean']:.4f} ± {s['male']['std']:.4f} | parent |"
            )
        for mid in ("stage4_gnn", "stage4_gnn_pooled"):
            if mid not in track_b:
                continue
            rec = track_b[mid]
            s = rec["summary"]["overall"]
            pr = (rec.get("paired_vs_parent") or {}).get("overall") or {}
            if "mean_delta_parent_minus_child" in pr:
                oc = pr.get("outcome") or outcome_from_delta(
                    pr["mean_delta_parent_minus_child"], pr["std_delta"], higher_better=True
                )
                pair = (
                    f"{pr['mean_delta_parent_minus_child']:+.4f} ± {pr['std_delta']:.4f} "
                    f"({oc})"
                )
            else:
                pair = ""
            lines.append(
                f"| {mid} | {rec['n_seeds']} | "
                f"{s['rmsle']['mean']:.4f} ± {s['rmsle']['std']:.4f} | "
                f"{s['male']['mean']:.4f} ± {s['male']['std']:.4f} | {pair} |"
            )
        # Track A Y1 reference beside Track B
        ta_ref = STYLE / "stage1_sage_cites" / "metrics.json"
        if ta_ref.is_file():
            ta = json.loads(ta_ref.read_text(encoding="utf-8"))
            sa = ta["summary"]["all"]
            lines += [
                "",
                "Track A Y1 (existing `sage_cites`, separate cohort — origin 2024 / label 2025): "
                f"AUC {sa['auc']['mean']:.4f} ± {sa['auc']['std']:.4f}, "
                f"RMSLE {sa['rmsle']['mean']:.4f} ± {sa['rmsle']['std']:.4f}, "
                f"MALE {sa['male']['mean']:.4f} ± {sa['male']['std']:.4f}.",
            ]
        lines += ["", "Details: `docs/results/stage4_baselines.md`, `docs/results/stage4_gnn.md`."]

    lines += ["", "## Descoped", ""]
    for d in descoped:
        lines += [f"- **{d['stage']}.** {d['reason']}", ""]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_JSON_TRACKED}")
    print(f"Wrote {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
