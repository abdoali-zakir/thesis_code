#!/usr/bin/env python3
"""
Re-evaluate the saved Thesis B models on the same validation ids, without retraining.

  GNN:      rebuild the graph with the unmodified scripts/05_train_gnn.py helpers,
            load models/gnn_two_stage.pt, forward once, AUC on the val mask.
  Baseline: rebuild features with the unmodified scripts/04_train_baseline.py helpers,
            load models/baseline_stageB_classifier.pkl, AUC on the same ids.

Both are compared to the probabilities stored in the saved prediction CSVs.
Nothing is written to models/ by this script.

Usage:
  python scripts/temporal/eval_thesis_b.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))


def _import(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subset", type=Path, default=ROOT / "data" / "subset.jsonl")
    ap.add_argument("--timeline", type=Path, default=ROOT / "data" / "true_citation_timeline.json")
    ap.add_argument("--gnn-weights", type=Path, default=ROOT / "models" / "gnn_two_stage.pt")
    ap.add_argument("--baseline-clf", type=Path, default=ROOT / "models" / "baseline_stageB_classifier.pkl")
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "cdchgn_style" / "thesis_b_reeval.json")
    args = ap.parse_args()

    bl = _import("thesis_b_baseline", "scripts/04_train_baseline.py")
    g5 = _import("thesis_b_gnn", "scripts/05_train_gnn.py")

    # ---- shared data ------------------------------------------------------------------
    papers = g5.load_papers_with_authors(args.subset, bl)
    timeline = bl.load_timeline(args.timeline)
    data, y_growth, years, paper_ids, meta = g5.build_graph_and_features(papers, timeline, bl)
    val_mask = data["paper"].val_mask
    val_idx = torch.where(val_mask)[0].numpy()
    val_ids = [paper_ids[i] for i in val_idx]
    y_val = y_growth[val_idx]
    y_bin = (y_val > 0).astype(int)
    print(f"Graph rebuilt: {meta['n_papers']:,} papers, {meta['n_authors']:,} authors, "
          f"{meta['n_cites']:,} cites, {meta['n_writes']:,} writes; val={len(val_idx):,}")

    # ---- GNN --------------------------------------------------------------------------
    ck = torch.load(args.gnn_weights, map_location="cpu", weights_only=False)
    assert ck["n_authors"] == meta["n_authors"], (ck["n_authors"], meta["n_authors"])
    assert ck["n_papers"] == meta["n_papers"], (ck["n_papers"], meta["n_papers"])
    assert ck["feature_names"] == meta["feature_names"]
    model = g5.TwoStageHeteroGNN(
        paper_in_dim=data["paper"].x.size(1), n_authors=meta["n_authors"],
        hidden=ck["hidden"], author_dim=ck["author_dim"],
    )
    model.load_state_dict(ck["model_state"])
    model.eval()
    with torch.no_grad():
        logit, _ = model(data)
        prob_gnn = torch.sigmoid(logit[val_mask]).numpy()
    auc_gnn = float(roc_auc_score(y_bin, prob_gnn))
    saved_gnn = ck["metrics"]["classification"]["auc"]

    # ---- Baseline Stage B -------------------------------------------------------------
    bundle = joblib.load(args.baseline_clf)
    rows = bl.build_dataset_from_timeline(papers, timeline)
    train_rows, val_rows = bl.split_train_val(rows)
    age_lookup = {int(k): v for k, v in bundle["age_lookup"].items()}
    bl.apply_expected_growth(val_rows, age_lookup, bundle["train_mean_growth"])
    X_val, fn = bl.build_feature_matrix(val_rows, bundle["venue_categories"])
    assert fn == bundle["feature_names"]
    by_id = {r["paper_id"]: i for i, r in enumerate(val_rows)}
    order = np.array([by_id[p] for p in val_ids])
    prob_b = bundle["model"].predict_proba(X_val[order])[:, 1]
    assert np.allclose(np.array([val_rows[i]["actual_growth"] for i in order], dtype=float), y_val)
    auc_b = float(roc_auc_score(y_bin, prob_b))
    saved_b = bundle["metrics"]["auc"]

    # ---- compare with saved CSVs ------------------------------------------------------
    csv_b = pd.read_csv(ROOT / "models" / "predictions_vs_actual.csv").set_index("paper_id").loc[val_ids]
    csv_g = pd.read_csv(ROOT / "models" / "gnn_predictions_vs_actual.csv").set_index("paper_id").loc[val_ids]
    csv_auc_b = float(roc_auc_score(y_bin, csv_b["predicted_prob_stageB"]))
    csv_auc_g = float(roc_auc_score(y_bin, csv_g["predicted_prob_gnn"]))
    max_dev_b = float(np.abs(csv_b["predicted_prob_stageB"].to_numpy() - prob_b).max())
    max_dev_g = float(np.abs(csv_g["predicted_prob_gnn"].to_numpy() - prob_gnn).max())

    rep = {
        "n_val": int(len(val_idx)),
        "gnn": {"auc_recomputed": auc_gnn, "auc_in_checkpoint": saved_gnn, "auc_from_csv": csv_auc_g,
                "max_abs_prob_dev_vs_csv": max_dev_g, "model_name": "TwoStageHeteroGNN",
                "hidden": ck["hidden"], "author_dim": ck["author_dim"]},
        "baseline_stageB": {"auc_recomputed": auc_b, "auc_in_pickle": saved_b, "auc_from_csv": csv_auc_b,
                            "max_abs_prob_dev_vs_csv": max_dev_b, "model_name": bundle["model_name"]},
    }
    print(json.dumps(rep, indent=2))
    ok = abs(auc_gnn - 0.726) <= 0.001 and abs(auc_b - 0.727) <= 0.001
    print(f"\nGNN AUC {auc_gnn:.4f} (target 0.726)  |  baseline AUC {auc_b:.4f} (target 0.727)  ->  {'OK' if ok else 'MISMATCH'}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
