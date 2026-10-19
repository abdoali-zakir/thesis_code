#!/usr/bin/env python3
"""
Train a small heterogeneous GraphSAGE model for citation GROWTH.

This is intentionally a much simpler heterogeneous GNN than CDCHGN's
SeHGNN / HGT / TGN pipeline — no temporal memory modules, no metapath
sampling, no attention over time — just two GraphSAGE hops with a
two-stage classify/regress head, mirroring the scikit-learn baseline's
structure (scripts/04_train_baseline.py Stages B+C) so the comparison
between "tabular features" and "message passing" is apples-to-apples.

Citation counts / growth labels come from data/true_citation_timeline.json
(full-DBLP derived), not core-only CITES edges.

Usage:
  python scripts/05_train_gnn.py
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, SAGEConv

# Laptop CPU: leave headroom for other work.
torch.set_num_threads(8)
print(f"torch.set_num_threads(8) → effective threads = {torch.get_num_threads()}")

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SUBSET = ROOT / "data" / "subset.jsonl"
DEFAULT_TIMELINE = ROOT / "data" / "true_citation_timeline.json"
PRED_PATH = ROOT / "models" / "gnn_predictions_vs_actual.csv"
MODEL_PATH = ROOT / "models" / "gnn_two_stage.pt"

# Match scripts/04_train_baseline.py
FEATURE_AS_OF_YEAR = 2024
LABEL_END_YEAR = 2025
TRAIN_MAX_YEAR = 2022
VAL_YEARS = {2023, 2024}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--subset", type=Path, default=DEFAULT_SUBSET)
    p.add_argument("--timeline", type=Path, default=DEFAULT_TIMELINE)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--author-dim", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pred-out", type=Path, default=PRED_PATH)
    p.add_argument("--model-out", type=Path, default=MODEL_PATH)
    return p.parse_args()


def _load_baseline_module():
    path = Path(__file__).resolve().parent / "04_train_baseline.py"
    spec = importlib.util.spec_from_file_location("train_baseline", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def author_id(author: dict) -> str | None:
    aid = author.get("id")
    if isinstance(aid, str) and aid.strip():
        return aid.strip()
    name = author.get("name")
    if isinstance(name, str) and name.strip():
        return f"name:{name.strip()}"
    return None


def load_papers_with_authors(path: Path, bl) -> list[dict]:
    """Like bl.load_papers but keep author id list for graph edges."""
    papers: list[dict] = []
    for rec in bl.iter_jsonl(path, "Loading subset (+authors)"):
        pid = rec.get("id")
        year = rec.get("year")
        if not isinstance(pid, str) or not pid:
            continue
        if not isinstance(year, int):
            continue
        authors_raw = rec.get("authors") or []
        author_ids_list: list[str] = []
        if isinstance(authors_raw, list):
            for a in authors_raw:
                if not isinstance(a, dict):
                    continue
                aid = author_id(a)
                if aid is not None:
                    author_ids_list.append(aid)
        refs = [r for r in bl.ref_list(rec) if isinstance(r, str) and r]
        papers.append(
            {
                "id": pid,
                "year": year,
                "venue": bl.normalize_venue(bl.venue_string(rec)),
                "num_authors": len(authors_raw) if isinstance(authors_raw, list) else 0,
                "num_references": len(refs),
                "references": refs,
                "author_ids": author_ids_list,
            }
        )
    return papers


def build_graph_and_features(
    papers: list[dict],
    timeline: dict,
    bl,
) -> tuple[HeteroData, np.ndarray, np.ndarray, list[str], dict]:
    """
    Returns:
      data: HeteroData
      y_growth: float array [n_papers]
      years: int array [n_papers]
      paper_ids: list[str]
      meta: dict with feature_names, masks helpers, etc.
    """
    n_papers = len(papers)
    paper_ids = [p["id"] for p in papers]
    paper_index = {pid: i for i, pid in enumerate(paper_ids)}
    years = np.array([p["year"] for p in papers], dtype=np.int64)

    # --- Labels / tabular rows (same as script 04) ---------------------------
    rows = bl.build_dataset_from_timeline(papers, timeline)
    # rows only include year <= 2024; map back onto full paper index
    train_rows = [r for r in rows if r["year"] <= TRAIN_MAX_YEAR]
    val_rows = [r for r in rows if r["year"] in VAL_YEARS]
    age_lookup, train_mean = bl.build_expected_growth_lookup(train_rows)
    bl.apply_expected_growth(train_rows, age_lookup, train_mean)
    bl.apply_expected_growth(val_rows, age_lookup, train_mean)
    # Also apply to any other eligible rows (unused for train/val) for tensor fill
    other = [r for r in rows if r["year"] > TRAIN_MAX_YEAR and r["year"] not in VAL_YEARS]
    bl.apply_expected_growth(other, age_lookup, train_mean)

    venue_categories = sorted({r["venue"] for r in rows if r["venue"]})
    # Build feature matrix for eligible rows, then scatter into full paper tensor
    all_eligible = train_rows + val_rows + other
    X_eligible, feature_names = bl.build_feature_matrix(all_eligible, venue_categories)
    feat_dim = X_eligible.shape[1]
    paper_x = np.zeros((n_papers, feat_dim), dtype=np.float32)
    y_growth = np.full(n_papers, np.nan, dtype=np.float32)

    for i, r in enumerate(all_eligible):
        pi = paper_index[r["paper_id"]]
        paper_x[pi] = X_eligible[i]
        y_growth[pi] = r["actual_growth"]

    train_mask = np.zeros(n_papers, dtype=bool)
    val_mask = np.zeros(n_papers, dtype=bool)
    for r in train_rows:
        train_mask[paper_index[r["paper_id"]]] = True
    for r in val_rows:
        val_mask[paper_index[r["paper_id"]]] = True

    # --- Authors + writes edges ---------------------------------------------
    author_index: dict[str, int] = {}
    writes_src: list[int] = []
    writes_dst: list[int] = []
    for p in papers:
        pi = paper_index[p["id"]]
        for aid in p["author_ids"]:
            if aid not in author_index:
                author_index[aid] = len(author_index)
            writes_src.append(author_index[aid])
            writes_dst.append(pi)
    n_authors = len(author_index)
    author_ids = [None] * n_authors
    for aid, idx in author_index.items():
        author_ids[idx] = aid

    # --- CITES edges (citer year <= 2024 only) -------------------------------
    cites_src: list[int] = []
    cites_dst: list[int] = []
    for p in papers:
        if p["year"] > FEATURE_AS_OF_YEAR:
            continue
        src = paper_index[p["id"]]
        for ref in p["references"]:
            dst = paper_index.get(ref)
            if dst is None or dst == src:
                continue
            cites_src.append(src)
            cites_dst.append(dst)

    data = HeteroData()
    data["paper"].x = torch.from_numpy(paper_x)
    data["paper"].y = torch.from_numpy(y_growth)
    data["paper"].year = torch.from_numpy(years)
    data["paper"].train_mask = torch.from_numpy(train_mask)
    data["paper"].val_mask = torch.from_numpy(val_mask)
    data["author"].num_nodes = n_authors

    data["author", "writes", "paper"].edge_index = torch.tensor(
        [writes_src, writes_dst], dtype=torch.long
    )
    data["paper", "written_by", "author"].edge_index = torch.tensor(
        [writes_dst, writes_src], dtype=torch.long
    )
    data["paper", "cites", "paper"].edge_index = torch.tensor(
        [cites_src, cites_dst], dtype=torch.long
    )

    meta = {
        "feature_names": feature_names,
        "venue_categories": venue_categories,
        "n_authors": n_authors,
        "n_papers": n_papers,
        "paper_ids": paper_ids,
        "author_ids": author_ids,
        "age_lookup": age_lookup,
        "train_mean_growth": train_mean,
        "n_train": int(train_mask.sum()),
        "n_val": int(val_mask.sum()),
        "n_cites": len(cites_src),
        "n_writes": len(writes_src),
    }
    return data, y_growth, years, paper_ids, meta


class TwoStageHeteroGNN(nn.Module):
    """2-layer HeteroConv(SAGEConv) + classify / regress heads on paper nodes."""

    def __init__(
        self,
        paper_in_dim: int,
        n_authors: int,
        hidden: int = 64,
        author_dim: int = 32,
    ):
        super().__init__()
        self.author_emb = nn.Embedding(n_authors, author_dim)
        self.paper_lin = nn.Linear(paper_in_dim, hidden)
        self.author_lin = nn.Linear(author_dim, hidden)

        self.convs = nn.ModuleList()
        for _ in range(2):
            conv = HeteroConv(
                {
                    ("paper", "cites", "paper"): SAGEConv(hidden, hidden),
                    ("author", "writes", "paper"): SAGEConv(hidden, hidden),
                    ("paper", "written_by", "author"): SAGEConv(hidden, hidden),
                },
                aggr="sum",
            )
            self.convs.append(conv)

        self.cls_head = nn.Linear(hidden, 1)
        self.reg_head = nn.Linear(hidden, 1)

    def encode(self, data: HeteroData) -> dict[str, torch.Tensor]:
        x_dict = {
            "paper": self.paper_lin(data["paper"].x),
            "author": self.author_lin(self.author_emb.weight),
        }
        edge_index_dict = {
            ("paper", "cites", "paper"): data["paper", "cites", "paper"].edge_index,
            ("author", "writes", "paper"): data["author", "writes", "paper"].edge_index,
            ("paper", "written_by", "author"): data[
                "paper", "written_by", "author"
            ].edge_index,
        }
        for i, conv in enumerate(self.convs):
            x_dict = conv(x_dict, edge_index_dict)
            x_dict = {k: F.relu(v) for k, v in x_dict.items()}
        return x_dict

    def forward(self, data: HeteroData) -> tuple[torch.Tensor, torch.Tensor]:
        x_dict = self.encode(data)
        paper_h = x_dict["paper"]
        cls_logit = self.cls_head(paper_h).squeeze(-1)
        reg_pred = self.reg_head(paper_h).squeeze(-1)
        return cls_logit, reg_pred


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """MSE only on masked rows — empty mask → 0 loss (no silent zero-target trick)."""
    if mask.sum() == 0:
        return pred.new_zeros(())
    return F.mse_loss(pred[mask], target[mask])


@torch.no_grad()
def eval_classification(
    logits: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    threshold: float = 0.5,
) -> dict:
    if mask.sum() == 0:
        return {
            "auc": float("nan"),
            "precision": float("nan"),
            "recall": float("nan"),
            "f1": float("nan"),
            "threshold": threshold,
        }
    prob = torch.sigmoid(logits[mask]).cpu().numpy()
    y_true = (y[mask].cpu().numpy() > 0).astype(int)
    y_pred = (prob >= threshold).astype(int)
    out = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "threshold": threshold,
    }
    if y_true.min() == y_true.max():
        out["auc"] = float("nan")
    else:
        out["auc"] = float(roc_auc_score(y_true, prob))
    return out


@torch.no_grad()
def sweep_f1_threshold(
    logits: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    lo: float = 0.05,
    hi: float = 0.95,
    step: float = 0.05,
) -> tuple[float, dict, list[dict]]:
    """
    Sweep decision thresholds on validation probs; return best-F1 threshold,
    metrics at that threshold, and the full sweep rows.
    """
    thresholds = np.arange(lo, hi + 1e-9, step)
    rows: list[dict] = []
    best_t = 0.5
    best_m: dict = {"f1": -1.0}

    for t in thresholds:
        m = eval_classification(logits, y, mask, threshold=float(t))
        row = {
            "threshold": float(t),
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "auc": m["auc"],
        }
        rows.append(row)
        if m["f1"] > best_m["f1"]:
            best_m = m
            best_t = float(t)

    return best_t, best_m, rows


def print_threshold_sweep(rows: list[dict], best_t: float) -> None:
    print("\n=== Validation threshold sweep (maximize F1) ===")
    print(f"{'thr':>6} {'precision':>10} {'recall':>10} {'F1':>10} {'AUC':>10}")
    for row in rows:
        marker = " ← best F1" if abs(row["threshold"] - best_t) < 1e-9 else ""
        print(
            f"{row['threshold']:>6.2f} {row['precision']:>10.4f} "
            f"{row['recall']:>10.4f} {row['f1']:>10.4f} {row['auc']:>10.4f}"
            f"{marker}"
        )


@torch.no_grad()
def eval_regression_nonzero(
    pred: torch.Tensor, y: torch.Tensor, mask: torch.Tensor
) -> dict:
    """MAE / R^2 on nodes where mask & (y > 0)."""
    m = mask & (y > 0)
    if m.sum() == 0:
        return {"mae": float("nan"), "r2": float("nan")}
    yt = y[m].cpu().numpy()
    yp = pred[m].cpu().numpy()
    return {
        "mae": float(mean_absolute_error(yt, yp)),
        "r2": float(r2_score(yt, yp)),
    }


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if not args.subset.is_file():
        print(f"ERROR: subset not found: {args.subset}", file=sys.stderr)
        return 1
    if not args.timeline.is_file():
        print(f"ERROR: timeline not found: {args.timeline}", file=sys.stderr)
        return 1

    bl = _load_baseline_module()
    print(f"Subset:   {args.subset}")
    print(f"Timeline: {args.timeline}")

    papers = load_papers_with_authors(args.subset, bl)
    timeline = bl.load_timeline(args.timeline)
    data, y_growth, years, paper_ids, meta = build_graph_and_features(
        papers, timeline, bl
    )

    print(
        f"Graph: {meta['n_papers']:,} papers, {meta['n_authors']:,} authors, "
        f"{meta['n_cites']:,} cites (year≤{FEATURE_AS_OF_YEAR}), "
        f"{meta['n_writes']:,} writes edges"
    )
    print(
        f"Split: train={meta['n_train']:,} (year≤{TRAIN_MAX_YEAR}), "
        f"val={meta['n_val']:,} (year in {sorted(VAL_YEARS)})"
    )
    print(f"Paper features ({len(meta['feature_names'])}): {meta['feature_names']}")

    device = torch.device("cpu")
    data = data.to(device)
    model = TwoStageHeteroGNN(
        paper_in_dim=data["paper"].x.size(1),
        n_authors=meta["n_authors"],
        hidden=args.hidden,
        author_dim=args.author_dim,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    y = data["paper"].y
    train_mask = data["paper"].train_mask
    val_mask = data["paper"].val_mask
    # Classification targets: 1 if growth > 0 (NaN papers never in masks)
    y_bin = (y > 0).float()
    y_bin = torch.where(torch.isnan(y), torch.zeros_like(y_bin), y_bin)

    # Class imbalance on the training set → pos_weight for BCEWithLogitsLoss
    n_pos = int(((train_mask) & (y > 0) & (~torch.isnan(y))).sum().item())
    n_neg = int(((train_mask) & (y == 0)).sum().item())
    if n_pos == 0:
        print("WARNING: no positive train examples; pos_weight=1.0", file=sys.stderr)
        pos_weight = torch.tensor([1.0], dtype=torch.float32)
    else:
        pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32)
    bce_logits = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    print(
        f"BCE pos_weight = {pos_weight.item():.4f} "
        f"(train neg={n_neg:,} / pos={n_pos:,})"
    )

    print(
        f"\nTraining on CPU for {args.epochs} epochs "
        f"(hidden={args.hidden}, lr={args.lr})..."
    )
    t0 = time.perf_counter()

    best_state = None
    best_auc = -1.0
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        opt.zero_grad()
        cls_logit, reg_pred = model(data)

        cls_loss = bce_logits(cls_logit[train_mask], y_bin[train_mask])
        # Proper masked regression: only true growth > 0 train nodes
        reg_mask = train_mask & (y > 0) & (~torch.isnan(y))
        reg_loss = masked_mse(reg_pred, y, reg_mask)
        loss = cls_loss + reg_loss
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            cls_logit_e, reg_pred_e = model(data)
            # Epoch log: AUC is threshold-free; P/R/F1 still at 0.5 for monitoring
            val_cls = eval_classification(cls_logit_e, y, val_mask, threshold=0.5)

        ep_dt = time.perf_counter() - ep_t0
        cum = time.perf_counter() - t0
        print(
            f"Epoch {epoch:02d}/{args.epochs}  "
            f"cls_loss={cls_loss.item():.4f}  "
            f"reg_loss={reg_loss.item():.4f}  "
            f"val_AUC={val_cls['auc']:.4f}  "
            f"epoch={ep_dt:.1f}s  cumulative={cum:.1f}s"
        )

        if val_cls["auc"] > best_auc:
            best_auc = float(val_cls["auc"])
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
        print(
            f"\nRestored best val_AUC checkpoint: epoch {best_epoch}/{args.epochs} "
            f"(AUC={best_auc:.4f})"
        )

    # --- Final validation: threshold sweep + Stage C -------------------------
    model.eval()
    with torch.no_grad():
        cls_logit, reg_pred = model(data)
        best_t, cls_m, sweep_rows = sweep_f1_threshold(cls_logit, y, val_mask)
        print_threshold_sweep(sweep_rows, best_t)
        reg_m = eval_regression_nonzero(reg_pred, y, val_mask)
        prob = torch.sigmoid(cls_logit)
        will_gain = (prob >= best_t).long()

    print(
        f"\nBest-F1 threshold = {best_t:.2f} "
        f"(P={cls_m['precision']:.4f}  R={cls_m['recall']:.4f}  "
        f"F1={cls_m['f1']:.4f}  AUC={cls_m['auc']:.4f})"
    )
    print("\n=== Final validation metrics (vs script 04 Stages B/C) ===")
    print(
        f"Stage B (GNN classifier @ thr={best_t:.2f}):  AUC={cls_m['auc']:.4f}  "
        f"P={cls_m['precision']:.4f}  R={cls_m['recall']:.4f}  F1={cls_m['f1']:.4f}"
    )
    print(
        f"Stage C (GNN regressor, growth>0):  "
        f"MAE={reg_m['mae']:.4f}  R^2={reg_m['r2']:.4f}"
    )
    print(
        f"(script 04 reference from last run: "
        f"LGBMClassifier AUC≈0.74 F1≈0.62; LGBMRegressor MAE≈0.82 R²≈0.11)"
    )

    # --- Save predictions CSV ------------------------------------------------
    args.pred_out.parent.mkdir(parents=True, exist_ok=True)
    val_idx = torch.where(val_mask)[0].tolist()
    with args.pred_out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "paper_id",
                "actual_growth",
                "predicted_will_gain_gnn",
                "predicted_prob_gnn",
                "predicted_growth_gnn",
                "paper_age_years",
            ],
        )
        writer.writeheader()
        for i in val_idx:
            # Magnitude only where classifier predicts gain (mirrors stage C CSV)
            wg = int(will_gain[i].item())
            growth_hat = float(reg_pred[i].item()) if wg == 1 else 0.0
            age = FEATURE_AS_OF_YEAR - int(years[i])
            writer.writerow(
                {
                    "paper_id": paper_ids[i],
                    "actual_growth": float(y[i].item()),
                    "predicted_will_gain_gnn": wg,
                    "predicted_prob_gnn": float(prob[i].item()),
                    "predicted_growth_gnn": growth_hat,
                    "paper_age_years": age,
                }
            )
    print(f"\nSaved predictions → {args.pred_out} ({len(val_idx):,} val rows)")

    torch.save(
        {
            "model_state": model.state_dict(),
            "feature_names": meta["feature_names"],
            "venue_categories": meta["venue_categories"],
            "n_authors": meta["n_authors"],
            "n_papers": meta["n_papers"],
            "hidden": args.hidden,
            "author_dim": args.author_dim,
            "pos_weight": float(pos_weight.item()),
            "best_f1_threshold": best_t,
            "metrics": {"classification": cls_m, "regression_nonzero": reg_m},
        },
        args.model_out,
    )
    print(f"Saved model → {args.model_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
