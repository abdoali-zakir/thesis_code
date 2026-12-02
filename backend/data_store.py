"""In-memory loaders for subset metadata, citation timeline, and prediction CSVs."""

from __future__ import annotations

import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from backend.config import (
    BASELINE_PRED_PATH,
    FEATURE_AS_OF_YEAR,
    GNN_PRED_PATH,
    ROOT,
    STATS_CACHE_TTL_SEC,
    SUBSET_PATH,
    TIMELINE_PATH,
)

# Extra models appear only when this file exists. A missing file keeps the Thesis B catalog.
REGISTRY_PATH = ROOT / "models" / "cdchgn_style" / "registry.json"

# ---------------------------------------------------------------------------
# Stats cache
# ---------------------------------------------------------------------------

_stats_cache: dict[str, Any] | None = None
_stats_cache_at: float = 0.0


def get_cached_stats(compute_fn) -> dict[str, Any]:
    global _stats_cache, _stats_cache_at
    now = time.time()
    if _stats_cache is not None and (now - _stats_cache_at) < STATS_CACHE_TTL_SEC:
        return _stats_cache
    _stats_cache = compute_fn()
    _stats_cache_at = now
    return _stats_cache


def clear_stats_cache() -> None:
    global _stats_cache, _stats_cache_at
    _stats_cache = None
    _stats_cache_at = 0.0


# ---------------------------------------------------------------------------
# Timeline + subset paper index
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def load_timeline() -> dict[str, dict[str, int]]:
    with TIMELINE_PATH.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return {pid: {str(y): int(n) for y, n in years.items()} for pid, years in raw.items()}


def citation_count_by_year(pid: str, max_year: int = FEATURE_AS_OF_YEAR) -> int:
    years = load_timeline().get(pid) or {}
    total = 0
    for y_str, n in years.items():
        try:
            y = int(y_str)
        except ValueError:
            continue
        if y <= max_year:
            total += int(n)
    return total


@lru_cache(maxsize=1)
def load_paper_index() -> dict[str, dict[str, Any]]:
    """paper_id -> {title, year, venue} from subset.jsonl."""
    index: dict[str, dict[str, Any]] = {}
    with SUBSET_PATH.open("rb") as f:
        for raw in f:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            rec = json.loads(line)
            pid = rec.get("id")
            if not isinstance(pid, str) or not pid:
                continue
            venue = rec.get("venue")
            if isinstance(venue, dict):
                venue = venue.get("raw") or venue.get("name") or ""
            elif not isinstance(venue, str):
                venue = ""
            index[pid] = {
                "title": rec.get("title") or "",
                "year": rec.get("year"),
                "venue": venue,
            }
    return index


def models_files_ready() -> bool:
    return BASELINE_PRED_PATH.is_file() and GNN_PRED_PATH.is_file() and SUBSET_PATH.is_file()


# ---------------------------------------------------------------------------
# Predictions / metrics
# ---------------------------------------------------------------------------

def thesis_b_model_ids() -> dict[str, dict[str, Any]]:
    """The two shipped Thesis B models. Labels and columns stay fixed."""
    return {
        "baseline_stageBC": {
            "id": "baseline_stageBC",
            "label": "LightGBM (two-stage, Thesis B)",
            "short_label": "LightGBM (Thesis B)",
            "path": BASELINE_PRED_PATH,
            "pred_col": "predicted_growth_stageC",
            "will_gain_col": "predicted_will_gain_stageB",
            "score_col": "predicted_prob_stageB",
        },
        "gnn": {
            "id": "gnn",
            "label": "GraphSAGE GNN (two-stage)",
            "path": GNN_PRED_PATH,
            "pred_col": "predicted_growth_gnn",
            "will_gain_col": "predicted_will_gain_gnn",
            "score_col": "predicted_prob_gnn",
        },
    }


def build_model_ids(registry_path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Thesis B models, plus registry entries when the file exists.

    Registry ids cannot replace baseline_stageBC or gnn. Paths in the file are
    relative to the repo root. A missing file returns exactly the Thesis B pair.
    """
    ids = thesis_b_model_ids()
    path = REGISTRY_PATH if registry_path is None else registry_path
    if path is None or not path.is_file():
        return ids
    payload = json.loads(path.read_text(encoding="utf-8"))
    entries = payload["models"] if isinstance(payload, dict) else payload
    for entry in entries:
        mid = entry["id"]
        if mid in ("baseline_stageBC", "gnn"):
            continue
        ids[mid] = {
            "id": mid,
            "label": entry["label"],
            "path": (ROOT / entry["path"]).resolve() if not Path(entry["path"]).is_absolute() else Path(entry["path"]),
            "pred_col": entry["pred_col"],
            "will_gain_col": entry["will_gain_col"],
            "score_col": entry["score_col"],
            "cohort": entry.get("cohort", ""),
            "protocol": entry.get("protocol", ""),
            "note": entry.get("note", ""),
            "short_label": entry.get("short_label", entry["label"]),
        }
    return ids


MODEL_IDS = build_model_ids()


@lru_cache(maxsize=32)
def load_predictions_df(model_id: str) -> pd.DataFrame:
    if model_id not in MODEL_IDS:
        raise KeyError(model_id)
    cfg = MODEL_IDS[model_id]
    path: Path = cfg["path"]
    df = pd.read_csv(path)
    # Normalize column access
    df["actual_growth"] = pd.to_numeric(df["actual_growth"], errors="coerce").fillna(0)
    df["predicted_growth"] = pd.to_numeric(df[cfg["pred_col"]], errors="coerce").fillna(0)
    df["predicted_will_gain"] = (
        pd.to_numeric(df[cfg["will_gain_col"]], errors="coerce").fillna(0).astype(int)
    )
    score_col = cfg.get("score_col")
    if score_col and score_col in df.columns:
        df["predicted_score"] = pd.to_numeric(df[score_col], errors="coerce")
    else:
        df["predicted_score"] = df["predicted_will_gain"].astype(float)
    return df


def compute_model_metrics(model_id: str) -> dict[str, Any]:
    df = load_predictions_df(model_id)
    y_true_cls = (df["actual_growth"] > 0).astype(int).to_numpy()
    y_pred_cls = df["predicted_will_gain"].to_numpy()
    y_score_cls = df["predicted_score"].fillna(df["predicted_will_gain"]).to_numpy(dtype=float)

    # End-to-end growth error on full validation set (two-stage gated predictions).
    mae = float(mean_absolute_error(df["actual_growth"], df["predicted_growth"]))
    try:
        r2 = float(r2_score(df["actual_growth"], df["predicted_growth"]))
    except ValueError:
        r2 = float("nan")

    precision = float(precision_score(y_true_cls, y_pred_cls, zero_division=0))
    recall = float(recall_score(y_true_cls, y_pred_cls, zero_division=0))
    f1 = float(f1_score(y_true_cls, y_pred_cls, zero_division=0))
    try:
        auc = (
            float(roc_auc_score(y_true_cls, y_score_cls))
            if y_true_cls.min() != y_true_cls.max()
            else float("nan")
        )
    except ValueError:
        auc = float("nan")

    return {
        "mae": mae,
        "r2": r2,
        "val_count": int(len(df)),
        "classifier_auc": auc,
        "classifier_precision": precision,
        "classifier_recall": recall,
        "classifier_f1": f1,
    }


def prediction_rows(model_id: str, limit: int = 300) -> list[dict[str, Any]]:
    df = load_predictions_df(model_id).copy()
    df["abs_err"] = (df["predicted_growth"] - df["actual_growth"]).abs()
    # Top 10% absolute errors → outliers (flagged for UI)
    if len(df) > 0:
        cutoff = float(df["abs_err"].quantile(0.90))
        df["is_outlier"] = df["abs_err"] >= cutoff
    else:
        df["is_outlier"] = False

    # Demo-friendly mixed sample: ~70% lowest error + ~30% highest error.
    # Full-val metrics still come from compute_model_metrics (all rows).
    if limit <= 0 or len(df) <= limit:
        sample = df
    else:
        n_high = max(1, int(round(limit * 0.30)))
        n_low = limit - n_high
        by_err = df.sort_values(["abs_err", "paper_id"], ascending=[True, True])
        low = by_err.head(n_low)
        high = by_err.tail(n_high)
        sample = (
            pd.concat([low, high], axis=0)
            .drop_duplicates(subset=["paper_id"], keep="first")
            .sort_values(["abs_err", "paper_id"], ascending=[True, True])
        )
        # If overlap trimmed the mix, top up from remaining mid-error rows
        if len(sample) < limit:
            rest = by_err[~by_err["paper_id"].isin(sample["paper_id"])]
            need = limit - len(sample)
            sample = pd.concat([sample, rest.head(need)], axis=0)

    papers = load_paper_index()
    out: list[dict[str, Any]] = []
    for _, row in sample.iterrows():
        pid = str(row["paper_id"])
        meta = papers.get(pid, {})
        out.append(
            {
                "paper_id": pid,
                "title": meta.get("title") or "",
                "year": meta.get("year"),
                "venue": meta.get("venue") or "",
                "predicted_growth": float(row["predicted_growth"]),
                "actual_growth": float(row["actual_growth"]),
                "is_outlier": bool(row["is_outlier"]),
            }
        )
    return out
