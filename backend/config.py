"""Environment / path configuration for the FastAPI backend."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")

ALLOWED_ORIGINS_RAW = os.getenv("ALLOWED_ORIGINS", "*")

SUBSET_PATH = Path(
    os.getenv("SUBSET_PATH", str(ROOT / "data" / "subset.jsonl"))
)
TIMELINE_PATH = Path(
    os.getenv(
        "TIMELINE_PATH", str(ROOT / "data" / "true_citation_timeline.json")
    )
)
BASELINE_PRED_PATH = Path(
    os.getenv(
        "BASELINE_PRED_PATH",
        str(ROOT / "models" / "predictions_vs_actual.csv"),
    )
)
GNN_PRED_PATH = Path(
    os.getenv(
        "GNN_PRED_PATH",
        str(ROOT / "models" / "gnn_predictions_vs_actual.csv"),
    )
)

STATS_CACHE_TTL_SEC = int(os.getenv("STATS_CACHE_TTL_SEC", "300"))
FEATURE_AS_OF_YEAR = 2024


def allowed_origins() -> list[str]:
    raw = ALLOWED_ORIGINS_RAW.strip()
    if not raw or raw == "*":
        return ["*"]
    return [o.strip() for o in raw.split(",") if o.strip()]
