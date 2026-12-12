"""
Thesis FastAPI backend — Author Explorer + Citation Growth Prediction.

Run from project root:
  uvicorn backend.main:app --reload --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from backend.config import (
    FEATURE_AS_OF_YEAR,
    SUBSET_PATH,
    TIMELINE_PATH,
    allowed_origins,
)
from backend import data_store
from backend import neo4j_client

LIST_CAP = 100
NEIGHBOR_COAUTHOR_CAP = 15
NEIGHBOR_PAPER_CAP = 15


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm paper index / timeline in background-ish sync on startup (optional).
    try:
        if SUBSET_PATH.is_file():
            data_store.load_paper_index()
        if TIMELINE_PATH.is_file():
            data_store.load_timeline()
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: startup data warm failed: {exc}")
    yield
    neo4j_client.close_driver()


app = FastAPI(title="DBLP Citation Prediction API", version="0.1.0", lifespan=lifespan)

_origins = allowed_origins()
if _origins == ["*"]:
    print(
        "WARNING: ALLOWED_ORIGINS is '*' (wide open). "
        "Restrict this before any real deployment "
        "(e.g. ALLOWED_ORIGINS=http://localhost:3000)."
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Health / stats
# ---------------------------------------------------------------------------


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "neo4j": neo4j_client.neo4j_reachable(),
        "models_loaded": data_store.models_files_ready(),
    }


def _compute_stats() -> dict[str, Any]:
    papers = neo4j_client.run_single("MATCH (p:Paper) RETURN count(p) AS c")["c"]
    authors = neo4j_client.run_single("MATCH (a:Author) RETURN count(a) AS c")["c"]
    citations = neo4j_client.run_single(
        "MATCH ()-[r:CITES]->() RETURN count(r) AS c"
    )["c"]
    yr = neo4j_client.run_single(
        "MATCH (p:Paper) WHERE p.year IS NOT NULL "
        "RETURN min(p.year) AS ymin, max(p.year) AS ymax"
    )
    from datetime import datetime, timezone

    return {
        "papers": int(papers),
        "authors": int(authors),
        "citations": int(citations),
        "year_range": [int(yr["ymin"]), int(yr["ymax"])],
        "last_ingested_at": datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z"),
    }


@app.get("/api/stats")
def stats() -> dict[str, Any]:
    if not neo4j_client.neo4j_reachable():
        raise HTTPException(status_code=503, detail="Neo4j unavailable")
    try:
        return data_store.get_cached_stats(_compute_stats)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"stats failed: {exc}") from exc


# ---------------------------------------------------------------------------
# Authors
# ---------------------------------------------------------------------------


@app.get("/api/authors/search")
def authors_search(
    q: str = Query(..., min_length=1),
    limit: int = Query(10, ge=1, le=50),
) -> list[dict[str, Any]]:
    if not neo4j_client.neo4j_reachable():
        raise HTTPException(status_code=503, detail="Neo4j unavailable")
    rows = neo4j_client.run_query(
        """
        CALL () {
            MATCH (a:Author)
            WHERE toLower(coalesce(a.name, '')) CONTAINS toLower($q)
               OR toLower(coalesce(a.org, '')) CONTAINS toLower($q)
            RETURN a, true AS name_or_org
            UNION
            MATCH (p:Paper)<-[:AUTHORED]-(a:Author)
            WHERE toLower(coalesce(p.title, '')) CONTAINS toLower($q)
            RETURN a, false AS name_or_org
        }
        WITH a, max(CASE WHEN name_or_org THEN 1 ELSE 0 END) AS name_rank
        OPTIONAL MATCH (a)-[:AUTHORED]->(p:Paper)
        WITH a, name_rank, count(p) AS paper_count
        RETURN a.id AS id, a.name AS name, a.org AS org, paper_count
        ORDER BY name_rank DESC, paper_count DESC
        LIMIT $limit
        """,
        q=q,
        limit=limit,
    )
    return [
        {
            "id": r["id"],
            "name": r["name"],
            "org": r.get("org"),
            "paper_count": int(r["paper_count"] or 0),
        }
        for r in rows
    ]


@app.get("/api/authors/{author_id}")
def author_detail(author_id: str) -> dict[str, Any]:
    if not neo4j_client.neo4j_reachable():
        raise HTTPException(status_code=503, detail="Neo4j unavailable")

    author = neo4j_client.run_single(
        """
        MATCH (a:Author {id: $aid})
        RETURN a.id AS id, a.name AS name, a.org AS org
        """,
        aid=author_id,
    )
    if not author:
        raise HTTPException(status_code=404, detail="Author not found")

    # Author's papers
    authored_rows = neo4j_client.run_query(
        """
        MATCH (a:Author {id: $aid})-[:AUTHORED]->(p:Paper)
        RETURN p.id AS id, p.title AS title, p.year AS year, p.venue AS venue
        ORDER BY p.year DESC
        """,
        aid=author_id,
    )
    papers_all = []
    for r in authored_rows:
        pid = r["id"]
        papers_all.append(
            {
                "id": pid,
                "title": r.get("title") or "",
                "year": r.get("year"),
                "venue": r.get("venue") or "",
                "citation_count_by_2024": data_store.citation_count_by_year(
                    pid, FEATURE_AS_OF_YEAR
                ),
            }
        )
    paper_ids = {p["id"] for p in papers_all}

    # Papers that CITE any of this author's papers
    cited_by_rows = neo4j_client.run_query(
        """
        MATCH (a:Author {id: $aid})-[:AUTHORED]->(mine:Paper)<-[:CITES]-(citer:Paper)
        RETURN citer.id AS id, citer.title AS title, citer.year AS year,
               citer.venue AS venue, collect(DISTINCT mine.id) AS cites_paper_ids
        ORDER BY citer.year DESC
        """,
        aid=author_id,
    )
    cited_by_all = [
        {
            "id": r["id"],
            "title": r.get("title") or "",
            "year": r.get("year"),
            "venue": r.get("venue") or "",
            "cites_paper_ids": r.get("cites_paper_ids") or [],
        }
        for r in cited_by_rows
    ]

    # Papers this author's papers CITE (dedup)
    ref_rows = neo4j_client.run_query(
        """
        MATCH (a:Author {id: $aid})-[:AUTHORED]->(mine:Paper)-[:CITES]->(ref:Paper)
        WITH DISTINCT ref
        RETURN ref.id AS id, ref.title AS title, ref.year AS year, ref.venue AS venue
        ORDER BY ref.year DESC
        """,
        aid=author_id,
    )
    references_all = [
        {
            "id": r["id"],
            "title": r.get("title") or "",
            "year": r.get("year"),
            "venue": r.get("venue") or "",
        }
        for r in ref_rows
        if r["id"] not in paper_ids  # optional: drop self-set; keep all distinct refs
    ]

    return {
        "id": author["id"],
        "name": author.get("name"),
        "org": author.get("org"),
        "papers": {
            "items": papers_all[:LIST_CAP],
            "total_count": len(papers_all),
        },
        "cited_by": {
            "items": cited_by_all[:LIST_CAP],
            "total_count": len(cited_by_all),
        },
        "references": {
            "items": references_all[:LIST_CAP],
            "total_count": len(references_all),
        },
    }


@app.get("/api/authors/{author_id}/neighborhood")
def author_neighborhood(author_id: str) -> dict[str, Any]:
    """1-hop neighborhood: ego author, their papers, ≤15 co-authors, ≤15 cite neighbors."""
    if not neo4j_client.neo4j_reachable():
        raise HTTPException(status_code=503, detail="Neo4j unavailable")

    author = neo4j_client.run_single(
        "MATCH (a:Author {id: $aid}) RETURN a.id AS id, a.name AS name",
        aid=author_id,
    )
    if not author:
        raise HTTPException(status_code=404, detail="Author not found")

    # Ego papers + authored edges
    papers = neo4j_client.run_query(
        """
        MATCH (a:Author {id: $aid})-[:AUTHORED]->(p:Paper)
        RETURN p.id AS id, p.title AS title
        ORDER BY coalesce(p.year, 0) DESC
        LIMIT 30
        """,
        aid=author_id,
    )

    # Top co-authors with one shared paper id each (for an authored edge)
    coauthors = neo4j_client.run_query(
        """
        MATCH (a:Author {id: $aid})-[:AUTHORED]->(p:Paper)<-[:AUTHORED]-(co:Author)
        WHERE co.id <> $aid
        WITH co, count(p) AS shared, collect(p.id)[0] AS sample_paper
        RETURN co.id AS id, co.name AS name, shared, sample_paper
        ORDER BY shared DESC
        LIMIT $cap
        """,
        aid=author_id,
        cap=NEIGHBOR_COAUTHOR_CAP,
    )

    # Citing papers (others → mine) and cited papers (mine → others), capped
    citers = neo4j_client.run_query(
        """
        MATCH (a:Author {id: $aid})-[:AUTHORED]->(mine:Paper)<-[:CITES]-(citer:Paper)
        RETURN DISTINCT citer.id AS id, citer.title AS title, mine.id AS mine_id
        LIMIT $cap
        """,
        aid=author_id,
        cap=NEIGHBOR_PAPER_CAP,
    )
    cited = neo4j_client.run_query(
        """
        MATCH (a:Author {id: $aid})-[:AUTHORED]->(mine:Paper)-[:CITES]->(ref:Paper)
        RETURN DISTINCT ref.id AS id, ref.title AS title, mine.id AS mine_id
        LIMIT $cap
        """,
        aid=author_id,
        cap=NEIGHBOR_PAPER_CAP,
    )

    nodes: list[dict[str, Any]] = [
        {
            "id": author["id"],
            "type": "author",
            "label": author.get("name") or author["id"],
        }
    ]
    edges: list[dict[str, str]] = []
    seen_nodes = {author["id"]}

    def add_paper_node(pid: str, title: str | None) -> None:
        if pid in seen_nodes:
            return
        nodes.append(
            {
                "id": pid,
                "type": "paper",
                "label": (title or pid)[:80],
            }
        )
        seen_nodes.add(pid)

    for p in papers:
        add_paper_node(p["id"], p.get("title"))
        edges.append(
            {"source": author["id"], "target": p["id"], "type": "authored"}
        )

    for co in coauthors:
        if co["id"] not in seen_nodes:
            nodes.append(
                {
                    "id": co["id"],
                    "type": "author",
                    "label": co.get("name") or co["id"],
                }
            )
            seen_nodes.add(co["id"])
        sp = co.get("sample_paper")
        if sp:
            add_paper_node(sp, None)
            edges.append({"source": co["id"], "target": sp, "type": "authored"})

    # Keep total external cite-neighbor papers ≤ NEIGHBOR_PAPER_CAP
    extra = 0
    for direction, rows in (("in", citers), ("out", cited)):
        for row in rows:
            if extra >= NEIGHBOR_PAPER_CAP:
                break
            rid, mid = row["id"], row["mine_id"]
            if rid not in seen_nodes:
                add_paper_node(rid, row.get("title"))
                extra += 1
            if mid in seen_nodes and rid in seen_nodes:
                if direction == "in":
                    edges.append({"source": rid, "target": mid, "type": "cites"})
                else:
                    edges.append({"source": mid, "target": rid, "type": "cites"})
        if extra >= NEIGHBOR_PAPER_CAP:
            break

    # Deduplicate edges
    uniq = []
    seen_e: set[tuple[str, str, str]] = set()
    for e in edges:
        key = (e["source"], e["target"], e["type"])
        if key in seen_e:
            continue
        seen_e.add(key)
        uniq.append(e)

    return {"nodes": nodes, "edges": uniq}


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


@app.get("/api/models")
def list_models() -> list[dict[str, str]]:
    # Thesis B is always the first two. Extra ids appear only when registry.json exists.
    out = []
    for m in data_store.MODEL_IDS.values():
        row = {"id": m["id"], "label": m["label"]}
        for key in ("cohort", "protocol", "note", "short_label"):
            if m.get(key):
                row[key] = m[key]
        out.append(row)
    return out


@app.get("/api/models/{model_id}/metrics")
def model_metrics(model_id: str) -> dict[str, Any]:
    if model_id not in data_store.MODEL_IDS:
        raise HTTPException(status_code=404, detail=f"Unknown model_id: {model_id}")
    path = data_store.MODEL_IDS[model_id]["path"]
    if not path.is_file():
        raise HTTPException(
            status_code=503, detail=f"Predictions file missing: {path}"
        )
    try:
        metrics = data_store.compute_model_metrics(model_id)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=500, detail=f"metrics failed: {exc}"
        ) from exc
    if model_id not in ("baseline_stageBC", "gnn"):
        cfg = data_store.MODEL_IDS[model_id]
        for key in ("cohort", "protocol", "note", "label"):
            if cfg.get(key):
                metrics[key] = cfg[key]
    return metrics


@app.get("/api/models/{model_id}/predictions")
def model_predictions(
    model_id: str,
    limit: int = Query(300, ge=1, le=5000),
) -> list[dict[str, Any]]:
    if model_id not in data_store.MODEL_IDS:
        raise HTTPException(status_code=404, detail=f"Unknown model_id: {model_id}")
    path = data_store.MODEL_IDS[model_id]["path"]
    if not path.is_file():
        raise HTTPException(
            status_code=503, detail=f"Predictions file missing: {path}"
        )
    try:
        return data_store.prediction_rows(model_id, limit=limit)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=500, detail=f"predictions failed: {exc}"
        ) from exc
