#!/usr/bin/env python3
"""
Load data/subset.jsonl into Neo4j (batched UNWIND MERGEs).

Requires a .env file in the project root with:
  NEO4J_URI=bolt://localhost:7687
  NEO4J_USER=neo4j
  NEO4J_PASSWORD=your-password

Import order matters for CITES: all Paper nodes are written first, then
CITES relationships in a separate phase. Creating CITES in the same loop
as Papers causes silent loss — MATCH (dst:Paper) fails when the target
appears later in the file and has not been MERGEd yet.

Usage:
  python scripts/03_load_neo4j.py
  python scripts/03_load_neo4j.py --wipe
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "data" / "subset.jsonl"
BATCH_SIZE = 1000
PROGRESS_EVERY = 5000

CONSTRAINTS = [
    "CREATE CONSTRAINT paper_id IF NOT EXISTS FOR (p:Paper) REQUIRE p.id IS UNIQUE",
    "CREATE CONSTRAINT author_id IF NOT EXISTS FOR (a:Author) REQUIRE a.id IS UNIQUE",
]

CYPHER_PAPERS = """
UNWIND $rows AS row
MERGE (p:Paper {id: row.id})
SET p.title = row.title,
    p.year = row.year,
    p.venue = row.venue,
    p.n_citation = row.n_citation
"""

CYPHER_AUTHORS = """
UNWIND $rows AS row
MERGE (a:Author {id: row.id})
SET a.name = row.name
FOREACH (_ IN CASE WHEN row.org IS NULL THEN [] ELSE [1] END |
  SET a.org = row.org
)
"""

CYPHER_AUTHORED = """
UNWIND $rows AS row
MATCH (a:Author {id: row.author_id})
MATCH (p:Paper {id: row.paper_id})
MERGE (a)-[:AUTHORED]->(p)
"""

# Safe only after ALL Paper nodes exist (separate phase).
CYPHER_CITES = """
UNWIND $rows AS row
MATCH (src:Paper {id: row.src})
MATCH (dst:Paper {id: row.dst})
MERGE (src)-[:CITES]->(dst)
"""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument(
        "--wipe",
        action="store_true",
        help="DETACH DELETE all nodes before import",
    )
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    return p.parse_args()


def load_neo4j_config() -> tuple[str, str, str]:
    load_dotenv(ROOT / ".env")
    uri = os.getenv("NEO4J_URI")
    user = os.getenv("NEO4J_USER")
    password = os.getenv("NEO4J_PASSWORD")
    missing = [
        name
        for name, val in (
            ("NEO4J_URI", uri),
            ("NEO4J_USER", user),
            ("NEO4J_PASSWORD", password),
        )
        if not val
    ]
    if missing:
        print(
            f"ERROR: missing {', '.join(missing)} in .env "
            f"(expected at {ROOT / '.env'})",
            file=sys.stderr,
        )
        raise SystemExit(1)
    return uri, user, password  # type: ignore[return-value]


def author_id(author: dict) -> str | None:
    """Prefer real author id; fall back to name-keyed synthetic id if missing."""
    aid = author.get("id")
    if isinstance(aid, str) and aid.strip():
        return aid.strip()
    name = author.get("name")
    if isinstance(name, str) and name.strip():
        return f"name:{name.strip()}"
    return None


def venue_value(rec: dict):
    venue = rec.get("venue")
    if isinstance(venue, str):
        return venue
    if isinstance(venue, dict):
        return venue.get("raw") or venue.get("name")
    return None


def ref_list(rec: dict) -> list:
    refs = rec.get("references")
    return refs if isinstance(refs, list) else []


def iter_jsonl(path: Path, desc: str):
    file_size = path.stat().st_size
    with path.open("rb") as f, tqdm(
        total=file_size,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        desc=desc,
    ) as pbar:
        for raw in f:
            pbar.update(len(raw))
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            yield json.loads(line)


def collect_paper_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    for rec in iter_jsonl(path, "Pass 1/3 (collect paper ids)"):
        pid = rec.get("id")
        if isinstance(pid, str) and pid:
            ids.add(pid)
    return ids


def run_batch(session, query: str, rows: list[dict], param_name: str = "rows") -> None:
    """Run one UNWIND batch. Auto-commit session.run commits each call."""
    if not rows:
        return
    session.run(query, **{param_name: rows})


def cite_count(session) -> int:
    return session.run("MATCH ()-[r:CITES]->() RETURN count(r) AS c").single()["c"]


def wipe_database(session) -> None:
    print("Wiping database: MATCH (n) DETACH DELETE n ...")
    deleted = 1
    total = 0
    while deleted:
        result = session.run(
            "MATCH (n) WITH n LIMIT 50000 DETACH DELETE n RETURN count(*) AS c"
        )
        deleted = result.single()["c"]
        total += deleted
    print(f"Deleted {total:,} nodes (and their relationships).")


def create_constraints(session) -> None:
    for q in CONSTRAINTS:
        session.run(q)
    print("Ensured uniqueness constraints on Paper.id and Author.id.")


def import_papers_and_authors(
    session, path: Path, paper_ids: set[str], batch_size: int
) -> int:
    """Phase A: MERGE all Paper / Author / AUTHORED. No CITES yet."""
    paper_rows: list[dict] = []
    author_rows: list[dict] = []
    authored_rows: list[dict] = []
    seen_authors_batch: set[str] = set()
    n_papers = 0

    for rec in iter_jsonl(path, "Pass 2/3 (papers + authors)"):
        pid = rec.get("id")
        if not isinstance(pid, str) or pid not in paper_ids:
            continue

        paper_rows.append(
            {
                "id": pid,
                "title": rec.get("title"),
                "year": rec.get("year"),
                "venue": venue_value(rec),
                "n_citation": rec.get("n_citation"),
            }
        )

        for author in rec.get("authors") or []:
            if not isinstance(author, dict):
                continue
            aid = author_id(author)
            if aid is None:
                continue
            if aid not in seen_authors_batch:
                org = author.get("org")
                author_rows.append(
                    {
                        "id": aid,
                        "name": author.get("name"),
                        "org": org if isinstance(org, str) and org.strip() else None,
                    }
                )
                seen_authors_batch.add(aid)
            authored_rows.append({"author_id": aid, "paper_id": pid})

        n_papers += 1

        if len(paper_rows) >= batch_size:
            run_batch(session, CYPHER_PAPERS, paper_rows)
            run_batch(session, CYPHER_AUTHORS, author_rows)
            run_batch(session, CYPHER_AUTHORED, authored_rows)
            paper_rows.clear()
            author_rows.clear()
            authored_rows.clear()
            seen_authors_batch.clear()

        if n_papers % PROGRESS_EVERY == 0:
            print(f"  … {n_papers:,} papers / authors imported")

    run_batch(session, CYPHER_PAPERS, paper_rows)
    run_batch(session, CYPHER_AUTHORS, author_rows)
    run_batch(session, CYPHER_AUTHORED, authored_rows)

    db_papers = session.run("MATCH (p:Paper) RETURN count(p) AS c").single()["c"]
    print(f"\nPapers phase done: local={n_papers:,}, Neo4j Paper nodes={db_papers:,}")
    if db_papers != n_papers:
        print(
            f"WARNING: Paper count mismatch (local {n_papers:,} vs Neo4j {db_papers:,})",
            file=sys.stderr,
        )
    return n_papers


def import_cites(
    session, path: Path, paper_ids: set[str], batch_size: int
) -> int:
    """
    Phase B: MERGE CITES only after every Paper node exists.

    Local counter counts distinct (src, dst) pairs (MERGE semantics).
    After each batch, re-query Neo4j CITES count and warn on divergence.
    """
    cites_rows: list[dict] = []
    seen_pairs: set[tuple[str, str]] = set()
    n_cites_kept = 0
    n_cites_skipped_dangling = 0
    n_cites_skipped_dup = 0
    n_papers = 0
    batch_num = 0

    def flush_cites() -> None:
        nonlocal batch_num, n_cites_kept
        if not cites_rows:
            return
        batch_num += 1
        expected_after = n_cites_kept
        run_batch(session, CYPHER_CITES, cites_rows)
        cites_rows.clear()

        actual = cite_count(session)
        if actual != expected_after:
            print(
                f"WARNING: after CITES batch #{batch_num}, "
                f"local kept={expected_after:,} but Neo4j CITES={actual:,} "
                f"(delta={actual - expected_after:+,})",
                file=sys.stderr,
            )
        elif batch_num % 10 == 0:
            print(
                f"  … CITES batch #{batch_num}: "
                f"local={expected_after:,} == Neo4j={actual:,}"
            )

    for rec in iter_jsonl(path, "Pass 3/3 (CITES)"):
        pid = rec.get("id")
        if not isinstance(pid, str) or pid not in paper_ids:
            continue
        n_papers += 1

        for ref in ref_list(rec):
            if not isinstance(ref, str) or not ref:
                continue
            if ref not in paper_ids:
                n_cites_skipped_dangling += 1
                continue
            pair = (pid, ref)
            if pair in seen_pairs:
                n_cites_skipped_dup += 1
                continue
            seen_pairs.add(pair)
            cites_rows.append({"src": pid, "dst": ref})
            n_cites_kept += 1

        if len(cites_rows) >= batch_size:
            flush_cites()

        if n_papers % PROGRESS_EVERY == 0:
            print(
                f"  … scanned {n_papers:,} papers "
                f"(cites kept={n_cites_kept:,}, "
                f"dangling={n_cites_skipped_dangling:,}, "
                f"dup={n_cites_skipped_dup:,})"
            )

    flush_cites()

    actual = cite_count(session)
    print(
        f"\nCITES phase done: local kept={n_cites_kept:,}, "
        f"Neo4j CITES={actual:,}, "
        f"dangling skipped={n_cites_skipped_dangling:,}, "
        f"duplicate pairs skipped={n_cites_skipped_dup:,}"
    )
    if actual != n_cites_kept:
        print(
            f"ERROR: final CITES mismatch — local {n_cites_kept:,} != Neo4j {actual:,}",
            file=sys.stderr,
        )
    else:
        print("CITES counts match exactly.")
    return n_cites_kept


def print_neo4j_summary(session, local_cites: int) -> None:
    papers = session.run("MATCH (p:Paper) RETURN count(p) AS c").single()["c"]
    authors = session.run("MATCH (a:Author) RETURN count(a) AS c").single()["c"]
    authored = session.run("MATCH ()-[r:AUTHORED]->() RETURN count(r) AS c").single()[
        "c"
    ]
    cites = session.run("MATCH ()-[r:CITES]->() RETURN count(r) AS c").single()["c"]
    print("\n=== Neo4j counts (from database) ===")
    print(f"Paper nodes:       {papers:,}")
    print(f"Author nodes:      {authors:,}")
    print(f"AUTHORED rels:     {authored:,}")
    print(f"CITES rels:        {cites:,}")
    print(f"Local cites kept:  {local_cites:,}")
    if papers:
        print(f"CITES / Paper:     {cites / papers:.2f}")
    if cites != local_cites:
        print(
            f"WARNING: local cites kept ({local_cites:,}) != Neo4j CITES ({cites:,})",
            file=sys.stderr,
        )


def main() -> int:
    args = parse_args()
    path: Path = args.input
    if not path.is_file():
        print(f"ERROR: input not found: {path}", file=sys.stderr)
        return 1

    uri, user, password = load_neo4j_config()
    print(f"Input:  {path} ({path.stat().st_size / (1024**2):.1f} MiB)")
    print(f"Neo4j:  {uri} (user={user})")
    print(f"Batch:  {args.batch_size}")

    paper_ids = collect_paper_ids(path)
    print(f"Subset paper IDs: {len(paper_ids):,}")

    driver = GraphDatabase.driver(uri, auth=(user, password))
    try:
        driver.verify_connectivity()
        with driver.session() as session:
            if args.wipe:
                wipe_database(session)
            create_constraints(session)
            import_papers_and_authors(session, path, paper_ids, args.batch_size)
            local_cites = import_cites(session, path, paper_ids, args.batch_size)
            print_neo4j_summary(session, local_cites)
    finally:
        driver.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
