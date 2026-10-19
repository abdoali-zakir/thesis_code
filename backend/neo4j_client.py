"""Neo4j driver helpers."""

from __future__ import annotations

from typing import Any

from neo4j import GraphDatabase, Driver

from backend.config import NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER

_driver: Driver | None = None


def get_driver() -> Driver:
    global _driver
    if _driver is None:
        _driver = GraphDatabase.driver(
            NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD)
        )
    return _driver


def close_driver() -> None:
    global _driver
    if _driver is not None:
        _driver.close()
        _driver = None


def neo4j_reachable() -> bool:
    try:
        driver = get_driver()
        driver.verify_connectivity()
        return True
    except Exception:  # noqa: BLE001
        return False


def run_query(cypher: str, **params: Any) -> list[dict]:
    driver = get_driver()
    with driver.session() as session:
        result = session.run(cypher, **params)
        return [record.data() for record in result]


def run_single(cypher: str, **params: Any) -> dict | None:
    rows = run_query(cypher, **params)
    return rows[0] if rows else None
