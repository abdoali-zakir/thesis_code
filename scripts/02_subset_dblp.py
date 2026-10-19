#!/usr/bin/env python3
"""
Build a venue/year subset of DBLP-Citation-network-V18.jsonl (core papers only).

Venue matching is exact and case-insensitive (not substring). Citation edges
kept in the output are core-to-core only — references outside the subset are
dropped from each paper's `references` list.

Workflow:
  1. Edit VENUE_FILTERS / YEAR_MIN / YEAR_MAX below.
  2. Explore venues first:
       python scripts/02_subset_dblp.py --venues-only
  3. Re-edit VENUE_FILTERS, then build the subset:
       python scripts/02_subset_dblp.py
     After Pass 1 you will be prompted before the write pass runs.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from tqdm import tqdm

# ---------------------------------------------------------------------------
# Edit these before a real subset run (exact venue strings, case-insensitive)
# ---------------------------------------------------------------------------
VENUE_FILTERS: list[str] = [
    "Expert Systems with Applications",
    "Information Sciences",
    "Neurocomputing",
    "Applied Mathematics and Computation",
    "European Journal of Operational Research",
]
YEAR_MIN = 2000
YEAR_MAX = 2025

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "data" / "DBLP-Citation-network-V18.jsonl"
DEFAULT_OUTPUT = ROOT / "data" / "subset.jsonl"
TOP_VENUES = 30


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument(
        "--venues-only",
        action="store_true",
        help="Print top venue strings and exit (no subset written)",
    )
    p.add_argument(
        "--top-venues",
        type=int,
        default=TOP_VENUES,
        help=f"How many venue strings to show (default: {TOP_VENUES})",
    )
    return p.parse_args()


def venue_string(rec: dict) -> str:
    """Normalize venue to a display/match string."""
    v = rec.get("venue")
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        for key in ("raw", "name", "id"):
            val = v.get(key)
            if isinstance(val, str) and val.strip():
                return val
    return str(v)


def matches_venue(venue: str, filters_lower: set[str]) -> bool:
    """Exact case-insensitive match against one of the filter strings."""
    if not venue or not filters_lower:
        return False
    return venue.lower() in filters_lower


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


def print_top_venues(path: Path, top_n: int) -> Counter:
    counts: Counter = Counter()
    for rec in iter_jsonl(path, "Scanning venues"):
        s = venue_string(rec)
        if s:
            counts[s] += 1

    print(f"\n=== Top {top_n} venue strings ===")
    print(f"{'count':>10}  venue")
    for venue, n in counts.most_common(top_n):
        print(f"{n:>10,}  {venue}")
    print(
        f"\n({len(counts):,} distinct venue strings; "
        f"{sum(counts.values()):,} papers with a non-empty venue)"
    )
    print(
        "\nEdit VENUE_FILTERS at the top of this script (exact strings), "
        "then re-run without --venues-only to build data/subset.jsonl."
    )
    return counts


def pass_find_core(path: Path, filters_lower: set[str]) -> set[str]:
    """Identify core paper IDs matching exact venue + year filter."""
    core_ids: set[str] = set()

    for rec in iter_jsonl(path, "Pass 1/2 (core filter)"):
        year = rec.get("year")
        if not isinstance(year, int) or year < YEAR_MIN or year > YEAR_MAX:
            continue
        if not matches_venue(venue_string(rec), filters_lower):
            continue
        pid = rec.get("id")
        if not isinstance(pid, str) or not pid:
            continue
        core_ids.add(pid)

    return core_ids


def pass_write_core(path: Path, output: Path, core_ids: set[str]) -> int:
    """
    Write only core papers. Keep references that point to other core papers;
    drop all out-of-core references.
    Returns number of papers written.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    n_written = 0

    with output.open("w", encoding="utf-8") as out:
        for rec in iter_jsonl(path, "Pass 2/2 (write core)"):
            pid = rec.get("id")
            if not isinstance(pid, str) or pid not in core_ids:
                continue

            # Core-to-core edges only (for summary stats and downstream use).
            rec["references"] = [
                r for r in ref_list(rec) if isinstance(r, str) and r in core_ids
            ]
            # Ensure legacy field is not present if somehow carried over.
            rec.pop("in_core_subset", None)

            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_written += 1

    print(f"\nWrote {n_written:,} core papers → {output}")
    return n_written


def summarize_subset(output: Path, core_ids: set[str]) -> None:
    """Count papers, core-to-core citation edges, authors; warn if unhealthy."""
    n_papers = 0
    n_edges = 0
    authors: set[str] = set()

    for rec in iter_jsonl(output, "Summarizing subset"):
        n_papers += 1
        # references were already filtered to core-to-core on write
        n_edges += len(ref_list(rec))
        for author in rec.get("authors") or []:
            if not isinstance(author, dict):
                continue
            aid = author.get("id")
            if isinstance(aid, str) and aid.strip():
                authors.add(f"id:{aid}")
            else:
                name = author.get("name")
                if isinstance(name, str) and name.strip():
                    authors.add(f"name:{name.strip()}")

    ratio = (n_edges / n_papers) if n_papers else 0.0

    print("\n=== Subset summary ===")
    print(f"Papers:              {n_papers:,}")
    print(f"Citation edges:      {n_edges:,}  (core-to-core only)")
    print(f"Distinct authors:    {len(authors):,}")
    print(f"Edges per paper:     {ratio:.2f}")
    print(f"Venue filters:       {VENUE_FILTERS!r}")
    print(f"Year range:          {YEAR_MIN}–{YEAR_MAX}")
    print(f"Core IDs (Pass 1):   {len(core_ids):,}")

    print_health_warnings(n_papers, n_edges)


def print_health_warnings(n_papers: int, n_edges: int) -> None:
    warnings: list[str] = []
    if n_papers > 250_000:
        warnings.append(
            f"WARNING: total papers = {n_papers:,} (> 250,000). "
            "This subset is probably too large for a laptop Neo4j import. "
            "Remove a venue from VENUE_FILTERS."
        )
    if n_papers < 80_000:
        warnings.append(
            f"WARNING: total papers = {n_papers:,} (< 80,000). "
            "The subset may be smaller than targeted. "
            "Add another related exact venue string to VENUE_FILTERS."
        )
    if n_papers > 0 and (n_edges / n_papers) < 2:
        warnings.append(
            f"WARNING: citation edges / papers = {n_edges / n_papers:.2f} (< 2). "
            "The subset is sparsely connected (average out-degree too low). "
            "Loosen the year range or pick more closely related venues "
            "(adding venues from very different subfields can lower density "
            "even as paper count rises, since papers across unrelated "
            "subfields rarely cite each other)."
        )
    if warnings:
        print("\n=== Health checks ===")
        for w in warnings:
            print(w)


def confirm_pass2(core_count: int) -> bool:
    print(f"\nCore papers matching exact venue+year filter: {core_count:,}")
    try:
        answer = input(
            "Proceed to Pass 2 (write)? This core count should ideally be in\n"
            "     the 100,000-150,000 range. [y/n]: "
        )
    except EOFError:
        print("\nNo input received; aborting before Pass 2.", file=sys.stderr)
        return False
    return answer.strip().lower() == "y"


def main() -> int:
    args = parse_args()
    path: Path = args.input
    if not path.is_file():
        print(f"ERROR: input not found: {path}", file=sys.stderr)
        return 1

    print(f"Input:  {path} ({path.stat().st_size / (1024**3):.2f} GiB)")
    print(f"Output: {args.output}")

    # Always show venue frequencies before building (or exit if venues-only).
    print_top_venues(path, args.top_venues)
    if args.venues_only:
        return 0

    filters_lower = {f.lower() for f in VENUE_FILTERS if f and f.strip()}
    if not filters_lower:
        print(
            "ERROR: VENUE_FILTERS is empty — set exact venue strings at the top "
            "of the script (or use --venues-only to explore).",
            file=sys.stderr,
        )
        return 1

    print(
        f"\nBuilding core-only subset with exact VENUE_FILTERS={VENUE_FILTERS!r}, "
        f"years {YEAR_MIN}-{YEAR_MAX}"
    )
    core_ids = pass_find_core(path, filters_lower)
    if not core_ids:
        print(
            "ERROR: no papers matched the exact venue/year filter. "
            "Adjust VENUE_FILTERS / YEAR_MIN / YEAR_MAX.",
            file=sys.stderr,
        )
        return 1

    if not confirm_pass2(len(core_ids)):
        print(
            "Aborted before Pass 2. Adjust VENUE_FILTERS and re-run "
            "(Pass 1 only will re-scan)."
        )
        return 0

    pass_write_core(path, args.output, core_ids)
    summarize_subset(args.output, core_ids)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
