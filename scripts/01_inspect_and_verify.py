#!/usr/bin/env python3
"""Stream-inspect DBLP-Citation-network-V18.jsonl and spot-check n_citation."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

from tqdm import tqdm

DEFAULT_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "DBLP-Citation-network-V18.jsonl"
)
SAMPLE_SIZE = 30
YEAR_CUTOFF = 2020


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--path",
        type=Path,
        default=DEFAULT_PATH,
        help=f"Path to JSONL file (default: {DEFAULT_PATH})",
    )
    p.add_argument("--seed", type=int, default=42, help="RNG seed for the random sample")
    p.add_argument(
        "--sample-size",
        type=int,
        default=SAMPLE_SIZE,
        help=f"Number of papers to spot-check (default: {SAMPLE_SIZE})",
    )
    return p.parse_args()


def nonempty_abstract(rec: dict) -> bool:
    abs_ = rec.get("abstract")
    return isinstance(abs_, str) and bool(abs_.strip())


def ref_list(rec: dict) -> list:
    refs = rec.get("references")
    return refs if isinstance(refs, list) else []


def pass1_stats_and_sample(
    path: Path, sample_size: int, rng: random.Random
) -> tuple[dict, list[dict]]:
    """First full pass: aggregate stats + reservoir-sample eligible papers."""
    total = 0
    years: list[int] = []
    min_year: int | None = None
    max_year: int | None = None
    with_abstract = 0
    with_references = 0
    null_org_authors = 0
    ref_counts: list[int] = []

    sample: list[dict] = []
    n_eligible = 0

    file_size = path.stat().st_size
    with path.open("rb") as f, tqdm(
        total=file_size,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        desc="Pass 1/2 (stats)",
    ) as pbar:
        for raw in f:
            pbar.update(len(raw))
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            rec = json.loads(line)
            total += 1

            year = rec.get("year")
            if isinstance(year, int):
                if min_year is None or year < min_year:
                    min_year = year
                if max_year is None or year > max_year:
                    max_year = year

            if nonempty_abstract(rec):
                with_abstract += 1

            refs = ref_list(rec)
            n_refs = len(refs)
            ref_counts.append(n_refs)
            if n_refs > 0:
                with_references += 1

            for author in rec.get("authors") or []:
                if isinstance(author, dict) and author.get("org") is None:
                    null_org_authors += 1

            # Reservoir sample of papers with year <= YEAR_CUTOFF
            if isinstance(year, int) and year <= YEAR_CUTOFF:
                n_eligible += 1
                item = {
                    "id": rec.get("id"),
                    "title": rec.get("title"),
                    "year": year,
                    "n_citation": rec.get("n_citation"),
                }
                if len(sample) < sample_size:
                    sample.append(item)
                else:
                    j = rng.randint(0, n_eligible - 1)
                    if j < sample_size:
                        sample[j] = item

    median_refs = statistics.median(ref_counts) if ref_counts else 0
    stats = {
        "total": total,
        "min_year": min_year,
        "max_year": max_year,
        "with_abstract": with_abstract,
        "with_references": with_references,
        "null_org_authors": null_org_authors,
        "ref_count_min": min(ref_counts) if ref_counts else 0,
        "ref_count_median": median_refs,
        "ref_count_max": max(ref_counts) if ref_counts else 0,
        "n_eligible_sample": n_eligible,
    }
    return stats, sample


def pass2_in_file_citations(path: Path, target_ids: set[str]) -> Counter:
    """Second full pass: count how often each target ID appears in references."""
    derived: Counter = Counter()
    file_size = path.stat().st_size
    with path.open("rb") as f, tqdm(
        total=file_size,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        desc="Pass 2/2 (citations)",
    ) as pbar:
        for raw in f:
            pbar.update(len(raw))
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            rec = json.loads(line)
            paper_id = rec.get("id")
            for ref in ref_list(rec):
                if ref in target_ids and ref != paper_id:
                    derived[ref] += 1
    return derived


def print_comparison(sample: list[dict], derived: Counter) -> list[dict]:
    print("\n=== In-file citation check (sample) ===")
    print(
        f"{'id':<26} {'year':>4} {'n_citation':>10} {'derived':>8} {'ratio':>8}  title"
    )
    rows = []
    for paper in sorted(sample, key=lambda x: (x.get("year") or 0, x.get("id") or "")):
        pid = paper.get("id")
        n_cit = paper.get("n_citation")
        d = derived.get(pid, 0) if pid else 0
        if isinstance(n_cit, (int, float)) and n_cit > 0:
            ratio = d / n_cit
            ratio_s = f"{ratio:.3f}"
        elif n_cit == 0 and d == 0:
            ratio_s = "n/a"
            ratio = None
        else:
            ratio_s = "inf" if d > 0 else "n/a"
            ratio = None
        title = (paper.get("title") or "")[:60]
        print(
            f"{str(pid):<26} {paper.get('year')!s:>4} {n_cit!s:>10} {d:>8} {ratio_s:>8}  {title}"
        )
        rows.append(
            {
                "id": pid,
                "n_citation": n_cit,
                "derived": d,
                "ratio": ratio,
            }
        )
    return rows


def print_summary(stats: dict, rows: list[dict]) -> None:
    total = stats["total"]
    print("\n=== Summary ===")
    print(f"Total records:              {total:,}")
    print(f"Year range:                 {stats['min_year']} – {stats['max_year']}")
    print(
        f"Non-empty abstract:         {stats['with_abstract']:,} "
        f"({100 * stats['with_abstract'] / total:.1f}%)"
        if total
        else "Non-empty abstract:         0"
    )
    print(
        f"With references:            {stats['with_references']:,} "
        f"({100 * stats['with_references'] / total:.1f}%)"
        if total
        else "With references:            0"
    )
    print(f"Authors with null org:      {stats['null_org_authors']:,}")
    print(
        f"Refs per paper (min/med/max): "
        f"{stats['ref_count_min']} / {stats['ref_count_median']} / {stats['ref_count_max']}"
    )

    comparable = [
        r
        for r in rows
        if isinstance(r["n_citation"], (int, float)) and r["n_citation"] > 0
    ]
    if comparable:
        ratios = [r["derived"] / r["n_citation"] for r in comparable]
        under = sum(1 for x in ratios if x < 0.5)
        close = sum(1 for x in ratios if 0.5 <= x <= 1.5)
        over = sum(1 for x in ratios if x > 1.5)
        print(
            f"\nCitation spot-check ({len(rows)} papers, year ≤ {YEAR_CUTOFF}):"
        )
        print(
            f"  median(derived / n_citation) = {statistics.median(ratios):.3f} "
            f"(n={len(comparable)} with n_citation > 0)"
        )
        print(f"  ratio < 0.5: {under} | 0.5–1.5: {close} | > 1.5: {over}")
        if statistics.median(ratios) < 0.5:
            print(
                "  → n_citation looks inflated vs in-file refs; "
                "prefer deriving citation counts from `references`."
            )
        elif statistics.median(ratios) > 1.5:
            print(
                "  → derived counts often exceed n_citation; "
                "field may be incomplete — prefer derived counts."
            )
        else:
            print(
                "  → n_citation is roughly consistent with in-file references "
                "for this sample (still incomplete vs the full literature)."
            )
    else:
        print(
            "\nCitation spot-check: no sample papers with n_citation > 0 to compare."
        )


def main() -> int:
    args = parse_args()
    path: Path = args.path
    if not path.is_file():
        print(f"ERROR: file not found: {path}", file=sys.stderr)
        return 1

    print(f"File: {path} ({path.stat().st_size / (1024**3):.2f} GiB)")
    rng = random.Random(args.seed)

    stats, sample = pass1_stats_and_sample(path, args.sample_size, rng)
    print(
        f"\nPass 1 done: {stats['total']:,} records; "
        f"{stats['n_eligible_sample']:,} eligible (year ≤ {YEAR_CUTOFF}); "
        f"sample size {len(sample)}"
    )

    target_ids = {p["id"] for p in sample if p.get("id")}
    if len(target_ids) < len(sample):
        print(
            f"WARNING: {len(sample) - len(target_ids)} sample papers missing id",
            file=sys.stderr,
        )

    derived = pass2_in_file_citations(path, target_ids)
    rows = print_comparison(sample, derived)
    print_summary(stats, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
