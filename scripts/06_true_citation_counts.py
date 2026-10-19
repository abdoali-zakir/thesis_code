#!/usr/bin/env python3
"""
Derive true per-year citation counts for core-subset papers from the FULL
DBLP dump (any venue), not just core-to-core edges.

Output: data/true_citation_timeline.json
  { core_paper_id: { "YYYY": count_of_distinct_citers_published_that_year } }

Usage:
  python scripts/06_true_citation_counts.py
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SUBSET = ROOT / "data" / "subset.jsonl"
DEFAULT_FULL = ROOT / "data" / "DBLP-Citation-network-V18.jsonl"
DEFAULT_OUT = ROOT / "data" / "true_citation_timeline.json"
FEATURE_AS_OF_YEAR = 2024
SAMPLE_N = 20


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--subset", type=Path, default=DEFAULT_SUBSET)
    p.add_argument("--full", type=Path, default=DEFAULT_FULL)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sample-size", type=int, default=SAMPLE_N)
    return p.parse_args()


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


def load_core(subset_path: Path) -> dict[str, int]:
    """Return {core_paper_id: year} for every paper in the subset."""
    core: dict[str, int] = {}
    for rec in iter_jsonl(subset_path, "Loading core subset IDs"):
        pid = rec.get("id")
        year = rec.get("year")
        if isinstance(pid, str) and pid and isinstance(year, int):
            core[pid] = year
    return core


def core_only_cites_by_2024(subset_path: Path, core_ids: set[str]) -> dict[str, int]:
    """
    OLD way: citation_count_by_2024 from core-subset CITES only
    (citers that are themselves in subset.jsonl with year <= 2024).
    """
    counts: dict[str, int] = defaultdict(int)
    for rec in iter_jsonl(subset_path, "Core-only cites by 2024"):
        year = rec.get("year")
        if not isinstance(year, int) or year > FEATURE_AS_OF_YEAR:
            continue
        for ref in ref_list(rec):
            if isinstance(ref, str) and ref in core_ids:
                counts[ref] += 1
    return dict(counts)


def stream_true_timeline(
    full_path: Path, core_ids: set[str]
) -> dict[str, dict[str, int]]:
    """
    Single pass over the full DBLP dump.

    For every citing paper (any venue), each distinct reference into the
    core set contributes +1 to that core paper's count for the citer's
    publication year.
    """
    # core_id -> year_str -> distinct citer count
    timeline: dict[str, dict[str, int]] = {pid: {} for pid in core_ids}
    n_events = 0
    n_citers_hitting_core = 0

    for rec in iter_jsonl(full_path, "Streaming full DBLP"):
        year = rec.get("year")
        if not isinstance(year, int):
            continue
        citer_id = rec.get("id")
        year_str = str(year)

        # Distinct core targets cited by this paper (avoid double-counting
        # duplicate reference entries from the same citer).
        hits: set[str] = set()
        for ref in ref_list(rec):
            if isinstance(ref, str) and ref in core_ids:
                if citer_id == ref:
                    continue  # skip self-cite
                hits.add(ref)

        if not hits:
            continue

        n_citers_hitting_core += 1
        for cited_id in hits:
            bucket = timeline[cited_id]
            bucket[year_str] = bucket.get(year_str, 0) + 1
            n_events += 1

    print(
        f"\nRecorded {n_events:,} citation events from "
        f"{n_citers_hitting_core:,} citing papers onto the core set."
    )
    return timeline


def true_count_by_year(
    timeline: dict[str, dict[str, int]], pid: str, max_year: int
) -> int:
    years = timeline.get(pid) or {}
    total = 0
    for y_str, n in years.items():
        try:
            y = int(y_str)
        except ValueError:
            continue
        if y <= max_year:
            total += n
    return total


def print_sample_comparison(
    core: dict[str, int],
    timeline: dict[str, dict[str, int]],
    core_only: dict[str, int],
    seed: int,
    sample_size: int,
) -> None:
    rng = random.Random(seed)
    sample_ids = rng.sample(sorted(core.keys()), min(sample_size, len(core)))

    print(
        f"\n=== Sample of {len(sample_ids)} core papers "
        f"(citation_count_by_{FEATURE_AS_OF_YEAR}) ==="
    )
    print(
        f"{'paper_id':<26} {'year':>4} {'core_only':>10} "
        f"{'true_full':>10} {'ratio':>8}"
    )
    for pid in sample_ids:
        old = core_only.get(pid, 0)
        new = true_count_by_year(timeline, pid, FEATURE_AS_OF_YEAR)
        if old > 0:
            ratio_s = f"{new / old:.2f}"
        elif new == 0:
            ratio_s = "n/a"
        else:
            ratio_s = "inf"
        print(
            f"{pid:<26} {core[pid]:>4} {old:>10,} {new:>10,} {ratio_s:>8}"
        )


def print_overall_summary(
    core: dict[str, int],
    timeline: dict[str, dict[str, int]],
    core_only: dict[str, int],
) -> None:
    true_by_2024 = []
    core_by_2024 = []
    ratios_defined = []  # true/core where core > 0
    ratios_all = []  # true / max(core, 1) over all papers

    for pid in core:
        t = true_count_by_year(timeline, pid, FEATURE_AS_OF_YEAR)
        c = core_only.get(pid, 0)
        true_by_2024.append(t)
        core_by_2024.append(c)
        ratios_all.append(t / max(c, 1))
        if c > 0:
            ratios_defined.append(t / c)

    true_arr = np.asarray(true_by_2024, dtype=np.int64)
    core_arr = np.asarray(core_by_2024, dtype=np.int64)
    n_true_pos = int((true_arr > 0).sum())
    n_core_pos = int((core_arr > 0).sum())
    n_true_only = int(((true_arr > 0) & (core_arr == 0)).sum())

    print(f"\n=== Overall summary (n={len(core):,} core papers) ===")
    print(
        f"Papers with >0 true citations by {FEATURE_AS_OF_YEAR}:     "
        f"{n_true_pos:,} ({100 * n_true_pos / len(core):.1f}%)"
    )
    print(
        f"Papers with >0 core-only citations by {FEATURE_AS_OF_YEAR}: "
        f"{n_core_pos:,} ({100 * n_core_pos / len(core):.1f}%)"
    )
    print(
        f"Papers with true>0 but core-only==0:             {n_true_only:,}"
    )
    print(
        f"Mean true count by {FEATURE_AS_OF_YEAR}:  {true_arr.mean():.3f}  "
        f"(median {np.median(true_arr):.1f})"
    )
    print(
        f"Mean core-only by {FEATURE_AS_OF_YEAR}:   {core_arr.mean():.3f}  "
        f"(median {np.median(core_arr):.1f})"
    )
    r_all = np.asarray(ratios_all, dtype=np.float64)
    print(
        f"True/core-only ratio over all {len(core):,} papers "
        f"(core-only 0 → denom 1): mean={r_all.mean():.2f}  "
        f"median={np.median(r_all):.2f}"
    )
    if ratios_defined:
        r = np.asarray(ratios_defined, dtype=np.float64)
        print(
            f"True/core-only ratio where core-only > 0 (n={len(ratios_defined):,}): "
            f"mean={r.mean():.2f}  median={np.median(r):.2f}"
        )


def main() -> int:
    args = parse_args()
    for label, path in (
        ("subset", args.subset),
        ("full DBLP", args.full),
    ):
        if not path.is_file():
            print(f"ERROR: {label} not found: {path}", file=sys.stderr)
            return 1

    print(f"Subset: {args.subset}")
    print(f"Full:   {args.full} ({args.full.stat().st_size / (1024**3):.2f} GiB)")
    print(f"Out:    {args.out}")

    core = load_core(args.subset)
    core_ids = set(core.keys())
    print(f"Core papers loaded: {len(core):,}")

    timeline = stream_true_timeline(args.full, core_ids)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(timeline, f, ensure_ascii=False, separators=(",", ":"))
    print(
        f"Saved timeline → {args.out} "
        f"({args.out.stat().st_size / (1024**2):.1f} MiB)"
    )

    # Comparison needs a second pass over the small subset file only.
    core_only = core_only_cites_by_2024(args.subset, core_ids)
    print_sample_comparison(
        core, timeline, core_only, args.seed, args.sample_size
    )
    print_overall_summary(core, timeline, core_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
