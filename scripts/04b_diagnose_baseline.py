#!/usr/bin/env python3
"""
Diagnose train/val distribution mismatch for the citation-growth baseline.

Reuses the same subset + feature/label derivation as scripts/04_train_baseline.py.

Usage:
  python scripts/04b_diagnose_baseline.py
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "data" / "subset.jsonl"
YEAR_LO, YEAR_HI = 2015, 2024


def _load_baseline_module():
    path = Path(__file__).resolve().parent / "04_train_baseline.py"
    spec = importlib.util.spec_from_file_location("train_baseline", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    return p.parse_args()


def pct_zero(values: list[int] | np.ndarray) -> float:
    if len(values) == 0:
        return float("nan")
    arr = np.asarray(values)
    return float((arr == 0).mean() * 100.0)


def print_by_year_table(rows: list[dict]) -> None:
    """(1) Mean / %zero of citation_count_by_2024 and growth, by pub year."""
    by_year: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        y = r["year"]
        if YEAR_LO <= y <= YEAR_HI:
            by_year[y].append(r)

    print("\n=== (1) By publication year: citation_count_by_2024 vs growth label ===")
    print(
        f"{'year':>6} {'n':>8} "
        f"{'c24_mean':>10} {'c24_%0':>8} "
        f"{'growth_mean':>12} {'growth_%0':>10}  split"
    )
    for y in range(YEAR_LO, YEAR_HI + 1):
        group = by_year.get(y, [])
        if not group:
            print(f"{y:>6} {'0':>8} {'—':>10} {'—':>8} {'—':>12} {'—':>10}")
            continue
        c24 = [r["citation_count_by_2024"] for r in group]
        growth = [r["actual_growth"] for r in group]
        split = "TRAIN" if y <= 2022 else "VAL"
        print(
            f"{y:>6} {len(group):>8,} "
            f"{np.mean(c24):>10.3f} {pct_zero(c24):>7.1f}% "
            f"{np.mean(growth):>12.3f} {pct_zero(growth):>9.1f}%  {split}"
        )
    print(
        "\nNote: features use citers with year <= 2024; growth = citers with "
        "year == 2025 (by_2025 − by_2024). Higher growth_%0 for older years "
        "is expected if few 2025 papers cite them in this core subset."
    )


def print_val_citer_year_breakdown(papers: list[dict], bl) -> None:
    """
    (2) For 2023-2024 papers, year distribution of their by-2025 citers.
    """
    id_to_year = {p["id"]: p["year"] for p in papers}
    val_ids = {pid for pid, y in id_to_year.items() if y in bl.VAL_YEARS}

    # citers of val papers with citer.year <= 2025, bucketed by citer year
    # Also track per-target lists for optional means.
    bucket_counts = Counter()  # "2025" | "2024" | "earlier"
    per_target_total: dict[str, int] = defaultdict(int)
    per_target_bucket: dict[str, Counter] = defaultdict(Counter)
    n_val_with_cites = 0

    for paper in papers:
        cy = paper["year"]
        if cy > bl.LABEL_END_YEAR:
            continue
        if cy == 2025:
            bucket = "2025"
        elif cy == 2024:
            bucket = "2024"
        else:
            bucket = "earlier"

        for ref in paper["references"]:
            if ref not in val_ids:
                continue
            bucket_counts[bucket] += 1
            per_target_total[ref] += 1
            per_target_bucket[ref][bucket] += 1

    n_val = len(val_ids)
    n_val_with_cites = sum(1 for pid in val_ids if per_target_total[pid] > 0)
    total_cites = sum(bucket_counts.values())

    print("\n=== (2) Citer-year mix for validation papers (pub year 2023–2024) ===")
    print(f"Validation papers:           {n_val:,}")
    print(f"  with ≥1 cite by end-2025:  {n_val_with_cites:,}")
    print(f"Total by-2025 citation edges onto val papers: {total_cites:,}")
    if total_cites == 0:
        print("  (no citing edges found)")
        return

    for key in ("2025", "2024", "earlier"):
        n = bucket_counts[key]
        print(f"  citers published in {key:<7}  {n:>8,}  ({100 * n / total_cites:5.1f}%)")

    # Among val papers that have any by-2025 cites, mean share of citers from 2025
    shares_2025 = []
    shares_2024 = []
    shares_earlier = []
    for pid in val_ids:
        tot = per_target_total[pid]
        if tot == 0:
            continue
        b = per_target_bucket[pid]
        shares_2025.append(b["2025"] / tot)
        shares_2024.append(b["2024"] / tot)
        shares_earlier.append(b["earlier"] / tot)

    if shares_2025:
        print(
            "\nAmong val papers with ≥1 by-2025 cite, mean fraction of citers from:"
        )
        print(f"  2025:    {100 * np.mean(shares_2025):5.1f}%")
        print(f"  2024:    {100 * np.mean(shares_2024):5.1f}%")
        print(f"  earlier: {100 * np.mean(shares_earlier):5.1f}%")

    # Growth edges are exactly the 2025-citer edges
    growth_edges = bucket_counts["2025"]
    print(
        f"\nGrowth-label mass for this cohort = cites from 2025 papers only: "
        f"{growth_edges:,} / {total_cites:,} "
        f"({100 * growth_edges / total_cites:.1f}% of all by-2025 cites)."
    )
    print(
        "If that share is large, val growth is driven by a thin recent citer "
        "slice (core-subset 2025 papers), not by a long citation history."
    )


def growth_histogram(train_growth: np.ndarray, val_growth: np.ndarray) -> None:
    """(3) Side-by-side text histogram of growth label."""
    # Buckets: 0, 1, 2, 3, 4, 5, 6-10, 11+
    edges = [0, 1, 2, 3, 4, 5, 6, 11]
    labels = ["0", "1", "2", "3", "4", "5", "6-10", "11+"]

    def bucketize(arr: np.ndarray) -> list[int]:
        counts = [0] * len(labels)
        for v in arr:
            v = int(v)
            if v <= 0:
                counts[0] += 1
            elif v == 1:
                counts[1] += 1
            elif v == 2:
                counts[2] += 1
            elif v == 3:
                counts[3] += 1
            elif v == 4:
                counts[4] += 1
            elif v == 5:
                counts[5] += 1
            elif v <= 10:
                counts[6] += 1
            else:
                counts[7] += 1
        return counts

    t_counts = bucketize(train_growth)
    v_counts = bucketize(val_growth)
    t_n, v_n = len(train_growth), len(val_growth)
    max_bar = 40

    def bar(frac: float) -> str:
        n = int(round(frac * max_bar))
        return "█" * n

    print("\n=== (3) Growth-label histogram: train vs validation ===")
    print(
        f"{'bucket':>8}  {'train_n':>10} {'train_%':>8}  {'val_n':>10} {'val_%':>8}  "
        f"{'train':<{max_bar}}  {'val':<{max_bar}}"
    )
    for lab, tc, vc in zip(labels, t_counts, v_counts):
        tp = 100 * tc / t_n if t_n else 0.0
        vp = 100 * vc / v_n if v_n else 0.0
        print(
            f"{lab:>8}  {tc:>10,} {tp:>7.1f}%  {vc:>10,} {vp:>7.1f}%  "
            f"{bar(tp / 100):<{max_bar}}  {bar(vp / 100):<{max_bar}}"
        )

    print(
        f"\n{'summary':>8}  "
        f"train mean={train_growth.mean():.3f}  median={np.median(train_growth):.3f}  "
        f"%0={pct_zero(train_growth):.1f}%  max={train_growth.max():.0f}"
    )
    print(
        f"{'':>8}  "
        f"val   mean={val_growth.mean():.3f}  median={np.median(val_growth):.3f}  "
        f"%0={pct_zero(val_growth):.1f}%  max={val_growth.max():.0f}"
    )
    _ = edges  # kept for readability of bucket design


def main() -> int:
    args = parse_args()
    path: Path = args.input
    if not path.is_file():
        print(f"ERROR: input not found: {path}", file=sys.stderr)
        return 1

    bl = _load_baseline_module()
    print(f"Input: {path}")
    print(
        f"Using derivation from 04_train_baseline.py "
        f"(feature_as_of={bl.FEATURE_AS_OF_YEAR}, label_end={bl.LABEL_END_YEAR}, "
        f"train_max={bl.TRAIN_MAX_YEAR}, val_years={sorted(bl.VAL_YEARS)})"
    )

    papers = bl.load_papers(path)
    cites_2024, cites_2025 = bl.derive_citation_counts(papers)
    rows = bl.build_dataset(papers, cites_2024, cites_2025)
    train_rows, val_rows = bl.split_train_val(rows)

    print(
        f"Loaded {len(papers):,} papers | eligible rows {len(rows):,} | "
        f"train {len(train_rows):,} | val {len(val_rows):,}"
    )

    print_by_year_table(rows)
    print_val_citer_year_breakdown(papers, bl)

    train_growth = np.array([r["actual_growth"] for r in train_rows], dtype=np.int64)
    val_growth = np.array([r["actual_growth"] for r in val_rows], dtype=np.int64)
    growth_histogram(train_growth, val_growth)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
