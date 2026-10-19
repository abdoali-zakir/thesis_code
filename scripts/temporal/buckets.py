#!/usr/bin/env python3
"""
Temporal bucket table for Track A predictions (docs/cdchgn_plan.md, "Metrics and buckets").

Buckets use citation history through 2024 only. The 2025 label year is never read.
Rules are applied in this order; the first match wins:

  early_bloomer   >= 60% of cites with year <= 2024 fall in the first two calendar
                  years of the paper's life (year in {pub, pub+1})
  late_bloomer    >= 60% of cites with year <= 2024 fall in 2023-2024
  sudden          largest single year in 2020-2024 is >= 2x the median non-zero
                  year in that window (needs >= 2 non-zero years in the window)
  steady          everything else with at least one cite through 2024
  no_cites_through_2024   zero cites through 2024 (the 60% rules are 0/0; kept
                  separate instead of being folded into "steady")

Every row is also stratified by paper age at origin 2024:
  age_1y = published 2024 (paper_age_years == 0 in the Thesis B CSVs)
  age_2y = published 2023 (paper_age_years == 1)

Known degeneracy, stated in the plan: for the 2023-2024 validation cohort every paper
with >= 1 cite through 2024 is an early bloomer by construction, because its whole
history is inside its first two years. The table makes that visible via the counts;
it does not re-order the rules to hide it. The multi-rule diagnostic shows how many
papers also satisfy late/sudden.

Usage:
  python scripts/temporal/buckets.py --holdout track_a
  python scripts/temporal/buckets.py --holdout track_a --csv models/foo.csv --pred-col predicted_growth_x
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from scripts.temporal.metrics import THESIS_B_CSVS, root_mean_squared_log_error  # noqa: E402

DEFAULT_TIMELINE = ROOT / "data" / "true_citation_timeline.json"
DEFAULT_SUBSET = ROOT / "data" / "subset.jsonl"
OUT_DIR = ROOT / "models" / "cdchgn_style"
DOC_DIR = ROOT / "docs" / "results"

ORIGIN = 2024
EARLY_SHARE = 0.60
LATE_SHARE = 0.60
LATE_YEARS = (2023, 2024)
SUDDEN_WINDOW = (2020, 2024)
SUDDEN_RATIO = 2.0

BUCKET_ORDER = ["early_bloomer", "late_bloomer", "sudden", "steady", "no_cites_through_2024"]
AGE_LABEL = {0: "age_1y (pub 2024)", 1: "age_2y (pub 2023)"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--holdout", choices=["track_a"], default="track_a")
    p.add_argument("--timeline", type=Path, default=DEFAULT_TIMELINE)
    p.add_argument("--subset", type=Path, default=DEFAULT_SUBSET,
                   help="only read if a CSV lacks paper_age_years")
    p.add_argument("--csv", type=Path, action="append", default=None,
                   help="extra CSV to score (repeatable); pair with --pred-col")
    p.add_argument("--pred-col", type=str, action="append", default=None)
    p.add_argument("--name", type=str, action="append", default=None)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--doc-dir", type=Path, default=DOC_DIR)
    return p.parse_args()


# ---------------------------------------------------------------------------
# History through 2024 and bucket assignment
# ---------------------------------------------------------------------------


def load_timeline(path: Path) -> dict[str, dict[int, int]]:
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    out: dict[str, dict[int, int]] = {}
    for pid, years in raw.items():
        d: dict[int, int] = {}
        for y, n in years.items():
            try:
                d[int(y)] = int(n)
            except (TypeError, ValueError):
                continue
        out[pid] = d
    return out


def history_through(timeline: dict[str, dict[int, int]], pid: str, max_year: int) -> dict[int, int]:
    return {y: n for y, n in (timeline.get(pid) or {}).items() if y <= max_year}


def rule_flags(hist: dict[int, int], pub_year: int) -> dict[str, bool]:
    """Evaluate every rule independently (for the multi-rule diagnostic)."""
    total = sum(hist.values())
    flags = {"early_bloomer": False, "late_bloomer": False, "sudden": False}
    if total == 0:
        return flags
    early = sum(n for y, n in hist.items() if pub_year <= y <= pub_year + 1)
    flags["early_bloomer"] = early / total >= EARLY_SHARE
    late = sum(n for y, n in hist.items() if LATE_YEARS[0] <= y <= LATE_YEARS[1])
    flags["late_bloomer"] = late / total >= LATE_SHARE
    window = [n for y, n in hist.items() if SUDDEN_WINDOW[0] <= y <= SUDDEN_WINDOW[1] and n > 0]
    if len(window) >= 2:
        flags["sudden"] = max(window) >= SUDDEN_RATIO * float(np.median(window))
    return flags


def assign_bucket(hist: dict[int, int], pub_year: int) -> str:
    if sum(hist.values()) == 0:
        return "no_cites_through_2024"
    f = rule_flags(hist, pub_year)
    for name in ("early_bloomer", "late_bloomer", "sudden"):
        if f[name]:
            return name
    return "steady"


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def pub_years_from_subset(path: Path, ids: set[str]) -> dict[str, int]:
    years: dict[str, int] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            pid = rec.get("id")
            if pid in ids and isinstance(rec.get("year"), int):
                years[pid] = rec["year"]
    return years


def load_predictions(csv_path: Path, pred_col: str, subset_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if pred_col not in df.columns:
        raise KeyError(f"{csv_path}: no column {pred_col!r}")
    keep = ["paper_id", "actual_growth", pred_col] + (["paper_age_years"] if "paper_age_years" in df.columns else [])
    df = df[keep].rename(columns={pred_col: "pred"})
    df["pred"] = pd.to_numeric(df["pred"], errors="coerce").fillna(0.0).clip(lower=0.0)
    if "paper_age_years" in df.columns:
        df["pub_year"] = ORIGIN - df["paper_age_years"].astype(int)
    else:
        print(f"  {csv_path.name}: no paper_age_years column; reading years from {subset_path}")
        years = pub_years_from_subset(subset_path, set(df.paper_id))
        df["pub_year"] = df.paper_id.map(years)
        df["paper_age_years"] = ORIGIN - df["pub_year"]
    df["age_stratum"] = df["paper_age_years"].map(AGE_LABEL).fillna("age_other")
    return df


def metrics_block(g: pd.DataFrame) -> dict:
    if len(g) == 0:
        return {"n": 0, "mae": float("nan"), "rmsle": float("nan"), "mean_actual": float("nan")}
    err = (g["pred"] - g["actual_growth"]).abs()
    return {
        "n": int(len(g)),
        "mae": float(err.mean()),
        "rmsle": root_mean_squared_log_error(g["pred"].to_numpy(), g["actual_growth"].to_numpy()),
        "mean_actual": float(g["actual_growth"].mean()),
    }


def bucket_table(df: pd.DataFrame, model: str) -> pd.DataFrame:
    rows = []
    strata = [s for s in AGE_LABEL.values() if s in set(df.age_stratum)] + ["all ages"]
    for stratum in strata:
        sub = df if stratum == "all ages" else df[df.age_stratum == stratum]
        for b in BUCKET_ORDER + ["all buckets"]:
            g = sub if b == "all buckets" else sub[sub.bucket == b]
            rows.append({"model": model, "age_stratum": stratum, "bucket": b, **metrics_block(g)})
    return pd.DataFrame(rows)


def multi_rule_diagnostic(df: pd.DataFrame) -> pd.DataFrame:
    """How many papers satisfy each rule independently, by age stratum."""
    out = []
    for stratum, sub in df.groupby("age_stratum", sort=True):
        out.append({
            "age_stratum": stratum,
            "n": len(sub),
            "n_zero_history": int(sub.flag_none.sum()),
            "n_early": int(sub.flag_early.sum()),
            "n_late": int(sub.flag_late.sum()),
            "n_sudden": int(sub.flag_sudden.sum()),
            "n_early_and_late": int((sub.flag_early & sub.flag_late).sum()),
        })
    return pd.DataFrame(out)


def fmt_table(t: pd.DataFrame) -> str:
    lines = ["| age stratum | bucket | n | MAE | RMSLE | mean actual |", "|---|---|---:|---:|---:|---:|"]
    for _, r in t.iterrows():
        if r.n == 0:
            lines.append(f"| {r.age_stratum} | {r.bucket} | 0 | - | - | - |")
        else:
            lines.append(f"| {r.age_stratum} | {r.bucket} | {r.n} | {r.mae:.4f} | {r.rmsle:.4f} | {r.mean_actual:.3f} |")
    return "\n".join(lines)


def fmt_diag(d: pd.DataFrame) -> str:
    lines = ["| age stratum | n | zero history | early | late | sudden | early and late |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for _, r in d.iterrows():
        lines.append(f"| {r.age_stratum} | {r.n} | {r.n_zero_history} | {r.n_early} | {r.n_late} | {r.n_sudden} | {r.n_early_and_late} |")
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    if not args.timeline.is_file():
        print(f"ERROR: timeline not found: {args.timeline}", file=sys.stderr)
        return 1

    jobs: list[tuple[str, Path, str]] = [(n, Path(p), c) for n, (p, c) in THESIS_B_CSVS.items() if Path(p).is_file()]
    if args.csv:
        cols = args.pred_col or []
        names = args.name or []
        if len(cols) != len(args.csv):
            print("ERROR: give one --pred-col per --csv", file=sys.stderr)
            return 1
        for i, (c, col) in enumerate(zip(args.csv, cols)):
            jobs.append((names[i] if i < len(names) else c.stem, c, col))
    if not jobs:
        print("ERROR: no prediction CSVs found", file=sys.stderr)
        return 1

    print(f"Timeline: {args.timeline}")
    timeline = load_timeline(args.timeline)

    all_tables, all_diags, md = [], [], []
    md.append(f"# Track A temporal buckets (origin {ORIGIN}, history through {ORIGIN} only)\n")
    md.append("Rules in order: early_bloomer, late_bloomer, sudden, steady; zero-history papers kept separate. "
              "age_1y = published 2024, age_2y = published 2023. Predictions clipped at 0. "
              "See scripts/temporal/buckets.py for definitions.\n")

    for model, csv_path, pred_col in jobs:
        print(f"\n=== {model}  ({csv_path.name}, {pred_col}) ===")
        df = load_predictions(csv_path, pred_col, args.subset)
        hists = [history_through(timeline, pid, ORIGIN) for pid in df.paper_id]
        df["bucket"] = [assign_bucket(h, int(y)) for h, y in zip(hists, df.pub_year)]
        flags = [rule_flags(h, int(y)) for h, y in zip(hists, df.pub_year)]
        df["flag_early"] = [f["early_bloomer"] for f in flags]
        df["flag_late"] = [f["late_bloomer"] for f in flags]
        df["flag_sudden"] = [f["sudden"] for f in flags]
        df["flag_none"] = [sum(h.values()) == 0 for h in hists]

        t = bucket_table(df, model)
        d = multi_rule_diagnostic(df)
        all_tables.append(t)
        all_diags.append(d.assign(model=model))
        print(fmt_table(t))
        print("\nrule diagnostic (independent rule hits):")
        print(fmt_diag(d))
        rel = csv_path.relative_to(ROOT) if csv_path.is_relative_to(ROOT) else csv_path
        md.append(f"\n## {model}\n\nCSV `{rel}`, column `{pred_col}`.\n")
        md.append(fmt_table(t))
        md.append("\nIndependent rule hits (a paper can satisfy several; the first in rule order wins):\n")
        md.append(fmt_diag(d))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.doc_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.out_dir / f"buckets_{args.holdout}.csv"
    out_md = args.doc_dir / f"buckets_{args.holdout}.md"
    pd.concat(all_tables, ignore_index=True).to_csv(out_csv, index=False)
    pd.concat(all_diags, ignore_index=True).to_csv(args.out_dir / f"buckets_{args.holdout}_rule_hits.csv", index=False)
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nSaved {out_csv}\nSaved {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
