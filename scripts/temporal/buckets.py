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

# Additional Track A prediction CSVs produced by scripts/temporal (scored if present).
EXTRA_TRACK_A_CSVS = {
    "lag_lightgbm": (OUT_DIR / "lag_lightgbm_predictions.csv", "predicted_growth_lag"),
    "lag_lightgbm_nolag": (OUT_DIR / "lag_lightgbm_nolag_predictions.csv", "predicted_growth_nolag"),
    # slice 3: Stage 2a tabular probe (step 1) and Stage 1 GNNs (steps 3-4); seed-0 predictions
    "stage2a_probe_degree": (OUT_DIR / "stage2a_probe_degree_predictions.csv", "predicted_growth"),
    "stage1_single_compat": (OUT_DIR / "stage1_single_compat" / "predictions.csv", "predicted_growth"),
    "stage1_single_clean": (OUT_DIR / "stage1_single_clean" / "predictions.csv", "predicted_growth"),
    "stage1_pooled": (OUT_DIR / "stage1_pooled" / "predictions.csv", "predicted_growth"),
}

# Slice families added in slice 2 (kept separate from the history buckets above).
#   growth_tier_2025     actual 2025 growth in {0, 1, 2-5, 6+}. OUTCOME-CONDITIONED: this slices on the
#                        label, so it is a diagnostic of where the error lives, not a deployable split.
#   cites_2024           zero vs non-zero citations received in calendar year 2024 (history, not label)
#   accel_tercile_age2   age-2 papers only: terciles of (cites in 2024 - cites in 2023); edges reported
GROWTH_TIER_EDGES = [-np.inf, 0, 1, 5, np.inf]
GROWTH_TIER_LABELS = ["growth 0", "growth 1", "growth 2-5", "growth 6+"]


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


def add_slices(df: pd.DataFrame, timeline: dict[str, dict[int, int]]) -> tuple[pd.DataFrame, dict]:
    """Attach the slice-2 columns. Returns (df, info) where info records tercile edges."""
    df = df.copy()
    df["growth_tier_2025"] = pd.cut(df["actual_growth"], GROWTH_TIER_EDGES, labels=GROWTH_TIER_LABELS).astype(str)
    c24 = np.array([(timeline.get(p) or {}).get(ORIGIN, 0) for p in df.paper_id], dtype=float)
    c23 = np.array([(timeline.get(p) or {}).get(ORIGIN - 1, 0) for p in df.paper_id], dtype=float)
    df["cites_2024"] = np.where(c24 > 0, "cites_2024 > 0", "cites_2024 = 0")
    df["accel"] = c24 - c23
    df["accel_tercile_age2"] = "n/a (age 1)"
    info = {}
    m = df["paper_age_years"] == 1
    if m.sum() >= 3:
        q1, q2 = np.quantile(df.loc[m, "accel"], [1 / 3, 2 / 3])
        edges = sorted({-np.inf, q1, q2, np.inf})
        labels = ["accel low", "accel mid", "accel high"][: len(edges) - 1]
        if len(edges) - 1 == 2:
            labels = ["accel low", "accel high"]
        df.loc[m, "accel_tercile_age2"] = pd.cut(df.loc[m, "accel"], edges, labels=labels, include_lowest=True).astype(str)
        info["accel_tercile_edges_age2"] = {
            "q1_3": float(q1), "q2_3": float(q2),
            "bins": [f"{labels[i]}: ({edges[i]}, {edges[i + 1]}]" for i in range(len(labels))],
        }
    return df, info


def slice_table(df: pd.DataFrame, model: str) -> pd.DataFrame:
    rows = []
    families = {
        "growth_tier_2025": GROWTH_TIER_LABELS,
        "cites_2024": ["cites_2024 = 0", "cites_2024 > 0"],
        "accel_tercile_age2": ["accel low", "accel mid", "accel high"],
    }
    strata = [s for s in AGE_LABEL.values() if s in set(df.age_stratum)] + ["all ages"]
    for fam, levels in families.items():
        for stratum in strata:
            if fam == "accel_tercile_age2" and stratum != "age_2y (pub 2023)":
                continue
            sub = df if stratum == "all ages" else df[df.age_stratum == stratum]
            for lv in levels:
                g = sub[sub[fam] == lv]
                rows.append({"model": model, "family": fam, "age_stratum": stratum, "slice": lv, **metrics_block(g)})
    return pd.DataFrame(rows)


def fmt_slices(t: pd.DataFrame) -> str:
    out = []
    for fam, sub in t.groupby("family", sort=False):
        title = {"growth_tier_2025": "Actual 2025 growth tier (outcome-conditioned diagnostic)",
                 "cites_2024": "Citations received in calendar 2024: zero vs non-zero",
                 "accel_tercile_age2": "Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)"}[fam]
        out.append(f"\n**{title}**\n")
        out.append("| age stratum | slice | n | MAE | RMSLE | mean actual |\n|---|---|---:|---:|---:|---:|")
        for _, r in sub.iterrows():
            if r.n == 0:
                out.append(f"| {r.age_stratum} | {r['slice']} | 0 | - | - | - |")
            else:
                out.append(f"| {r.age_stratum} | {r['slice']} | {r.n} | {r.mae:.4f} | {r.rmsle:.4f} | {r.mean_actual:.3f} |")
    return "\n".join(out)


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

    jobs: list[tuple[str, Path, str]] = [(n, Path(p), c) for n, (p, c) in {**THESIS_B_CSVS, **EXTRA_TRACK_A_CSVS}.items() if Path(p).is_file()]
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

    all_tables, all_diags, all_slices, md = [], [], [], []
    md.append(f"# Track A temporal buckets (origin {ORIGIN}, history through {ORIGIN} only)\n")
    md.append("Rules in order: early_bloomer, late_bloomer, sudden, steady; zero-history papers kept separate. "
              "age_1y = published 2024, age_2y = published 2023. Predictions clipped at 0. "
              "See scripts/temporal/buckets.py for definitions.\n")
    md.append("Slice families (slice 2): actual-2025-growth tier is outcome-conditioned (it splits on the label) and is a "
              "diagnostic only; cites_2024 is history (calendar-2024 citations, zero vs non-zero); the acceleration "
              "tercile is for age-2 papers only, on cites_2024 minus cites_2023, with edges reported per table.\n")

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
        df, slice_info = add_slices(df, timeline)
        s = slice_table(df, model)
        all_tables.append(t)
        all_diags.append(d.assign(model=model))
        all_slices.append(s)
        print(fmt_table(t))
        print("\nrule diagnostic (independent rule hits):")
        print(fmt_diag(d))
        print(fmt_slices(s))
        if slice_info:
            print(f"\nacceleration tercile edges (age 2): {slice_info['accel_tercile_edges_age2']['bins']}")
        rel = csv_path.relative_to(ROOT) if csv_path.is_relative_to(ROOT) else csv_path
        md.append(f"\n## {model}\n\nCSV `{rel}`, column `{pred_col}`.\n")
        md.append(fmt_table(t))
        md.append("\nIndependent rule hits (a paper can satisfy several; the first in rule order wins):\n")
        md.append(fmt_diag(d))
        md.append(fmt_slices(s))
        if slice_info:
            md.append(f"\nAcceleration tercile edges (age 2): {', '.join(slice_info['accel_tercile_edges_age2']['bins'])}\n")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.doc_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.out_dir / f"buckets_{args.holdout}.csv"
    out_md = args.doc_dir / f"buckets_{args.holdout}.md"
    pd.concat(all_tables, ignore_index=True).to_csv(out_csv, index=False)
    pd.concat(all_diags, ignore_index=True).to_csv(args.out_dir / f"buckets_{args.holdout}_rule_hits.csv", index=False)
    pd.concat(all_slices, ignore_index=True).to_csv(args.out_dir / f"buckets_{args.holdout}_slices.csv", index=False)
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nSaved {out_csv}\nSaved {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
