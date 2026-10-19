#!/usr/bin/env python3
"""
Build yearly graph snapshots for Thesis C (docs/cdchgn_plan.md, Stage 1).

  python scripts/07_build_snapshots.py --config configs/cdchgn_style/stage1.yaml
  python scripts/07_build_snapshots.py --config configs/cdchgn_style/stage1.yaml --years 2023 2024 --force
  python scripts/07_build_snapshots.py --config configs/cdchgn_style/stage1.yaml --debug

Writes data/snapshots/<T>/graph.pt + sidecar.json and data/snapshots/global_index.json.
Reads only data/subset.jsonl and data/true_citation_timeline.json. See scripts/temporal/snapshots.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.temporal.snapshots import build_all, load_config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "cdchgn_style" / "stage1.yaml")
    ap.add_argument("--years", type=int, nargs="*", default=None)
    ap.add_argument("--force", action="store_true", help="rebuild even if cached")
    ap.add_argument("--debug", action="store_true", help="debug config: first N papers, snapshots 2023-2024, out_dir/debug")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.debug:
        cfg["debug"]["enabled"] = True
        cfg["snapshots"]["out_dir"] = cfg["snapshots"]["out_dir"] / "debug"
    for k in ("subset", "timeline"):
        if not cfg["data"][k].is_file():
            print(f"ERROR: missing {cfg['data'][k]}", file=sys.stderr)
            return 1
    print(f"Config: {args.config}  out_dir: {cfg['snapshots']['out_dir']}  debug: {cfg['debug']['enabled']}")
    sidecars = build_all(cfg, years=args.years, force=args.force)
    print("\n| T | papers | authors | cites | writes | train | val | val by pub year | refs to core papers after T |")
    print("|---|---:|---:|---:|---:|---:|---:|---|---:|")
    for sc in sidecars:
        print(f"| {sc['T']} | {sc['n_papers']:,} | {sc['n_authors']:,} | {sc['n_cites']:,} | {sc['n_writes']:,} | "
              f"{sc['n_train']:,} | {sc['n_val']:,} | {sc['n_val_by_pub_year']} | {sc['dropped_refs_to_core_papers_published_after_T']:,} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
