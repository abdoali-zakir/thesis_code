#!/usr/bin/env python3
"""
Choose the Stage 3 decay alpha from the tuning slice only.

Reads models/cdchgn_style/stage1_decay_alpha<alpha>/metrics.json. The score is the mean over
seeds of `selection_auc_at_best` (AUC on the tuning slice at the chosen epoch). Validation AUC
is not read. The winner is written to models/cdchgn_style/stage3_alpha.json before any
validation number is printed.

    ./venv/bin/python scripts/temporal/select_alpha.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from scripts.temporal import snapshots as snap  # noqa: E402


def main() -> int:
    cfg = snap.load_config(ROOT / "configs" / "cdchgn_style" / "stage1.yaml")
    grid = [float(a) for a in cfg["stage3"]["alpha_grid"]]
    out_root = ROOT / cfg["output"]["dir"]
    rows = []
    for alpha in grid:
        path = out_root / f"stage1_decay_alpha{alpha}" / "metrics.json"
        if not path.is_file():
            print(f"missing {path}", file=sys.stderr)
            return 1
        m = json.loads(path.read_text(encoding="utf-8"))
        sel = [ps["selection_auc_at_best"] for ps in m["per_seed"]]
        rows.append({"alpha": alpha, "mean_tune_auc": sum(sel) / len(sel), "per_seed_tune_auc": sel,
                     "n_seeds": len(sel), "dir": str(path.parent.relative_to(ROOT))})
    rows.sort(key=lambda r: (-r["mean_tune_auc"], r["alpha"]))
    chosen = rows[0]
    record = {"chosen_alpha": chosen["alpha"], "score": "mean selection_auc_at_best on the tuning slice",
              "grid": rows, "note": "validation cohort was not used to choose alpha"}
    dest = out_root / "stage3_alpha.json"
    dest.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"chosen alpha {chosen['alpha']}  mean tune AUC {chosen['mean_tune_auc']:.4f}")
    for r in sorted(rows, key=lambda r: r["alpha"]):
        mark = "  <-- chosen" if r["alpha"] == chosen["alpha"] else ""
        print(f"  alpha {r['alpha']}: tune AUC {r['mean_tune_auc']:.4f}{mark}")
    print(f"Wrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
