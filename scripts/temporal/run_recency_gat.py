#!/usr/bin/env python3
"""
Train recency GATv2 variants sequentially with a hard wall-clock budget.

  ./venv-cuda/bin/python scripts/temporal/run_recency_gat.py --hours 4 --device cuda

Order: control (both cohorts) → alpha → time2vec. Stops when the budget is
exhausted; writes docs/results/recency_gat_status.json listing completed vs
"implemented, partial".
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "models" / "cdchgn_style"
STATUS = ROOT / "docs" / "results" / "recency_gat_status.json"
LOG_DIR = ROOT / "logs"

VARIANTS = [
    "gat_recency_control",
    "gat_recency_control_mature",
    "gat_recency_alpha",
    "gat_recency_alpha_mature",
    "gat_recency_t2v",
    "gat_recency_t2v_mature",
]


def metrics_complete(variant: str) -> bool:
    p = OUT / f"stage1_{variant}" / "metrics.json"
    if not p.is_file():
        return False
    m = json.loads(p.read_text())
    return list(m.get("seeds", [])) == [0, 1, 2, 3, 4]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=4.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--python", default=str(ROOT / "venv-cuda" / "bin" / "python"))
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    STATUS.parent.mkdir(parents=True, exist_ok=True)

    deadline = time.time() + args.hours * 3600
    completed, partial, pending = [], [], []
    t_start = time.time()
    print(f"recency GAT runner: budget {args.hours}h device={args.device} deadline in {args.hours}h", flush=True)

    for v in VARIANTS:
        if metrics_complete(v):
            print(f"SKIP {v}: already complete", flush=True)
            completed.append({"variant": v, "status": "complete", "note": "pre-existing"})
            continue
        remaining = deadline - time.time()
        if remaining <= 60:
            partial.append({"variant": v, "status": "implemented, partial", "reason": "4h wall-clock budget exhausted before start"})
            pending.extend(VARIANTS[VARIANTS.index(v) + 1 :])
            break
        log = LOG_DIR / f"recency_{v}.log"
        cmd = [
            args.python, "-u", str(ROOT / "scripts" / "temporal" / "train.py"),
            "--variant", v, "--device", args.device,
        ]
        if args.epochs:
            cmd += ["--epochs", str(args.epochs)]
        print(f"START {v} ({remaining/3600:.2f}h left) -> {log}", flush=True)
        t0 = time.time()
        with log.open("w") as f:
            proc = subprocess.run(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT)
        dt = time.time() - t0
        if proc.returncode == 0 and metrics_complete(v):
            completed.append({"variant": v, "status": "complete", "seconds": dt, "returncode": 0})
            print(f"DONE {v} in {dt:.0f}s", flush=True)
        else:
            partial.append({
                "variant": v,
                "status": "implemented, partial",
                "reason": f"train exited {proc.returncode} or metrics incomplete after {dt:.0f}s",
                "seconds": dt,
                "returncode": proc.returncode,
                "log": str(log.relative_to(ROOT)),
            })
            print(f"FAIL/PARTIAL {v} rc={proc.returncode} after {dt:.0f}s", flush=True)
            # continue to next if time remains; do not abort whole suite
        if time.time() >= deadline:
            rest = [x for x in VARIANTS if x not in {c["variant"] for c in completed} and x not in {p["variant"] for p in partial}]
            for r in rest:
                partial.append({"variant": r, "status": "implemented, partial", "reason": "4h wall-clock budget exhausted"})
            break

    status = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t_start)),
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "budget_hours": args.hours,
        "elapsed_hours": (time.time() - t_start) / 3600,
        "device": args.device,
        "completed": completed,
        "partial": partial,
        "variants": VARIANTS,
    }
    STATUS.write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2), flush=True)
    return 0 if not partial else 2


if __name__ == "__main__":
    raise SystemExit(main())
