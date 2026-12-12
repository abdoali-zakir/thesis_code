#!/usr/bin/env python3
"""
Recompute Stage 4 Track B paired tests after a parent re-run, and regenerate
docs/results/stage4_gnn.md with per-horizon tables, persistence comparisons,
and log1p sanity. Does not retrain GNN models.

  ./venv/bin/python scripts/temporal/stage4_report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from scripts.temporal.metrics import mean_absolute_log_error, root_mean_squared_log_error  # noqa: E402

STYLE = ROOT / "models" / "cdchgn_style"
BASE = STYLE / "stage4_baselines"
GNN = STYLE / "stage4_gnn"
POOLED = STYLE / "stage4_gnn_pooled"
HORIZONS = [1, 2, 3, 4, 5]
KEYS = [f"Y{k}" for k in HORIZONS] + ["overall"]


def outcome(mean_delta: float, std_delta: float, *, lower_better: bool) -> str:
    """
    mean_delta is parent - child for RMSLE (positive => child better).
    For AUC-style, pass child - parent as mean_delta with lower_better=False.
    """
    good = mean_delta if not lower_better else mean_delta  # already signed good-positive
    if good > std_delta:
        return "improved"
    if good < -std_delta:
        return "worse"
    return "no difference"


def paired_rmsle(child_per_seed: list[float], parent_per_seed: list[float]) -> dict:
    c = np.asarray(child_per_seed, dtype=float)
    p = np.asarray(parent_per_seed, dtype=float)
    d = p - c  # positive => child better (lower RMSLE)
    std = float(d.std(ddof=1)) if len(d) > 1 else 0.0
    mean = float(d.mean())
    return {
        "mean_delta_parent_minus_child": mean,
        "std_delta": std,
        "per_seed": d.tolist(),
        "accept": bool(mean > std),  # legacy flag == improved
        "outcome": outcome(mean, std, lower_better=True),
        "child_mean": float(c.mean()),
        "parent_mean": float(p.mean()),
        "child_std": float(c.std(ddof=1)) if len(c) > 1 else 0.0,
        "parent_std": float(p.std(ddof=1)) if len(p) > 1 else 0.0,
    }


def load_parent() -> dict:
    return json.loads((ROOT / "docs" / "results" / "stage4_baselines_lag_lightgbm_metrics.json").read_text())


def parent_seed_metric(parent: dict, key: str, metric: str) -> list[float]:
    return [float(ps["scores"][key][metric]) for ps in parent["per_seed"]]


def score_df(df: pd.DataFrame, pred_prefix: str = "pred_Y") -> dict:
    y = np.column_stack([df[f"Y{k}"].to_numpy(dtype=float) for k in HORIZONS])
    p = np.column_stack([df[f"{pred_prefix}{k}"].to_numpy(dtype=float) for k in HORIZONS])
    out = {}
    for j, k in enumerate(HORIZONS):
        out[f"Y{k}"] = {
            "n": int(len(df)),
            "male": mean_absolute_log_error(p[:, j], y[:, j]),
            "rmsle": root_mean_squared_log_error(p[:, j], y[:, j]),
            "mean_log1p_pred": float(np.log1p(np.clip(p[:, j], 0, None)).mean()),
            "mean_log1p_true": float(np.log1p(np.clip(y[:, j], 0, None)).mean()),
            "mean_pred": float(p[:, j].mean()),
            "mean_true": float(y[:, j].mean()),
        }
    out["overall"] = {
        "n": int(y.size),
        "male": mean_absolute_log_error(p.reshape(-1), y.reshape(-1)),
        "rmsle": root_mean_squared_log_error(p.reshape(-1), y.reshape(-1)),
        "mean_log1p_pred": float(np.log1p(np.clip(p, 0, None)).mean()),
        "mean_log1p_true": float(np.log1p(np.clip(y, 0, None)).mean()),
        "mean_pred": float(p.mean()),
        "mean_true": float(y.mean()),
    }
    return out


def deterministic_baseline(name: str) -> dict:
    """persistence / mean_by_age: single prediction file, no seed variance."""
    path = BASE / f"{name}_predictions.csv"
    df = pd.read_csv(path)
    scores = score_df(df)
    summary = {
        k: {
            "male": {"mean": scores[k]["male"], "std": 0.0, "per_seed": [scores[k]["male"]]},
            "rmsle": {"mean": scores[k]["rmsle"], "std": 0.0, "per_seed": [scores[k]["rmsle"]]},
        }
        for k in KEYS
    }
    sanity = {
        k: {
            "mean_log1p_pred": scores[k]["mean_log1p_pred"],
            "mean_log1p_true": scores[k]["mean_log1p_true"],
            "mean_pred": scores[k]["mean_pred"],
            "mean_true": scores[k]["mean_true"],
        }
        for k in KEYS
    }
    return {"name": name, "n_seeds": 1, "summary": summary, "sanity": sanity, "scores": scores}


def lgbm_model(parent: dict) -> dict:
    summary = parent["summary"]
    # rebuild sanity from all-seeds predictions
    pred_path = BASE / "lag_lightgbm_predictions_all_seeds.csv"
    sanity = {k: {"mean_log1p_pred": [], "mean_log1p_true": [], "mean_pred": [], "mean_true": []} for k in KEYS}
    if pred_path.is_file():
        df = pd.read_csv(pred_path)
        per_seed_sanity = []
        for seed, g in df.groupby("seed"):
            sc = score_df(g)
            per_seed_sanity.append(sc)
        for k in KEYS:
            sanity[k] = {
                "mean_log1p_pred": float(np.mean([s[k]["mean_log1p_pred"] for s in per_seed_sanity])),
                "mean_log1p_true": float(np.mean([s[k]["mean_log1p_true"] for s in per_seed_sanity])),
                "mean_pred": float(np.mean([s[k]["mean_pred"] for s in per_seed_sanity])),
                "mean_true": float(np.mean([s[k]["mean_true"] for s in per_seed_sanity])),
                "per_seed_log1p_pred": [s[k]["mean_log1p_pred"] for s in per_seed_sanity],
            }
    return {
        "name": "lag_lightgbm_multi",
        "n_seeds": len(parent["seeds"]),
        "summary": summary,
        "sanity": sanity,
        "per_seed": parent["per_seed"],
        "seeds": parent["seeds"],
    }


def gnn_model(dir_path: Path, name: str, parent: dict) -> dict:
    metrics = json.loads((dir_path / "metrics.json").read_text())
    # recompute paired vs (possibly updated) parent
    paired = {}
    for key in KEYS:
        child = [float(ps["scores"][key]["rmsle"]) for ps in metrics["per_seed"]]
        par = parent_seed_metric(parent, key, "rmsle")
        paired[key] = paired_rmsle(child, par)
    metrics["paired_vs_parent"] = {
        "parent": "lag_lightgbm_multi",
        "comparison_role": "primary",
        "primary_metric": "rmsle",
        **paired,
    }
    # sanity from predictions_all_seeds
    pred_path = dir_path / "predictions_all_seeds.csv"
    sanity = {}
    if pred_path.is_file():
        df = pd.read_csv(pred_path)
        per = []
        for seed, g in df.groupby("seed"):
            per.append(score_df(g))
        for k in KEYS:
            sanity[k] = {
                "mean_log1p_pred": float(np.mean([s[k]["mean_log1p_pred"] for s in per])),
                "mean_log1p_true": float(np.mean([s[k]["mean_log1p_true"] for s in per])),
                "mean_pred": float(np.mean([s[k]["mean_pred"] for s in per])),
                "mean_true": float(np.mean([s[k]["mean_true"] for s in per])),
            }
    metrics["sanity_log1p"] = sanity
    # write updated metrics back (paired only; GNN scores unchanged)
    (dir_path / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")
    tracked = ROOT / "docs" / "results" / f"{name}_metrics.json"
    tracked.write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")
    return {
        "name": name,
        "n_seeds": len(metrics["seeds"]),
        "summary": metrics["summary"],
        "paired_vs_parent": metrics["paired_vs_parent"],
        "sanity": sanity,
        "validity": metrics.get("validity", "ok"),
        "runtime": metrics.get("runtime") or json.loads((dir_path / "runtime.json").read_text()),
        "metrics": metrics,
    }


def beats_persistence(model_rmsle: float, pers_rmsle: float) -> str:
    return "yes" if model_rmsle < pers_rmsle else "no"


def fmt_ms(mean: float, std: float) -> str:
    if std == 0:
        return f"{mean:.6f}"
    return f"{mean:.6f} ± {std:.6f}"


def write_stage4_gnn_md(models: dict, pers: dict) -> None:
    lines = [
        "# Stage 4 Track B GNN (five-horizon sage_cites)",
        "",
        "Parent: multi-output lag LightGBM (`lag_lightgbm_multi`), with "
        "`random_state` / `bagging_seed` / `feature_fraction_seed` all set per seed. "
        "Primary metric RMSLE (lower better). Outcome wording per GROUND_RULES (o): "
        "**improved** / **worse** / **no difference**.",
        "",
        f"- Stacked GNN validity: **{models['stage4_gnn']['validity']}**. "
        f"Pooled validity: **{models['stage4_gnn_pooled']['validity']}**.",
        f"- Device/torch (stacked): `{models['stage4_gnn']['runtime'].get('device')}` / "
        f"`{models['stage4_gnn']['runtime'].get('torch')}`.",
        f"- Device/torch (pooled): `{models['stage4_gnn_pooled']['runtime'].get('device')}` / "
        f"`{models['stage4_gnn_pooled']['runtime'].get('torch')}`.",
        f"- Baselines runtime: see `models/cdchgn_style/stage4_baselines/runtime.json` "
        f"(device cpu; torch_build recorded).",
        "",
        "## Per-horizon RMSLE (mean ± std)",
        "",
    ]
    # header
    names = ["persistence", "mean_by_age", "lag_lightgbm_multi", "stage4_gnn", "stage4_gnn_pooled"]
    lines.append("| set | " + " | ".join(names) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(names)) + "|")
    for key in KEYS:
        cells = []
        for n in names:
            s = models[n]["summary"][key]["rmsle"]
            cells.append(fmt_ms(s["mean"], s["std"]))
        lines.append(f"| {key} | " + " | ".join(cells) + " |")

    lines += ["", "## Per-horizon MALE (mean ± std)", "",
              "| set | " + " | ".join(names) + " |",
              "|---|" + "|".join(["---:"] * len(names)) + "|"]
    for key in KEYS:
        cells = []
        for n in names:
            s = models[n]["summary"][key]["male"]
            cells.append(fmt_ms(s["mean"], s["std"]))
        lines.append(f"| {key} | " + " | ".join(cells) + " |")

    # beats persistence
    lines += ["", "## Beats persistence on RMSLE?", "",
              "| set | mean_by_age | lag_lightgbm_multi | stage4_gnn | stage4_gnn_pooled |",
              "|---|---|---|---|---|"]
    for key in KEYS:
        pr = pers["summary"][key]["rmsle"]["mean"]
        row = [key]
        for n in ["mean_by_age", "lag_lightgbm_multi", "stage4_gnn", "stage4_gnn_pooled"]:
            row.append(beats_persistence(models[n]["summary"][key]["rmsle"]["mean"], pr))
        lines.append("| " + " | ".join(row) + " |")

    # paired per horizon vs parent
    lines += ["", "## Paired vs lag_lightgbm_multi (RMSLE; Δ = parent − child)", ""]
    for n in ("stage4_gnn", "stage4_gnn_pooled"):
        lines.append(f"### {n}")
        lines.append("")
        lines.append("| set | child RMSLE | parent RMSLE | Δ mean ± std | outcome |")
        lines.append("|---|---:|---:|---|---|")
        for key in KEYS:
            b = models[n]["paired_vs_parent"][key]
            lines.append(
                f"| {key} | {b['child_mean']:.6f} | {b['parent_mean']:.6f} | "
                f"{b['mean_delta_parent_minus_child']:+.6f} ± {b['std_delta']:.6f} | "
                f"**{b['outcome']}** |"
            )
        lines.append("")

    # sanity log1p
    lines += ["", "## Sanity: mean predicted vs mean actual log1p count", "",
              "| model | set | mean log1p(pred) | mean log1p(true) | mean pred | mean true |",
              "|---|---|---:|---:|---:|---:|"]
    for n in names:
        for key in KEYS:
            s = models[n]["sanity"][key]
            lines.append(
                f"| {n} | {key} | {s['mean_log1p_pred']:.6f} | {s['mean_log1p_true']:.6f} | "
                f"{s['mean_pred']:.6f} | {s['mean_true']:.6f} |"
            )

    lines += [
        "",
        "## Track A Y1 (existing sage_cites; separate cohort)",
        "",
    ]
    ta = STYLE / "stage1_sage_cites" / "metrics.json"
    if ta.is_file():
        raw = json.loads(ta.read_text())
        sa = raw["summary"]["all"]
        lines.append(
            f"- `sage_cites` Track A: AUC {sa['auc']['mean']:.4f} ± {sa['auc']['std']:.4f}, "
            f"RMSLE {sa['rmsle']['mean']:.4f} ± {sa['rmsle']['std']:.4f}, "
            f"MALE {sa['male']['mean']:.4f} ± {sa['male']['std']:.4f}."
        )
    lines += [
        "",
        "## Runtime",
        "",
        f"- stage4_gnn seconds/seed: {models['stage4_gnn']['runtime'].get('seconds_per_seed')}",
        f"- stage4_gnn_pooled seconds/seed: {models['stage4_gnn_pooled']['runtime'].get('seconds_per_seed')}",
        "",
        "Artefacts under `models/cdchgn_style/stage4_gnn/` and `stage4_gnn_pooled/`. "
        "Baselines under `models/cdchgn_style/stage4_baselines/`.",
        "",
    ]
    path = ROOT / "docs" / "results" / "stage4_gnn.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {path}")


def main() -> int:
    # copy fresh baseline metrics into docs/
    for name in ("metrics", "persistence_metrics", "mean_by_age_metrics", "lag_lightgbm_metrics"):
        src = BASE / f"{name if name != 'metrics' else 'metrics'}.json"
        # map names
    mapping = {
        BASE / "metrics.json": ROOT / "docs" / "results" / "stage4_baselines_metrics.json",
        BASE / "persistence_metrics.json": ROOT / "docs" / "results" / "stage4_baselines_persistence_metrics.json",
        BASE / "mean_by_age_metrics.json": ROOT / "docs" / "results" / "stage4_baselines_mean_by_age_metrics.json",
        BASE / "lag_lightgbm_metrics.json": ROOT / "docs" / "results" / "stage4_baselines_lag_lightgbm_metrics.json",
    }
    for src, dst in mapping.items():
        if src.is_file():
            dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
            print(f"copied {src.name} -> {dst.relative_to(ROOT)}")

    parent = load_parent()
    print(
        "parent overall RMSLE",
        parent["summary"]["overall"]["rmsle"],
        "unique seeds",
        len(set(round(x, 10) for x in parent["summary"]["overall"]["rmsle"]["per_seed"])),
    )

    pers = deterministic_baseline("persistence")
    mba = deterministic_baseline("mean_by_age")
    lgbm = lgbm_model(parent)
    gnn = gnn_model(GNN, "stage4_gnn", parent)
    pooled = gnn_model(POOLED, "stage4_gnn_pooled", parent)

    # also refresh pooled md briefly
    models = {
        "persistence": pers,
        "mean_by_age": mba,
        "lag_lightgbm_multi": lgbm,
        "stage4_gnn": gnn,
        "stage4_gnn_pooled": pooled,
    }
    write_stage4_gnn_md(models, pers)

    # print console table for the user
    print("\n=== RMSLE mean±std ===")
    hdr = f"{'set':8s} " + " ".join(f"{n:22s}" for n in models)
    print(hdr)
    for key in KEYS:
        cells = []
        for n, m in models.items():
            s = m["summary"][key]["rmsle"]
            cells.append(f"{s['mean']:.4f}±{s['std']:.4f}")
        print(f"{key:8s} " + " ".join(f"{c:22s}" for c in cells))

    print("\n=== Beats persistence? ===")
    for key in KEYS:
        pr = pers["summary"][key]["rmsle"]["mean"]
        bits = []
        for n in ["mean_by_age", "lag_lightgbm_multi", "stage4_gnn", "stage4_gnn_pooled"]:
            bits.append(f"{n}={beats_persistence(models[n]['summary'][key]['rmsle']['mean'], pr)}")
        print(key, *bits)

    print("\n=== Paired outcomes vs parent ===")
    for n in ("stage4_gnn", "stage4_gnn_pooled"):
        for key in KEYS:
            b = models[n]["paired_vs_parent"][key]
            print(f"{n} {key}: Δ {b['mean_delta_parent_minus_child']:+.4f}±{b['std_delta']:.4f} -> {b['outcome']}")

    print("\n=== Sanity log1p ===")
    for n, m in models.items():
        for key in ("Y1", "overall"):
            s = m["sanity"][key]
            print(f"{n} {key}: log1p pred={s['mean_log1p_pred']:.4f} true={s['mean_log1p_true']:.4f}")

    # runtime confirm
    for label, path in [
        ("baselines", BASE / "runtime.json"),
        ("stage4_gnn", GNN / "runtime.json"),
        ("pooled", POOLED / "runtime.json"),
    ]:
        rt = json.loads(path.read_text())
        print(f"runtime {label}: device={rt.get('device')} torch={rt.get('torch') or rt.get('torch_build')}")

    # dump a small report json for headline
    report = {
        "models": {
            n: {
                "summary": m["summary"],
                "sanity": m.get("sanity"),
                "paired_vs_parent": m.get("paired_vs_parent"),
                "validity": m.get("validity"),
            }
            for n, m in models.items()
        }
    }
    (ROOT / "docs" / "results" / "stage4_track_b_table.json").write_text(
        json.dumps(report, indent=2, default=float), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
