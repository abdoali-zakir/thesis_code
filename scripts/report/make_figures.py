#!/usr/bin/env python3
"""
Regenerate docs/report/figures/ from on-disk results (no training).

Reads docs/results/ablation.json, sensitivity.md / sensitivity_status.json,
stage4 metrics, and data/true_citation_timeline.json. Writes PNG (300 dpi) + PDF
and captions.md. Colour-blind-safe Okabe–Ito palette.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "report" / "figures"
ABLATION = ROOT / "docs" / "results" / "ablation.json"
SENS = ROOT / "docs" / "results" / "sensitivity_status.json"
SENS_MD = ROOT / "docs" / "results" / "sensitivity.md"
STAGE4 = ROOT / "docs" / "results" / "stage4_gnn.md"
STAGE4_JSON = ROOT / "docs" / "results" / "stage4_gnn_metrics.json"
STAGE4_POOL = ROOT / "docs" / "results" / "stage4_gnn_pooled_metrics.json"
STAGE4_BASE = ROOT / "docs" / "results" / "stage4_baselines_metrics.json"
PERS = ROOT / "models" / "cdchgn_style" / "stage4_baselines" / "persistence_metrics.json"
MBA = ROOT / "models" / "cdchgn_style" / "stage4_baselines" / "mean_by_age_metrics.json"
LGB4 = ROOT / "models" / "cdchgn_style" / "stage4_baselines" / "lag_lightgbm_metrics.json"
TIMELINE = ROOT / "data" / "true_citation_timeline.json"
LIGHT_A = ROOT / "models" / "cdchgn_style" / "sensitivity" / "lag_leaves15_lr0p05_track_a.json"
LIGHT_M = ROOT / "models" / "cdchgn_style" / "sensitivity" / "lag_leaves15_lr0p05_mature.json"
SAGE_SENS_A = ROOT / "models" / "cdchgn_style" / "stage1_sage_sens_h128_lr0p001_d0p0" / "metrics.json"
SAGE_SENS_M = ROOT / "models" / "cdchgn_style" / "stage1_sage_sens_h128_lr0p001_d0p0_mature" / "metrics.json"

# Okabe–Ito
C = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "grey": "#999999",
}


def save(fig: plt.Figure, stem: str) -> list[Path]:
    OUT.mkdir(parents=True, exist_ok=True)
    png = OUT / f"{stem}.png"
    pdf = OUT / f"{stem}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return [png, pdf]


def load_ablation() -> dict:
    return json.loads(ABLATION.read_text(encoding="utf-8"))


def auc_all(models: dict, name: str) -> tuple[float, float, int] | None:
    m = models.get(name)
    if not m:
        return None
    a = m["strata"]["all"]["auc"]
    return float(a["mean"]), float(a["std"]), int(m.get("n_seeds", 1))


def fig1_ranking(ab: dict) -> tuple[list[Path], str]:
    """Track A and mature AUC ranking bars with std; Thesis B marked single-run."""
    order_ta = [
        "tabemb_title_abs", "lag_lightgbm", "tabemb_both", "tabemb_trajectory", "tabemb_keyword",
        "emb_traj_sage", "stage2a_degree", "sage_cites", "emb_both_sage", "baseline_stageBC", "gnn",
        "stage3_recency", "stage2a_sage_cites", "gat_recency_alpha", "gat_recency_control",
        "stage1_single_clean", "emb_title_sage", "gat_recency_t2v", "stage2a_single", "emb_kw_sage",
        "stage1_concat", "stage1_pooled", "gcn", "gat",
    ]
    labels = {
        "baseline_stageBC": "Thesis B LightGBM",
        "gnn": "Thesis B GraphSAGE",
        "lag_lightgbm": "lag LightGBM",
        "stage1_single_clean": "single_clean",
        "stage1_pooled": "pooled",
        "stage1_concat": "concat",
        "stage3_recency": "decay α0.1",
        "stage2a_degree": "stage2a degree",
        "stage2a_single": "stage2a single",
        "stage2a_sage_cites": "stage2a sage",
        "tabemb_title_abs": "title/abs LGB",
        "tabemb_keyword": "keyword LGB",
        "tabemb_trajectory": "trajectory LGB",
        "tabemb_both": "both LGB",
        "gat_recency_control": "GATv2 root-skip",
        "gat_recency_alpha": "GATv2 α",
        "gat_recency_t2v": "GATv2 T2V",
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 8), sharey=False)
    outs: list[Path] = []
    for ax, cohort, title in [
        (axes[0], "track_a", "Track A AUC"),
        (axes[1], "track_a_mature", "Mature holdout AUC"),
    ]:
        models = ab["models"][cohort]
        rows = []
        for name in order_ta:
            got = auc_all(models, name)
            if got is None:
                continue
            rows.append((labels.get(name, name), *got, name in ("baseline_stageBC", "gnn")))
        rows.sort(key=lambda r: r[1])
        names = [r[0] for r in rows]
        means = [r[1] for r in rows]
        stds = [r[2] for r in rows]
        single = [r[4] for r in rows]
        colors = [C["grey"] if s else C["blue"] for s in single]
        y = np.arange(len(names))
        ax.barh(y, means, xerr=stds, color=colors, ecolor=C["black"], capsize=2, height=0.7)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=8)
        ax.set_xlabel("AUC")
        ax.set_title(title)
        ax.set_xlim(0.62, 0.82 if cohort == "track_a_mature" else 0.76)
        ax.axvline(0.0, color=C["black"], lw=0.5)
    axes[0].legend(
        handles=[Patch(color=C["blue"], label="Five seeds (mean ± std)"),
                 Patch(color=C["grey"], label="Thesis B single run")],
        loc="lower right", fontsize=8,
    )
    fig.suptitle("Citation-growth AUC ranking", fontsize=12)
    fig.tight_layout()
    outs = save(fig, "fig1_auc_ranking")
    cap = (
        "Figure 1. Track A (left) and mature-holdout (right) AUC means with seed standard-deviation "
        "error bars from docs/results/ablation.json. Grey bars are Thesis B single shipped runs "
        "(std shown as zero)."
    )
    return outs, cap


def fig2_tuned_vs_default() -> tuple[list[Path], str]:
    light_a = json.loads(LIGHT_A.read_text())["summary"]["all"]["auc"]
    light_m = json.loads(LIGHT_M.read_text())["summary"]["all"]["auc"]
    sage_a = json.loads(SAGE_SENS_A.read_text())["summary"]["all"]["auc"]
    sage_m = json.loads(SAGE_SENS_M.read_text())["summary"]["all"]["auc"]
    ab = load_ablation()
    def_a = ab["models"]["track_a"]["lag_lightgbm"]["strata"]["all"]["auc"]
    def_m = ab["models"]["track_a_mature"]["lag_lightgbm"]["strata"]["all"]["auc"]
    sage_def_a = ab["models"]["track_a"]["sage_cites"]["strata"]["all"]["auc"]
    sage_def_m = ab["models"]["track_a_mature"]["sage_cites"]["strata"]["all"]["auc"]

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    for ax, title, pairs in [
        (axes[0], "LightGBM (leaves/lr)", [
            ("Track A default\n(31 / 0.1)", def_a["mean"], def_a["std"]),
            ("Track A selected\n(15 / 0.05)", light_a["mean"], light_a["std"]),
            ("Mature default", def_m["mean"], def_m["std"]),
            ("Mature selected", light_m["mean"], light_m["std"]),
        ]),
        (axes[1], "sage_cites (hidden/lr/drop)", [
            ("Track A default\n(64 / 1e-3 / 0)", sage_def_a["mean"], sage_def_a["std"]),
            ("Track A selected\n(128 / 1e-3 / 0)", sage_a["mean"], sage_a["std"]),
            ("Mature default", sage_def_m["mean"], sage_def_m["std"]),
            ("Mature selected", sage_m["mean"], sage_m["std"]),
        ]),
    ]:
        x = np.arange(len(pairs))
        means = [p[1] for p in pairs]
        stds = [p[2] for p in pairs]
        cols = [C["sky"], C["orange"], C["sky"], C["orange"]]
        ax.bar(x, means, yerr=stds, color=cols, ecolor=C["black"], capsize=3, width=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels([p[0] for p in pairs], fontsize=7)
        ax.set_ylabel("AUC")
        ax.set_title(title)
        ax.set_ylim(0.70, 0.81)
    axes[0].legend(
        handles=[Patch(color=C["sky"], label="Default (headline)"),
                 Patch(color=C["orange"], label="Tune-slice selected")],
        fontsize=8,
    )
    fig.suptitle("Sensitivity: selected config vs headline default (5 seeds)")
    fig.tight_layout()
    outs = save(fig, "fig2_tuned_vs_default")
    cap = (
        "Figure 2. Five-seed AUC for headline defaults versus tune-slice selected LightGBM "
        "(leaves=15, lr=0.05) and sage_cites (hidden=128), from sensitivity metrics JSON and ablation.json. "
        "Headline defaults remain the primary protocol."
    )
    return outs, cap


def fig3_forest(ab: dict) -> tuple[list[Path], str]:
    rows = [
        r for r in ab["rows"]
        if r.get("comparison_role") == "primary"
        and r.get("metric") == "auc"
        and r.get("cohort") in ("track_a", "track_a_mature")
        and r.get("mean_delta") is not None
        and r.get("std_delta") is not None
        and r.get("outcome") in ("improved", "worse", "no difference")
    ]
    # acceptance: mean > std in good direction (GROUND_RULES (o))
    labels, means, stds, colors = [], [], [], []
    for r in rows:
        lab = (
            f"{r['cohort'].replace('track_a_mature','mature').replace('track_a','TA')}: "
            f"{r['stage']} − {r['parent'].replace('stage1_','').replace('_mature','')}"
        )
        labels.append(lab[:60])
        means.append(float(r["mean_delta"]))
        stds.append(float(r["std_delta"]))
        out = r.get("outcome", "")
        colors.append(C["green"] if out == "improved" else C["vermillion"] if out == "worse" else C["grey"])
    # order by mean
    order = np.argsort(means)
    labels = [labels[i] for i in order]
    means = [means[i] for i in order]
    stds = [stds[i] for i in order]
    colors = [colors[i] for i in order]
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10, max(6, 0.28 * len(labels))))
    ax.errorbar(means, y, xerr=stds, fmt="o", color=C["black"], ecolor=C["black"],
                elinewidth=1, capsize=2, markersize=4)
    for yi, m, c in zip(y, means, colors):
        ax.plot(m, yi, "o", color=c, markersize=5)
    ax.axvline(0, color=C["black"], lw=1)
    # acceptance threshold visualisation: shade where |mean| > std is the rule; show ± noise floor if present
    nf = ab.get("noise_floor", {}).get("auc")
    if nf:
        ax.axvspan(-nf, nf, color=C["yellow"], alpha=0.25, label=f"noise floor ≈ {nf:.2f} AUC")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Paired five-seed Δ AUC (child − parent)")
    ax.set_title("Primary paired tests (GROUND_RULES (o): improved if mean > std)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    outs = save(fig, "fig3_paired_forest")
    cap = (
        "Figure 3. Primary AUC paired deltas (mean ± std across seeds 0–4) from docs/results/ablation.json. "
        "Acceptance requires the signed mean to exceed the sample std in the good direction (GROUND_RULES (o)). "
        "Yellow band marks the same-device zero-column noise floor when recorded in ablation.json."
    )
    return outs, cap


def fig4_age(ab: dict) -> tuple[list[Path], str]:
    names = ["lag_lightgbm", "sage_cites", "tabemb_title_abs"]
    pretty = ["lag LightGBM", "sage_cites", "title/abstract"]
    models = ab["models"]["track_a"]
    x = np.arange(len(names))
    w = 0.35
    a1 = [models[n]["strata"]["age_1y (pub 2024)"]["auc"] for n in names]
    a2 = [models[n]["strata"]["age_2y (pub 2023)"]["auc"] for n in names]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(x - w / 2, [a["mean"] for a in a1], w, yerr=[a["std"] for a in a1],
           color=C["sky"], ecolor=C["black"], capsize=3, label="age 1y (pub 2024)")
    ax.bar(x + w / 2, [a["mean"] for a in a2], w, yerr=[a["std"] for a in a2],
           color=C["orange"], ecolor=C["black"], capsize=3, label="age 2y (pub 2023)")
    ax.set_xticks(x)
    ax.set_xticklabels(pretty)
    ax.set_ylabel("AUC")
    ax.set_ylim(0.68, 0.76)
    ax.legend(fontsize=8)
    ax.set_title("Track A age strata (five seeds)")
    fig.tight_layout()
    outs = save(fig, "fig4_age_strata")
    cap = (
        "Figure 4. Track A AUC by paper age for lag LightGBM, sage_cites, and title/abstract LightGBM "
        "(ablation.json strata age_1y / age_2y)."
    )
    return outs, cap


def fig5_mature_by_year(ab: dict) -> tuple[list[Path], str]:
    years = ["pub 2018", "pub 2019", "pub 2020", "pub 2021"]
    series = {
        "lag LightGBM": ("lag_lightgbm", C["blue"]),
        "sage_cites": ("sage_cites", C["orange"]),
        "title/abstract": ("tabemb_title_abs", C["green"]),
        "single_clean": ("stage1_single_clean", C["purple"]),
    }
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(years))
    models = ab["models"]["track_a_mature"]
    for label, (key, col) in series.items():
        means = [models[key]["strata"][y]["auc"]["mean"] for y in years]
        stds = [models[key]["strata"][y]["auc"]["std"] for y in years]
        ax.errorbar(x, means, yerr=stds, marker="o", color=col, label=label, capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels([y.replace("pub ", "") for y in years])
    ax.set_xlabel("Publication year")
    ax.set_ylabel("AUC")
    ax.set_title("Mature holdout AUC by publication year")
    ax.legend(fontsize=8)
    fig.tight_layout()
    outs = save(fig, "fig5_mature_by_year")
    cap = (
        "Figure 5. Mature-holdout AUC (mean ± std over five seeds) by publication year 2018–2021 "
        "from docs/results/ablation.json."
    )
    return outs, cap


def fig6_stage4() -> tuple[list[Path], str]:
    sets = ["Y1", "Y2", "Y3", "Y4", "Y5"]
    pers = json.loads(PERS.read_text())["scores"]
    mba = json.loads(MBA.read_text())["scores"]
    lgb = json.loads(LGB4.read_text())
    gnn = json.loads(STAGE4_JSON.read_text())
    pool = json.loads(STAGE4_POOL.read_text())

    def mean_std(obj, horizon, metric="rmsle"):
        vals = [s["scores"][horizon][metric] for s in obj["per_seed"]]
        a = np.asarray(vals, float)
        return float(a.mean()), float(a.std(ddof=1))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(sets))
    series = [
        ("persistence", [pers[h]["rmsle"] for h in sets], None, C["grey"], ":"),
        ("mean-by-age", [mba[h]["rmsle"] for h in sets], None, C["purple"], "--"),
        ("lag_lightgbm_multi", [mean_std(lgb, h)[0] for h in sets], [mean_std(lgb, h)[1] for h in sets], C["blue"], "-"),
        ("stage4_gnn", [mean_std(gnn, h)[0] for h in sets], [mean_std(gnn, h)[1] for h in sets], C["vermillion"], "-"),
        ("stage4_gnn_pooled", [mean_std(pool, h)[0] for h in sets], [mean_std(pool, h)[1] for h in sets], C["orange"], "-"),
    ]
    for name, means, stds, col, ls in series:
        if stds is None:
            ax.plot(x, means, marker="o", color=col, linestyle=ls, label=name)
        else:
            ax.errorbar(x, means, yerr=stds, marker="o", color=col, linestyle=ls, label=name, capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels(sets)
    ax.set_ylabel("RMSLE")
    ax.set_xlabel("Horizon")
    ax.set_title("Stage 4 Track B RMSLE by horizon")
    ax.legend(fontsize=8)
    fig.tight_layout()
    outs = save(fig, "fig6_stage4_rmsle")
    cap = (
        "Figure 6. Stage 4 eval-cohort RMSLE by horizon Y1–Y5 from models/cdchgn_style/stage4_* metrics "
        "(five-seed mean ± std for learned models; single curve for persistence and mean-by-age)."
    )
    return outs, cap


def fig7_events() -> tuple[list[Path], str]:
    data = json.loads(TIMELINE.read_text())
    c: Counter[int] = Counter()
    for v in data.values():
        if isinstance(v, dict):
            for y, n in v.items():
                c[int(y)] += int(n) if not isinstance(n, list) else len(n)
    years = list(range(2020, 2026))
    counts = [c[y] for y in years]
    fig, ax = plt.subplots(figsize=(7, 4))
    cols = [C["sky"] if y != 2025 else C["vermillion"] for y in years]
    ax.bar(years, counts, color=cols, edgecolor=C["black"], linewidth=0.5)
    ax.set_xlabel("Calendar year")
    ax.set_ylabel("Citation events")
    ax.set_title("DBLP-subset citation events by year")
    ax.ticklabel_format(style="plain", axis="y")
    fig.tight_layout()
    outs = save(fig, "fig7_citation_events")
    cap = (
        "Figure 7. Citation-event counts by calendar year 2020–2025 from data/true_citation_timeline.json. "
        f"2025 (Track A label year) has {c[2025]} events versus {c[2024]} in 2024."
    )
    return outs, cap


def main() -> int:
    # non-interactive
    import matplotlib
    matplotlib.use("Agg")

    ab = load_ablation()
    captions: list[str] = []
    written: list[Path] = []
    for fn in (fig1_ranking,):
        paths, cap = fn(ab)
        written += paths
        captions.append(cap)
    for fn in (fig2_tuned_vs_default,):
        paths, cap = fn()
        written += paths
        captions.append(cap)
    paths, cap = fig3_forest(ab)
    written += paths
    captions.append(cap)
    paths, cap = fig4_age(ab)
    written += paths
    captions.append(cap)
    paths, cap = fig5_mature_by_year(ab)
    written += paths
    captions.append(cap)
    paths, cap = fig6_stage4()
    written += paths
    captions.append(cap)
    paths, cap = fig7_events()
    written += paths
    captions.append(cap)

    cap_path = OUT / "captions.md"
    cap_path.write_text("# Figure captions\n\n" + "\n\n".join(captions) + "\n", encoding="utf-8")
    written.append(cap_path)
    print("Wrote:")
    for p in written:
        print(f"  {p.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
