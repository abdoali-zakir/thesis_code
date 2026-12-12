#!/usr/bin/env python3
"""
Final report figures (no training, read-only).

Writes every figure to docs/report/figures/final/ as PNG (300 dpi) and PDF, plus
captions.md and case_study.csv. Every plotted or printed number is read from
docs/results/, models/cdchgn_style/ or data/ at run time. A figure whose input is
missing is skipped and listed at the end.

Style: white background, Okabe-Ito palette (colour-blind safe), 11 pt text, no
titles inside the images (captions carry them).

Run:  venv/bin/python scripts/report/make_all_figures.py
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
import traceback
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.temporal.lag_features import LAG_FEATURE_NAMES, lag_row  # noqa: E402

OUT = ROOT / "docs" / "report" / "figures" / "final"
RES = ROOT / "docs" / "results"
MOD = ROOT / "models" / "cdchgn_style"
DATA = ROOT / "data"

# Okabe-Ito
C = {
    "black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
    "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7",
    "grey": "#999999", "lightgrey": "#E6E6E6", "ink": "#222222",
}
OUTCOME_COL = {"improved": C["green"], "worse": C["vermillion"],
               "no difference": C["grey"], "reference": C["blue"]}

plt.rcParams.update({
    "font.size": 11, "axes.labelsize": 11, "axes.titlesize": 11, "xtick.labelsize": 11,
    "ytick.labelsize": 11, "legend.fontsize": 10, "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white", "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#444444", "axes.grid": False,
    "font.family": "DejaVu Sans", "pdf.fonttype": 42,
})

PRETTY = {
    "baseline_stageBC": "Thesis B LightGBM", "gnn": "Thesis B GraphSAGE",
    "lag_lightgbm": "lag LightGBM", "lag_lightgbm_tuned": "lag LightGBM, tuned (15 / 0.05)",
    "stage1_single_clean": "single_clean (hetero SAGE)", "stage1_pooled": "pooled snapshots",
    "stage1_concat": "concat (1b)", "stage3_recency": "recency decay α", "gcn": "GCN",
    "sage_cites": "sage_cites (paper-paper)", "sage_cites_h128": "sage_cites, hidden 128",
    "stage2a_degree": "Δ degree (LightGBM probe)", "stage2a_single": "Δ centrality, hetero SAGE",
    "stage2a_sage_cites": "Δ centrality, sage_cites", "gat": "GAT (plain)",
    "tabemb_keyword": "LightGBM + keyword", "tabemb_trajectory": "LightGBM + trajectory",
    "tabemb_both": "LightGBM + keyword+traj", "tabemb_title_abs": "LightGBM + title/abstract",
    "emb_kw_sage": "sage_cites + keyword", "emb_traj_sage": "sage_cites + trajectory",
    "emb_both_sage": "sage_cites + keyword+traj", "emb_title_sage": "sage_cites + title/abstract",
    "gat_recency_control": "GATv2 root-skip (control)", "gat_recency_alpha": "GATv2 + learned α",
    "gat_recency_t2v": "GATv2 + Time2Vec", "lag_lightgbm_multi": "lag LightGBM (multi)",
    "stage4_gnn": "Stage 4 GNN", "stage4_gnn_pooled": "Stage 4 GNN pooled",
}
THESIS_B = {"baseline_stageBC", "gnn"}


def pretty(name: str) -> str:
    return PRETTY.get(norm(name), name)


def norm(name: str) -> str:
    """Map parent names in ablation rows onto model keys."""
    n = name.replace("_mature", "")
    if n.startswith("stage1_") and n not in ("stage1_single_clean", "stage1_pooled", "stage1_concat"):
        n = n[len("stage1_"):]
    return n


# --------------------------------------------------------------------------- io
def jload(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


_CACHE: dict = {}


def ablation() -> dict:
    if "ab" not in _CACHE:
        _CACHE["ab"] = jload(RES / "ablation.json")
    return _CACHE["ab"]


def timeline() -> dict:
    if "tl" not in _CACHE:
        _CACHE["tl"] = jload(DATA / "true_citation_timeline.json")
    return _CACHE["tl"]


def subset() -> dict:
    """id -> dict(title, year, authors, refs, venue) from data/subset.jsonl."""
    if "sub" not in _CACHE:
        out = {}
        with open(DATA / "subset.jsonl", encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                out[d["id"]] = {
                    "title": d.get("title") or "", "year": d.get("year"),
                    "authors": [a.get("name", "") for a in (d.get("authors") or [])],
                    "refs": d.get("references") or [], "venue": d.get("venue") or "",
                }
        _CACHE["sub"] = out
    return _CACHE["sub"]


def tl_count(pid: str, year: int) -> int:
    v = (timeline().get(pid) or {}).get(str(year))
    return int(v) if v is not None else 0


def tl_cum(pid: str, upto: int) -> int:
    return sum(int(n) for y, n in (timeline().get(pid) or {}).items() if int(y) <= upto)


def auc_stat(cohort: str, model: str, stratum: str = "all", metric: str = "auc"):
    m = ablation()["models"][cohort].get(model)
    if not m:
        return None
    s = m["strata"].get(stratum, {}).get(metric)
    if not s:
        return None
    return float(s["mean"]), float(s.get("std") or 0.0), int(m.get("n_seeds", 1))


SHORT = {
    "lag_lightgbm": "lag LGB", "tabemb_title_abs": "LGB+title/abs", "tabemb_keyword": "LGB+kw",
    "tabemb_trajectory": "LGB+traj", "tabemb_both": "LGB+kw+traj", "stage2a_degree": "LGB+Δdeg",
    "baseline_stageBC": "ThB LGB", "gnn": "ThB SAGE", "stage1_single_clean": "single_clean",
    "stage1_pooled": "pooled", "stage1_concat": "concat", "stage3_recency": "decay α", "gcn": "GCN",
    "gat": "GAT", "sage_cites": "sage_cites", "stage2a_single": "Δcent hetero", "stage2a_sage_cites": "Δcent sage",
    "emb_kw_sage": "sage+kw", "emb_traj_sage": "sage+traj", "emb_both_sage": "sage+kw+traj",
    "emb_title_sage": "sage+title", "gat_recency_control": "GATv2 ctrl", "gat_recency_alpha": "GATv2 α",
    "gat_recency_t2v": "GATv2 T2V",
}
TABULAR = lambda k: k.startswith("lag") or k.startswith("tabemb") or k in ("baseline_stageBC", "stage2a_degree")


def comparison_counts() -> dict:
    ab = ablation()
    rows = ab["rows"]
    c = {
        "total": len(rows),
        "primary": sum(r["comparison_role"] == "primary" for r in rows),
        "exploratory": sum(r["comparison_role"] == "exploratory" for r in rows),
        "auc": sum(r["metric"] == "auc" for r in rows),
        "rmsle": sum(r["metric"] == "rmsle" for r in rows),
        "auc_five_seed": sum(r["metric"] == "auc" and r.get("std_delta") is not None for r in rows),
        "auc_primary": sum(r["metric"] == "auc" and r["comparison_role"] == "primary" for r in rows),
    }
    c["auc_bootstrap"] = c["auc"] - c["auc_five_seed"]
    c["auc_five_seed_primary"] = sum(r["metric"] == "auc" and r.get("std_delta") is not None
                                     and r["comparison_role"] == "primary" for r in rows)
    assert c["total"] == ab["n_comparisons"] and c["primary"] == ab["n_primary_comparisons"]
    assert c["exploratory"] == ab["n_exploratory_comparisons"]
    return c


def save(fig, stem: str) -> list[Path]:
    OUT.mkdir(parents=True, exist_ok=True)
    png, pdf = OUT / f"{stem}.png", OUT / f"{stem}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return [png, pdf]


def fmt_int(n) -> str:
    return f"{int(n):,}"


def short(t: str, n: int = 60) -> str:
    t = t.rstrip(".")
    return t if len(t) <= n else t[: n - 1].rstrip() + "…"


# ------------------------------------------------------------- drawing helpers
def box(ax, x, y, w, h, text, fc="white", ec=C["ink"], fs=10, lw=1.2, weight="normal", tc=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.03",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            weight=weight, color=tc or C["ink"], wrap=True)


def arrow(ax, p0, p1, color=C["ink"], lw=1.3, style="-|>", ms=12, ls="-", cs="arc3"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=color,
                                 lw=lw, linestyle=ls, connectionstyle=cs, shrinkA=2, shrinkB=2))


def blank_ax(fig_w, fig_h, xlim=(0, 1), ylim=(0, 1)):
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    return fig, ax


# ======================================================================= F3.1
def f3_1():
    sub = subset()
    years = [p["year"] for p in sub.values() if p["year"]]
    dump_gb = (DATA / "DBLP-Citation-network-V18.jsonl").stat().st_size / 1e9
    snaps = sorted(int(p.name) for p in (DATA / "snapshots").iterdir() if p.name.isdigit())
    ta_snaps = [y for y in snaps if y >= 2020]
    tb_snaps = [y for y in snaps if y < 2020]
    ab = ablation()
    seeds = ab["seeds"]
    n_models = len(ab["models"]["track_a"])
    sc = jload(DATA / "snapshots" / "2024" / "sidecar.json")
    venues = sc["venue_categories"]

    fig, ax = blank_ax(13, 3.0, (0, 13), (1.0, 4.0))
    w, h, y = 1.85, 1.5, 2.3
    xs = [0.1, 2.25, 4.4, 6.55, 8.7, 10.85]
    texts = [
        f"DBLP V18 dump\n(full JSONL,\n{dump_gb:.1f} GB)",
        f"Core subset\n{fmt_int(len(sub))} papers\n{len(venues)} journals\n{min(years)}–{max(years)}",
        f"Yearly snapshots\n{ta_snaps[0]}–{ta_snaps[-1]} (Track A)\n{tb_snaps[0]}–{tb_snaps[-1]} (Track B)\n"
        f"subset.jsonl +\ncitation timeline",
        "Models\nLightGBM (lag)\n|\nGNNs (SAGE, GCN,\nGAT, pooled…)",
        f"Five-seed paired\nevaluation\nseeds {seeds[0]}–{seeds[-1]}\nmean ± sample std",
        "Results\n(docs/results)\n+\ndemo app",
    ]
    fills = [C["lightgrey"], "white", "white", "white", "white", C["lightgrey"]]
    for x, t, fc in zip(xs, texts, fills):
        box(ax, x, y, w, h, t, fc=fc, fs=10)
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, (a + w, y + h / 2), (b, y + h / 2))
    notes = [
        (xs[1] + w / 2, "trim citations\nto core papers"),
        (xs[2] + w / 2, f"2024 snapshot: {fmt_int(sc['n_papers'])} papers,\n"
                        f"{fmt_int(sc['n_cites'])} cites edges,\nno Neo4j read"),
        (xs[3] + w / 2, f"{n_models} Track A models\nin ablation.json"),
        (xs[4] + w / 2, (lambda c: f"{c['total']} paired comparisons\n({c['primary']} primary, {c['exploratory']} exploratory;\n"
                                   f"{c['auc']} AUC, {c['rmsle']} Track B RMSLE)")(comparison_counts())),
    ]
    for x, t in notes:
        ax.text(x, y - 0.25, t, ha="center", va="top", fontsize=9, color="#555555")
    fig.tight_layout()
    return save(fig, "pipeline"), (
        "Data and modelling pipeline. The DBLP V18 dump is reduced to a core subset of "
        f"{fmt_int(len(sub))} papers from {len(venues)} journals; yearly snapshots are rebuilt from "
        "data/subset.jsonl and the true citation timeline (not from Neo4j), and every model is scored "
        f"with seeds {seeds[0]}–{seeds[-1]} under the paired acceptance rule.")


# ======================================================================= F3.2
def pick_schema_example():
    sub = subset()
    gidx = set(jload(DATA / "snapshots" / "global_index.json")["paper_ids"])
    citers = defaultdict(list)
    for pid, p in sub.items():
        for r in p["refs"]:
            if r in sub and r != pid:
                citers[r].append(pid)
    cands = []
    for pid in sorted(citers):
        p = sub[pid]
        if not p["year"] or p["year"] > 2022 or pid not in gidx:
            continue
        cs = citers[pid]
        if len(cs) != 3 or not (1 <= len(p["authors"]) <= 2) or len(p["title"]) > 70:
            continue
        yrs = [sub[c]["year"] for c in cs]
        if sum(y == 2024 for y in yrs) == 1 and all(y is not None and y <= 2024 for y in yrs):
            cands.append(pid)
    if not cands:
        raise LookupError("no paper with 2 citers by 2023 and 1 new citer in 2024")
    pid = cands[0]
    return pid, sorted(citers[pid], key=lambda c: sub[c]["year"])


def f3_2():
    sub = subset()
    sc = jload(DATA / "snapshots" / "2024" / "sidecar.json")
    pid, cs = pick_schema_example()
    p = sub[pid]
    fig = plt.figure(figsize=(13, 5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.15, 1.15], wspace=0.05)
    # schema
    ax = fig.add_subplot(gs[0]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_aspect("equal")
    ax.text(0.5, 0.97, "Schema", ha="center", va="top", weight="bold")
    paper_xy, author_xy = (0.5, 0.35), (0.5, 0.78)
    ax.add_patch(plt.Circle(paper_xy, 0.12, fc=C["sky"], ec=C["ink"]))
    ax.add_patch(plt.Circle(author_xy, 0.10, fc=C["orange"], ec=C["ink"]))
    ax.text(*paper_xy, "paper", ha="center", va="center")
    ax.text(*author_xy, "author", ha="center", va="center")
    arrow(ax, (0.5, 0.68), (0.5, 0.47))
    ax.text(0.54, 0.575, "writes", ha="left", va="center")
    arrow(ax, (0.61, 0.40), (0.61, 0.30), cs="arc3,rad=-2.2")
    ax.text(0.5, 0.16, "cites (paper → paper)", ha="center", va="center")
    ax.text(0.5, -0.04, f"2024 snapshot: {fmt_int(sc['n_papers'])} papers, {fmt_int(sc['n_authors'])} authors,\n"
            f"{fmt_int(sc['n_cites'])} cites, {fmt_int(sc['n_writes'])} writes",
            ha="center", va="top", fontsize=9, color="#555555")

    def panel(axp, T):
        axp.set_xlim(0, 1); axp.set_ylim(-0.12, 1.05); axp.axis("off"); axp.set_aspect("equal")
        axp.text(0.5, 1.05, f"Snapshot {T}", ha="center", va="top", weight="bold")
        tx, ty = 0.5, 0.42
        axp.add_patch(plt.Circle((tx, ty), 0.075, fc=C["sky"], ec=C["ink"], lw=1.5))
        axp.text(tx, ty, str(p["year"]), ha="center", va="center", fontsize=10)
        axp.text(tx + 0.1, ty, "target", ha="left", va="center", fontsize=9, color="#555555")
        for i, a in enumerate(p["authors"]):
            ax_ = 0.5 + (i - (len(p["authors"]) - 1) / 2) * 0.3
            axp.add_patch(plt.Circle((ax_, 0.82), 0.06, fc=C["orange"], ec=C["ink"]))
            axp.text(ax_, 0.82 + 0.075, a, ha="center", va="bottom", fontsize=9)
            arrow(axp, (ax_, 0.76), (tx, ty + 0.08), color="#555555")
        xs = [0.13, 0.5, 0.87]
        for x, c in zip(xs, cs):
            cy = sub[c]["year"]
            present = cy <= T
            new = cy == T and T == 2024
            fc = C["vermillion"] if new else (C["sky"] if present else "white")
            ec = C["ink"] if present else C["grey"]
            cyy = 0.1
            axp.add_patch(plt.Circle((x, cyy), 0.06, fc=fc, ec=ec, ls="-" if present else "--"))
            axp.text(x, cyy, str(cy), ha="center", va="center", fontsize=9,
                     color=C["ink"] if present else C["grey"])
            if present:
                arrow(axp, (x, cyy + 0.06), (tx + (x - tx) * 0.12, ty - 0.075),
                      color=C["vermillion"] if new else C["ink"], lw=2.0 if new else 1.2)
            else:
                axp.text(x, cyy - 0.08, "not yet\npublished", ha="center", va="top", fontsize=8,
                         color=C["grey"])
        if T == 2024:
            axp.text(0.87, 0.1 - 0.08, "new citer\n(2024)", ha="center", va="top", fontsize=9,
                     color=C["vermillion"])
        axp.text(0.02, 0.62, f"cumulative\ncites in graph:\n{sum(sub[c]['year'] <= T for c in cs)}",
                 ha="left", va="center", fontsize=9)

    panel(fig.add_subplot(gs[1]), 2023)
    panel(fig.add_subplot(gs[2]), 2024)
    fig.text(0.66, 0.02, f"Target paper: “{short(p['title'], 80)}” ({p['year']}); circles show publication years",
             ha="center", va="bottom", fontsize=10, style="italic")
    return save(fig, "graph_schema"), (
        "Graph schema (left) and a real example from the 2023 and 2024 snapshots (right): paper "
        f"“{short(p['title'], 70)}” ({p['year']}) and its in-subset citing papers. A snapshot at year T "
        "holds only papers published by T, so the 2024 citer (orange-red) first appears in the 2024 snapshot.")


# ======================================================================= F3.3
def lgb_threshold() -> float:
    src = (ROOT / "scripts" / "temporal" / "lag_lightgbm.py").read_text()
    m = re.search(r"will_gain\s*=\s*\(prob\s*>=\s*([0-9.]+)\)", src)
    if not m:
        raise LookupError("threshold not found in scripts/temporal/lag_lightgbm.py")
    return float(m.group(1))


def f3_3():
    sub = subset()
    thr = lgb_threshold()
    df = pd.read_csv(MOD / "lag_lightgbm_predictions.csv")
    assert ((df.predicted_prob_lag >= thr).astype(int) == df.predicted_will_gain_lag).all()
    pick = None
    n_pre = 0
    for r in df.sort_values("paper_id").itertuples():
        p = sub.get(r.paper_id)
        if not p or not p["year"]:
            continue
        pre = any(int(y) < p["year"] for y in (timeline().get(r.paper_id) or {}))
        n_pre += pre
        if pick is not None or pre or p["year"] != 2023 or len(p["title"]) > 90:
            continue
        if tl_count(r.paper_id, 2024) >= 3 and tl_count(r.paper_id, 2025) >= 1:
            pick = (r, p)
    _CACHE["n_val_pre_pub"] = (n_pre, len(df))
    print(f"  validation papers with citation events dated before their publication year: {n_pre} of {len(df)}")
    if pick is None:
        raise LookupError("no Track A paper published 2023, no pre-publication events, >=3 cites in 2024, >=1 in 2025")
    r, p = pick
    assert int(r.actual_growth) == tl_count(r.paper_id, 2025)
    lags = dict(zip(LAG_FEATURE_NAMES, lag_row(timeline(), r.paper_id, p["year"], 2024)))

    fig = plt.figure(figsize=(12, 6.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.6, 1.25], hspace=0.12, wspace=0.2)
    ax = fig.add_subplot(gs[0, :]); ax.set_xlim(0, 12); ax.set_ylim(0.2, 2.1); ax.axis("off")
    bw, bh, by = 2.1, 1.3, 0.7
    xs = [0.1, 2.9, 5.7, 8.6]
    box(ax, xs[0], by, bw, bh, "Paper features\n(history, lags,\nage, venue)", fc=C["lightgrey"])
    box(ax, xs[1], by, bw, bh, "Stage 1: classifier\nP(will gain ≥1\ncitation in 2025)")
    box(ax, xs[2], by, bw, bh, f"Threshold\nP ≥ {thr:g} ?")
    box(ax, xs[3], by, bw + 0.6, bh, "Stage 2: regressor\n(trained on gain > 0)\n→ how many", )
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, (a + bw, by + bh / 2), (b, by + bh / 2))
    ax.text(xs[2] + bw / 2, by - 0.15, "no → predict 0", ha="center", va="top", fontsize=10)
    ax.text((xs[2] + bw + xs[3]) / 2, by + bh / 2 + 0.12, "yes", ha="center", va="bottom", fontsize=10)
    ax.text(xs[3] + (bw + 0.6) / 2, by - 0.15, "final predicted 2025 count", ha="center", va="top",
            fontsize=10)

    axb = fig.add_subplot(gs[1, 0])
    yrs = list(range(p["year"], 2025))
    vals = [tl_count(r.paper_id, y) for y in yrs]
    axb.bar(yrs, vals, color=C["sky"], edgecolor=C["ink"], lw=0.6, width=0.6, label="observed (input)")
    axb.bar([2025], [tl_count(r.paper_id, 2025)], color="white", edgecolor=C["vermillion"], lw=1.5,
            hatch="//", width=0.6, label="2025 (label, hidden)")
    for y, v in zip(yrs + [2025], vals + [tl_count(r.paper_id, 2025)]):
        axb.text(y, v, str(v), ha="center", va="bottom", fontsize=10)
    axb.set_xticks(yrs + [2025])
    axb.set_xlabel("Calendar year")
    axb.set_ylabel("Citations in year")
    axb.legend(frameon=False, loc="upper left")
    axb.set_ylim(0, max(vals + [tl_count(r.paper_id, 2025)]) * 1.3 + 0.5)

    axt = fig.add_subplot(gs[1, 1]); axt.axis("off")
    f = lambda v: "NaN" if (isinstance(v, float) and math.isnan(v)) else (f"{v:g}" if isinstance(v, float) else str(v))
    rows = [
        ("Published (stratum)", f"{p['year']} (age {2025 - p['year']})"),
        ("Citations by 2024", str(tl_cum(r.paper_id, 2024))),
        ("Citations in 2024", str(tl_count(r.paper_id, 2024))),
        ("lag_count_T (2024)", f(lags["lag_count_T"])),
        ("lag_count_Tm1 (2023)", f(lags["lag_count_Tm1"])),
        ("lag_ratio", f(round(lags["lag_ratio"], 3)) if not math.isnan(lags["lag_ratio"])
         else ("undefined (not published in 2023)" if math.isnan(lags["lag_count_Tm1"]) else "undefined (0 in 2023)")),
        ("tm1 / ratio missing", f"{int(lags['lag_tm1_missing'])} / {int(lags['lag_ratio_missing'])}"),
        ("Seed-0 P(will gain)", f"{r.predicted_prob_lag:.3f}"),
        (f"Above threshold {thr:g}?", "yes" if r.predicted_will_gain_lag else "no"),
        ("Predicted 2025 count", f"{r.predicted_growth_lag:.2f}"),
        ("Actual 2025 count", str(int(r.actual_growth))),
    ]
    axt.text(0.5, 1.02, f"“{short(p['title'], 60)}”", transform=axt.transAxes, ha="center", va="bottom",
             fontsize=10, style="italic", wrap=True)
    t = axt.table(cellText=[[a, b] for a, b in rows], colWidths=[0.6, 0.4], loc="center",
                  cellLoc="left", edges="horizontal")
    t.auto_set_font_size(False); t.set_fontsize(9.5); t.scale(1, 1.45)
    for (i, j), cell in t.get_celld().items():
        cell.set_edgecolor("#BBBBBB")
        if j == 0:
            cell.get_text().set_color("#444444")
    print(f"  F3.3 paper: {r.paper_id} | {p['title']} | prob={r.predicted_prob_lag:.4f} "
          f"pred={r.predicted_growth_lag:.3f} actual={int(r.actual_growth)}")
    return save(fig, "two_stage_example"), (
        "Two-stage prediction: a classifier estimates the probability of gaining at least one citation "
        f"in 2025, a threshold of {thr:g} gates it, and a regressor trained on gaining papers sets the count. "
        f"Below, the first Track A validation paper by id that was published in 2023, has no citation events "
        f"dated before publication, at least 3 citations in 2024 and at least 1 in 2025 (“{short(p['title'], 60)}”, "
        f"{p['year']}) with its lag features and the seed-0 lag LightGBM output "
        f"(P = {r.predicted_prob_lag:.3f}, predicted {r.predicted_growth_lag:.2f}, actual {int(r.actual_growth)}).")


# ======================================================================= F3.4
def f3_4():
    al = jload(MOD / "stage3_alpha.json")
    alpha = float(al["chosen_alpha"])
    grid = [float(g["alpha"]) for g in al["grid"]]
    ages = [0, 2, 4]  # illustration ages
    fig = plt.figure(figsize=(11, 4.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.25)
    ax = fig.add_subplot(gs[0]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    T = 2024
    ax.add_patch(FancyBboxPatch((0.8, 0.08), 0.17, 0.88, boxstyle="round,pad=0.01,rounding_size=0.04",
                                fc=C["sky"], ec=C["ink"], zorder=4))
    ax.text(0.885, 0.52, "target\npaper", ha="center", va="center", fontsize=10, zorder=5)
    x0 = 0.07
    for i, a in enumerate(ages):
        y = 0.82 - i * 0.33
        w = math.exp(-alpha * a)
        ax.scatter([x0], [y], s=1500, color="white", edgecolor=C["ink"], zorder=4)
        ax.text(x0, y, f"{T - a}", ha="center", va="center", fontsize=10, zorder=5)
        ax.text(x0, y - 0.09, f"age {a}", ha="center", va="top", fontsize=9, color="#555555")
        ax.add_patch(FancyArrowPatch((x0 + 0.07, y), (0.79, y), arrowstyle="-|>", mutation_scale=14,
                                     lw=1 + 7 * w, color=C["blue"], alpha=0.35 + 0.65 * w, zorder=3))
        ax.text(0.45, y + 0.05, f"w = exp(−{alpha:g}·{a}) = {w:.2f}", ha="center", va="bottom", fontsize=10)
    ax.text(0.5, -0.02, f"snapshot T = {T}; age = T − citing paper's publication year",
            ha="center", va="top", fontsize=9, color="#555555")
    ax2 = fig.add_subplot(gs[1])
    xs = np.linspace(0, 10, 200)
    cols = [C["blue"], C["orange"], C["vermillion"], C["green"], C["purple"]]
    for a, c in zip(grid, cols):
        lbl = f"α = {a:g}" + (" (chosen)" if a == alpha else "")
        ax2.plot(xs, np.exp(-a * xs), color=c, lw=2.2 if a == alpha else 1.6, label=lbl)
    ax2.set_xlabel("Citing-paper age (years)")
    ax2.set_ylabel("Edge weight exp(−α·age)")
    ax2.set_ylim(0, 1.05)
    ax2.legend(frameon=False)
    return save(fig, "recency_example"), (
        f"Recency decay. Each citing edge is weighted by exp(−α·age); with the tuning-slice choice α = {alpha:g}, "
        f"citers aged 0, 2 and 4 years get weights {', '.join(f'{math.exp(-alpha * a):.2f}' for a in ages)}. "
        f"Right: the decay curves for the α grid {', '.join(f'{g:g}' for g in grid)}.")


# ======================================================================= F3.5
def find_row(stage, parent, cohort, metric="auc"):
    for r in ablation()["rows"]:
        if r["stage"] == stage and norm(r["parent"]) == norm(parent) and r["cohort"] == cohort \
                and r["metric"] == metric:
            return r
    return None


def f3_5():
    pairs = [("stage1_sage_cites", "sage_cites", "sage_cites − single_clean"),
             ("stage1_pooled", "stage1_pooled", "pooled − single_clean")]
    fig = plt.figure(figsize=(11, 4.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.6, 1], wspace=0.3)
    outs = []
    for k, (d, stage, lab) in enumerate(pairs):
        pv = jload(MOD / d / "metrics.json")["paired_vs_parent"]
        assert norm(pv["parent"]) == "stage1_single_clean"
        per = np.asarray(pv["all/auc"]["per_seed"], float)
        mean, sd = per.mean(), per.std(ddof=1)
        row = find_row(stage, "stage1_single_clean", "track_a")
        outcome = row["outcome"] if row else ("improved" if mean > sd else "worse" if -mean > sd else "no difference")
        outs.append((lab, mean, sd, outcome))
        ax = fig.add_subplot(gs[k])
        x = np.arange(len(per))
        ax.axhspan(mean - sd, mean + sd, color=OUTCOME_COL[outcome], alpha=0.15, lw=0,
                   label="mean ± 1 sample std")
        ax.axhline(mean, color=OUTCOME_COL[outcome], lw=2, label=f"mean Δ = {mean:+.4f}")
        ax.axhline(0, color=C["ink"], lw=1, ls="--", label="zero")
        ax.scatter(x, per, s=60, color=OUTCOME_COL[outcome], edgecolor=C["ink"], zorder=3,
                   label="per-seed Δ AUC")
        ax.set_xticks(x, [f"seed {s}" for s in ablation()["seeds"]], fontsize=10 if k == 0 else 9)
        ax.set_ylabel("Paired Δ AUC (Track A)")
        ax.text(0.02, 0.97 if k == 0 else 0.03,
                f"{lab}\n|mean| {abs(mean):.4f} {'>' if abs(mean) > sd else '≤'} std {sd:.4f}"
                f"\n→ {outcome}", transform=ax.transAxes, ha="left", va="top" if k == 0 else "bottom",
                fontsize=10, bbox=dict(fc="white", ec="#BBBBBB"))
        lo = min(per.min(), mean - sd, 0); hi = max(per.max(), mean + sd, 0)
        pad = (hi - lo) * 0.25
        ax.set_ylim(lo - pad * (0.4 if k == 0 else 2.2), hi + pad * (1.6 if k == 0 else 0.4))
        if k == 0:
            ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.8, -0.1), ncol=4, fontsize=9)
    return save(fig, "decision_rule_example"), (
        "The acceptance rule applied to two Track A comparisons. Dots are the five per-seed paired AUC "
        "differences, the line their mean and the band ±1 sample std; a change counts as improved or worse "
        f"only when |mean| exceeds the std. sage_cites vs single_clean: {outs[0][1]:+.4f} ± {outs[0][2]:.4f} "
        f"({outs[0][3]}); pooled vs single_clean: {outs[1][1]:+.4f} ± {outs[1][2]:.4f} ({outs[1][3]}).")


# ======================================================================= F4.1
def f4_1():
    sc = jload(DATA / "snapshots" / "2024" / "sidecar.json")
    tune = jload(DATA / "snapshots" / "cohorts" / "track_a_tune_T2024.json")
    hold = jload(DATA / "snapshots" / "cohorts" / "track_a_mature_holdout_T2024.json")
    s4 = jload(RES / "stage4_gnn_metrics.json")["data"]
    po = s4["per_origin"]
    origins = [int(o) for o in s4["origins"]]
    hz = [int(h) for h in s4["horizons"]]
    eval_origin = max(origins)
    n_eval = po[str(eval_origin)]["n_val"]
    sub = subset()
    y0 = min(p["year"] for p in sub.values() if p["year"])
    n2025 = sum(tl_count(pid, sc["label_year"]) for pid in timeline())
    tmax = sc["cohort_rule"]["train_pub_year_max"]
    vy = sc["cohort_rule"]["val_pub_years"]
    hy = hold["pub_years"]
    # Track B train cut-off: first origin from which the train set stops growing
    tb_train_max = max(int(o) for o, v in po.items() if v["n_train"] == po[str(eval_origin)]["n_train"]
                       and int(o) == min(int(k) for k, vv in po.items() if vv["n_train"] == po[str(eval_origin)]["n_train"]))

    fig, ax = plt.subplots(figsize=(13, 5.6))
    rows = [
        ("Track A train", y0, tmax, C["blue"], None,
         f"pub ≤ {tmax}: {fmt_int(sc['n_train'])} papers ({fmt_int(sc['n_train'] - tune['n_tune'])} in loss)"),
        ("Tuning slice", y0, tmax, C["sky"], "//",
         f"{int(tune['fraction'] * 100)}% of train, seed {tune['seed']}: {fmt_int(tune['n_tune'])}"),
        ("Mature holdout", hy[0], hy[-1], C["purple"], None,
         f"{int(hold['fraction'] * 100)}% of {hy[0]}–{hy[-1]}, seed {hold['seed']}: "
         f"{fmt_int(hold['n_holdout'])} of {fmt_int(hold['n_eligible'])}"),
        ("Validation", vy[0], vy[-1], C["orange"], None,
         f"{fmt_int(sc['n_val'])} ({'; '.join(f'{y}: {fmt_int(n)}' for y, n in sc['n_val_by_pub_year'].items())})"),
        ("Label year", sc["label_year"], sc["label_year"], C["vermillion"], None,
         f"{fmt_int(n2025)} citation events"),
        ("Track B train", y0, tb_train_max, C["green"], None,
         f"pub ≤ {tb_train_max}: {fmt_int(po[str(eval_origin)]['n_train'])} + "
         f"{fmt_int(po[str(eval_origin)]['n_tune'])} tune"),
        ("Track B origins", origins[0], origins[-1], C["green"], "..", "stacked origins"),
        ("Track B eval", tb_train_max + 1, eval_origin, C["yellow"], None,
         f"pub {tb_train_max + 1}–{eval_origin} at origin {eval_origin}: {fmt_int(n_eval)}"),
        ("Track B horizons", eval_origin + hz[0], eval_origin + hz[-1], C["yellow"], "xx",
         f"Y{hz[0]}–Y{hz[-1]}"),
    ]
    place = {"Track A train": "in", "Tuning slice": "in", "Track B train": "in", "Track B origins": "right"}
    for i, (name, a, b, col, hatch, note) in enumerate(rows):
        yy = len(rows) - 1 - i
        ax.barh(yy, b - a + 1, left=a - 0.5, height=0.62, color=col if not hatch else "white",
                edgecolor=col if hatch else C["ink"], hatch=hatch, lw=1.2 if hatch else 0.6)
        where = place.get(name, "left")
        if where == "in":
            ax.text(a, yy, note, va="center", ha="left", fontsize=10,
                    color="white" if not hatch else C["ink"],
                    bbox=None if not hatch else dict(fc="white", ec="none", pad=1))
        elif where == "right":
            ax.text(b + 0.7, yy, note, va="center", ha="left", fontsize=10)
        else:
            ax.text(a - 0.7, yy, note, va="center", ha="right", fontsize=10)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.set_xlim(y0 - 0.8, sc["label_year"] + 0.8)
    ax.set_xticks(range(y0, sc["label_year"] + 1, 5))
    ax.set_xticks(range(y0, sc["label_year"] + 1), minor=True)
    ax.axvline(sc["T"] + 0.5, color=C["ink"], ls="--", lw=1)
    ax.text(sc["T"] + 0.3, len(rows) - 0.4, f"Track A origin {sc['T']}", ha="right", va="bottom", fontsize=10)
    ax.set_xlabel("Publication / calendar year")
    ax.grid(axis="x", which="major", color="#EEEEEE")
    ax.set_axisbelow(True)
    return save(fig, "split_timeline"), (
        f"Evaluation splits. Track A trains on papers published up to {tmax} (a {int(tune['fraction'] * 100)}% tuning "
        f"slice selects epochs and thresholds), validates on {vy[0]}–{vy[-1]} papers at origin {sc['T']} with "
        f"{sc['label_year']} citations as the label, and scores a {int(hold['fraction'] * 100)}% mature holdout of "
        f"{hy[0]}–{hy[-1]} papers. Track B trains up to {tb_train_max} with stacked origins "
        f"{origins[0]}–{origins[-1]} and evaluates {tb_train_max + 1}–{eval_origin} papers on horizons "
        f"{eval_origin + hz[0]}–{eval_origin + hz[-1]}.")


# ======================================================================= F4.2
def f4_2():
    c: Counter = Counter()
    for v in timeline().values():
        for y, n in (v or {}).items():
            c[int(y)] += int(n)
    years = list(range(2015, 2026))
    counts = [c[y] for y in years]
    after = sum(n for y, n in c.items() if y > 2025)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    cols = [C["vermillion"] if y == 2025 else C["sky"] for y in years]
    ax.bar(years, counts, color=cols, edgecolor=C["ink"], lw=0.5, width=0.7)
    for y, n in zip(years, counts):
        ax.text(y, n, f"{n / 1000:.1f}k", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(years, [str(y) for y in years], rotation=0, fontsize=10)
    ax.set_xlabel("Calendar year of citation")
    ax.set_ylabel("Citation events")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    ax.legend(handles=[Patch(color=C["sky"], label="feature years"),
                       Patch(color=C["vermillion"], label="label year 2025 (partial)")],
              frameon=False, loc="upper left")
    return save(fig, "label_counts"), (
        "Citation events per calendar year in data/true_citation_timeline.json. The 2025 label year has "
        f"{fmt_int(c[2025])} events against {fmt_int(c[2024])} in 2024, so the label bucket is thin; " +
        (f"{after} event after 2025 is ignored." if after == 1 else f"{after} events after 2025 are ignored."))


# ======================================================================= F5.1
def _maxdepth(edges) -> int:
    parents = defaultdict(list)
    for p_, c_ in edges:
        parents[c_].append(p_)
    memo: dict = {}

    def dep(n):
        if n not in memo:
            memo[n] = 0 if not parents.get(n) else 1 + max(dep(p_) for p_ in parents[n])
        return memo[n]
    return max(dep(n) for e in edges for n in e)


LAD_W, LAD_DX = 4.0, 4.8


def _ladder(ax, edges, outc, W=LAD_W, H=0.62, dx=LAD_DX):
    nodes = sorted({n for e in edges for n in e})
    parents = defaultdict(list)
    for p_, c_ in edges:
        parents[c_].append(p_)
    depth: dict = {}

    def dep(n):
        if n not in depth:
            depth[n] = 0 if not parents.get(n) else 1 + max(dep(p_) for p_ in parents[n])
        return depth[n]
    for n in nodes:
        dep(n)
    cols = defaultdict(list)
    for n in nodes:
        cols[depth[n]].append(n)
    idx: dict = {}
    for d in sorted(cols):
        ns = cols[d]
        if d == 0:
            ns.sort()
        else:
            # barycentre of parents' row index keeps arrows from crossing
            ns.sort(key=lambda n: (np.mean([idx[p_] for p_ in parents[n]]), len(parents[n]), n))
        for i, n in enumerate(ns):
            idx[n] = i - (len(ns) - 1) / 2
    pos = {n: (depth[n] * dx, -idx[n] * 1.0) for n in nodes}
    for p_, c_ in sorted(edges):
        (x0, y0), (x1, y1) = pos[p_], pos[c_]
        arrow(ax, (x0 + W, y0), (x1, y1), color="#777777", lw=1.0, ms=10)
    for n, (x, y) in pos.items():
        o = outc.get(n, {})
        ta = o.get("track_a")
        ma = o.get("track_a_mature")
        main = ta or "reference"
        box(ax, x, y - H / 2, W, H, pretty(n), fc=OUTCOME_COL[main], ec=C["ink"], fs=9,
            tc="white" if main in ("worse", "reference", "improved") else C["ink"])
        if ma and ma != "reference":
            ax.add_patch(plt.Circle((x + W - 0.05, y + H / 2), 0.14, fc=OUTCOME_COL[ma], ec=C["ink"],
                                    lw=0.8, zorder=5))
            ax.text(x + W - 0.05, y + H / 2, "M", ha="center", va="center", fontsize=7,
                    color="white" if ma != "no difference" else C["ink"], zorder=6)
    xs = [x for x, _ in pos.values()]; ys = [y for _, y in pos.values()]
    ax.set_xlim(min(xs) - 0.2, max(xs) + W + 0.3)
    ax.set_ylim(min(ys) - 0.9, max(ys) + 0.9)
    ax.axis("off")
    return max(len(v) for v in cols.values())


def f5_1():
    rows = [r for r in ablation()["rows"] if r["cohort"] in ("track_a", "track_a_mature") and r["metric"] == "auc"]
    outc: dict = {}
    tab_edges, gnn_edges = set(), set()
    for r in rows:
        child, par = norm(r["stage"]), norm(r["parent"])
        o = r.get("outcome") or None
        # a model compared to two parents keeps its first-listed (primary) outcome
        outc.setdefault(child, {}).setdefault(r["cohort"], o)
        if TABULAR(child):
            if not TABULAR(par) and par not in THESIS_B:
                continue  # lag LightGBM vs single_clean (mature, exploratory): noted in the caption
            tab_edges.add((par, child))
        else:
            gnn_edges.add((par, child))
    spans = [_maxdepth(e) * LAD_DX + LAD_W + 0.5 for e in (tab_edges, gnn_edges)]
    fig = plt.figure(figsize=(0.62 * sum(spans), 7.5))
    gs = fig.add_gridspec(1, 2, width_ratios=spans, wspace=0.04)
    ax1, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    _ladder(ax1, tab_edges, outc)
    _ladder(ax2, gnn_edges, outc)
    ax1.text(0.0, 1.0, "Tabular probes (parent: lag LightGBM)", transform=ax1.transAxes, weight="bold", va="bottom")
    ax2.text(0.0, 1.0, "Graph models (parent: single_clean / sage_cites)", transform=ax2.transAxes, weight="bold", va="bottom")
    handles = [Patch(fc=OUTCOME_COL[k], ec=C["ink"], label=k) for k in ("improved", "worse", "no difference", "reference")]
    handles.append(Line2D([], [], marker="o", ls="", mfc="white", mec=C["ink"], ms=9,
                          label="M badge = mature-holdout outcome"))
    fig.legend(handles=handles, loc="lower center", frameon=False, ncol=5, fontsize=10, bbox_to_anchor=(0.5, 0.0))
    lag_m = outc.get("lag_lightgbm", {}).get("track_a_mature")
    return save(fig, "stage_ladder"), (
        "Stage ladder, tabular probes (left) and graph models (right). Each arrow points from the parent a model "
        "was compared against; box colour is the Track A outcome under the paired rule and the M badge the "
        "mature-holdout outcome (docs/results/ablation.json). Reference boxes are parents or single-run Thesis B "
        f"models; lag LightGBM's M badge ({lag_m}) is its exploratory mature comparison against single_clean.")


# ======================================================================= F6.1
def f6_1():
    reg = jload(MOD / "registry.json")["models"]
    routes = sorted(set(re.findall(r'@app\.(?:get|post)\("([^"]+)"',
                                   "".join(p.read_text() for p in (ROOT / "backend").rglob("*.py")))))
    app_js = (ROOT / "frontend" / "src" / "App.js").read_text()
    pages = re.findall(r'path="(/[a-z]+)"', app_js)
    views = sorted(p.stem for p in (ROOT / "frontend" / "src" / "views").glob("*.jsx"))
    sc = jload(DATA / "snapshots" / "2024" / "sidecar.json")
    fig, ax = blank_ax(12, 7.5, (0, 12), (0, 8))
    layers = [
        ("React frontend", f"pages {', '.join(pages)}\n({', '.join(views)})", C["sky"]),
        ("FastAPI backend", "\n".join(["   ".join(routes[i:i + 2]) for i in range(0, len(routes), 2)]), C["orange"]),
        ("Model registry +\nsaved predictions",
         f"models/cdchgn_style/registry.json: {len(reg)} models\n"
         "(Thesis B fallback if missing); predictions CSV per model", C["green"]),
        ("Neo4j data layer", "Paper, Author nodes; AUTHORED, CITES relations\n"
         f"core subset (experiments read subset.jsonl instead)", C["purple"]),
    ]
    for i, (name, detail, col) in enumerate(layers):
        y = 6.2 - i * 1.95
        ax.add_patch(FancyBboxPatch((0.3, y), 11.4, 1.45, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="white", ec=col, lw=2.5))
        ax.add_patch(FancyBboxPatch((0.3, y), 3.2, 1.45, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=col, ec=col, lw=2.5))
        ax.text(1.9, y + 0.72, name, ha="center", va="center", fontsize=11, weight="bold",
                color="white" if col in (C["green"], C["purple"]) else C["ink"], wrap=True)
        ax.text(7.6, y + 0.72, detail, ha="center", va="center", fontsize=9 if i == 1 else 10, family="DejaVu Sans Mono"
                if i == 1 else "DejaVu Sans")
        if i < 3:
            arrow(ax, (6.0, y - 0.05), (6.0, y - 0.45), style="<|-|>")
    return save(fig, "architecture"), (
        "System architecture: the Neo4j graph and the saved model predictions (registered in registry.json) "
        f"are served by a FastAPI backend ({len(routes)} routes) to a React frontend with the "
        f"{', '.join(pages)} pages. All reported numbers come from the experiment pipeline, not the app.")


# ======================================================================= F7.1
def five_seed_models():
    """(key, ta (m,s,n) or None, mature (m,s,n) or None) incl. tuned sensitivity runs."""
    ab = ablation()
    out = []
    for k in ab["models"]["track_a"]:
        out.append((k, auc_stat("track_a", k), auc_stat("track_a_mature", k)))
    sens = [
        ("lag_lightgbm_tuned", MOD / "sensitivity" / "lag_leaves15_lr0p05_track_a.json",
         MOD / "sensitivity" / "lag_leaves15_lr0p05_mature.json"),
        ("sage_cites_h128", MOD / "stage1_sage_sens_h128_lr0p001_d0p0" / "metrics.json",
         MOD / "stage1_sage_sens_h128_lr0p001_d0p0_mature" / "metrics.json"),
    ]
    for k, pa, pm in sens:
        vals = []
        for p in (pa, pm):
            s = jload(p)
            a = s["summary"]["all"]["auc"]
            rm = s["summary"]["all"].get("rmsle")
            vals.append((float(a["mean"]), float(a["std"]), 5, rm))
        out.append((k, vals[0][:3], vals[1][:3]))
    return out


def f7_1():
    ms = [m for m in five_seed_models() if m[1] is not None]
    ms.sort(key=lambda m: m[1][0])
    y = np.arange(len(ms))
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.36 * len(ms) + 1.5), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    base = 0.5
    for ax, idx, xl in [(axes[0], 1, "Track A AUC"), (axes[1], 2, "Mature-holdout AUC")]:
        for yi, m in zip(y, ms):
            v = m[idx]
            if v is None:
                ax.text(base + 0.005, yi, "not run", va="center", fontsize=9, color="#777777")
                continue
            mean, sd, n = v
            if m[0] in THESIS_B:
                ax.plot(mean, yi, "o", mfc="white", mec=C["ink"], ms=8, mew=1.5, zorder=3)
            else:
                col = C["orange"] if m[0] in ("lag_lightgbm_tuned", "sage_cites_h128") else C["blue"]
                ax.barh(yi, mean - base, left=base, height=0.68, color=col, edgecolor="white", lw=1)
                ax.errorbar(mean, yi, xerr=sd, fmt="none", ecolor=C["ink"], capsize=2, lw=1)
        ax.set_xlabel(xl)
        lo = base
        hi = max(v[idx][0] + v[idx][1] for v in ms if v[idx] is not None) + 0.01
        ax.set_xlim(lo, hi)
        ax.grid(axis="x", color="#EEEEEE"); ax.set_axisbelow(True)
    axes[0].set_yticks(y, [pretty(m[0]) for m in ms], fontsize=10)
    axes[0].legend(handles=[Patch(color=C["blue"], label="five seeds, mean ± std"),
                            Patch(color=C["orange"], label="five seeds, tuned config"),
                            Line2D([], [], marker="o", ls="", mfc="white", mec=C["ink"], ms=8,
                                   label="Thesis B single run")],
                   loc="upper center", bbox_to_anchor=(1.05, -0.06), ncol=3, frameon=False, fontsize=10)
    return save(fig, "ranking"), (
        "AUC of every five-seed model on Track A (left, sorted) and the mature holdout (right, same order); "
        "bars start at the chance level 0.5 and whiskers are ±1 sample std. Hollow points are the single "
        "shipped Thesis B runs, which have no mature-holdout score.")


# ======================================================================= F7.2
def f7_2():
    ms = {m[0]: m for m in five_seed_models()}
    pairs = [("LightGBM", "lag_lightgbm", "lag_lightgbm_tuned", "default (31 leaves / lr 0.1)", "tuned (15 / 0.05)"),
             ("sage_cites", "sage_cites", "sage_cites_h128", "default (hidden 64)", "tuned (hidden 128)")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    txt = []
    for ax, (fam, d, t, ld, lt) in zip(axes, pairs):
        x = np.arange(2)
        w = 0.36
        for j, (k, lab, col) in enumerate([(d, ld, C["sky"]), (t, lt, C["orange"])]):
            vals = [ms[k][1], ms[k][2]]
            ax.bar(x + (j - 0.5) * w, [v[0] - 0.5 for v in vals], w, bottom=0.5, yerr=[v[1] for v in vals],
                   color=col, edgecolor="white", lw=1, ecolor=C["ink"], capsize=3, label=lab)
            for xi, v in zip(x, vals):
                ax.text(xi + (j - 0.5) * w, v[0] + v[1] + 0.003, f"{v[0]:.4f}", ha="center",
                        va="bottom", fontsize=9)
        txt.append(f"{fam} {ms[d][1][0]:.4f}→{ms[t][1][0]:.4f} (Track A), "
                   f"{ms[d][2][0]:.4f}→{ms[t][2][0]:.4f} (mature)")
        ax.set_xticks(x, ["Track A", "Mature holdout"])
        ax.text(0.02, 0.98, fam, transform=ax.transAxes, ha="left", va="top", weight="bold")
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=9.5)
        ax.set_ylim(0.5, 0.85)
    axes[0].set_ylabel("AUC (mean ± std, 5 seeds)")
    return save(fig, "tuned_vs_default"), (
        "Default versus tuned configurations on both cohorts (bars from AUC 0.5, ±1 sample std): "
        + "; ".join(txt) + ". Tuning shifts are of the same size as many between-model differences.")


# ======================================================================= F7.3
def group_of(stage: str, parent: str = "") -> str:
    if norm(parent) in THESIS_B:
        return "Thesis B reference (seed-0 bootstrap)"
    if stage in ("stage1_pooled", "stage1_concat"):
        return "Stage 1 snapshots"
    if stage.startswith("stage2a"):
        return "Stage 2a centrality"
    if stage.startswith("tabemb") or stage.startswith("emb_"):
        return "Stage 2 text / keyword"
    if stage.startswith("stage3") or stage.startswith("gat_recency"):
        return "Stage 3 recency"
    return "Controls"


def f7_3():
    cc = comparison_counts()
    rows = [r for r in ablation()["rows"] if r["metric"] == "auc" and r.get("mean_delta") is not None]
    assert len(rows) == cc["auc"]
    groups = ["Thesis B reference (seed-0 bootstrap)", "Stage 1 snapshots", "Stage 2a centrality", "Stage 2 text / keyword", "Stage 3 recency", "Controls"]
    rows.sort(key=lambda r: (groups.index(group_of(r["stage"], r["parent"])), r["stage"], norm(r["parent"]), r["cohort"]))
    fig, ax = plt.subplots(figsize=(11, 0.3 * len(rows) + 2.0))
    y = len(rows) + len(groups)
    yt, yl = [], []
    cur = None
    for r in rows:
        g = group_of(r["stage"], r["parent"])
        if g != cur:
            y -= 1
            ax.text(-0.005, y, g, transform=matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData),
                    ha="right", va="center", weight="bold", fontsize=10)
            cur = g
        y -= 1
        m = float(r["mean_delta"])
        if r.get("std_delta") is None:
            lo, hi = r["bootstrap_all"]["ci95"]
            xerr = [[m - lo], [hi - m]]
            col, mk = OUTCOME_COL["reference"], "D"
        else:
            xerr = float(r["std_delta"])
            col = OUTCOME_COL.get(r.get("outcome") or "reference", C["blue"])
            mk = "o" if r["cohort"] == "track_a" else "s"
        ax.errorbar(m, y, xerr=xerr, fmt=mk, color=col, ecolor=col, ms=6, capsize=2, lw=1.4,
                    mfc=col if r["comparison_role"] == "primary" else "white", mew=1.5)
        yt.append(y)
        yl.append(f"{pretty(r['stage'])} − {pretty(r['parent'])} "
                  f"[{'TA' if r['cohort'] == 'track_a' else 'M'}]")
    ax.axvline(0, color=C["ink"], lw=1)
    ax.set_yticks(yt, yl, fontsize=9)
    ax.set_ylim(y - 1, len(rows) + len(groups))
    ax.set_xlabel("Paired Δ AUC, child − parent (mean ± sample std, 5 seeds)")
    ax.grid(axis="x", color="#EEEEEE"); ax.set_axisbelow(True)
    h = [Line2D([], [], marker="o", ls="", color=OUTCOME_COL[k], label=k, ms=7) for k in ("improved", "worse", "no difference")]
    h += [Line2D([], [], marker="o", ls="", color=C["ink"], label="Track A (TA)", ms=7),
          Line2D([], [], marker="s", ls="", color=C["ink"], label="mature (M)", ms=7),
          Line2D([], [], marker="o", ls="", mfc="white", mec=C["ink"], label="exploratory", ms=7),
          Line2D([], [], marker="D", ls="", color=OUTCOME_COL["reference"], label="vs Thesis B: Δ, 95% CI", ms=7)]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.4, -0.05), frameon=False, fontsize=10, ncol=4)
    note = (f"{cc['auc']} AUC comparisons shown of {cc['total']} in ablation.json "
            f"({cc['primary']} primary, {cc['exploratory']} exploratory); "
            f"the other {cc['rmsle']} are Track B RMSLE (Figure 7.5)")
    ax.text(0.4, -0.115, note, transform=ax.transAxes, ha="center", va="top", fontsize=10, color="#444444")
    return save(fig, "forest_plot"), (
        f"All {cc['auc']} AUC comparisons in docs/results/ablation.json ({cc['auc_primary']} primary), grouped by "
        f"stage. {cc['auc_five_seed']} are five-seed paired tests (point = mean Δ, whiskers ±1 sample std, colour = "
        f"outcome under |mean| > std); {cc['auc_bootstrap']} compare against the single-run Thesis B models and show "
        f"the seed-0 bootstrap Δ with its 95% CI. With the {cc['rmsle']} Track B RMSLE comparisons (Figure 7.5) this "
        f"makes {cc['total']} comparisons, {cc['primary']} primary and {cc['exploratory']} exploratory.")


# ======================================================================= F7.4
def f7_4():
    names = ["lag_lightgbm", "sage_cites", "tabemb_title_abs"]
    strata = [("age_1y (pub 2024)", "age 1 (published 2024)", C["sky"]),
              ("age_2y (pub 2023)", "age 2 (published 2023)", C["blue"])]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    x = np.arange(len(names)); w = 0.36
    for j, (k, lab, col) in enumerate(strata):
        v = [auc_stat("track_a", n, k) for n in names]
        ax.bar(x + (j - 0.5) * w, [a[0] - 0.5 for a in v], w, bottom=0.5, yerr=[a[1] for a in v],
               color=col, edgecolor="white", ecolor=C["ink"], capsize=3, label=lab)
        for xi, a in zip(x, v):
            ax.text(xi + (j - 0.5) * w, a[0] + a[1] + 0.003, f"{a[0]:.4f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, [pretty(n) for n in names])
    ax.set_ylabel("Track A AUC (mean ± std)")
    ax.set_ylim(0.5, 0.8)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    a1 = {n: auc_stat("track_a", n, strata[0][0])[0] for n in names}
    a2 = {n: auc_stat("track_a", n, strata[1][0])[0] for n in names}
    return save(fig, "age_strata"), (
        "Track A AUC by paper age (five seeds, bars from 0.5). sage_cites is ahead of lag LightGBM at age 1 "
        f"({a1['sage_cites']:.4f} vs {a1['lag_lightgbm']:.4f}) but behind at age 2 "
        f"({a2['sage_cites']:.4f} vs {a2['lag_lightgbm']:.4f}); these strata are post hoc and exploratory.")


# ======================================================================= F7.5
def f7_5():
    sets = ["Y1", "Y2", "Y3", "Y4", "Y5"]
    pers = jload(MOD / "stage4_baselines" / "persistence_metrics.json")["scores"]
    mba = jload(MOD / "stage4_baselines" / "mean_by_age_metrics.json")["scores"]
    lgb = jload(MOD / "stage4_baselines" / "lag_lightgbm_metrics.json")
    gnn = jload(RES / "stage4_gnn_metrics.json")
    pool = jload(RES / "stage4_gnn_pooled_metrics.json")

    def ms(obj, h):
        a = np.asarray([s["scores"][h]["rmsle"] for s in obj["per_seed"]], float)
        return float(a.mean()), float(a.std(ddof=1))
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    x = np.arange(len(sets))
    series = [("persistence", [pers[h]["rmsle"] for h in sets], None, C["grey"], ":", "s"),
              ("mean-by-age", [mba[h]["rmsle"] for h in sets], None, C["purple"], "--", "D"),
              ("lag LightGBM (multi)", [ms(lgb, h)[0] for h in sets], [ms(lgb, h)[1] for h in sets], C["blue"], "-", "o"),
              ("Stage 4 GNN", [ms(gnn, h)[0] for h in sets], [ms(gnn, h)[1] for h in sets], C["vermillion"], "-", "^"),
              ("Stage 4 GNN pooled", [ms(pool, h)[0] for h in sets], [ms(pool, h)[1] for h in sets], C["orange"], "-", "v")]
    for name, m, s, col, ls, mk in series:
        ax.errorbar(x, m, yerr=s, marker=mk, color=col, ls=ls, lw=2, ms=7, capsize=3, label=name)
    ax.set_xticks(x, sets)
    ax.set_xlabel("Horizon (origin 2019 → 2020…2024)")
    ax.set_ylabel("RMSLE (lower is better)")
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    ax.grid(axis="y", color="#EEEEEE"); ax.set_axisbelow(True)
    ymin, ymax = ax.get_ylim(); ax.set_ylim(ymin, ymax + (ymax - ymin) * 0.25)
    best = [min(series, key=lambda s_: s_[1][i])[0] for i in range(len(sets))]
    lg_best = [h for h, b in zip(sets, best) if b == series[2][0]]
    paired = {"Stage 4 GNN": gnn["paired_vs_parent"], "Stage 4 GNN pooled": pool["paired_vs_parent"]}
    notes = []
    for h, b in zip(sets, best):
        if b == series[2][0] or b not in paired:
            continue
        pv = paired[b][h]
        d, sd = pv["mean_delta_parent_minus_child"], pv["std_delta"]
        if pv["outcome"] == "no difference":
            notes.append(f"at {h} the {b} mean is lower by {d:.4f}, which is within noise "
                         f"(paired Δ {d:+.4f} ± {sd:.4f}, no difference)")
        else:
            notes.append(f"at {h} the {b} is lower under the paired rule (Δ {d:+.4f} ± {sd:.4f}, {pv['outcome']})")
    return save(fig, "stage4_horizons"), (
        "Track B RMSLE by horizon Y1–Y5 (five-seed mean ± std for learned models; persistence and "
        f"mean-by-age are deterministic). The multi-output lag LightGBM has the lowest mean RMSLE at "
        f"{', '.join(lg_best)}" + ("; " + "; ".join(notes) if notes else "") +
        ". Both learned families beat persistence and mean-by-age at every horizon.")


# ======================================================================= F7.6
def f7_6():
    years = ["pub 2018", "pub 2019", "pub 2020", "pub 2021"]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    x = np.array([int(y.split()[1]) for y in years])
    for k, col, mk, off in [("lag_lightgbm", C["blue"], "o", -0.05), ("stage1_single_clean", C["orange"], "s", 0.05)]:
        v = [auc_stat("track_a_mature", k, y) for y in years]
        ax.errorbar(x + off, [a[0] for a in v], yerr=[a[1] for a in v], marker=mk, color=col, lw=2,
                    ms=7, capsize=3, label=pretty(k))
    ax.set_xticks(x, [str(i) for i in x])
    ax.set_xlabel("Publication year (mature holdout)")
    ax.set_ylabel("AUC (mean ± std)")
    ax.legend(frameon=False)
    ax.grid(axis="y", color="#EEEEEE"); ax.set_axisbelow(True)
    lw = [auc_stat("track_a_mature", "lag_lightgbm", y)[0] for y in years]
    sw = [auc_stat("track_a_mature", "stage1_single_clean", y)[0] for y in years]
    ahead = sum(a > b for a, b in zip(lw, sw))
    return save(fig, "mature_by_year"), (
        "Mature-holdout AUC by publication year 2018–2021 for lag LightGBM and the single-snapshot "
        f"hetero SAGE (five seeds, mean ± std). Lag LightGBM has the higher mean in {ahead} of {len(years)} years, "
        f"and both models are lowest for {years[int(np.argmin(lw))].split()[1]} papers.")


# ======================================================================= F7.7
def f7_7():
    ab = ablation()
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.5), gridspec_kw={"wspace": 0.28})
    for ax, coh, lab in [(axes[0], "track_a", "Track A"), (axes[1], "track_a_mature", "Mature holdout")]:
        pts = []
        for k in ab["models"][coh]:
            a = auc_stat(coh, k); r = auc_stat(coh, k, metric="rmsle")
            if a and r:
                pts.append((k, a[0], r[0]))
        for k, a, r in pts:
            ax.scatter(a, r, s=45, marker="D" if k in THESIS_B else "o",
                       color=C["blue"] if TABULAR(k) else C["orange"], edgecolor=C["ink"], lw=0.6, zorder=3)
        xs_ = [p_[1] for p_ in pts]; ys_ = [p_[2] for p_ in pts]
        xr = max(xs_) - min(xs_); yr = max(ys_) - min(ys_)
        y0, y1 = min(ys_) - yr * 0.04, max(ys_) + yr * 0.04
        # every point gets a label in a column to the right, evenly spaced in point-y order
        xcol = max(xs_) + xr * 0.18
        # assign points to label slots by minimum total leader length (in axes-scaled units); a
        # minimum-length matching never has crossing leaders
        from scipy.optimize import linear_sum_assignment
        slots = [y0 + (y1 - y0) * i / max(1, len(pts) - 1) for i in range(len(pts))]
        xspan, yspan = xr * 1.53, (y1 - y0) * 1.08
        cost = np.array([[math.hypot((xcol - a) / xspan, 1.2 * (yl - r) / yspan) for yl in slots]
                         for _, a, r in pts])
        ri, ci = linear_sum_assignment(cost)
        for i_, j_ in zip(ri, ci):
            k, a, r = pts[i_]
            yl = slots[j_]
            ax.annotate(SHORT.get(k, k), (a, r), xytext=(xcol, yl), textcoords="data", fontsize=8.5,
                        va="center", ha="left", color="#222222",
                        arrowprops=dict(arrowstyle="-", color="#AAAAAA", lw=0.5, shrinkA=0, shrinkB=3))
        ax.set_xlim(min(xs_) - xr * 0.05, max(xs_) + xr * 0.48)
        ax.set_ylim(y0 - yr * 0.04, y1 + yr * 0.04)
        ax.set_xlabel(f"{lab} AUC (higher better)")
        ax.set_ylabel(f"{lab} RMSLE (lower better)")
        ax.grid(color="#F0F0F0"); ax.set_axisbelow(True)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", mfc=C["blue"], mec=C["ink"], label="tabular (LightGBM)"),
                        Line2D([], [], marker="o", ls="", mfc=C["orange"], mec=C["ink"], label="graph (GNN)"),
                        Line2D([], [], marker="D", ls="", mfc="white", mec=C["ink"], label="Thesis B single run (ThB)")],
               frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.03), ncol=3, fontsize=10)
    return save(fig, "auc_vs_rmsle"), (
        "Mean AUC against mean RMSLE for every model in ablation.json on Track A (left) and the mature holdout "
        "(right); better models sit to the lower right. Labels use short names (LGB = lag LightGBM, kw = keyword, "
        "traj = trajectory, Δcent = centrality change, ThB = Thesis B). AUC and RMSLE do not always agree on the "
        "ordering.")


# ======================================================================= F7.8
def f7_8():
    sub = subset()
    lg = pd.read_csv(MOD / "lag_lightgbm_predictions.csv")[["paper_id", "actual_growth", "predicted_prob_lag", "paper_age_years"]]
    sg = pd.read_csv(MOD / "stage1_sage_cites" / "predictions.csv")[["paper_id", "predicted_prob"]]
    df = lg.merge(sg, on="paper_id")
    df["pct_lgb"] = df.predicted_prob_lag.rank(pct=True)
    df["pct_sage"] = df.predicted_prob.rank(pct=True)
    df = df[df.paper_age_years == 0].copy()  # report "age 1" = published 2024
    df["y"] = (df.actual_growth > 0).astype(int)
    # positive score: sage ranks the true outcome better (higher pct if gained, lower if not)
    df["adv"] = (df.pct_sage - df.pct_lgb) * np.where(df.y == 1, 1, -1)
    df = df.sort_values(["adv", "paper_id"])
    pick = pd.concat([df.tail(3).iloc[::-1].assign(better="sage_cites"), df.head(3).assign(better="lag LightGBM")])
    rows = []
    for r in pick.itertuples():
        p = sub[r.paper_id]
        rows.append({
            "paper_id": r.paper_id, "better_model": r.better, "title": short(p["title"], 55),
            "age": int(r.paper_age_years) + 1, "pub_year": p["year"], "citations_by_2024": tl_cum(r.paper_id, 2024),
            "actual_2025": int(r.actual_growth), "lightgbm_prob": round(float(r.predicted_prob_lag), 3),
            "sage_prob": round(float(r.predicted_prob), 3),
            "lightgbm_pct_rank": round(float(r.pct_lgb), 3), "sage_pct_rank": round(float(r.pct_sage), 3),
        })
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "case_study.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    fig, ax = plt.subplots(figsize=(13, 3.6)); ax.axis("off")
    hdr = ["Better model", "Title", "Age", "Cites\nby 2024", "Actual\n2025", "LightGBM\nP", "SAGE\nP"]
    cell = [[r["better_model"], r["title"], r["age"], r["citations_by_2024"], r["actual_2025"],
             f"{r['lightgbm_prob']:.3f}", f"{r['sage_prob']:.3f}"] for r in rows]
    t = ax.table(cellText=cell, colLabels=hdr, loc="center", cellLoc="left",
                 colWidths=[0.12, 0.5, 0.05, 0.08, 0.07, 0.09, 0.07])
    t.auto_set_font_size(False); t.set_fontsize(10); t.scale(1, 1.7)
    for (i, j), c in t.get_celld().items():
        c.set_edgecolor("#BBBBBB")
        c.PAD = 0.03 if j != 1 else 0.012
        c.get_text().set_ha("left")
        if i == 0:
            c.set_height(c.get_height() * 1.6)
            c.set_facecolor(C["lightgrey"]); c.get_text().set_weight("bold")
        elif j == 0:
            c.set_facecolor("#E3F1FA" if rows[i - 1]["better_model"] == "sage_cites" else "#FBEBD9")
    return save(fig, "case_study") + [OUT / "case_study.csv"], (
        "Case study of six age-1 validation papers (seed 0). The top three are the papers where sage_cites "
        "ranks the true 2025 outcome furthest above lag LightGBM (by within-model percentile rank of the "
        "probability), the bottom three the reverse; values in case_study.csv.")


# ======================================================================= F7.9
def f7_9():
    lg = pd.read_csv(MOD / "lag_lightgbm_predictions.csv")
    sg = pd.read_csv(MOD / "stage1_sage_cites" / "predictions.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
    rng = np.random.default_rng(0)
    for ax, (df, col, lab, c) in zip(axes, [(lg, "predicted_growth_lag", "lag LightGBM", C["blue"]),
                                             (sg, "predicted_growth", "sage_cites", C["orange"])]):
        a = np.log1p(df.actual_growth.to_numpy(float))
        p = np.log1p(np.clip(df[col].to_numpy(float), 0, None))
        jit = rng.uniform(-0.04, 0.04, len(a))
        ax.scatter(a + jit, p, s=5, alpha=0.18, color=c, lw=0)
        mx = max(a.max(), p.max()) + 0.2
        ax.plot([0, mx], [0, mx], color=C["ink"], lw=1, ls="--")
        rmsle = float(np.sqrt(np.mean((p - a) ** 2)))
        ax.text(0.03, 0.97, f"{lab}, seed 0\nn = {len(a):,}\nRMSLE = {rmsle:.4f}", transform=ax.transAxes,
                ha="left", va="top", fontsize=10, bbox=dict(fc="white", ec="#BBBBBB"))
        ax.set_xlabel("Actual 2025 citations, log1p (jittered)")
        ticks = [0, 1, 2, 5, 10, 20, 50]
        ticks = [t for t in ticks if np.log1p(t) <= mx]
        ax.set_xticks(np.log1p(ticks), ticks)
        ax.set_yticks(np.log1p(ticks), ticks)
        ax.set_xlim(-0.1, mx); ax.set_ylim(-0.1, mx)
    axes[0].set_ylabel("Predicted 2025 citations, log1p")
    return save(fig, "pred_vs_actual"), (
        "Seed-0 predicted versus actual 2025 citation counts for the 12,885 Track A validation papers "
        "on log1p axes (dashed line y = x), lag LightGBM (left) and sage_cites (right). Both under-predict "
        "the few highly cited papers.".replace("12,885", f"{len(lg):,}"))


# ======================================================================= numbers
REQUESTED = [
    ("lag LightGBM", "lag_lightgbm"), ("LightGBM light grid", None), ("LightGBM + title/abstract", "tabemb_title_abs"),
    ("keyword k20", None), ("keyword k50", None), ("trajectory probe", "tabemb_trajectory"),
    ("degree", "stage2a_degree"), ("author", None), ("degree+author", None),
    ("single_clean", "stage1_single_clean"), ("pooled", "stage1_pooled"), ("concat", "stage1_concat"),
    ("recency decay", "stage3_recency"), ("GATv2 control", "gat_recency_control"),
    ("GATv2 learned alpha", "gat_recency_alpha"), ("sage_cites", "sage_cites"), ("sage_cites h128", None),
    ("stage2a single", "stage2a_single"), ("stage2a sage_cites", "stage2a_sage_cites"), ("GCN", "gcn"), ("GAT", "gat"),
]


def _ms(v, nd=4):
    return "—" if v is None else f"{v[0]:.{nd}f} ± {v[1]:.{nd}f}"


def _outside_values() -> dict:
    """Five-seed results that live outside ablation.json, read from their own metric files."""
    out = {}
    for k, base in (("LightGBM light grid", "lag_leaves15_lr0p05"),):
        a = jload(MOD / "sensitivity" / f"{base}_track_a.json")["summary"]["all"]
        m = jload(MOD / "sensitivity" / f"{base}_mature.json")["summary"]["all"]
        out[k] = (f"models/cdchgn_style/sensitivity/{base}_*.json",
                  f"TA AUC {_ms((a['auc']['mean'], a['auc']['std']))}, M AUC {_ms((m['auc']['mean'], m['auc']['std']))}")
    a = jload(MOD / "stage1_sage_sens_h128_lr0p001_d0p0" / "metrics.json")["summary"]["all"]
    m = jload(MOD / "stage1_sage_sens_h128_lr0p001_d0p0_mature" / "metrics.json")["summary"]["all"]
    out["sage_cites h128"] = ("models/cdchgn_style/stage1_sage_sens_h128_lr0p001_d0p0{,_mature}/metrics.json",
                              f"TA AUC {_ms((a['auc']['mean'], a['auc']['std']))}, M AUC {_ms((m['auc']['mean'], m['auc']['std']))}")
    kw = jload(MOD / "keyword_probe_metrics.json")["cohorts"]
    for kk in ("20", "50"):
        ta, ma = kw["track_a"][kk], kw["track_a_mature"][kk]
        pa, pm = ta["paired_vs_parent"]["all/auc"], ma["paired_vs_parent"]["all/auc"]
        out[f"keyword k{kk}"] = ("models/cdchgn_style/keyword_probe_metrics.json",
                                 f"TA AUC {_ms((ta['summary']['all']['auc']['mean'], ta['summary']['all']['auc']['std']))}, "
                                 f"Δ vs lag {pa['mean_delta']:+.4f} ± {pa['std_delta']:.4f}; "
                                 f"M AUC {_ms((ma['summary']['all']['auc']['mean'], ma['summary']['all']['auc']['std']))}, "
                                 f"Δ vs lag {pm['mean_delta']:+.4f} ± {pm['std_delta']:.4f}")
    s2 = jload(MOD / "stage2a_probe_metrics.json")
    for name, kk in (("author", "author"), ("degree+author", "degree_author")):
        sm = s2["results"][kk]["summary"]["all"]["auc"]
        pv = s2["paired_vs_parent"][kk]["all/auc"]
        out[name] = ("models/cdchgn_style/stage2a_probe_metrics.json",
                     f"TA AUC {_ms((sm['mean'], sm['std']))}, Δ vs lag {pv['mean_delta']:+.4f} ± {pv['std_delta']:.4f} "
                     "(Track A only)")
    return out


def numbers_report() -> Path:
    ab = ablation()
    cc = comparison_counts()
    keys = list(dict.fromkeys(list(ab["models"]["track_a"]) + list(ab["models"]["track_a_mature"])))
    five = [k for k in keys if max(ab["models"][c].get(k, {}).get("n_seeds", 0) for c in ab["models"]) == 5]
    single = [k for k in keys if k not in five]
    rows_by = defaultdict(list)
    for r in ab["rows"]:
        if r["metric"] == "auc":
            rows_by[(r["stage"], norm(r["parent"]))].append(r)
    hdr = ("| # | id | name | parent | TA AUC | M AUC | TA RMSLE | M RMSLE | Δ AUC TA | Δ AUC M | outcome TA / M | role |\n"
           "|---|---|---|---|---|---|---|---|---|---|---|---|")
    lines = [hdr]
    n = 0
    for k in five:
        ta, ma = auc_stat("track_a", k), auc_stat("track_a_mature", k)
        tr, mr = auc_stat("track_a", k, metric="rmsle"), auc_stat("track_a_mature", k, metric="rmsle")
        parents = [par for (st, par) in rows_by if st == k] or ["—"]
        n += 1
        for j, par in enumerate(parents):
            rs = {r["cohort"]: r for r in rows_by.get((k, par), [])}

            def d(c):
                r = rs.get(c)
                if not r:
                    return "—"
                if r.get("std_delta") is None:
                    return f"{r['mean_delta']:+.4f} (seed-0 boot)"
                return f"{r['mean_delta']:+.4f} ± {r['std_delta']:.4f}"
            out = " / ".join((rs[c].get("outcome") or "bootstrap only") if c in rs else "—"
                             for c in ("track_a", "track_a_mature"))
            role = ", ".join(sorted({r["comparison_role"] for r in rs.values()})) or "—"
            first = j == 0
            lines.append(f"| {n if first else ''} | {k if first else ''} | {pretty(k) if first else ''} | {pretty(par)} | "
                         f"{_ms(ta) if first else ''} | {_ms(ma) if first else ''} | {_ms(tr) if first else ''} | "
                         f"{_ms(mr) if first else ''} | {d('track_a')} | {d('track_a_mature')} | {out} | {role} |")
    in_ab = set(five)
    miss = [(name, key) for name, key in REQUESTED if key is None or key not in in_ab]
    extra = [k for k in five if k not in {key for _, key in REQUESTED}]
    outside = _outside_values()
    npre, nval = _CACHE.get("n_val_pre_pub", (None, None))
    md = ["# Report numbers (read from disk by make_all_figures.py)", "",
          f"## Five-seed models in docs/results/ablation.json ({len(five)})", "",
          "TA = Track A, M = mature holdout. Δ AUC is child − parent, paired over seeds 0–4 (mean ± sample std). "
          "Rows vs Thesis B are the seed-0 bootstrap because Thesis B is a single run. "
          f"Single-run models in ablation.json, not counted here: {', '.join(pretty(k) for k in single)}.", "",
          *lines, "",
          "## Requested models that are NOT in ablation.json", "",
          "| requested | where the five-seed numbers are | values |", "|---|---|---|",
          *[f"| {name} | {outside.get(name, ('?', ''))[0]} | {outside.get(name, ('', '—'))[1]} |" for name, _ in miss], "",
          "Models in ablation.json that were not on the requested list: "
          + ", ".join(f"{pretty(k)} (`{k}`)" for k in extra) + ". "
          "Note: `tabemb_keyword` is the keyword block of the tabular-embedding probe, not the k20/k50 keyword probe.", "",
          "## Comparison counts", "",
          f"- Total paired comparisons: **{cc['total']}**",
          f"- Primary: **{cc['primary']}**, exploratory: **{cc['exploratory']}**",
          f"- AUC: **{cc['auc']}** ({cc['auc_primary']} primary) = {cc['auc_five_seed']} five-seed paired + "
          f"{cc['auc_bootstrap']} vs single-run Thesis B (seed-0 bootstrap)",
          f"- RMSLE (Track B, Stage 4): **{cc['rmsle']}** (both primary)", "",
          f"The earlier pipeline.png quoted {cc['total']}/{cc['primary']} (all comparisons) while forest_plot.png quoted "
          f"{cc['auc_five_seed']}/{cc['auc_five_seed_primary']}: the forest plot left out the {cc['auc_bootstrap']} "
          f"Thesis B bootstrap rows (all primary) and the {cc['rmsle']} Track B RMSLE rows (both primary), i.e. "
          f"{cc['total']} − {cc['auc_bootstrap']} − {cc['rmsle']} = {cc['auc_five_seed']} and "
          f"{cc['primary']} − {cc['auc_bootstrap']} − {cc['rmsle']} = {cc['auc_five_seed_primary']}. "
          f"Both figures now state {cc['total']} comparisons ({cc['primary']} primary, {cc['exploratory']} exploratory); "
          f"the forest plot shows all {cc['auc']} AUC comparisons, including the Thesis B rows with bootstrap CIs.", "",
          "## Data check", "",
          f"- Track A validation papers with citation events dated before their publication year: "
          f"**{npre} of {nval}**.", ""]
    path = OUT / "report_numbers.md"
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return path


# ======================================================================= main
FIGS = [
    ("3.1", "pipeline", "Section 3", f3_1),
    ("3.2", "graph_schema", "Section 3", f3_2),
    ("3.3", "two_stage_example", "Section 3", f3_3),
    ("3.4", "recency_example", "Section 3", f3_4),
    ("3.5", "decision_rule_example", "Section 3", f3_5),
    ("4.1", "split_timeline", "Section 4", f4_1),
    ("4.2", "label_counts", "Section 4", f4_2),
    ("5.1", "stage_ladder", "Section 5", f5_1),
    ("6.1", "architecture", "Section 6.2", f6_1),
    ("7.1", "ranking", "Section 7.2", f7_1),
    ("7.2", "tuned_vs_default", "Section 7.2", f7_2),
    ("7.3", "forest_plot", "Section 7.4", f7_3),
    ("7.4", "age_strata", "Section 7.8", f7_4),
    ("7.5", "stage4_horizons", "Section 7.7", f7_5),
    ("7.6", "mature_by_year", "Section 7.8", f7_6),
    ("7.7", "auc_vs_rmsle", "Section 7.2", f7_7),
    ("7.8", "case_study", "Section 7.8", f7_8),
    ("7.9", "pred_vs_actual", "Section 7.8", f7_9),
]


def main() -> int:
    only = set(sys.argv[1:])
    written, caps, skipped = [], [], []
    for num, stem, section, fn in FIGS:
        if only and num not in only and stem not in only:
            continue
        try:
            paths, cap = fn()
            written += paths
            caps.append((num, stem, section, cap))
            print(f"F{num} {stem}: ok")
        except (FileNotFoundError, KeyError, LookupError) as e:
            skipped.append((num, stem, f"{type(e).__name__}: {e}"))
            print(f"F{num} {stem}: SKIPPED ({type(e).__name__}: {e})")
            traceback.print_exc()
    skipped.append(("6.1", "app_authors / app_predictions / app_ablation",
                    "screenshots not taken by this script (need the app at localhost:3000 and Playwright)"))
    if not only:
        if "n_val_pre_pub" not in _CACHE:
            f3_3()
        written.append(numbers_report())
        lines = ["# Final report figures — captions", "",
                 "Generated by `scripts/report/make_all_figures.py` from files on disk "
                 "(docs/results/, models/cdchgn_style/, data/). Each figure is saved as PNG (300 dpi) and PDF.", ""]
        for num, stem, section, cap in caps:
            lines += [f"## Figure {num} — `{stem}.png` / `{stem}.pdf`", "", f"**Insert in:** {section}", "",
                      f"**Caption.** *Figure {num}.* {cap}", ""]
        lines += ["## Skipped", ""] + [f"- Figure {n} (`{s}`): {why}" for n, s, why in skipped] + [""]
        (OUT / "captions.md").write_text("\n".join(lines), encoding="utf-8")
        written.append(OUT / "captions.md")
    print("\nWrote:")
    for p in written:
        print(f"  {p.relative_to(ROOT)}")
    print("Skipped:")
    for n, s, why in skipped:
        print(f"  F{n} {s}: {why}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
