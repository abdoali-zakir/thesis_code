#!/usr/bin/env python3
"""
Tabular keyword probe (demo step 3). Time-boxed at 3 hours; writes a skip note and exits
if that box is exceeded before the LightGBM fits finish.

all-MiniLM-L6-v2 encodes each paper's keyword string. KMeans k=20 and k=50 are fit on
that cohort's training papers only, then one-hot cluster ids are added to the lag LightGBM
features. Five seeds, paired against the already-trained lag model. Track A and the mature
holdout. AUC is primary.

    ./venv/bin/python scripts/temporal/keyword_probe.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from scripts.temporal import cohorts  # noqa: E402
from scripts.temporal import snapshots as snap  # noqa: E402
from scripts.temporal.lag_features import LAG_FEATURE_NAMES, build_lag_matrix  # noqa: E402
from scripts.temporal.lag_lightgbm import (  # noqa: E402
    fit_two_stage,
    import_thesis_b,
    load_config,
    stratified,
    summarize,
)
from scripts.temporal.train import paired  # noqa: E402

STYLE = ROOT / "models" / "cdchgn_style"
KS = (20, 50)
LIMIT_S = 3 * 3600
START = time.time()


def over_budget(stage: str) -> bool:
    used = time.time() - START
    if used <= LIMIT_S:
        return False
    note = (
        f"Skipped at {stage} after {used / 3600:.2f} h. "
        "The 3-hour box was exceeded before a complete paired result existed."
    )
    path = ROOT / "docs" / "results" / "keyword_probe.md"
    path.write_text("# Keyword probe\n\n" + note + "\n", encoding="utf-8")
    print(note)
    return True


def keyword_text(rec: dict) -> str:
    kw = rec.get("keywords") or []
    if isinstance(kw, str):
        return kw.strip()
    return " ".join(x.strip() for x in kw if isinstance(x, str) and x.strip())


def load_keyword_map(path: Path) -> dict[str, str]:
    out = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            pid = rec.get("id")
            if isinstance(pid, str) and pid:
                out[pid] = keyword_text(rec)
    return out


def embeddings(ids: list[str], texts: list[str]) -> np.ndarray:
    cache_ids = STYLE / "keyword_emb_ids.json"
    cache_emb = STYLE / "keyword_emb.npy"
    if cache_ids.is_file() and cache_emb.is_file():
        cached = json.loads(cache_ids.read_text(encoding="utf-8"))
        if cached == ids:
            emb = np.load(cache_emb)
            print(f"loaded cached embeddings {emb.shape}")
            return emb
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    emb = model.encode(texts, batch_size=128, show_progress_bar=True, normalize_embeddings=True)
    emb = np.asarray(emb, dtype=np.float32)
    STYLE.mkdir(parents=True, exist_ok=True)
    np.save(cache_emb, emb)
    cache_ids.write_text(json.dumps(ids), encoding="utf-8")
    print(f"encoded {emb.shape} in {time.time() - START:.0f}s")
    return emb


def one_hot(labels: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros((len(labels), k), dtype=np.float32)
    out[np.arange(len(labels)), labels] = 1.0
    return out


def track_a_matrices(tb, lag_cfg, rows, timeline):
    origin = tb.FEATURE_AS_OF_YEAR
    train_rows, val_rows = tb.split_train_val(rows)
    lookup, fallback = tb.build_expected_growth_lookup(train_rows)
    tb.apply_expected_growth(train_rows, lookup, fallback)
    tb.apply_expected_growth(val_rows, lookup, fallback)
    venues = sorted({r["venue"] for r in rows if r["venue"]})
    X_tr, _ = tb.build_feature_matrix(train_rows, venues)
    X_va, _ = tb.build_feature_matrix(val_rows, venues)
    X_tr = np.hstack([X_tr, build_lag_matrix(timeline, train_rows, origin)])
    X_va = np.hstack([X_va, build_lag_matrix(timeline, val_rows, origin)])
    y_tr = np.array([r["actual_growth"] for r in train_rows], dtype=np.float64)
    y_va = np.array([r["actual_growth"] for r in val_rows], dtype=np.float64)
    ages = np.array([r["paper_age_years"] for r in val_rows], dtype=int)
    strata = {int(k): v for k, v in lag_cfg["report"]["age_strata"].items()}
    return {
        "name": "track_a", "train_rows": train_rows, "val_rows": val_rows,
        "X_tr": X_tr, "X_va": X_va, "y_tr": y_tr, "y_va": y_va, "ages": ages, "strata": strata,
        "parent_metrics": STYLE / "lag_lightgbm_metrics.json",
    }


def mature_matrices(tb, lag_cfg, rows, timeline):
    origin = tb.FEATURE_AS_OF_YEAR
    stage = snap.load_config(ROOT / "configs" / "cdchgn_style" / "stage1.yaml")
    ccfg = stage["cohorts"]
    mc = ccfg["track_a_mature"]
    by_id = {r["paper_id"]: r for r in rows}
    hold_years = [int(y) for y in mc["holdout_pub_years"]]
    eligible = [r["paper_id"] for r in rows if r["year"] in hold_years]
    holdout = set(cohorts._sample(eligible, float(mc["holdout_fraction"]), int(mc["holdout_seed"])))
    train_pool = [r["paper_id"] for r in rows if r["year"] <= tb.TRAIN_MAX_YEAR and r["paper_id"] not in holdout]
    tune = set(cohorts._sample(train_pool, float(ccfg["tune_fraction"]), int(ccfg["tune_seed"])))
    train_rows = [by_id[i] for i in train_pool if i not in tune]
    val_rows = [by_id[i] for i in sorted(holdout)]
    lookup, fallback = tb.build_expected_growth_lookup(train_rows)
    tb.apply_expected_growth(train_rows, lookup, fallback)
    tb.apply_expected_growth(val_rows, lookup, fallback)
    venues = sorted({r["venue"] for r in rows if r["venue"]})
    X_tr, _ = tb.build_feature_matrix(train_rows, venues)
    X_va, _ = tb.build_feature_matrix(val_rows, venues)
    X_tr = np.hstack([X_tr, build_lag_matrix(timeline, train_rows, origin)])
    X_va = np.hstack([X_va, build_lag_matrix(timeline, val_rows, origin)])
    y_tr = np.array([r["actual_growth"] for r in train_rows], dtype=np.float64)
    y_va = np.array([r["actual_growth"] for r in val_rows], dtype=np.float64)
    ages = np.array([origin - r["year"] for r in val_rows], dtype=int)
    strata = {origin - y: f"pub {y}" for y in hold_years}
    return {
        "name": "track_a_mature", "train_rows": train_rows, "val_rows": val_rows,
        "X_tr": X_tr, "X_va": X_va, "y_tr": y_tr, "y_va": y_va, "ages": ages, "strata": strata,
        "parent_metrics": STYLE / "lag_lightgbm_mature_metrics.json",
    }


def run_k(pack: dict, emb_by_id: dict[str, np.ndarray], k: int, model_cfg: dict, seeds: list[int]) -> dict:
    from sklearn.cluster import KMeans
    tr_ids = [r["paper_id"] for r in pack["train_rows"]]
    va_ids = [r["paper_id"] for r in pack["val_rows"]]
    emb_tr = np.stack([emb_by_id[i] for i in tr_ids])
    emb_va = np.stack([emb_by_id[i] for i in va_ids])
    km = KMeans(n_clusters=k, random_state=0, n_init=10)
    lab_tr = km.fit_predict(emb_tr)
    lab_va = km.predict(emb_va)
    X_tr = np.hstack([pack["X_tr"], one_hot(lab_tr, k)])
    X_va = np.hstack([pack["X_va"], one_hot(lab_va, k)])
    per_seed, frames = [], []
    for seed in seeds:
        _, _, prob, wg, growth = fit_two_stage(X_tr, pack["y_tr"], X_va, model_cfg, seed)
        res = stratified(pack["y_va"], prob, growth, pack["ages"], pack["strata"])
        per_seed.append(res)
        frames.append(pd.DataFrame({
            "paper_id": va_ids, "seed": seed, "actual_growth": pack["y_va"],
            "predicted_will_gain": wg, "predicted_prob": prob,
            "predicted_growth": growth, "paper_age_years": pack["ages"],
        }))
        print(f"  {pack['name']} k={k} seed {seed}: AUC {res['all']['auc']:.4f}")
    parent = json.loads(pack["parent_metrics"].read_text(encoding="utf-8"))
    comparison = paired(per_seed, parent["per_seed"])
    comparison["parent"] = "lag_lightgbm"
    return {"per_seed": per_seed, "summary": summarize(per_seed), "paired_vs_parent": comparison, "frames": frames}


def write_docs(payload: dict) -> None:
    lines = ["# Keyword probe (tabular)", "",
             "all-MiniLM-L6-v2 on the keyword string. KMeans fit on that cohort's training papers only. "
             "One-hot cluster id added to lag LightGBM. Five paired seeds. Primary metric AUC. "
             "This is the time-boxed tabular probe, not the descoped keyword-clustering stage.", ""]
    for cohort, block in payload["cohorts"].items():
        lines.append(f"## {cohort}")
        lines.append("")
        for k, rec in block.items():
            s = rec["summary"]["all"]
            cell = rec["paired_vs_parent"]["all/auc"]
            lines.append(
                f"- k={k}: AUC {s['auc']['mean']:.4f} ± {s['auc']['std']:.4f}, "
                f"RMSLE {s['rmsle']['mean']:.4f} ± {s['rmsle']['std']:.4f}, "
                f"paired vs lag AUC {cell['mean_delta']:+.4f} ± {cell['std_delta']:.4f}, "
                f"accepted={cell['accept']}"
            )
        lines.append("")
    (ROOT / "docs" / "results" / "keyword_probe.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Fold into the ablation record. The keyword-clustering row stays descoped: this probe
    # does not start that stage.
    for path in (STYLE / "ablation.json", ROOT / "docs" / "results" / "ablation.json"):
        abl = json.loads(path.read_text(encoding="utf-8"))
        abl["rows"] = [r for r in abl["rows"] if not str(r.get("stage", "")).startswith("keyword_k")]
        for cohort, block in payload["cohorts"].items():
            for k, rec in block.items():
                cell = rec["paired_vs_parent"]["all/auc"]
                summ = rec["summary"]
                abl["rows"].append({
                    "stage": f"keyword_k{k}",
                    "cohort": cohort,
                    "parent": "lag_lightgbm",
                    "metric": "auc",
                    "mean_delta": cell["mean_delta"],
                    "std_delta": cell["std_delta"],
                    "accepted": cell["accept"],
                    "acceptance": "mean of the five paired seed deltas exceeds their std",
                    "auc_age_1y": (summ.get("age_1y (pub 2024)") or {}).get("auc"),
                    "auc_age_2y": (summ.get("age_2y (pub 2023)") or {}).get("auc"),
                    "auc_by_stratum": {name: block_s["auc"] for name, block_s in summ.items() if "auc" in block_s},
                    "status": "ran",
                })
        for d in abl["descoped"]:
            if d["stage"] == "keyword clustering":
                d["reason"] = (
                    "The keyword-clustering stage stays descoped: the plan starts it only after a recorded "
                    "Stage 3 AUC lift, and that lift was not accepted. A separate 3-hour tabular probe "
                    "(MiniLM embeddings, KMeans k=20 and k=50, added to lag LightGBM) did run; see the keyword_k20 and keyword_k50 rows."
                )
        path.write_text(json.dumps(abl, indent=2), encoding="utf-8")

    headline = ROOT / "docs" / "results" / "headline.md"
    text = headline.read_text(encoding="utf-8")
    extra = ["", "## Keyword probe (tabular, added to lag LightGBM)", ""]
    for cohort, block in payload["cohorts"].items():
        for k, rec in block.items():
            s = rec["summary"]["all"]
            cell = rec["paired_vs_parent"]["all/auc"]
            extra.append(
                f"- {cohort} k={k}: AUC {s['auc']['mean']:.4f} ± {s['auc']['std']:.4f}, "
                f"RMSLE {s['rmsle']['mean']:.4f} ± {s['rmsle']['std']:.4f}, "
                f"vs lag {cell['mean_delta']:+.4f} ± {cell['std_delta']:.4f} "
                f"({'accepted' if cell['accept'] else 'not accepted'})"
            )
    extra.append("")
    if "## Keyword probe" not in text:
        headline.write_text(text.rstrip() + "\n" + "\n".join(extra) + "\n", encoding="utf-8")


def main() -> int:
    print(f"keyword probe start, limit {LIMIT_S}s")
    lag_cfg = load_config(ROOT / "configs" / "cdchgn_style" / "lag_lightgbm.yaml")
    tb = import_thesis_b()
    papers = tb.load_papers(lag_cfg["data"]["subset"])
    timeline = tb.load_timeline(lag_cfg["data"]["timeline"])
    rows = tb.build_dataset_from_timeline(papers, timeline)
    if over_budget("after loading the cohort"):
        return 0
    kw = load_keyword_map(ROOT / lag_cfg["data"]["subset"])
    ids = [r["paper_id"] for r in rows]
    texts = [kw.get(i, "") for i in ids]
    n_empty = sum(1 for t in texts if not t)
    print(f"keyword strings: {len(ids):,} papers, {n_empty:,} empty")
    if over_budget("before encoding"):
        return 0
    emb = embeddings(ids, texts)
    if over_budget("after encoding"):
        return 0
    emb_by_id = {i: emb[n] for n, i in enumerate(ids)}
    import copy
    pack_a = track_a_matrices(tb, lag_cfg, copy.deepcopy(rows), timeline)
    pack_m = mature_matrices(tb, lag_cfg, copy.deepcopy(rows), timeline)
    seeds = [int(s) for s in lag_cfg["seeds"]]
    cohorts_out = {}
    for pack in (pack_a, pack_m):
        cohorts_out[pack["name"]] = {}
        for k in KS:
            if over_budget(f"before {pack['name']} k={k}"):
                return 0
            rec = run_k(pack, emb_by_id, k, lag_cfg["model"], seeds)
            cohorts_out[pack["name"]][str(k)] = {key: rec[key] for key in ("per_seed", "summary", "paired_vs_parent")}
            tag = f"keyword_k{k}" + ("" if pack["name"] == "track_a" else "_mature")
            frames = pd.concat(rec["frames"], ignore_index=True)
            frames[frames.seed == seeds[0]].drop(columns=["seed"]).to_csv(STYLE / f"{tag}_predictions.csv", index=False)
            frames.to_csv(STYLE / f"{tag}_predictions_all_seeds.csv", index=False)
    payload = {
        "model": "all-MiniLM-L6-v2",
        "fit": "KMeans on training papers of that cohort only; validation papers are assigned afterwards",
        "empty_keyword_strings": n_empty,
        "n_papers_encoded": len(ids),
        "seeds": seeds,
        "elapsed_s": round(time.time() - START, 1),
        "cohorts": cohorts_out,
    }
    (STYLE / "keyword_probe_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_docs(payload)
    print(f"done in {time.time() - START:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
