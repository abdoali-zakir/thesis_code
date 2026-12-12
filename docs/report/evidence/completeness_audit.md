# Completeness audit

- **HEAD:** `455dd129725a56a87a60a99eaf30bd627efca05a` (`455dd12`)
- **Branch:** `thesis-c-final-train`
- **Date:** 24 Nov 2026
- **Constraints:** no training; no model/config/seed edits; this file only under `docs/report/`.

Statuses: **PASS** / **FAIL** / **PARTIAL**.

---

## A. Results data

| # | item | status | path / evidence |
|---:|---|---|---|
| 1 | Table 7.1 five-seed Track A + mature AUC (±) for listed models + Thesis B | **PARTIAL** | Track A+mature five-seed AUCs present in `docs/results/ablation.json` / `headline.md` for lag default, title_abs, sage_cites, single_clean, decay α0.1 (`stage3_recency`), gat_recency_control, pooled, GCN, GAT. Light grid + sage h=128 in `docs/results/sensitivity.md` + `models/cdchgn_style/sensitivity/` / `stage1_sage_sens_*`. Thesis B single-run Track A only (`baseline_stageBC`, `gnn`); **mature Thesis B rows MISSING**. |
| 2 | MALE + RMSLE for every model in (1) | **PASS** | In per-model `metrics.json` (and Thesis B CSVs). Ablation/headline omit MALE but disk has it. Examples: lag MALE 0.3423±0.0041; sage_cites 0.3304±0.0065; light-grid TA MALE 0.3342±0.0016; sage h=128 TA MALE 0.3478±0.0415. **None missing** among shipped folders for item 1. |
| 3 | Paired Δ±std for ablation stage comparisons | **PARTIAL** | Present in `docs/results/ablation.json` rows: pooled, concat, stage2a_*, stage3_recency, gat_recency_alpha/t2v (+ exploratory control). Stage 2a **tabular** degree/author in `docs/results/stage2a_probe.md` (author all/auc −0.0036±0.0051). **Author-edge / hetero recency control: descoped** — no paired row (`headline.md` Descoped; ablation `descoped`). |
| 4 | Temporal bucket MAE/RMSLE mean±std per bucket for every Track A model | **FAIL** | `docs/results/buckets_track_a.md` covers baseline_stageBC, gnn, lag (± nolag), stage2a probes, single_compat/clean, pooled, concat, decay only. **Missing buckets for:** sage_cites, GCN, GAT, gat_recency_*, tabemb_*, emb_*, sensitivity variants. |
| 5 | Age 1 vs age 2 for lag, sage_cites, title/abstract | **PASS** | `docs/results/headline.md` / `ablation.json` strata; e.g. lag age1 0.7149±0.0056 / age2 0.7383±0.0026; sage 0.7283±0.0054 / 0.7218±0.0054; title_abs 0.7257±0.0012 / 0.7420±0.0021. |
| 6 | Mature holdout by pub year 2018–2021 | **PASS** | `headline.md` mature table + `ablation.json` `track_a_mature` strata `pub 2018`…`pub 2021` (lag, sage_cites, title_abs, and other shipped models). |
| 7 | Stage 4 Y1–Y5 + overall RMSLE/MALE + Track A Y1 figure | **PASS** | `docs/results/stage4_gnn.md` (+ baseline metrics). Track A Y1 sage_cites: AUC 0.7285±0.0049, RMSLE 0.5313±0.0062, MALE 0.3304±0.0065. |
| 8 | origin2023_robustness.md numbers | **PASS** | `docs/results/origin2023_robustness.md`: lag all 0.8896±0.0015 / pub2023 0.7294±0.0028; sage val 0.7327±0.0321 / pub2023 0.6824±0.0470; paired GNN vs lag all **worse**; sage vs single_clean **no difference**. |
| 9 | Label counts calendar years 2020–2025 (thin 2025) | **PASS** | Recomputed from `data/true_citation_timeline.json`: 2020=136818, 2021=144024, 2022=141032, 2023=172396, 2024=163337, **2025=29126** (thin vs 2024); 2026=1 ignored. Plan prose: `docs/cdchgn_plan.md` (~29k vs ~163k). |
| 10 | Learned α seed 0 gat_recency_alpha | **PASS** | `models/cdchgn_style/stage1_gat_recency_alpha/seed0.pt`: conv1 α ≈ [0.103, 0.083, 0.070, 0.101]; conv2 ≈ [0.098, 0.105, 0.098, 0.080]. Mature seed0 also on disk. Seeds 1–4 checkpoints still absent (known freeze gap). |

### Item 1 AUC snapshot (for quoting)

| model | Track A AUC | mature AUC |
|---|---|---|
| lag LightGBM default | 0.7330 ± 0.0036 | 0.7909 ± 0.0012 |
| LightGBM light grid (15/0.05) | 0.7452 ± 0.0020 | 0.7941 ± 0.0005 |
| LightGBM + title/abstract | 0.7391 ± 0.0014 | 0.7887 ± 0.0020 |
| sage_cites default | 0.7285 ± 0.0049 | 0.7763 ± 0.0043 |
| sage_cites h=128 | 0.7357 ± 0.0082 | 0.7833 ± 0.0013 |
| single_clean | 0.7153 ± 0.0091 | 0.7757 ± 0.0036 |
| recency decay α0.1 | 0.7248 ± 0.0072 | 0.7757 ± 0.0027 |
| GATv2 root-skip control | 0.7197 ± 0.0097 | 0.7744 ± 0.0077 |
| pooled | 0.6895 ± 0.0137 | 0.7566 ± 0.0100 |
| GCN | 0.6847 ± 0.0139 | 0.7441 ± 0.0047 |
| GAT | 0.6436 ± 0.0211 | 0.7479 ± 0.0052 |
| Thesis B LightGBM | 0.7270 (1 run) | **MISSING** |
| Thesis B GraphSAGE | 0.7263 (1 run) | **MISSING** |

---

## B. Code and reproducibility

| # | item | status | path / evidence |
|---:|---|---|---|
| 11 | configs ↔ results artefacts | **PARTIAL** | All 10 `configs/cdchgn_style/*.yaml` have matching docs/results and/or model dirs. Shipped `stage1_*` dirs checked: **55/55** have `metrics.json` + preds + `runtime.json`. Tabular lag: metrics+preds **yes**, `lag_lightgbm_runtime.json` **MISSING**. |
| 12 | `python -m pytest -q` | **PARTIAL** | Full suite: **79 passed**, 0 failed (`/tmp/pytest_audit.txt`). Named leakage files: **63 passed** (snapshot+embed+recency+stage2a_gnn+stage4×2). Expected “32 passed” from older plan note — **count is 63 now**, not 32. |
| 13 | README / appendix_reproducibility commands `--help` | **FAIL** | **`README.md` absent. `docs/appendix_reproducibility.md` absent.** Spot-check: `buckets.py`/`train.py`/`lag_lightgbm.py` `--help` exit 0. `headline.py` has **no argparse** — `--help` starts a full regenerate (not a dry help). |
| 14 | `scripts/report/make_figures.py` regenerates `docs/report/figures/` | **FAIL** | **`scripts/report/make_figures.py` absent; `docs/report/figures/` absent.** Cannot run. |
| 15 | `docs/ICML1_RUNBOOK.md`; report independent of ICML1 | **PASS** | File exists. No `docs/results/*` claim depends on ICML1 paths; Track A/B artefacts are local CDCHGN-style runs. |
| 16 | git clean (except logs/); freeze ancestor of HEAD | **PASS** | `git status`: only `?? logs/`. `thesis-c-freeze` == HEAD `455dd12` (ancestor). **Commits after freeze: none.** |
| 17 | `models/cdchgn_style/registry.json` | **PASS** | **Present.** `backend/data_store.py` `build_model_ids`: if missing → Thesis B pair only; if present → adds extra model ids (cannot replace baseline/gnn). App uses registry for extra prediction toggles. |

---

## C. Report-side

| # | item | status | path / evidence |
|---:|---|---|---|
| 18 | `docs/report/` listing | **PASS** | Only `evidence/` so far: `claims_ledger.md` (5727 B, 2026-11-22 13:15); `freeze_check.md` (6684 B, 2026-11-22 15:32); this audit (new). **No** `figures/`, chapters, or tex. |
| 19 | claims_ledger.md | **PASS** | **25 claims.** All cited `docs/` / `models/` / `frontend/` / `scripts/` source paths that exist as files resolve; **no missing source files.** |

---

## Blocking for the report

Numbers that cannot be quoted as specified without new work (not necessarily retrain):

1. **Bucket table for every Track A model** — sage_cites, GCN, GAT, gat_recency_*, tabemb_*, etc. absent from `buckets_track_a.md` (re-run `scripts/temporal/buckets.py` on saved CSVs; **no training**).
2. **Thesis B mature AUC/MALE/RMSLE** — not on disk for mature holdout.
3. **`make_figures.py` / `docs/report/figures/`** — missing; cannot ship figures from the scripted path.
4. **README / `appendix_reproducibility.md`** — missing; cannot verify documented commands.
5. **Learned α for gat_recency_alpha seeds 1–4** — still only seed0.pt (**retrain/re-save** if those values must be quoted).

## Nice to have

- Put MALE into `ablation.json` / headline for Table 7.1 convenience (already in metrics).
- Add `lag_lightgbm` `runtime.json`.
- Align “32 leakage tests” wording with current **63** leakage-file tests / **79** full suite.
- Give `headline.py` a real `--help` so dry-runs do not regenerate.
- Author-edge hetero recency paired row — descoped by design; quote as descoped, not missing data.
- Document label-year event counts (2020–2025) in a small results snippet (computed above from timeline).

## Retrain list (stop)

| need | retrain? |
|---|---|
| gat_recency_alpha α seeds 1–4 | **yes**, if report requires them |
| Thesis B on mature holdout | **yes**, if Table 7.1 must include mature Thesis B |
| Everything else above | **no** — regenerate docs/tables from saved preds/metrics, or write missing report scripts |

**No retraining performed in this audit.**
