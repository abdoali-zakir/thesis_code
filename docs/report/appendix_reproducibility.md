# Appendix: reproducibility

Rebuild every reported Thesis C table from this repository without guessing. **No reported number depends on ICML1.** Scientific numbers were frozen at tag **`thesis-c-freeze`**. Report packaging (this appendix, README, buckets refresh, figures) lands at **`thesis-c-report-ready`**.

---

## Environment

| item | value |
|---|---|
| Python | 3.12.3 (both venvs) |
| `./venv` | CPU: `torch 2.13.0+cpu`; has LightGBM; used for tabular / headline / buckets / pytest |
| `./venv-cuda` | CUDA wheel: `torch 2.11.0+cu128`; used for GNN training/eval on GPU |
| Dependencies | root `requirements.txt` (lower-bound pins: `torch>=2.0`, `torch-geometric>=2.4`, `lightgbm>=4.0`, `pytest>=8.0`, `pyyaml>=6.0`, `sentence-transformers>=3.3`, …); `backend/requirements.txt` for the API |
| Laptop GPU | NVIDIA GeForce **RTX 2050** (4 GB); confirmed via `venv-cuda` + `nvidia-smi` outside the Cursor sandbox |
| WSL memory | **≈ 5 GB WSL RAM** practical ceiling on this laptop; stay within recorded peak MiB in each run’s `runtime.json` |
| Sandbox | Cursor agent sandbox blocks GPU (`torch.cuda.is_available()` False even with a good wheel). GROUND_RULES (n): run GPU jobs **outside** the sandbox |

```bash
./venv/bin/python -c "import torch; print(torch.__version__)"
./venv-cuda/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# expect outside sandbox: 2.11.0+cu128 True
```

---

## Data inputs

| path | role |
|---|---|
| `data/subset.jsonl` | DBLP V18 CS subset (~gitignored) |
| `data/true_citation_timeline.json` | Per-paper year → citation counts (~gitignored) |

**Snapshots are never built from Neo4j.** Thesis C reads the JSONL + timeline and writes snapshot caches under `models/cdchgn_style/` (gitignored). Neo4j is only for the optional live demo backend and must be **stopped** while training (GROUND_RULES (g)).

---

## Seeds and splits

| name | value |
|---|---|
| Training / paired seeds | **0, 1, 2, 3, 4** |
| Tuning-slice seed | **20241** (10% of train-cohort paper ids; checkpoint + threshold) |
| Mature holdout seed | **18212** (15% of papers published 2018–2021) |

| cohort | definition | sizes (recorded) |
|---|---|---|
| Track A train | pub ≤ 2022 at origin 2024 | **74,872** papers (before tune carve-out) |
| Track A val | pub ∈ {2023, 2024}, label = **2025** citation bucket | **12,885** |
| Tune slice | 10% of train ids, seed 20241 | held out of loss; never use val for selection (~7,217 on mature-aware runs) |
| Mature val | 15% of pub 2018–2021, seed 18212 | **2,700** of 18,003; excluded from train + age lookup |
| Stage 4 eval | pub ∈ {2018, 2019} at origin 2019; Y1–Y5 fully observed | **8,172** papers / horizon |

---

## Command sequence (raw data → report tables)

Do **not** re-run training to “refresh” the frozen report unless you intend a new tag. Order below is the build path; each stage names its config.

1. **Data present** — place `data/subset.jsonl` and `data/true_citation_timeline.json` (Thesis B pipeline). Do not rebuild from Neo4j.
2. **Stage 1 / GNN family** — `configs/cdchgn_style/stage1.yaml`  
   `./venv-cuda/bin/python scripts/temporal/train.py --config configs/cdchgn_style/stage1.yaml --variant <name> --device cuda`  
   Variants include `single_clean`, `pooled`, `concat`, `sage_cites`, decay / embed / stage2a-in-GNN names defined in the yaml.
3. **Lag LightGBM** — `configs/cdchgn_style/lag_lightgbm.yaml`  
   `./venv/bin/python scripts/temporal/lag_lightgbm.py --config configs/cdchgn_style/lag_lightgbm.yaml`
4. **Stage 2a tabular probe** — `configs/cdchgn_style/stage2a_probe.yaml`  
   `./venv/bin/python scripts/temporal/tabular_probe.py --config configs/cdchgn_style/stage2a_probe.yaml`
5. **Stage 2a-in-GNN** — `configs/cdchgn_style/stage2a_gnn.yaml` (via `train.py --variant …`)
6. **GAT paper–paper** — `configs/cdchgn_style/gat.yaml`
7. **Tabular embed probes** — `configs/cdchgn_style/tabular_embed_probe.yaml`  
   `./venv/bin/python scripts/temporal/tabular_embed_probe.py`
8. **Recency GATv2** — `scripts/temporal/run_recency_gat.py` (wraps `train.py`; device cuda)
9. **Stage 4 baselines** — `configs/cdchgn_style/stage4_baselines.yaml`  
   `./venv/bin/python scripts/temporal/stage4_baselines.py --config configs/cdchgn_style/stage4_baselines.yaml`
10. **Stage 4 GNN** — `configs/cdchgn_style/stage4_gnn.yaml`  
    `./venv-cuda/bin/python scripts/temporal/stage4_gnn.py --config configs/cdchgn_style/stage4_gnn.yaml --variant stacked|pooled --device cuda`
11. **Origin-2023 robustness** — `configs/cdchgn_style/origin2023.yaml`  
    `./venv-cuda/bin/python scripts/temporal/origin2023_robustness.py`
12. **Sensitivity** — `scripts/temporal/sensitivity_grid.py`; selected sage config `configs/cdchgn_style/sensitivity_sage_h128_lr0p001_d0p0.yaml` (LGB half needs `./venv`)
13. **Headline / ablation** — `./venv/bin/python scripts/temporal/headline.py` → `docs/results/headline.md`, `docs/results/ablation.json` (no argparse; regenerates from saved preds — **not training**)
14. **Buckets** — `./venv/bin/python scripts/temporal/buckets.py --holdout track_a` → `docs/results/buckets_track_a.md`
15. **Figures** — `./venv/bin/python scripts/report/make_figures.py` → `docs/report/figures/`

Primary tables: `docs/results/headline.md`, `stage4_gnn.md`, `sensitivity.md`, `origin2023_robustness.md`, `gat.md`, `recency_gat.md`, …

---

## Claims ledger → result file → tag

Ledger: `docs/report/evidence/claims_ledger.md` (25 claims).

| claim id | primary result path | git tag |
|---:|---|---|
| 1 | `docs/GROUND_RULES.md` | `thesis-c-freeze` |
| 2 | `docs/GROUND_RULES.md` | `thesis-c-freeze` |
| 3 | `frontend/src/components/prediction/ModelToggle.jsx` | `thesis-c-freeze` |
| 4 | `docs/results/headline.md`; `docs/results/ablation.json` | `thesis-c-freeze` |
| 5 | `docs/results/headline.md`; `docs/results/tabular_embed_probe.md` | `thesis-c-freeze` |
| 6 | `docs/results/headline.md`; `docs/results/embed_blocks_gnn.md` | `thesis-c-freeze` |
| 7 | `docs/cdchgn_plan.md`; `docs/results/ablation.json` | `thesis-c-freeze` |
| 8 | `docs/results/headline.md`; `docs/cdchgn_plan.md` | `thesis-c-freeze` |
| 9 | `docs/results/gat.md`; `docs/results/headline.md` | `thesis-c-freeze` |
| 10 | `models/cdchgn_style/stage1_gat/runtime.json`; `stage1_gat_mature/runtime.json` | `thesis-c-freeze` |
| 11 | `scripts/temporal/models.py` | `thesis-c-freeze` |
| 12 | `docs/results/headline.md`; `docs/cdchgn_plan.md` | `thesis-c-freeze` |
| 13 | `docs/results/recency_gat.md`; `docs/results/headline.md` | `thesis-c-freeze` |
| 14 | `docs/results/stage4_gnn.md`; `models/cdchgn_style/stage4_gnn/metrics.json` | `thesis-c-freeze` |
| 15 | `docs/results/stage4_gnn.md`; `models/cdchgn_style/stage4_gnn_pooled/metrics.json` | `thesis-c-freeze` |
| 16 | `docs/results/stage4_gnn.md` | `thesis-c-freeze` |
| 17 | `docs/results/stage4_gnn.md` | `thesis-c-freeze` |
| 18 | `docs/results/sensitivity.md`; `docs/results/sensitivity_status.json` | `thesis-c-freeze` |
| 19 | `docs/results/sensitivity.md` | `thesis-c-freeze` |
| 20 | `docs/results/origin2023_robustness.md` | `thesis-c-freeze` |
| 21 | `docs/results/age_strata_exploratory.md` | `thesis-c-freeze` |
| 22 | `docs/results/cuda_ladder.md`; `docs/results/headline.md` | `thesis-c-freeze` |
| 23 | `docs/results/headline.md`; `docs/cdchgn_plan.md` | `thesis-c-freeze` |
| 24 | `docs/cdchgn_plan.md`; archived `models/cdchgn_style/stage1_stage2a_*_invalid_raw_*` | `thesis-c-freeze` |
| 25 | `docs/results/stage2a_gnn.md`; `docs/results/headline.md` | `thesis-c-freeze` |

Report packaging that cites these claims (figures, buckets, this appendix): **`thesis-c-report-ready`**.

---

## Tests

```bash
./venv/bin/python -m pytest -q
```

**Full suite: 79 tests collected, 79 passed** (`pytest --collect-only -q` → `79 tests collected`).

Per-file `def test_` counts in source (parametrize expands collection above these defs):

| file | `# def test_` |
|---|---:|
| `tests/test_snapshot_leakage.py` | 9 |
| `tests/test_stage4_leakage.py` | 8 |
| `tests/test_embed_blocks_leakage.py` | 7 |
| `tests/test_stage4_gnn_leakage.py` | 6 |
| `tests/test_stage2a_gnn_leakage.py` | 6 |
| `tests/test_lag_features.py` | 4 |
| `tests/test_recency_gat_leakage.py` | 4 |
| `tests/test_rmsle_thesis_b.py` | 4 |
| `tests/test_bucket_seeds.py` | 3 |
| `tests/test_cohorts.py` | 2 |
| `tests/test_model_registry.py` | 2 |
| **sum of defs** | **55** |

Named leakage group (snapshot + embed + recency + stage2a_gnn + stage4 + stage4_gnn): **63 passed** when run as a group.

---

## ICML1

Optional remote GPU path: **`docs/ICML1_RUNBOOK.md`**.

**No number in the report depends on ICML1.** All headline / Stage 4 / sensitivity / origin-2023 figures were produced on the laptop `venv-cuda` (or CPU `venv` for LightGBM) and recorded under `docs/results/`.

---

## Known limits

1. **Thin 2025 label** — Track A uses calendar-2025 citation counts (~29k events vs ~163k in 2024).
2. **GPU outside Cursor sandbox** — sandbox hides the device; use a normal WSL shell for CUDA.
3. **`gat_recency_alpha` learned α** — only **seed 0** checkpoints (`seed0.pt`) on disk for Track A and mature; seeds 1–4 α not saved.
4. **Thesis B has no mature-holdout score** — Thesis B LightGBM / GraphSAGE trained with those papers in-sample; mature metrics exist only for Thesis C re-runs.
5. **`headline.py` / `make_figures.py`** have no argparse `--help` — invoking `--help` regenerates outputs (no training).
6. **Sensitivity light-grid LightGBM** — metrics JSON only; no `predictions_all_seeds.csv` for buckets.

---

## Command verification (this appendix)

Verified with `--help` (exit 0), no training:

| command | verified |
|---|---|
| `scripts/temporal/train.py --help` | yes |
| `scripts/temporal/buckets.py --help` | yes |
| `scripts/temporal/lag_lightgbm.py --help` | yes |
| `scripts/temporal/stage4_baselines.py --help` | yes |
| `scripts/temporal/stage4_gnn.py --help` | yes |
| `scripts/temporal/tabular_probe.py --help` | yes |
| `scripts/temporal/tabular_embed_probe.py --help` | yes |
| `scripts/temporal/origin2023_robustness.py --help` | yes |
| `scripts/temporal/sensitivity_grid.py --help` | yes |
| `scripts/temporal/run_recency_gat.py --help` | yes |
| `scripts/temporal/paired_bootstrap.py --help` | yes |
| `scripts/temporal/eval_thesis_b.py --help` | yes |
| `scripts/temporal/metrics.py --help` | yes |
| `pytest --collect-only -q` | yes → 79 tests |
| `scripts/temporal/headline.py --help` | **no dry help** — regenerates headline/ablation |
| `scripts/report/make_figures.py --help` | **no dry help** — rewrites figures |

Could not verify as dry-run / help-only: **`headline.py`**, **`make_figures.py`**.
