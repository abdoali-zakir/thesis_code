# Sensitivity analysis (tuning-slice grid)

Default protocol remains the headline. This grid scores **tuning-slice AUC only** to pick alternate configs; winners are re-run for five seeds on both cohorts when they differ from the default. The tabular baseline is **not** called tuned.

**Selection never uses validation.** Lag LightGBM grid carves the fixed 10% tuning slice (seed 20241) from the train cohort (pub ≤ 2021) and scores that slice only. sage_cites grid trains on `train_mask` and selects by `tune_mask` AUC (same train-cohort IDs; `val_mask` unused for selection).

**Venvs:** lag LightGBM grid + 5-seed re-runs → `./venv/bin/python` (CPU, has LightGBM). sage_cites grid + 5-seed re-runs → `./venv-cuda/bin/python` / device `cuda` (torch 2.11.0+cu128). An earlier attempt to run the LGB half under `venv-cuda` was **invalid** (`ModuleNotFoundError: lightgbm`) and was discarded.
## lag LightGBM grid

| num_leaves | learning_rate | tune AUC |
|---:|---:|---:|
| 15 | 0.05 | 0.8653 ← selected |
| 31 | 0.05 | 0.8639 |
| 15 | 0.1 | 0.8638 |
| 63 | 0.05 | 0.8626 |
| 31 | 0.1 | 0.8617 ← default |
| 63 | 0.1 | 0.8565 |

## sage_cites grid

| hidden | lr | dropout | tune AUC |
|---:|---:|---:|---:|
| 128 | 0.001 | 0.0 | 0.8553 ← selected |
| 128 | 0.001 | 0.2 | 0.8546 |
| 128 | 0.003 | 0.2 | 0.8546 |
| 64 | 0.003 | 0.0 | 0.8543 |
| 128 | 0.003 | 0.0 | 0.8541 |
| 32 | 0.003 | 0.2 | 0.8507 |
| 32 | 0.003 | 0.0 | 0.8500 |
| 64 | 0.003 | 0.2 | 0.8500 |
| 64 | 0.001 | 0.0 | 0.8499 ← default |
| 64 | 0.001 | 0.2 | 0.8466 |
| 32 | 0.001 | 0.2 | 0.8361 |
| 32 | 0.001 | 0.0 | 0.8342 |

## Selected re-runs beside defaults (headline unchanged)

Default protocol stays the headline; these are sensitivity checks only. Do **not** call the tabular baseline tuned.

| model | cohort | config | AUC all (5 seeds) | default headline AUC |
|---|---|---|---|---|
| lag LightGBM | track_a | leaves=15, lr=0.05 (selected) | 0.7452 ± 0.0020 | 0.7330 ± 0.0036 (leaves=31, lr=0.1) |
| lag LightGBM | mature | leaves=15, lr=0.05 (selected) | 0.7941 ± 0.0005 | 0.7909 ± 0.0012 |
| sage_cites | track_a | hidden=128, lr=1e-3, drop=0 (selected) | 0.7357 ± 0.0082 | 0.7285 ± 0.0049 (hidden=64, lr=1e-3, drop=0) |
| sage_cites | mature | hidden=128, lr=1e-3, drop=0 (selected) | 0.7833 ± 0.0013 | 0.7763 ± 0.0043 |

Artefacts: `models/cdchgn_style/sensitivity/`, `models/cdchgn_style/stage1_sage_sens_*`, `docs/results/sensitivity_status.json`.
