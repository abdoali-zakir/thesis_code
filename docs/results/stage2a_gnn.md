# Stage 2a inside the GNN

Concatenates onto `paper.x`: `log1p(core_in_deg_T)`, degree delta vs snapshot T−1 with missing indicator, and T-limited author aggregates from the tabular probe. **Train-mask mean/std standardisation** (fit on train papers only), `log1p` on heavy-tailed author cites, NaN fill + missing indicator, clip |z| ≤ 20. Tuning-slice checkpoint selection. Seeds 0–4. Primary metric AUC. Device: CUDA (`venv-cuda`).

Parents: `single_clean` (hetero SAGE) and `sage_cites` (paper–paper SAGE). Leakage/control tests: `tests/test_stage2a_gnn_leakage.py` (6 passed).

## Bug (first ship, archived)

Raw concatenation without standardisation collapsed the GNN (~0.14 AUC drop vs parents) while the tabular Stage 2a probe moved AUC by <0.005. Cause: `auth_cites_max` train max ~1.17e4 vs base `paper.x` std ~16. Archived under `models/cdchgn_style/stage1_stage2a_*_invalid_raw_20261117`. Labelled **invalid**, not null (GROUND_RULES (k)).

## Sanity ladder (Track A, seeds 0–2, parent seed0–2 mean AUC 0.7141)

| step | mode | mean AUC |
|---|---|---|
| a | zeros (zero-column control) | 0.7200 |
| b | noise | 0.7194 |
| c | log1p degree | 0.7186 |
| d | delta (+ missing) | 0.7168 |
| e | author block | 0.7221 |

Zero-control matches the parent within seed noise (rule (j)).

## Track A (fixed)

| model | AUC | RMSLE | MALE | AUC age1 | AUC age2 | vs parent AUC Δ | accept |
|---|---|---|---|---|---|---|---|
| stage2a_single | 0.7101 ± 0.0040 | 0.5476 ± 0.0291 | 0.3719 ± 0.0534 | 0.6863 ± 0.0031 | 0.7197 ± 0.0032 | −0.0050 ± 0.0115 vs single_clean | no |
| stage2a_sage_cites | 0.7242 ± 0.0068 | 0.5268 ± 0.0074 | 0.3289 ± 0.0055 | 0.7165 ± 0.0125 | 0.7253 ± 0.0034 | −0.0043 ± 0.0100 vs sage_cites | no |

## Mature holdout (fixed)

| model | AUC | RMSLE | MALE | vs parent AUC Δ | accept |
|---|---|---|---|---|---|
| stage2a_single_mature | 0.7776 ± 0.0047 | 0.5140 ± 0.0050 | 0.3225 ± 0.0066 | +0.0019 ± 0.0050 vs single_clean_mature | no |
| stage2a_sage_cites_mature | 0.7798 ± 0.0044 | 0.4937 ± 0.0047 | 0.3049 ± 0.0081 | +0.0035 ± 0.0062 vs sage_cites_mature | no |

## Decision

All primary AUC paired tests are scientific **nulls** after the fix. Keep the parents. Outputs under `models/cdchgn_style/stage1_stage2a_{single,sage_cites}[_mature]`.
