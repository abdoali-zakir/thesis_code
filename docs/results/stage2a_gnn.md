# Stage 2a inside the GNN

Concatenates onto `paper.x`: `log1p(core_in_deg_T)`, degree delta vs snapshot T−1 with missing indicator, and T-limited author aggregates from the tabular probe. Tuning-slice checkpoint selection. Seeds 0–4. Primary metric AUC. Device: CPU (`venv-cuda`, CUDA unavailable in this environment).

Parents: `single_clean` (hetero SAGE) and `sage_cites` (paper–paper SAGE). Leakage tests: `tests/test_stage2a_gnn_leakage.py` (4 passed).

## Track A

| model | AUC | RMSLE | MALE | AUC age1 | AUC age2 | vs parent AUC Δ | accept |
|---|---|---|---|---|---|---|---|
| stage2a_single | 0.5755 ± 0.0423 | 0.5851 ± 0.0139 | 0.3903 ± 0.0174 | 0.5614 ± 0.0371 | 0.5813 ± 0.0456 | −0.1396 ± 0.0493 vs single_clean | no |
| stage2a_sage_cites | 0.5890 ± 0.0224 | 0.5699 ± 0.0167 | 0.3729 ± 0.0127 | 0.5502 ± 0.0273 | 0.6053 ± 0.0115 | −0.1396 ± 0.0261 vs sage_cites | no |

## Mature holdout

| model | AUC | RMSLE | MALE | vs parent AUC Δ | accept |
|---|---|---|---|---|---|
| stage2a_single_mature | 0.6155 ± 0.0503 | 0.5653 ± 0.0247 | 0.3705 ± 0.0345 | −0.1602 ± 0.0502 vs single_clean_mature | no |
| stage2a_sage_cites_mature | 0.6570 ± 0.0333 | 0.5452 ± 0.0263 | 0.3652 ± 0.0267 | −0.1193 ± 0.0343 vs sage_cites_mature | no |

## Decision

All primary AUC paired tests are nulls. Keep the parents. Outputs under `models/cdchgn_style/stage1_stage2a_*`.
