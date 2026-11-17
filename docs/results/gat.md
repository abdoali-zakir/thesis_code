# Paper–paper GATv2 baseline

2-layer GATv2 on the snapshot-2024 cites graph only. Hidden 64, 4 heads, no edge attributes. Tuning-slice checkpoint selection. Seeds 0–4. Primary metric AUC. Device: CPU (`venv-cuda`, CUDA unavailable in this environment).

Parents (both primary): `sage_cites` and `gcn`.

## Track A

| AUC | RMSLE | MALE | age1 AUC | age2 AUC |
|---|---|---|---|---|
| 0.6436 ± 0.0212 | 0.7056 ± 0.0592 | 0.5692 ± 0.0797 | 0.6368 ± 0.0241 | 0.6654 ± 0.0118 |

| parent | AUC Δ | accept |
|---|---|---|
| sage_cites | −0.0849 ± 0.0188 | no |
| gcn | −0.0411 ± 0.0183 | no |

## Mature holdout

| AUC | RMSLE | MALE |
|---|---|---|
| 0.7473 ± 0.0049 | 0.5776 ± 0.0150 | 0.3994 ± 0.0186 |

| parent | AUC Δ | accept |
|---|---|---|
| sage_cites_mature | −0.0290 ± 0.0061 | no |
| gcn_mature | +0.0032 ± 0.0082 | no |

## Decision

All primary AUC paired tests are nulls. Keep the parents. Outputs under `models/cdchgn_style/stage1_gat` and `stage1_gat_mature`.

## Per-seed audit

Track A seed AUCs ~0.62–0.67 (mean 0.6436 ± 0.0212); mature ~0.74–0.75 (mean 0.7473 ± 0.0049). No NaN losses, no collapse to chance (~0.5) AUC. Weak vs parents but not an implementation bug; protocol unchanged.

