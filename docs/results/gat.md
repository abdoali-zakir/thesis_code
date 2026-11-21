# Paper–paper GATv2 baseline

2-layer GATv2 on the snapshot-2024 cites graph only. Hidden 64, 4 heads, no edge attributes. Tuning-slice checkpoint selection. Seeds 0–4. Primary metric AUC. Device: **cuda** / torch **2.11.0+cu128** (NVIDIA GeForce RTX 2050). Replaces the earlier CPU entries (same protocol; GROUND_RULES l–n).

Parents (both primary): `sage_cites` and `gcn`.

## Track A

| AUC | RMSLE | MALE | age1 AUC | age2 AUC |
|---|---|---|---|---|
| 0.6436 ± 0.0211 | 0.7147 ± 0.0468 | 0.5846 ± 0.0585 | 0.6369 ± 0.0241 | 0.6655 ± 0.0115 |

| parent | AUC Δ | accept |
|---|---|---|
| sage_cites | −0.0850 ± 0.0186 | no |
| gcn | −0.0412 ± 0.0182 | no |

### Per-seed AUC (Track A)

| seed | AUC |
|---|---|
| 0 | 0.6741 |
| 1 | 0.6196 |
| 2 | 0.6284 |
| 3 | 0.6497 |
| 4 | 0.6461 |

## Mature holdout

| AUC | RMSLE | MALE |
|---|---|---|
| 0.7479 ± 0.0052 | 0.5716 ± 0.0168 | 0.3918 ± 0.0166 |

| parent | AUC Δ | accept |
|---|---|---|
| sage_cites_mature | −0.0284 ± 0.0065 | no |
| gcn_mature | +0.0038 ± 0.0094 | no |

### Per-seed AUC (mature)

| seed | AUC |
|---|---|
| 0 | 0.7541 |
| 1 | 0.7495 |
| 2 | 0.7507 |
| 3 | 0.7443 |
| 4 | 0.7411 |

## Decision

All primary AUC paired tests are nulls. Keep the parents. Outputs under `models/cdchgn_style/stage1_gat` and `stage1_gat_mature`. No NaN losses; no collapse to chance AUC. Protocol unchanged aside from device.
