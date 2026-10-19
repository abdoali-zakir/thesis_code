# Stage 1: Hetero GraphSAGE on snapshots (CDCHGN-style, Thesis C slice 3)

Protocol: Thesis B settings (hidden 64, author_dim 32, Adam lr 0.001, 80 epochs, full-batch, BCE(pos_weight)+masked MSE, best-val-AUC checkpoint, will_gain threshold from val F1 sweep). Seeds [0, 1, 2, 3, 4]. No tuning. Reference Thesis B GNN AUC 0.726 (single run, seed 42), tolerance 0.005.

Cohort: origin 2024, label = citations received in calendar 2025, val = papers published 2023/2024 (12,885).
Selection caveat (as in Thesis B): checkpoint and threshold are chosen on the same validation cohort that is scored.

## AUC / RMSLE per variant (mean ± std over seeds)

| run | device | snapshots | shell nodes | AUC all | AUC age_1y (pub 2024) | AUC age_2y (pub 2023) | RMSLE all | gap vs 0.726 | within tol |
|---|---|---|---|---|---|---|---|---|---|
| single_clean | cpu | [2024] | False | 0.7206 ± 0.0045 | 0.7050 ± 0.0054 | 0.7205 ± 0.0054 | 0.5326 ± 0.0195 | -0.0054 | no |
| single_compat | cpu | [2024] | True | 0.7207 ± 0.0033 | 0.7053 ± 0.0045 | 0.7205 ± 0.0042 | 0.5414 ± 0.0183 | -0.0053 | no |

## Per-seed AUC (all / age_1y / age_2y), RMSLE, best epoch

### single_clean

| seed | AUC all | AUC age_1y | AUC age_2y | RMSLE | MALE | best epoch | train s |
|---|---|---|---|---|---|---|---|
| 0 | 0.7157 | 0.6986 | 0.7139 | 0.5527 | 0.3880 | 76 | 98 |
| 1 | 0.7231 | 0.7085 | 0.7205 | 0.5229 | 0.3580 | 40 | 90 |
| 2 | 0.7197 | 0.7046 | 0.7166 | 0.5222 | 0.3488 | 64 | 94 |
| 3 | 0.7269 | 0.7120 | 0.7271 | 0.5110 | 0.3382 | 68 | 96 |
| 4 | 0.7177 | 0.7013 | 0.7243 | 0.5539 | 0.3979 | 79 | 99 |

### single_compat

| seed | AUC all | AUC age_1y | AUC age_2y | RMSLE | MALE | best epoch | train s |
|---|---|---|---|---|---|---|---|
| 0 | 0.7171 | 0.7015 | 0.7151 | 0.5604 | 0.3937 | 77 | 91 |
| 1 | 0.7224 | 0.7074 | 0.7200 | 0.5227 | 0.3565 | 39 | 89 |
| 2 | 0.7194 | 0.7015 | 0.7182 | 0.5365 | 0.3717 | 74 | 96 |
| 3 | 0.7255 | 0.7120 | 0.7251 | 0.5263 | 0.3610 | 69 | 91 |
| 4 | 0.7189 | 0.7040 | 0.7242 | 0.5609 | 0.4030 | 80 | 92 |

## Step 3: reproduction on snapshot 2024

- (a) `single_compat` (Thesis B graph: + 3,208 papers published after 2024 as zero-feature shell nodes, +7,458 authors, +14,166 writes edges, +7 cites edges): AUC **0.7207 ± 0.0033**, gap -0.0053 vs 0.726; within 0.005: **no**; within max(tol, seed std): no.
- (b) `single_clean` (snapshot only, no post-2024 nodes): AUC **0.7206 ± 0.0045**, gap -0.0054 vs 0.726; within 0.005: **no**.
- Estimated shell effect = (a) − (b) = **+0.0000** AUC (per-seed deltas: +0.0014, -0.0007, -0.0003, -0.0014, +0.0012).
- Thesis B's 0.7263 is a single seed-42 run; its best seed here (seed 3, AUC 0.7255) reaches it, the 5-seed mean does not. Node ordering differs from scripts/05 (snapshot order + appended shell nodes, global author ids), so the seed-42 RNG stream is not reproducible bit-for-bit.

## Runtime and memory

| run | device | torch | threads | s/epoch | s/seed | peak CUDA MiB |
|---|---|---|---|---|---|---|
| single_clean | cpu | 2.13.0+cpu | 6 | 1.18 | 98, 90, 94, 96, 99 | - |
| single_compat | cpu | 2.13.0+cpu | 8 | 1.14 | 91, 89, 96, 91, 92 | - |

### OOM records

None recorded (every run finished full-batch).
