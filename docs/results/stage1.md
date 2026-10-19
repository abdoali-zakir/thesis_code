# Stage 1: Hetero GraphSAGE on snapshots (CDCHGN-style, Thesis C slice 3)

Protocol: Thesis B settings (hidden 64, author_dim 32, Adam lr 0.001, 80 epochs, full-batch, BCE(pos_weight)+masked MSE, best-val-AUC checkpoint, will_gain threshold from val F1 sweep). Seeds [0, 1, 2, 3, 4]. No tuning. Reference Thesis B GNN AUC 0.726 (single run, seed 42), tolerance 0.005.

Cohort: origin 2024, label = citations received in calendar 2025, val = papers published 2023/2024 (12,885).
Selection caveat (as in Thesis B): checkpoint and threshold are chosen on the same validation cohort that is scored.

## AUC / RMSLE per variant (mean ± std over seeds)

| run | device | snapshots | shell nodes | AUC all | AUC age_1y (pub 2024) | AUC age_2y (pub 2023) | RMSLE all | gap vs 0.726 | within tol |
|---|---|---|---|---|---|---|---|---|---|
| pooled | cpu | [2020, 2021, 2022, 2023, 2024] | False | 0.7060 ± 0.0130 | 0.6965 ± 0.0154 | 0.7028 ± 0.0036 | 0.5877 ± 0.0304 | -0.0200 | no |
| pooled_cuda | cuda | [2020, 2021, 2022, 2023, 2024] | False | 0.7148 ± 0.0000 | 0.7092 ± 0.0000 | 0.7021 ± 0.0000 | 0.5624 ± 0.0000 | -0.0112 | no |
| single_clean | cpu | [2024] | False | 0.7206 ± 0.0045 | 0.7050 ± 0.0054 | 0.7205 ± 0.0054 | 0.5326 ± 0.0195 | -0.0054 | no |
| single_clean_cuda | cuda | [2024] | False | 0.7158 ± 0.0000 | 0.6988 ± 0.0000 | 0.7140 ± 0.0000 | 0.5541 ± 0.0000 | -0.0102 | no |
| single_compat | cpu | [2024] | True | 0.7207 ± 0.0033 | 0.7053 ± 0.0045 | 0.7205 ± 0.0042 | 0.5414 ± 0.0183 | -0.0053 | no |

## Per-seed AUC (all / age_1y / age_2y), RMSLE, best epoch

### pooled

| seed | AUC all | AUC age_1y | AUC age_2y | RMSLE | MALE | best epoch | train s |
|---|---|---|---|---|---|---|---|
| 0 | 0.7148 | 0.7092 | 0.7021 | 0.5621 | 0.3823 | 52 | 301 |
| 1 | 0.7065 | 0.6913 | 0.7051 | 0.5712 | 0.4080 | 53 | 291 |
| 2 | 0.7143 | 0.7088 | 0.7031 | 0.5773 | 0.4046 | 50 | 295 |
| 3 | 0.7108 | 0.7007 | 0.7065 | 0.5886 | 0.4399 | 54 | 293 |
| 4 | 0.6835 | 0.6722 | 0.6971 | 0.6393 | 0.4953 | 75 | 289 |

### pooled_cuda

| seed | AUC all | AUC age_1y | AUC age_2y | RMSLE | MALE | best epoch | train s |
|---|---|---|---|---|---|---|---|
| 0 | 0.7148 | 0.7092 | 0.7021 | 0.5624 | 0.3830 | 52 | 49 |

### single_clean

| seed | AUC all | AUC age_1y | AUC age_2y | RMSLE | MALE | best epoch | train s |
|---|---|---|---|---|---|---|---|
| 0 | 0.7157 | 0.6986 | 0.7139 | 0.5527 | 0.3880 | 76 | 98 |
| 1 | 0.7231 | 0.7085 | 0.7205 | 0.5229 | 0.3580 | 40 | 90 |
| 2 | 0.7197 | 0.7046 | 0.7166 | 0.5222 | 0.3488 | 64 | 94 |
| 3 | 0.7269 | 0.7120 | 0.7271 | 0.5110 | 0.3382 | 68 | 96 |
| 4 | 0.7177 | 0.7013 | 0.7243 | 0.5539 | 0.3979 | 79 | 99 |

### single_clean_cuda

| seed | AUC all | AUC age_1y | AUC age_2y | RMSLE | MALE | best epoch | train s |
|---|---|---|---|---|---|---|---|
| 0 | 0.7158 | 0.6988 | 0.7140 | 0.5541 | 0.3896 | 76 | 13 |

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

## Paired comparison: pooled vs single_clean

Step 4 outcome: mean-pooling shared-SAGE states over snapshots [2020, 2021, 2022, 2023, 2024] is **not accepted on any stratum/metric**. All-cohort AUC Δ -0.0146 ± 0.0129; the pooled model is also less stable across seeds (AUC std 0.0130 vs parent). Recorded as-is, no tuning.

Acceptance rule: mean of paired seed deltas exceeds their std (AUC higher is better, RMSLE lower is better).

| stratum / metric | mean Δ | std Δ | per-seed Δ | accept |
|---|---|---|---|---|
| all/auc | -0.0146 | 0.0129 | -0.0009, -0.0166, -0.0053, -0.0162, -0.0342 | no |
| all/rmsle | +0.0552 | 0.0298 | +0.0094, +0.0483, +0.0551, +0.0777, +0.0854 | no |
| age_1y (pub 2024)/auc | -0.0086 | 0.0161 | +0.0106, -0.0171, +0.0042, -0.0113, -0.0291 | no |
| age_1y (pub 2024)/rmsle | +0.0646 | 0.0419 | -0.0014, +0.0581, +0.0646, +0.1035, +0.0979 | no |
| age_2y (pub 2023)/auc | -0.0177 | 0.0062 | -0.0118, -0.0154, -0.0135, -0.0206, -0.0271 | no |
| age_2y (pub 2023)/rmsle | +0.0448 | 0.0181 | +0.0208, +0.0380, +0.0451, +0.0496, +0.0707 | no |

## Paired comparison: pooled_cuda vs single_clean

Not available: seed lists differ: [0, 1, 2, 3, 4] vs [0] (runs tagged `_cuda` are single-seed timing runs, not comparisons).

## Runtime and memory

| run | device | torch | threads | s/epoch | s/seed | peak CUDA MiB |
|---|---|---|---|---|---|---|
| pooled | cpu | 2.13.0+cpu | 6 | 3.65 | 301, 291, 295, 293, 289 | - |
| pooled_cuda | NVIDIA GeForce RTX 2050 | 2.11.0+cu128 | 6 | 0.60 | 49 | 1529 |
| single_clean | cpu | 2.13.0+cpu | 6 | 1.18 | 98, 90, 94, 96, 99 | - |
| single_clean_cuda | NVIDIA GeForce RTX 2050 | 2.11.0+cu128 | 6 | 0.16 | 13 | 541 |
| single_compat | cpu | 2.13.0+cpu | 8 | 1.14 | 91, 89, 96, 91, 92 | - |

### OOM records

None recorded (every run finished full-batch).

## Step 5: history buckets and slices on seed-0 predictions (RMSLE, all ages)

Full tables for every model: `docs/results/buckets_track_a.md`. Stage 1 CSVs hold the seed-0 model only; seed 0 is the worst-RMSLE seed for both single variants (0.5604 / 0.5527 vs 5-seed means 0.5414 / 0.5326), so the rows below understate the Stage 1 regressors relative to the 5-seed summary above.

| history bucket | gnn | stage1_single_compat | stage1_single_clean | stage1_pooled | lag_lightgbm |
|---|---|---|---|---|---|
| all buckets | 0.5118 | 0.5604 | 0.5527 | 0.5621 | 0.5188 |
| early_bloomer | 0.5746 | 0.6154 | 0.6080 | 0.6336 | 0.5998 |
| late_bloomer | 0.5283 | 0.6396 | 0.6181 | 0.6652 | 0.5376 |
| no_cites_through_2024 | 0.3996 | 0.4643 | 0.4564 | 0.4315 | 0.3650 |
| steady | 0.5126 | 0.5994 | 0.5842 | 0.5679 | 0.5403 |
| sudden | 0.5815 | 0.5140 | 0.4959 | 0.5644 | 0.6511 |

| 2025 growth tier (outcome-conditioned) | gnn | stage1_single_compat | stage1_single_clean | stage1_pooled | lag_lightgbm |
|---|---|---|---|---|---|
| growth 0 | 0.4656 | 0.5564 | 0.5404 | 0.5400 | 0.4677 |
| growth 1 | 0.4159 | 0.4428 | 0.4412 | 0.4915 | 0.4822 |
| growth 2-5 | 0.6957 | 0.6563 | 0.6667 | 0.6740 | 0.6815 |
| growth 6+ | 1.1860 | 1.1227 | 1.1384 | 1.0958 | 1.0254 |
