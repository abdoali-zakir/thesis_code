# Stage 1 / Stage 3: Hetero GraphSAGE on snapshots (CDCHGN-style, Thesis C slices 3-4)

Protocol: Thesis B settings (hidden 64, author_dim 32, Adam lr 0.001, 80 epochs, full-batch, BCE(pos_weight)+masked MSE, best-AUC checkpoint, will_gain threshold from an F1 sweep). Seeds [0, 1, 2, 3, 4]. No tuning of architecture or optimiser. Reference Thesis B GNN AUC 0.726 (single run, seed 42), tolerance 0.005.

Selection protocols:

- `val` (slice 3, dirs `*_valsel`): checkpoint = best validation-cohort AUC, threshold = validation F1 sweep (Thesis B).
- `tune` (slice 4 on): a fixed 10% slice of the cohort's training papers (seed 20241, removed from the loss) selects the checkpoint and the threshold; the validation cohort is scored once. The age-lookup feature `expected_growth_for_age` is refit on the remaining training rows. The `val-oracle` column reports, for the same training run, the validation AUC at the epoch validation selection would have picked — the optimism of the Thesis B protocol.

Cohorts:

- `track_a`: origin 2024, label = citations in calendar 2025, val = papers published 2023/2024 (12,885), train pub ≤ 2022.
- `track_a_mature`: fixed random 15% of papers published 2018–2021 (seed 18212) held out as validation, excluded from training and from the lookup fit; train = remaining pub ≤ 2022; papers published 2023/2024 carry no mask.

## Track A (young cohort)

### Validation-selected (slice 3)

| run | selection | device | snapshots | AUC all | AUC age_1y (pub 2024) | AUC age_2y (pub 2023) | RMSLE all | gap vs 0.726 |
|---|---|---|---|---|---|---|---|---|
| pooled_cuda_valsel | val | cuda | [2020, 2021, 2022, 2023, 2024] | 0.7148 ± 0.0000 | 0.7092 ± 0.0000 | 0.7021 ± 0.0000 | 0.5624 ± 0.0000 | -0.0112 |
| pooled_valsel | val | cpu | [2020, 2021, 2022, 2023, 2024] | 0.7060 ± 0.0130 | 0.6965 ± 0.0154 | 0.7028 ± 0.0036 | 0.5877 ± 0.0304 | -0.0200 |
| single_clean_cuda_valsel | val | cuda | [2024] | 0.7158 ± 0.0000 | 0.6988 ± 0.0000 | 0.7140 ± 0.0000 | 0.5541 ± 0.0000 | -0.0102 |
| single_clean_valsel | val | cpu | [2024] | 0.7206 ± 0.0045 | 0.7050 ± 0.0054 | 0.7205 ± 0.0054 | 0.5326 ± 0.0195 | -0.0054 |
| single_compat_valsel | val | cpu | [2024] | 0.7207 ± 0.0033 | 0.7053 ± 0.0045 | 0.7205 ± 0.0042 | 0.5414 ± 0.0183 | -0.0053 |

### Tuning-slice-selected (slice 4)

| run | selection | device | snapshots | AUC all | AUC age_1y (pub 2024) | AUC age_2y (pub 2023) | RMSLE all | gap vs 0.726 |
|---|---|---|---|---|---|---|---|---|
| concat | tune | cuda | [2020, 2021, 2022, 2023, 2024] | 0.6919 ± 0.0327 | 0.6662 ± 0.0477 | 0.7199 ± 0.0138 | 0.5466 ± 0.0132 | -0.0341 |
| pooled | tune | cuda | [2020, 2021, 2022, 2023, 2024] | 0.6895 ± 0.0137 | 0.6799 ± 0.0188 | 0.6928 ± 0.0088 | 0.6346 ± 0.0222 | -0.0365 |
| single_clean | tune | cuda | [2024] | 0.7151 ± 0.0091 | 0.6924 ± 0.0191 | 0.7207 ± 0.0035 | 0.5383 ± 0.0139 | -0.0109 |

### Step 1: selection protocol side by side (same variants, 5 seeds)

| variant | AUC val-selected | AUC tune-selected | Δ (tune − val) | val-oracle AUC of the tune runs | best epochs (val) | best epochs (tune) | RMSLE val-sel | RMSLE tune-sel |
|---|---|---|---|---|---|---|---|---|
| pooled | 0.7060 ± 0.0130 | 0.6895 ± 0.0137 | -0.0165 | 0.7075 ± 0.0140 | [52, 53, 50, 54, 75] | [69, 74, 70, 80, 80] | 0.5877 ± 0.0304 | 0.6346 ± 0.0222 |
| single_clean | 0.7206 ± 0.0045 | 0.7151 ± 0.0091 | -0.0055 | 0.7214 ± 0.0050 | [76, 40, 64, 68, 79] | [79, 80, 77, 80, 80] | 0.5326 ± 0.0195 | 0.5383 ± 0.0139 |

Note: the val-selected runs trained on all 74,872 training papers with the Thesis B lookup; the tune-selected runs train on the 90% remainder (67,385 papers; tuning slice 7,487, sha recorded in metrics.json), so Δ mixes the selection effect with a 10% smaller training set. The val-oracle column isolates the selection effect on the same trained models. The unweighted encoder matches `HeteroConv(SAGEConv, aggr='sum')` (max absolute difference 0 on a shared-weight forward). Val-selected runs are CPU; tune-selected runs are the RTX 2050. A seed-0 CUDA re-run of the val protocol previously matched the CPU AUC to 0.0001.

### Slice 3 step 3: reproduction on snapshot 2024 (validation-selected)

- (a) `single_compat` (Thesis B graph: +3,208 post-2024 shell papers, +7,458 authors, +14,166 writes, +7 cites): AUC **0.7207 ± 0.0033**, gap -0.0053.
- (b) `single_clean`: AUC **0.7206 ± 0.0045**, gap -0.0054. Both miss the 0.005 tolerance by 0.0003 but lie within one seed std; best seed reaches 0.7269.
- Estimated shell effect (a) − (b) = **+0.0000** AUC.

### Step 3: variant 1b, concatenate [h_T, mean of earlier-snapshot states, missing flag]

One variant only, five seeds, tuning-slice checkpoint selection, paired against `single_clean`. Primary AUC Δ -0.0232 ± 0.0382 (accept=False); all-cohort RMSLE Δ +0.0083 ± 0.0217 (accept=False). The only accepted cell is age-2 RMSLE (-0.0147 ± 0.0114). AUC is the primary metric, so the parent is kept.

### Per-seed (Track A)

#### concat (track_a, selection=tune)

| seed | AUC all | AUC age_1y (pub 2024) | AUC age_2y (pub 2023) | RMSLE | MALE | best epoch | val-oracle epoch (AUC) | train s |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.6702 | 0.6457 | 0.6966 | 0.5601 | 0.3546 | 80 | 58 (0.6738) | 57 |
| 1 | 0.7049 | 0.6683 | 0.7234 | 0.5322 | 0.3235 | 77 | 50 (0.7166) | 49 |
| 2 | 0.6479 | 0.6005 | 0.7193 | 0.5590 | 0.3423 | 75 | 32 (0.6797) | 49 |
| 3 | 0.7056 | 0.6879 | 0.7308 | 0.5474 | 0.3320 | 74 | 37 (0.7181) | 49 |
| 4 | 0.7308 | 0.7287 | 0.7292 | 0.5345 | 0.3275 | 80 | 74 (0.7321) | 49 |

#### pooled (track_a, selection=tune)

| seed | AUC all | AUC age_1y (pub 2024) | AUC age_2y (pub 2023) | RMSLE | MALE | best epoch | val-oracle epoch (AUC) | train s |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.7072 | 0.7045 | 0.7016 | 0.6578 | 0.5064 | 69 | 48 (0.7192) | 47 |
| 1 | 0.6707 | 0.6552 | 0.6784 | 0.6181 | 0.4718 | 74 | 54 (0.7013) | 47 |
| 2 | 0.6904 | 0.6791 | 0.6920 | 0.6474 | 0.5059 | 70 | 42 (0.7147) | 47 |
| 3 | 0.6960 | 0.6903 | 0.6952 | 0.6049 | 0.4481 | 80 | 56 (0.7167) | 46 |
| 4 | 0.6830 | 0.6705 | 0.6969 | 0.6450 | 0.4988 | 80 | 76 (0.6857) | 46 |

#### pooled_cuda_valsel (track_a, selection=val)

| seed | AUC all | AUC age_1y (pub 2024) | AUC age_2y (pub 2023) | RMSLE | MALE | best epoch | val-oracle epoch (AUC) | train s |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.7148 | 0.7092 | 0.7021 | 0.5624 | 0.3830 | 52 | = best epoch | 49 |

#### pooled_valsel (track_a, selection=val)

| seed | AUC all | AUC age_1y (pub 2024) | AUC age_2y (pub 2023) | RMSLE | MALE | best epoch | val-oracle epoch (AUC) | train s |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.7148 | 0.7092 | 0.7021 | 0.5621 | 0.3823 | 52 | = best epoch | 301 |
| 1 | 0.7065 | 0.6913 | 0.7051 | 0.5712 | 0.4080 | 53 | = best epoch | 291 |
| 2 | 0.7143 | 0.7088 | 0.7031 | 0.5773 | 0.4046 | 50 | = best epoch | 295 |
| 3 | 0.7108 | 0.7007 | 0.7065 | 0.5886 | 0.4399 | 54 | = best epoch | 293 |
| 4 | 0.6835 | 0.6722 | 0.6971 | 0.6393 | 0.4953 | 75 | = best epoch | 289 |

#### single_clean (track_a, selection=tune)

| seed | AUC all | AUC age_1y (pub 2024) | AUC age_2y (pub 2023) | RMSLE | MALE | best epoch | val-oracle epoch (AUC) | train s |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.7203 | 0.7055 | 0.7185 | 0.5480 | 0.3639 | 79 | 76 (0.7207) | 14 |
| 1 | 0.7000 | 0.6594 | 0.7157 | 0.5409 | 0.3241 | 80 | 40 (0.7223) | 13 |
| 2 | 0.7220 | 0.7038 | 0.7216 | 0.5297 | 0.3278 | 77 | 71 (0.7248) | 13 |
| 3 | 0.7200 | 0.7009 | 0.7244 | 0.5193 | 0.3134 | 80 | 70 (0.7260) | 13 |
| 4 | 0.7133 | 0.6926 | 0.7231 | 0.5536 | 0.4006 | 80 | 80 (0.7133) | 13 |

#### single_clean_cuda_valsel (track_a, selection=val)

| seed | AUC all | AUC age_1y (pub 2024) | AUC age_2y (pub 2023) | RMSLE | MALE | best epoch | val-oracle epoch (AUC) | train s |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.7158 | 0.6988 | 0.7140 | 0.5541 | 0.3896 | 76 | = best epoch | 13 |

#### single_clean_valsel (track_a, selection=val)

| seed | AUC all | AUC age_1y (pub 2024) | AUC age_2y (pub 2023) | RMSLE | MALE | best epoch | val-oracle epoch (AUC) | train s |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.7157 | 0.6986 | 0.7139 | 0.5527 | 0.3880 | 76 | = best epoch | 98 |
| 1 | 0.7231 | 0.7085 | 0.7205 | 0.5229 | 0.3580 | 40 | = best epoch | 90 |
| 2 | 0.7197 | 0.7046 | 0.7166 | 0.5222 | 0.3488 | 64 | = best epoch | 94 |
| 3 | 0.7269 | 0.7120 | 0.7271 | 0.5110 | 0.3382 | 68 | = best epoch | 96 |
| 4 | 0.7177 | 0.7013 | 0.7243 | 0.5539 | 0.3979 | 79 | = best epoch | 99 |

#### single_compat_valsel (track_a, selection=val)

| seed | AUC all | AUC age_1y (pub 2024) | AUC age_2y (pub 2023) | RMSLE | MALE | best epoch | val-oracle epoch (AUC) | train s |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.7171 | 0.7015 | 0.7151 | 0.5604 | 0.3937 | 77 | = best epoch | 91 |
| 1 | 0.7224 | 0.7074 | 0.7200 | 0.5227 | 0.3565 | 39 | = best epoch | 89 |
| 2 | 0.7194 | 0.7015 | 0.7182 | 0.5365 | 0.3717 | 74 | = best epoch | 96 |
| 3 | 0.7255 | 0.7120 | 0.7251 | 0.5263 | 0.3610 | 69 | = best epoch | 91 |
| 4 | 0.7189 | 0.7040 | 0.7242 | 0.5609 | 0.4030 | 80 | = best epoch | 92 |

### Paired: concat vs stage1_single_clean (track_a, selection=tune)

Acceptance rule: mean of paired seed deltas exceeds their std (AUC higher is better, RMSLE lower is better). Accepted on: `age_2y (pub 2023)/rmsle`

| stratum / metric | mean Δ | std Δ | per-seed Δ | accept |
|---|---|---|---|---|
| all/auc | -0.0232 | 0.0382 | -0.0501, +0.0049, -0.0741, -0.0143, +0.0176 | no |
| all/rmsle | +0.0083 | 0.0217 | +0.0122, -0.0087, +0.0292, +0.0281, -0.0191 | no |
| age_1y (pub 2024)/auc | -0.0262 | 0.0556 | -0.0597, +0.0090, -0.1033, -0.0130, +0.0361 | no |
| age_1y (pub 2024)/rmsle | +0.0288 | 0.0372 | +0.0352, +0.0065, +0.0740, +0.0498, -0.0213 | no |
| age_2y (pub 2023)/auc | -0.0008 | 0.0124 | -0.0219, +0.0076, -0.0023, +0.0064, +0.0061 | no |
| age_2y (pub 2023)/rmsle | -0.0147 | 0.0114 | -0.0132, -0.0254, -0.0221, +0.0038, -0.0166 | **yes** |

### Paired: pooled vs stage1_single_clean (track_a, selection=tune)

Acceptance rule: mean of paired seed deltas exceeds their std (AUC higher is better, RMSLE lower is better). **Not accepted on any stratum/metric.**

| stratum / metric | mean Δ | std Δ | per-seed Δ | accept |
|---|---|---|---|---|
| all/auc | -0.0256 | 0.0076 | -0.0131, -0.0293, -0.0316, -0.0240, -0.0302 | no |
| all/rmsle | +0.0964 | 0.0169 | +0.1099, +0.0772, +0.1177, +0.0856, +0.0914 | no |
| age_1y (pub 2024)/auc | -0.0125 | 0.0106 | -0.0009, -0.0042, -0.0248, -0.0107, -0.0222 | no |
| age_1y (pub 2024)/rmsle | +0.1206 | 0.0304 | +0.1555, +0.0949, +0.1521, +0.0994, +0.1011 | no |
| age_2y (pub 2023)/auc | -0.0279 | 0.0074 | -0.0169, -0.0373, -0.0296, -0.0293, -0.0262 | no |
| age_2y (pub 2023)/rmsle | +0.0690 | 0.0109 | +0.0577, +0.0579, +0.0791, +0.0705, +0.0801 | no |

### Paired: pooled_cuda_valsel vs single_clean (track_a, selection=val)

Not available: seed lists differ: [0, 1, 2, 3, 4] vs [0]

### Paired: pooled_valsel vs single_clean (track_a, selection=val)

Acceptance rule: mean of paired seed deltas exceeds their std (AUC higher is better, RMSLE lower is better). **Not accepted on any stratum/metric.**

| stratum / metric | mean Δ | std Δ | per-seed Δ | accept |
|---|---|---|---|---|
| all/auc | -0.0146 | 0.0129 | -0.0009, -0.0166, -0.0053, -0.0162, -0.0342 | no |
| all/rmsle | +0.0552 | 0.0298 | +0.0094, +0.0483, +0.0551, +0.0777, +0.0854 | no |
| age_1y (pub 2024)/auc | -0.0086 | 0.0161 | +0.0106, -0.0171, +0.0042, -0.0113, -0.0291 | no |
| age_1y (pub 2024)/rmsle | +0.0646 | 0.0419 | -0.0014, +0.0581, +0.0646, +0.1035, +0.0979 | no |
| age_2y (pub 2023)/auc | -0.0177 | 0.0062 | -0.0118, -0.0154, -0.0135, -0.0206, -0.0271 | no |
| age_2y (pub 2023)/rmsle | +0.0448 | 0.0181 | +0.0208, +0.0380, +0.0451, +0.0496, +0.0707 | no |

## Runtime and memory

| run | device | torch | threads | s/epoch | s/seed | peak CUDA MiB |
|---|---|---|---|---|---|---|
| concat | NVIDIA GeForce RTX 2050 | 2.11.0+cu128 | 6 | 0.61 | 57, 49, 49, 49, 49 | 1502 |
| pooled | NVIDIA GeForce RTX 2050 | 2.11.0+cu128 | 6 | 0.57 | 47, 47, 47, 46, 46 | 1509 |
| pooled_cuda_valsel | NVIDIA GeForce RTX 2050 | 2.11.0+cu128 | 6 | 0.60 | 49 | 1529 |
| pooled_valsel | cpu | 2.13.0+cpu | 6 | 3.65 | 301, 291, 295, 293, 289 | - |
| single_clean | NVIDIA GeForce RTX 2050 | 2.11.0+cu128 | 6 | 0.15 | 14, 13, 13, 13, 13 | 519 |
| single_clean_cuda_valsel | NVIDIA GeForce RTX 2050 | 2.11.0+cu128 | 6 | 0.16 | 13 | 541 |
| single_clean_valsel | cpu | 2.13.0+cpu | 6 | 1.18 | 98, 90, 94, 96, 99 | - |
| single_compat_valsel | cpu | 2.13.0+cpu | 8 | 1.14 | 91, 89, 96, 91, 92 | - |

### OOM records

None recorded (every run finished full-batch).
