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
| decay_alpha0.1 α=0.1 | tune | cuda | [2024] | 0.7248 ± 0.0072 | 0.7086 ± 0.0119 | 0.7246 ± 0.0051 | 0.5266 ± 0.0118 | -0.0012 |
| decay_alpha0.5 α=0.5 | tune | cuda | [2024] | 0.7244 ± 0.0087 | 0.7098 ± 0.0155 | 0.7222 ± 0.0062 | 0.5289 ± 0.0173 | -0.0016 |
| decay_alpha1.0 α=1.0 | tune | cuda | [2024] | 0.7249 ± 0.0109 | 0.7112 ± 0.0169 | 0.7221 ± 0.0076 | 0.5270 ± 0.0140 | -0.0011 |
| gcn | tune | cuda | [2024] | 0.6847 ± 0.0139 | 0.6674 ± 0.0218 | 0.6915 ± 0.0093 | 0.5840 ± 0.0312 | -0.0413 |
| pooled | tune | cuda | [2020, 2021, 2022, 2023, 2024] | 0.6895 ± 0.0137 | 0.6799 ± 0.0188 | 0.6928 ± 0.0088 | 0.6346 ± 0.0222 | -0.0365 |
| sage_cites | tune | cuda | [2024] | 0.7285 ± 0.0049 | 0.7283 ± 0.0054 | 0.7218 ± 0.0054 | 0.5313 ± 0.0062 | +0.0025 |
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

#### decay_alpha0.1 (track_a, selection=tune)

| seed | AUC all | AUC age_1y (pub 2024) | AUC age_2y (pub 2023) | RMSLE | MALE | best epoch | val-oracle epoch (AUC) | train s |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.7191 | 0.6984 | 0.7216 | 0.5376 | 0.3243 | 76 | 67 (0.7214) | 20 |
| 1 | 0.7311 | 0.7168 | 0.7270 | 0.5136 | 0.3162 | 80 | 73 (0.7326) | 14 |
| 2 | 0.7252 | 0.7162 | 0.7207 | 0.5325 | 0.3328 | 79 | 79 (0.7252) | 14 |
| 3 | 0.7324 | 0.7187 | 0.7325 | 0.5141 | 0.3165 | 79 | 74 (0.7333) | 14 |
| 4 | 0.7161 | 0.6932 | 0.7211 | 0.5353 | 0.3333 | 73 | 65 (0.7186) | 14 |

#### decay_alpha0.5 (track_a, selection=tune)

| seed | AUC all | AUC age_1y (pub 2024) | AUC age_2y (pub 2023) | RMSLE | MALE | best epoch | val-oracle epoch (AUC) | train s |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.7197 | 0.6991 | 0.7214 | 0.5345 | 0.3244 | 57 | 54 (0.7202) | 15 |
| 1 | 0.7307 | 0.7158 | 0.7297 | 0.5190 | 0.3190 | 80 | 77 (0.7310) | 15 |
| 2 | 0.7276 | 0.7244 | 0.7164 | 0.5254 | 0.3298 | 80 | 69 (0.7286) | 14 |
| 3 | 0.7324 | 0.7215 | 0.7272 | 0.5102 | 0.3193 | 75 | 77 (0.7327) | 14 |
| 4 | 0.7116 | 0.6883 | 0.7161 | 0.5553 | 0.3747 | 73 | 50 (0.7164) | 14 |

#### decay_alpha1.0 (track_a, selection=tune)

| seed | AUC all | AUC age_1y (pub 2024) | AUC age_2y (pub 2023) | RMSLE | MALE | best epoch | val-oracle epoch (AUC) | train s |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.7170 | 0.7015 | 0.7147 | 0.5286 | 0.3306 | 80 | 73 (0.7191) | 15 |
| 1 | 0.7355 | 0.7260 | 0.7314 | 0.5138 | 0.3191 | 80 | 80 (0.7355) | 14 |
| 2 | 0.7279 | 0.7222 | 0.7194 | 0.5164 | 0.3232 | 80 | 72 (0.7294) | 14 |
| 3 | 0.7337 | 0.7201 | 0.7288 | 0.5268 | 0.3165 | 80 | 80 (0.7337) | 14 |
| 4 | 0.7102 | 0.6862 | 0.7160 | 0.5492 | 0.3668 | 70 | 68 (0.7107) | 14 |

#### gcn (track_a, selection=tune)

| seed | AUC all | AUC age_1y (pub 2024) | AUC age_2y (pub 2023) | RMSLE | MALE | best epoch | val-oracle epoch (AUC) | train s |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.6834 | 0.6573 | 0.6941 | 0.6258 | 0.4739 | 80 | 77 (0.6838) | 44 |
| 1 | 0.6655 | 0.6392 | 0.6836 | 0.6014 | 0.4362 | 80 | 80 (0.6655) | 7 |
| 2 | 0.6787 | 0.6617 | 0.6803 | 0.5856 | 0.4167 | 80 | 80 (0.6787) | 7 |
| 3 | 0.6957 | 0.6867 | 0.6970 | 0.5527 | 0.3873 | 80 | 80 (0.6957) | 8 |
| 4 | 0.7004 | 0.6919 | 0.7025 | 0.5545 | 0.3539 | 80 | 65 (0.7045) | 7 |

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

#### sage_cites (track_a, selection=tune)

| seed | AUC all | AUC age_1y (pub 2024) | AUC age_2y (pub 2023) | RMSLE | MALE | best epoch | val-oracle epoch (AUC) | train s |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.7289 | 0.7312 | 0.7221 | 0.5313 | 0.3306 | 80 | 80 (0.7289) | 7 |
| 1 | 0.7214 | 0.7218 | 0.7169 | 0.5389 | 0.3409 | 80 | 80 (0.7214) | 5 |
| 2 | 0.7272 | 0.7236 | 0.7221 | 0.5251 | 0.3292 | 80 | 80 (0.7272) | 5 |
| 3 | 0.7351 | 0.7300 | 0.7302 | 0.5252 | 0.3230 | 80 | 80 (0.7351) | 5 |
| 4 | 0.7301 | 0.7348 | 0.7174 | 0.5358 | 0.3284 | 80 | 80 (0.7301) | 5 |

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

### Paired: decay_alpha0.1 vs stage1_single_clean (track_a, selection=tune)

Acceptance rule: mean of paired seed deltas exceeds their std (AUC higher is better, RMSLE lower is better). Accepted on: `all/rmsle`

| stratum / metric | mean Δ | std Δ | per-seed Δ | accept |
|---|---|---|---|---|
| all/auc | +0.0097 | 0.0130 | -0.0012, +0.0311, +0.0032, +0.0125, +0.0028 | no |
| all/rmsle | -0.0117 | 0.0116 | -0.0104, -0.0273, +0.0028, -0.0051, -0.0183 | **yes** |
| age_1y (pub 2024)/auc | +0.0162 | 0.0250 | -0.0071, +0.0574, +0.0123, +0.0177, +0.0005 | no |
| age_1y (pub 2024)/rmsle | -0.0167 | 0.0192 | -0.0062, -0.0270, +0.0020, -0.0071, -0.0452 | no |
| age_2y (pub 2023)/auc | +0.0039 | 0.0057 | +0.0031, +0.0113, -0.0009, +0.0081, -0.0020 | no |
| age_2y (pub 2023)/rmsle | -0.0062 | 0.0153 | -0.0149, -0.0277, +0.0037, -0.0030, +0.0110 | no |

### Paired: decay_alpha0.5 vs stage1_single_clean (track_a, selection=tune)

Acceptance rule: mean of paired seed deltas exceeds their std (AUC higher is better, RMSLE lower is better). Accepted on: `all/rmsle`, `age_1y (pub 2024)/rmsle`

| stratum / metric | mean Δ | std Δ | per-seed Δ | accept |
|---|---|---|---|---|
| all/auc | +0.0093 | 0.0132 | -0.0006, +0.0307, +0.0056, +0.0125, -0.0016 | no |
| all/rmsle | -0.0094 | 0.0090 | -0.0135, -0.0218, -0.0043, -0.0091, +0.0018 | **yes** |
| age_1y (pub 2024)/auc | +0.0174 | 0.0254 | -0.0063, +0.0564, +0.0206, +0.0206, -0.0043 | no |
| age_1y (pub 2024)/rmsle | -0.0130 | 0.0079 | -0.0079, -0.0245, -0.0038, -0.0132, -0.0155 | **yes** |
| age_2y (pub 2023)/auc | +0.0015 | 0.0083 | +0.0029, +0.0140, -0.0052, +0.0028, -0.0070 | no |
| age_2y (pub 2023)/rmsle | -0.0054 | 0.0164 | -0.0195, -0.0190, -0.0049, -0.0047, +0.0210 | no |

### Paired: decay_alpha1.0 vs stage1_single_clean (track_a, selection=tune)

Acceptance rule: mean of paired seed deltas exceeds their std (AUC higher is better, RMSLE lower is better). **Not accepted on any stratum/metric.**

| stratum / metric | mean Δ | std Δ | per-seed Δ | accept |
|---|---|---|---|---|
| all/auc | +0.0098 | 0.0160 | -0.0033, +0.0355, +0.0059, +0.0138, -0.0030 | no |
| all/rmsle | -0.0113 | 0.0134 | -0.0194, -0.0271, -0.0133, +0.0076, -0.0044 | no |
| age_1y (pub 2024)/auc | +0.0187 | 0.0293 | -0.0040, +0.0666, +0.0184, +0.0191, -0.0065 | no |
| age_1y (pub 2024)/rmsle | -0.0128 | 0.0135 | -0.0185, -0.0249, -0.0102, +0.0094, -0.0200 | no |
| age_2y (pub 2023)/auc | +0.0014 | 0.0090 | -0.0038, +0.0157, -0.0022, +0.0044, -0.0071 | no |
| age_2y (pub 2023)/rmsle | -0.0096 | 0.0180 | -0.0203, -0.0295, -0.0166, +0.0056, +0.0130 | no |

### Paired: gcn vs stage1_single_clean (track_a, selection=tune)

Acceptance rule: mean of paired seed deltas exceeds their std (AUC higher is better, RMSLE lower is better). **Not accepted on any stratum/metric.**

| stratum / metric | mean Δ | std Δ | per-seed Δ | accept |
|---|---|---|---|---|
| all/auc | -0.0304 | 0.0119 | -0.0369, -0.0346, -0.0433, -0.0242, -0.0129 | no |
| all/rmsle | +0.0457 | 0.0296 | +0.0778, +0.0605, +0.0559, +0.0335, +0.0009 | no |
| age_1y (pub 2024)/auc | -0.0251 | 0.0197 | -0.0481, -0.0201, -0.0421, -0.0142, -0.0008 | no |
| age_1y (pub 2024)/rmsle | +0.0533 | 0.0520 | +0.1120, +0.0797, +0.0686, +0.0292, -0.0232 | no |
| age_2y (pub 2023)/auc | -0.0292 | 0.0080 | -0.0244, -0.0321, -0.0413, -0.0275, -0.0206 | no |
| age_2y (pub 2023)/rmsle | +0.0373 | 0.0057 | +0.0394, +0.0394, +0.0422, +0.0380, +0.0275 | no |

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

### Paired: sage_cites vs stage1_single_clean (track_a, selection=tune)

Acceptance rule: mean of paired seed deltas exceeds their std (AUC higher is better, RMSLE lower is better). Accepted on: `all/auc`, `age_1y (pub 2024)/auc`

| stratum / metric | mean Δ | std Δ | per-seed Δ | accept |
|---|---|---|---|---|
| all/auc | +0.0134 | 0.0065 | +0.0086, +0.0214, +0.0052, +0.0151, +0.0168 | **yes** |
| all/rmsle | -0.0070 | 0.0101 | -0.0167, -0.0019, -0.0046, +0.0059, -0.0177 | no |
| age_1y (pub 2024)/auc | +0.0358 | 0.0170 | +0.0257, +0.0624, +0.0198, +0.0291, +0.0421 | **yes** |
| age_1y (pub 2024)/rmsle | -0.0126 | 0.0151 | -0.0138, -0.0113, -0.0030, +0.0022, -0.0370 | no |
| age_2y (pub 2023)/auc | +0.0011 | 0.0043 | +0.0036, +0.0012, +0.0005, +0.0058, -0.0057 | no |
| age_2y (pub 2023)/rmsle | -0.0009 | 0.0123 | -0.0198, +0.0079, -0.0062, +0.0100, +0.0035 | no |

## Mature cohort (track_a_mature)

Holdout: 2,700 of 18,003 eligible papers (sha256/16 `761fd71838163f64`), by pub year {'2018': 580, '2019': 617, '2020': 676, '2021': 827}; train 64,955, tuning slice 7,217.

### Summary

| run | selection | device | snapshots | AUC all | AUC pub 2018 | AUC pub 2019 | AUC pub 2020 | AUC pub 2021 | RMSLE all | gap vs 0.726 |
|---|---|---|---|---|---|---|---|---|---|---|
| concat_mature | tune | cuda | [2020, 2021, 2022, 2023, 2024] | 0.7767 ± 0.0103 | 0.7810 ± 0.0088 | 0.8100 ± 0.0097 | 0.7658 ± 0.0129 | 0.7376 ± 0.0157 | 0.5233 ± 0.0115 | n/a |
| decay_mature_alpha0.1 α=0.1 | tune | cuda | [2024] | 0.7757 ± 0.0027 | 0.7730 ± 0.0104 | 0.8128 ± 0.0026 | 0.7605 ± 0.0045 | 0.7437 ± 0.0055 | 0.5225 ± 0.0146 | n/a |
| gcn_mature | tune | cuda | [2024] | 0.7441 ± 0.0047 | 0.7319 ± 0.0091 | 0.7829 ± 0.0044 | 0.7399 ± 0.0056 | 0.7130 ± 0.0061 | 0.5724 ± 0.0161 | n/a |
| pooled_mature | tune | cuda | [2020, 2021, 2022, 2023, 2024] | 0.7566 ± 0.0100 | 0.7634 ± 0.0060 | 0.7882 ± 0.0130 | 0.7488 ± 0.0072 | 0.7159 ± 0.0154 | 0.5678 ± 0.0138 | n/a |
| sage_cites_mature | tune | cuda | [2024] | 0.7763 ± 0.0043 | 0.7800 ± 0.0033 | 0.8069 ± 0.0053 | 0.7657 ± 0.0039 | 0.7416 ± 0.0064 | 0.5111 ± 0.0056 | n/a |
| single_clean_mature | tune | cuda | [2024] | 0.7757 ± 0.0036 | 0.7803 ± 0.0060 | 0.8041 ± 0.0060 | 0.7644 ± 0.0052 | 0.7422 ± 0.0089 | 0.5138 ± 0.0136 | n/a |

### Per-seed (mature)

#### concat_mature (track_a_mature, selection=tune)

| seed | AUC all | AUC pub 2018 | AUC pub 2019 | AUC pub 2020 | AUC pub 2021 | RMSLE | MALE | best epoch | val-oracle epoch (AUC) | train s |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.7641 | 0.7805 | 0.7997 | 0.7480 | 0.7196 | 0.5381 | 0.3551 | 80 | 73 (0.7661) | 50 |
| 1 | 0.7720 | 0.7764 | 0.8039 | 0.7594 | 0.7367 | 0.5081 | 0.3140 | 73 | 65 (0.7742) | 47 |
| 2 | 0.7725 | 0.7692 | 0.8058 | 0.7749 | 0.7259 | 0.5227 | 0.3381 | 78 | 67 (0.7738) | 47 |
| 3 | 0.7873 | 0.7888 | 0.8196 | 0.7807 | 0.7476 | 0.5175 | 0.3286 | 80 | 79 (0.7873) | 48 |
| 4 | 0.7874 | 0.7902 | 0.8210 | 0.7662 | 0.7581 | 0.5299 | 0.3432 | 80 | 80 (0.7874) | 48 |

#### decay_mature_alpha0.1 (track_a_mature, selection=tune)

| seed | AUC all | AUC pub 2018 | AUC pub 2019 | AUC pub 2020 | AUC pub 2021 | RMSLE | MALE | best epoch | val-oracle epoch (AUC) | train s |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.7788 | 0.7908 | 0.8107 | 0.7623 | 0.7436 | 0.5178 | 0.3298 | 75 | 74 (0.7789) | 14 |
| 1 | 0.7734 | 0.7691 | 0.8152 | 0.7628 | 0.7380 | 0.5098 | 0.3187 | 80 | 80 (0.7734) | 14 |
| 2 | 0.7730 | 0.7706 | 0.8123 | 0.7525 | 0.7457 | 0.5460 | 0.3697 | 77 | 27 (0.7775) | 14 |
| 3 | 0.7784 | 0.7636 | 0.8156 | 0.7627 | 0.7518 | 0.5125 | 0.3255 | 73 | 74 (0.7787) | 14 |
| 4 | 0.7750 | 0.7708 | 0.8099 | 0.7624 | 0.7391 | 0.5263 | 0.3350 | 72 | 69 (0.7757) | 14 |

#### gcn_mature (track_a_mature, selection=tune)

| seed | AUC all | AUC pub 2018 | AUC pub 2019 | AUC pub 2020 | AUC pub 2021 | RMSLE | MALE | best epoch | val-oracle epoch (AUC) | train s |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.7410 | 0.7246 | 0.7830 | 0.7333 | 0.7127 | 0.5992 | 0.4297 | 80 | 80 (0.7410) | 42 |
| 1 | 0.7443 | 0.7369 | 0.7849 | 0.7351 | 0.7093 | 0.5751 | 0.3888 | 80 | 80 (0.7443) | 6 |
| 2 | 0.7381 | 0.7197 | 0.7752 | 0.7468 | 0.7052 | 0.5599 | 0.3642 | 80 | 80 (0.7381) | 6 |
| 3 | 0.7495 | 0.7407 | 0.7861 | 0.7430 | 0.7177 | 0.5664 | 0.3795 | 80 | 80 (0.7495) | 6 |
| 4 | 0.7477 | 0.7373 | 0.7851 | 0.7412 | 0.7201 | 0.5615 | 0.3727 | 80 | 80 (0.7477) | 6 |

#### pooled_mature (track_a_mature, selection=tune)

| seed | AUC all | AUC pub 2018 | AUC pub 2019 | AUC pub 2020 | AUC pub 2021 | RMSLE | MALE | best epoch | val-oracle epoch (AUC) | train s |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.7589 | 0.7684 | 0.7932 | 0.7463 | 0.7104 | 0.5635 | 0.3621 | 80 | 73 (0.7594) | 49 |
| 1 | 0.7405 | 0.7563 | 0.7687 | 0.7371 | 0.6989 | 0.5887 | 0.3951 | 72 | 65 (0.7452) | 47 |
| 2 | 0.7558 | 0.7706 | 0.7902 | 0.7530 | 0.7108 | 0.5733 | 0.3919 | 71 | 60 (0.7575) | 47 |
| 3 | 0.7601 | 0.7627 | 0.7846 | 0.7542 | 0.7191 | 0.5524 | 0.3581 | 76 | 74 (0.7604) | 50 |
| 4 | 0.7676 | 0.7591 | 0.8041 | 0.7534 | 0.7403 | 0.5612 | 0.3640 | 78 | 80 (0.7678) | 48 |

#### sage_cites_mature (track_a_mature, selection=tune)

| seed | AUC all | AUC pub 2018 | AUC pub 2019 | AUC pub 2020 | AUC pub 2021 | RMSLE | MALE | best epoch | val-oracle epoch (AUC) | train s |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.7756 | 0.7764 | 0.8071 | 0.7629 | 0.7425 | 0.5093 | 0.3228 | 80 | 75 (0.7761) | 6 |
| 1 | 0.7723 | 0.7777 | 0.8049 | 0.7642 | 0.7333 | 0.5161 | 0.3314 | 80 | 55 (0.7752) | 5 |
| 2 | 0.7797 | 0.7849 | 0.8105 | 0.7623 | 0.7478 | 0.5053 | 0.3209 | 80 | 80 (0.7797) | 5 |
| 3 | 0.7818 | 0.7813 | 0.8128 | 0.7718 | 0.7476 | 0.5070 | 0.3198 | 80 | 80 (0.7818) | 5 |
| 4 | 0.7722 | 0.7800 | 0.7990 | 0.7675 | 0.7371 | 0.5178 | 0.3317 | 80 | 80 (0.7722) | 5 |

#### single_clean_mature (track_a_mature, selection=tune)

| seed | AUC all | AUC pub 2018 | AUC pub 2019 | AUC pub 2020 | AUC pub 2021 | RMSLE | MALE | best epoch | val-oracle epoch (AUC) | train s |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.7749 | 0.7889 | 0.8042 | 0.7586 | 0.7331 | 0.5214 | 0.3278 | 79 | 58 (0.7764) | 14 |
| 1 | 0.7716 | 0.7757 | 0.8022 | 0.7647 | 0.7388 | 0.5305 | 0.3421 | 80 | 74 (0.7731) | 13 |
| 2 | 0.7735 | 0.7797 | 0.7988 | 0.7644 | 0.7385 | 0.5158 | 0.3315 | 75 | 51 (0.7746) | 13 |
| 3 | 0.7777 | 0.7833 | 0.8010 | 0.7726 | 0.7441 | 0.5059 | 0.3128 | 80 | 79 (0.7783) | 13 |
| 4 | 0.7807 | 0.7740 | 0.8143 | 0.7618 | 0.7566 | 0.4953 | 0.2953 | 80 | 80 (0.7807) | 13 |

### Paired: concat_mature vs stage1_single_clean_mature (track_a_mature, selection=tune)

Acceptance rule: mean of paired seed deltas exceeds their std (AUC higher is better, RMSLE lower is better). **Not accepted on any stratum/metric.**

| stratum / metric | mean Δ | std Δ | per-seed Δ | accept |
|---|---|---|---|---|
| all/auc | +0.0010 | 0.0079 | -0.0108, +0.0004, -0.0010, +0.0096, +0.0068 | no |
| all/rmsle | +0.0095 | 0.0207 | +0.0167, -0.0224, +0.0069, +0.0116, +0.0347 | no |
| pub 2018/auc | +0.0007 | 0.0109 | -0.0084, +0.0007, -0.0105, +0.0055, +0.0162 | no |
| pub 2018/rmsle | -0.0141 | 0.0394 | +0.0241, -0.0771, -0.0084, -0.0214, +0.0125 | no |
| pub 2019/auc | +0.0059 | 0.0085 | -0.0045, +0.0017, +0.0069, +0.0186, +0.0067 | no |
| pub 2019/rmsle | +0.0003 | 0.0203 | +0.0071, -0.0199, -0.0102, -0.0077, +0.0323 | no |
| pub 2020/auc | +0.0014 | 0.0090 | -0.0106, -0.0053, +0.0104, +0.0081, +0.0044 | no |
| pub 2020/rmsle | +0.0332 | 0.0261 | +0.0468, -0.0080, +0.0273, +0.0385, +0.0612 | no |
| pub 2021/auc | -0.0046 | 0.0079 | -0.0135, -0.0021, -0.0126, +0.0035, +0.0015 | no |
| pub 2021/rmsle | +0.0104 | 0.0146 | -0.0047, -0.0037, +0.0110, +0.0220, +0.0274 | no |

### Paired: decay_mature_alpha0.1 vs stage1_single_clean_mature (track_a_mature, selection=tune)

Acceptance rule: mean of paired seed deltas exceeds their std (AUC higher is better, RMSLE lower is better). Accepted on: `pub 2019/auc`

| stratum / metric | mean Δ | std Δ | per-seed Δ | accept |
|---|---|---|---|---|
| all/auc | +0.0001 | 0.0036 | +0.0039, +0.0017, -0.0005, +0.0007, -0.0057 | no |
| all/rmsle | +0.0087 | 0.0222 | -0.0036, -0.0207, +0.0302, +0.0066, +0.0311 | no |
| pub 2018/auc | -0.0073 | 0.0080 | +0.0018, -0.0066, -0.0091, -0.0197, -0.0031 | no |
| pub 2018/rmsle | +0.0217 | 0.0202 | +0.0380, -0.0099, +0.0346, +0.0129, +0.0331 | no |
| pub 2019/auc | +0.0087 | 0.0079 | +0.0066, +0.0131, +0.0135, +0.0146, -0.0044 | **yes** |
| pub 2019/rmsle | +0.0005 | 0.0239 | -0.0083, -0.0304, +0.0256, -0.0083, +0.0237 | no |
| pub 2020/auc | -0.0039 | 0.0067 | +0.0037, -0.0019, -0.0119, -0.0099, +0.0006 | no |
| pub 2020/rmsle | +0.0111 | 0.0280 | -0.0000, -0.0314, +0.0392, +0.0171, +0.0306 | no |
| pub 2021/auc | +0.0015 | 0.0114 | +0.0105, -0.0008, +0.0073, +0.0077, -0.0175 | no |
| pub 2021/rmsle | +0.0047 | 0.0254 | -0.0269, -0.0124, +0.0233, +0.0042, +0.0352 | no |

### Paired: gcn_mature vs stage1_single_clean_mature (track_a_mature, selection=tune)

Acceptance rule: mean of paired seed deltas exceeds their std (AUC higher is better, RMSLE lower is better). **Not accepted on any stratum/metric.**

| stratum / metric | mean Δ | std Δ | per-seed Δ | accept |
|---|---|---|---|---|
| all/auc | -0.0316 | 0.0036 | -0.0339, -0.0273, -0.0354, -0.0282, -0.0330 | no |
| all/rmsle | +0.0586 | 0.0145 | +0.0778, +0.0447, +0.0441, +0.0604, +0.0662 | no |
| pub 2018/auc | -0.0485 | 0.0128 | -0.0643, -0.0388, -0.0599, -0.0426, -0.0366 | no |
| pub 2018/rmsle | +0.0883 | 0.0375 | +0.1515, +0.0515, +0.0742, +0.0802, +0.0840 | no |
| pub 2019/auc | -0.0212 | 0.0056 | -0.0212, -0.0173, -0.0236, -0.0149, -0.0293 | no |
| pub 2019/rmsle | +0.0606 | 0.0204 | +0.0857, +0.0465, +0.0347, +0.0629, +0.0732 | no |
| pub 2020/auc | -0.0245 | 0.0053 | -0.0253, -0.0296, -0.0176, -0.0295, -0.0206 | no |
| pub 2020/rmsle | +0.0529 | 0.0176 | +0.0791, +0.0348, +0.0389, +0.0574, +0.0543 | no |
| pub 2021/auc | -0.0292 | 0.0062 | -0.0204, -0.0295, -0.0333, -0.0264, -0.0365 | no |
| pub 2021/rmsle | +0.0438 | 0.0128 | +0.0271, +0.0473, +0.0356, +0.0487, +0.0603 | no |

### Paired: pooled_mature vs stage1_single_clean_mature (track_a_mature, selection=tune)

Acceptance rule: mean of paired seed deltas exceeds their std (AUC higher is better, RMSLE lower is better). **Not accepted on any stratum/metric.**

| stratum / metric | mean Δ | std Δ | per-seed Δ | accept |
|---|---|---|---|---|
| all/auc | -0.0191 | 0.0070 | -0.0160, -0.0311, -0.0177, -0.0176, -0.0131 | no |
| all/rmsle | +0.0541 | 0.0096 | +0.0421, +0.0582, +0.0575, +0.0465, +0.0659 | no |
| pub 2018/auc | -0.0169 | 0.0050 | -0.0206, -0.0194, -0.0091, -0.0206, -0.0148 | no |
| pub 2018/rmsle | +0.0620 | 0.0129 | +0.0546, +0.0539, +0.0658, +0.0525, +0.0830 | no |
| pub 2019/auc | -0.0159 | 0.0102 | -0.0110, -0.0335, -0.0087, -0.0164, -0.0102 | no |
| pub 2019/rmsle | +0.0527 | 0.0123 | +0.0442, +0.0662, +0.0496, +0.0388, +0.0649 | no |
| pub 2020/auc | -0.0156 | 0.0076 | -0.0123, -0.0275, -0.0114, -0.0183, -0.0084 | no |
| pub 2020/rmsle | +0.0470 | 0.0077 | +0.0363, +0.0509, +0.0511, +0.0419, +0.0549 | no |
| pub 2021/auc | -0.0263 | 0.0087 | -0.0227, -0.0399, -0.0276, -0.0250, -0.0163 | no |
| pub 2021/rmsle | +0.0561 | 0.0109 | +0.0390, +0.0616, +0.0630, +0.0518, +0.0652 | no |

### Paired: sage_cites_mature vs stage1_single_clean_mature (track_a_mature, selection=tune)

Acceptance rule: mean of paired seed deltas exceeds their std (AUC higher is better, RMSLE lower is better). **Not accepted on any stratum/metric.**

| stratum / metric | mean Δ | std Δ | per-seed Δ | accept |
|---|---|---|---|---|
| all/auc | +0.0006 | 0.0056 | +0.0007, +0.0007, +0.0061, +0.0041, -0.0084 | no |
| all/rmsle | -0.0027 | 0.0153 | -0.0120, -0.0143, -0.0105, +0.0011, +0.0225 | no |
| pub 2018/auc | -0.0003 | 0.0076 | -0.0126, +0.0020, +0.0052, -0.0021, +0.0060 | no |
| pub 2018/rmsle | -0.0007 | 0.0227 | +0.0152, -0.0256, -0.0102, -0.0128, +0.0300 | no |
| pub 2019/auc | +0.0028 | 0.0110 | +0.0029, +0.0028, +0.0117, +0.0118, -0.0153 | no |
| pub 2019/rmsle | -0.0078 | 0.0227 | -0.0151, -0.0244, -0.0216, -0.0094, +0.0314 | no |
| pub 2020/auc | +0.0013 | 0.0035 | +0.0043, -0.0005, -0.0021, -0.0008, +0.0057 | no |
| pub 2020/rmsle | -0.0002 | 0.0131 | -0.0012, -0.0200, -0.0023, +0.0076, +0.0151 | no |
| pub 2021/auc | -0.0006 | 0.0122 | +0.0094, -0.0055, +0.0093, +0.0035, -0.0196 | no |
| pub 2021/rmsle | -0.0021 | 0.0205 | -0.0338, +0.0039, -0.0098, +0.0113, +0.0180 | no |

### Lag LightGBM on the same holdout (sha match: yes)

Train 64,955, tuning slice held out of the fit 7,217, val 2,700. AUC 0.7909 ± 0.0012, RMSLE 0.5363 ± 0.0019.

### Paired: lag_lightgbm_mature vs stage1_single_clean_mature (track_a_mature, selection=n/a (no checkpoint))

Acceptance rule: mean of paired seed deltas exceeds their std (AUC higher is better, RMSLE lower is better). Accepted on: `all/auc`, `pub 2018/auc`, `pub 2020/auc`

| stratum / metric | mean Δ | std Δ | per-seed Δ | accept |
|---|---|---|---|---|
| all/auc | +0.0152 | 0.0038 | +0.0163, +0.0197, +0.0160, +0.0148, +0.0092 | **yes** |
| all/rmsle | +0.0226 | 0.0148 | +0.0118, +0.0060, +0.0215, +0.0305, +0.0430 | no |
| pub 2018/auc | +0.0207 | 0.0065 | +0.0116, +0.0211, +0.0235, +0.0183, +0.0293 | **yes** |
| pub 2018/rmsle | +0.0125 | 0.0251 | +0.0471, -0.0224, +0.0049, +0.0133, +0.0198 | no |
| pub 2019/auc | +0.0075 | 0.0102 | +0.0136, +0.0144, +0.0084, +0.0112, -0.0102 | no |
| pub 2019/rmsle | +0.0114 | 0.0218 | -0.0037, -0.0097, +0.0051, +0.0207, +0.0447 | no |
| pub 2020/auc | +0.0235 | 0.0039 | +0.0251, +0.0255, +0.0250, +0.0165, +0.0254 | **yes** |
| pub 2020/rmsle | +0.0296 | 0.0115 | +0.0253, +0.0128, +0.0294, +0.0398, +0.0408 | no |
| pub 2021/auc | +0.0085 | 0.0090 | +0.0202, +0.0107, +0.0079, +0.0086, -0.0050 | no |
| pub 2021/rmsle | +0.0308 | 0.0245 | -0.0086, +0.0283, +0.0361, +0.0403, +0.0578 | no |

## Step 5: Stage 3, exp(-alpha * age) on snapshot-2024 cites edges

Age on a cites edge is T minus the citing paper's publication year. The snapshot stores reference edges, not a separate citation-event year, so that publication year is the citer year. Author edges stay unweighted SAGE. Alpha was chosen from the tuning slice only (0.1 → tune AUC 0.8475, 0.5 → tune AUC 0.8447, 1.0 → tune AUC 0.8439). Frozen alpha **0.1**. Validation AUC was not an input to that choice.

- Track A, paired against `stage1_single_clean`: AUC Δ +0.0097 ± 0.0130 (accept=False), RMSLE Δ -0.0117 ± 0.0116 (accept=True). Primary metric is AUC, so the parent is kept.

- mature cohort, paired against `stage1_single_clean_mature`: AUC Δ +0.0001 ± 0.0036 (accept=False), RMSLE Δ +0.0087 ± 0.0222 (accept=False). Primary metric is AUC, so the parent is kept.

## Runtime and memory

| run | device | torch | threads | s/epoch | s/seed | peak CUDA MiB |
|---|---|---|---|---|---|---|
| concat | NVIDIA GeForce RTX 2050 | 2.11.0+cu128 | 6 | 0.61 | 57, 49, 49, 49, 49 | 1502 |
| concat_mature | NVIDIA GeForce RTX 2050 | 2.11.0+cu128 | 6 | 0.58 | 50, 47, 47, 48, 48 | 1502 |
| decay_alpha0.1 | NVIDIA GeForce RTX 2050 | 2.11.0+cu128 | 6 | 0.17 | 20, 14, 14, 14, 14 | 520 |
| decay_alpha0.5 | NVIDIA GeForce RTX 2050 | 2.11.0+cu128 | 6 | 0.16 | 15, 15, 14, 14, 14 | 520 |
| decay_alpha1.0 | NVIDIA GeForce RTX 2050 | 2.11.0+cu128 | 6 | 0.16 | 15, 14, 14, 14, 14 | 520 |
| decay_mature_alpha0.1 | NVIDIA GeForce RTX 2050 | 2.11.0+cu128 | 6 | 0.16 | 14, 14, 14, 14, 14 | 520 |
| gcn | NVIDIA GeForce RTX 2050 | 2.11.0+cu128 | 6 | 0.18 | 44, 7, 7, 8, 7 | 301 |
| gcn_mature | NVIDIA GeForce RTX 2050 | 2.11.0+cu128 | 6 | 0.16 | 42, 6, 6, 6, 6 | 301 |
| pooled | NVIDIA GeForce RTX 2050 | 2.11.0+cu128 | 6 | 0.57 | 47, 47, 47, 46, 46 | 1509 |
| pooled_cuda_valsel | NVIDIA GeForce RTX 2050 | 2.11.0+cu128 | 6 | 0.60 | 49 | 1529 |
| pooled_mature | NVIDIA GeForce RTX 2050 | 2.11.0+cu128 | 6 | 0.58 | 49, 47, 47, 50, 48 | 1509 |
| pooled_valsel | cpu | 2.13.0+cpu | 6 | 3.65 | 301, 291, 295, 293, 289 | - |
| sage_cites | NVIDIA GeForce RTX 2050 | 2.11.0+cu128 | 6 | 0.07 | 7, 5, 5, 5, 5 | 220 |
| sage_cites_mature | NVIDIA GeForce RTX 2050 | 2.11.0+cu128 | 6 | 0.06 | 6, 5, 5, 5, 5 | 220 |
| single_clean | NVIDIA GeForce RTX 2050 | 2.11.0+cu128 | 6 | 0.15 | 14, 13, 13, 13, 13 | 519 |
| single_clean_cuda_valsel | NVIDIA GeForce RTX 2050 | 2.11.0+cu128 | 6 | 0.16 | 13 | 541 |
| single_clean_mature | NVIDIA GeForce RTX 2050 | 2.11.0+cu128 | 6 | 0.15 | 14, 13, 13, 13, 13 | 519 |
| single_clean_valsel | cpu | 2.13.0+cpu | 6 | 1.18 | 98, 90, 94, 96, 99 | - |
| single_compat_valsel | cpu | 2.13.0+cpu | 8 | 1.14 | 91, 89, 96, 91, 92 | - |

### OOM records

None recorded (every run finished full-batch).
