# Headline results (CDCHGN-style, DBLP V18)

Not a CDCHGN reproduction. Thesis B models are one shipped run (no ±). Every other model is mean ± std over seeds 0–4. GNN checkpoints use the fixed 10% tuning slice. Primary metric is AUC. The bootstrap interval resamples validation papers of the seed-0 (or only) run. It is not the five-seed acceptance test.

## Track A (val = papers published 2023–2024, label = citations in 2025)

| model | seeds | AUC all | RMSLE all | AUC age 1 | AUC age 2 |
|---|---:|---|---|---|---|
| baseline_stageBC | 1 | 0.7270 | 0.5245 | 0.7066 | 0.7314 |
| gnn | 1 | 0.7263 | 0.5118 | 0.7096 | 0.7249 |
| lag_lightgbm | 5 | 0.7330 ± 0.0036 | 0.5198 ± 0.0027 | 0.7149 ± 0.0056 | 0.7383 ± 0.0026 |
| stage1_single_clean | 5 | 0.7151 ± 0.0091 | 0.5383 ± 0.0139 | 0.6924 ± 0.0191 | 0.7207 ± 0.0035 |
| stage1_pooled | 5 | 0.6895 ± 0.0137 | 0.6346 ± 0.0222 | 0.6799 ± 0.0188 | 0.6928 ± 0.0088 |
| stage1_concat | 5 | 0.6919 ± 0.0327 | 0.5466 ± 0.0132 | 0.6662 ± 0.0477 | 0.7199 ± 0.0138 |
| stage3_recency | 5 | 0.7248 ± 0.0072 | 0.5266 ± 0.0118 | 0.7086 ± 0.0119 | 0.7246 ± 0.0051 |
| gcn | 5 | 0.6847 ± 0.0139 | 0.5840 ± 0.0312 | 0.6674 ± 0.0218 | 0.6915 ± 0.0093 |
| stage2a_degree | 5 | 0.7313 ± 0.0013 | 0.5152 ± 0.0027 | 0.7132 ± 0.0023 | 0.7361 ± 0.0014 |

## Mature holdout (15% of papers published 2018–2021)

| model | seeds | AUC all | RMSLE all | AUC by publication year |
|---|---:|---|---|---|
| lag_lightgbm | 5 | 0.7909 ± 0.0012 | 0.5363 ± 0.0019 | pub 2018 0.8011 ± 0.0027, pub 2019 0.8116 ± 0.0059, pub 2020 0.7879 ± 0.0026, pub 2021 0.7507 ± 0.0028 |
| stage1_single_clean | 5 | 0.7757 ± 0.0036 | 0.5138 ± 0.0136 | pub 2018 0.7803 ± 0.0060, pub 2019 0.8041 ± 0.0060, pub 2020 0.7644 ± 0.0052, pub 2021 0.7422 ± 0.0089 |
| stage1_pooled | 5 | 0.7566 ± 0.0100 | 0.5678 ± 0.0138 | pub 2018 0.7634 ± 0.0060, pub 2019 0.7882 ± 0.0130, pub 2020 0.7488 ± 0.0072, pub 2021 0.7159 ± 0.0154 |
| stage1_concat | 5 | 0.7767 ± 0.0103 | 0.5233 ± 0.0115 | pub 2018 0.7810 ± 0.0088, pub 2019 0.8100 ± 0.0097, pub 2020 0.7658 ± 0.0129, pub 2021 0.7376 ± 0.0157 |
| stage3_recency | 5 | 0.7757 ± 0.0027 | 0.5225 ± 0.0146 | pub 2018 0.7730 ± 0.0104, pub 2019 0.8128 ± 0.0026, pub 2020 0.7605 ± 0.0045, pub 2021 0.7437 ± 0.0055 |
| gcn | 5 | 0.7441 ± 0.0047 | 0.5724 ± 0.0161 | pub 2018 0.7319 ± 0.0091, pub 2019 0.7829 ± 0.0044, pub 2020 0.7399 ± 0.0056, pub 2021 0.7130 ± 0.0061 |

## Paired bootstrap 95% CI, seed-0 AUC difference

| cohort | comparison | stratum | delta AUC | 95% CI |
|---|---|---|---:|---|
| track_a | lag_lightgbm - gnn | all | +0.0074 | [+0.0010, +0.0138] |
| track_a | lag_lightgbm - gnn | age_1y (pub 2024) | +0.0059 | [-0.0063, +0.0182] |
| track_a | lag_lightgbm - gnn | age_2y (pub 2023) | +0.0148 | [+0.0075, +0.0227] |
| track_a | lag_lightgbm - baseline_stageBC | all | +0.0067 | [+0.0038, +0.0099] |
| track_a | lag_lightgbm - baseline_stageBC | age_1y (pub 2024) | +0.0089 | [+0.0028, +0.0150] |
| track_a | lag_lightgbm - baseline_stageBC | age_2y (pub 2023) | +0.0083 | [+0.0042, +0.0123] |
| track_a | stage1_single_clean - gnn | all | -0.0059 | [-0.0107, -0.0007] |
| track_a | stage1_single_clean - gnn | age_1y (pub 2024) | -0.0041 | [-0.0136, +0.0062] |
| track_a | stage1_single_clean - gnn | age_2y (pub 2023) | -0.0064 | [-0.0113, -0.0015] |
| track_a | stage1_pooled - stage1_single_clean | all | -0.0131 | [-0.0175, -0.0089] |
| track_a | stage1_pooled - stage1_single_clean | age_1y (pub 2024) | -0.0009 | [-0.0088, +0.0065] |
| track_a | stage1_pooled - stage1_single_clean | age_2y (pub 2023) | -0.0169 | [-0.0223, -0.0114] |
| track_a | stage1_concat - stage1_single_clean | all | -0.0501 | [-0.0578, -0.0424] |
| track_a | stage1_concat - stage1_single_clean | age_1y (pub 2024) | -0.0597 | [-0.0724, -0.0474] |
| track_a | stage1_concat - stage1_single_clean | age_2y (pub 2023) | -0.0219 | [-0.0296, -0.0143] |
| track_a | stage3_recency - stage1_single_clean | all | -0.0012 | [-0.0061, +0.0040] |
| track_a | stage3_recency - stage1_single_clean | age_1y (pub 2024) | -0.0071 | [-0.0173, +0.0033] |
| track_a | stage3_recency - stage1_single_clean | age_2y (pub 2023) | +0.0031 | [-0.0021, +0.0084] |
| track_a | gcn - stage1_single_clean | all | -0.0369 | [-0.0449, -0.0287] |
| track_a | gcn - stage1_single_clean | age_1y (pub 2024) | -0.0481 | [-0.0622, -0.0326] |
| track_a | gcn - stage1_single_clean | age_2y (pub 2023) | -0.0244 | [-0.0333, -0.0152] |
| track_a | stage2a_degree - lag_lightgbm | all | -0.0031 | [-0.0062, -0.0000] |
| track_a | stage2a_degree - lag_lightgbm | age_1y (pub 2024) | -0.0021 | [-0.0083, +0.0046] |
| track_a | stage2a_degree - lag_lightgbm | age_2y (pub 2023) | -0.0039 | [-0.0073, -0.0005] |
| track_a_mature | lag_lightgbm - stage1_single_clean | all | +0.0163 | [+0.0068, +0.0262] |
| track_a_mature | stage1_pooled - stage1_single_clean | all | -0.0160 | [-0.0230, -0.0089] |
| track_a_mature | stage1_concat - stage1_single_clean | all | -0.0108 | [-0.0185, -0.0032] |
| track_a_mature | stage3_recency - stage1_single_clean | all | +0.0039 | [-0.0035, +0.0113] |
| track_a_mature | gcn - stage1_single_clean | all | -0.0339 | [-0.0468, -0.0204] |

## Five-seed paired tests (accept if mean delta exceeds std)

| cohort | stage | parent | AUC delta | accepted |
|---|---|---|---|---|
| track_a | stage1_pooled | stage1_single_clean | -0.0256 ± 0.0076 | no |
| track_a | stage1_concat | stage1_single_clean | -0.0232 ± 0.0382 | no |
| track_a | stage3_recency | stage1_single_clean | +0.0097 ± 0.0130 | no |
| track_a | gcn | stage1_single_clean | -0.0304 ± 0.0119 | no |
| track_a | stage2a_degree | lag_lightgbm | -0.0017 ± 0.0028 | no |
| track_a_mature | lag_lightgbm | stage1_single_clean | +0.0152 ± 0.0038 | yes |
| track_a_mature | stage1_pooled | stage1_single_clean_mature | -0.0191 ± 0.0070 | no |
| track_a_mature | stage1_concat | stage1_single_clean_mature | +0.0010 ± 0.0079 | no |
| track_a_mature | stage3_recency | stage1_single_clean_mature | +0.0001 ± 0.0036 | no |
| track_a_mature | gcn | stage1_single_clean_mature | -0.0316 ± 0.0036 | no |

## Descoped

- **keyword clustering.** The stage stays descoped: the plan starts it only after a recorded Stage 3 AUC lift, and that lift was not accepted. The time-boxed tabular probe below did run and was not accepted on AUC.

- **recency attention.** GATv2 or TransformerConv on citation age. The plan runs it only after the weighted-mean Stage 3 (stage3_recency, alpha 0.1) shows a paired AUC lift. That lift was not accepted.

- **five-horizon head.** Stage 4 stretch: five outputs at origin 2019 for papers published 2018-2019. On the cut list, and 10-23 Nov is unused, so it is not carried into the report window.

## Keyword probe (tabular, added to lag LightGBM)

- track_a k=20: AUC 0.7341 ± 0.0031, RMSLE 0.5165 ± 0.0021, vs lag +0.0011 ± 0.0050 (not accepted)
- track_a k=50: AUC 0.7355 ± 0.0025, RMSLE 0.5182 ± 0.0024, vs lag +0.0025 ± 0.0033 (not accepted)
- track_a_mature k=20: AUC 0.7915 ± 0.0025, RMSLE 0.5336 ± 0.0009, vs lag +0.0006 ± 0.0028 (not accepted)
- track_a_mature k=50: AUC 0.7897 ± 0.0003, RMSLE 0.5351 ± 0.0021, vs lag -0.0012 ± 0.0009 (not accepted)

