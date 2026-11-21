# Headline results (CDCHGN-style, DBLP V18)

Not a CDCHGN reproduction. Thesis B models are one shipped run (no ±). Every other model is mean ± std over seeds 0–4. GNN checkpoints use the fixed 10% tuning slice. Primary metric is AUC. The bootstrap interval resamples validation papers of the seed-0 (or only) run. It is not the five-seed acceptance test.

## Track A (val = papers published 2023–2024, label = citations in 2025)

| model | seeds | AUC all | RMSLE all | AUC age 1 | AUC age 2 |
|---|---:|---|---|---|---|
| baseline_stageBC | 1 | 0.7270 | 0.5245 | 0.7066 | 0.7314 |
| gnn | 1 | 0.7263 | 0.5118 | 0.7096 | 0.7249 |
| lag_lightgbm | 5 | 0.7330 ± 0.0036 | 0.5198 ± 0.0027 | 0.7149 ± 0.0056 | 0.7383 ± 0.0026 |
| stage1_single_clean | 5 | 0.7153 ± 0.0091 | 0.5387 ± 0.0134 | 0.6927 ± 0.0193 | 0.7206 ± 0.0036 |
| stage1_pooled | 5 | 0.6895 ± 0.0137 | 0.6346 ± 0.0222 | 0.6799 ± 0.0188 | 0.6928 ± 0.0088 |
| stage1_concat | 5 | 0.6919 ± 0.0327 | 0.5466 ± 0.0132 | 0.6662 ± 0.0477 | 0.7199 ± 0.0138 |
| stage3_recency | 5 | 0.7248 ± 0.0072 | 0.5266 ± 0.0118 | 0.7086 ± 0.0119 | 0.7246 ± 0.0051 |
| gcn | 5 | 0.6847 ± 0.0139 | 0.5840 ± 0.0312 | 0.6674 ± 0.0218 | 0.6915 ± 0.0093 |
| sage_cites | 5 | 0.7285 ± 0.0049 | 0.5313 ± 0.0062 | 0.7283 ± 0.0054 | 0.7218 ± 0.0054 |
| stage2a_degree | 5 | 0.7313 ± 0.0013 | 0.5152 ± 0.0027 | 0.7132 ± 0.0023 | 0.7361 ± 0.0014 |
| stage2a_single | 5 | 0.7101 ± 0.0040 | 0.5476 ± 0.0291 | 0.6863 ± 0.0031 | 0.7197 ± 0.0032 |
| stage2a_sage_cites | 5 | 0.7242 ± 0.0068 | 0.5268 ± 0.0074 | 0.7165 ± 0.0125 | 0.7253 ± 0.0034 |
| gat | 5 | 0.6436 ± 0.0211 | 0.7147 ± 0.0468 | 0.6369 ± 0.0241 | 0.6655 ± 0.0115 |
| tabemb_keyword | 5 | 0.7318 ± 0.0018 | 0.5159 ± 0.0019 | 0.7127 ± 0.0041 | 0.7365 ± 0.0017 |
| tabemb_trajectory | 5 | 0.7330 ± 0.0020 | 0.5186 ± 0.0020 | 0.7127 ± 0.0043 | 0.7390 ± 0.0007 |
| tabemb_both | 5 | 0.7337 ± 0.0018 | 0.5148 ± 0.0025 | 0.7179 ± 0.0046 | 0.7372 ± 0.0003 |
| tabemb_title_abs | 5 | 0.7391 ± 0.0014 | 0.5116 ± 0.0015 | 0.7257 ± 0.0012 | 0.7420 ± 0.0021 |
| emb_kw_sage | 5 | 0.7101 ± 0.0097 | 0.5343 ± 0.0038 | 0.6874 ± 0.0165 | 0.7132 ± 0.0067 |
| emb_traj_sage | 5 | 0.7360 ± 0.0069 | 0.5403 ± 0.0036 | 0.7321 ± 0.0151 | 0.7213 ± 0.0051 |
| emb_both_sage | 5 | 0.7305 ± 0.0039 | 0.5415 ± 0.0084 | 0.7223 ± 0.0084 | 0.7175 ± 0.0023 |
| emb_title_sage | 5 | 0.7142 ± 0.0067 | 0.5294 ± 0.0062 | 0.6951 ± 0.0130 | 0.7168 ± 0.0039 |
| gat_recency_control | 5 | 0.7197 ± 0.0097 | 0.5308 ± 0.0068 | 0.7093 ± 0.0126 | 0.7137 ± 0.0102 |
| gat_recency_alpha | 5 | 0.7205 ± 0.0091 | 0.5334 ± 0.0089 | 0.7112 ± 0.0121 | 0.7141 ± 0.0096 |
| gat_recency_t2v | 5 | 0.7126 ± 0.0162 | 0.5272 ± 0.0109 | 0.6917 ± 0.0319 | 0.7165 ± 0.0070 |

## Mature holdout (15% of papers published 2018–2021)

| model | seeds | AUC all | RMSLE all | AUC by publication year |
|---|---:|---|---|---|
| lag_lightgbm | 5 | 0.7909 ± 0.0012 | 0.5363 ± 0.0019 | pub 2018 0.8011 ± 0.0027, pub 2019 0.8116 ± 0.0059, pub 2020 0.7879 ± 0.0026, pub 2021 0.7507 ± 0.0028 |
| stage1_single_clean | 5 | 0.7757 ± 0.0036 | 0.5138 ± 0.0136 | pub 2018 0.7803 ± 0.0060, pub 2019 0.8041 ± 0.0060, pub 2020 0.7644 ± 0.0052, pub 2021 0.7422 ± 0.0089 |
| stage1_pooled | 5 | 0.7566 ± 0.0100 | 0.5678 ± 0.0138 | pub 2018 0.7634 ± 0.0060, pub 2019 0.7882 ± 0.0130, pub 2020 0.7488 ± 0.0072, pub 2021 0.7159 ± 0.0154 |
| stage1_concat | 5 | 0.7767 ± 0.0103 | 0.5233 ± 0.0115 | pub 2018 0.7810 ± 0.0088, pub 2019 0.8100 ± 0.0097, pub 2020 0.7658 ± 0.0129, pub 2021 0.7376 ± 0.0157 |
| stage3_recency | 5 | 0.7757 ± 0.0027 | 0.5225 ± 0.0146 | pub 2018 0.7730 ± 0.0104, pub 2019 0.8128 ± 0.0026, pub 2020 0.7605 ± 0.0045, pub 2021 0.7437 ± 0.0055 |
| gcn | 5 | 0.7441 ± 0.0047 | 0.5724 ± 0.0161 | pub 2018 0.7319 ± 0.0091, pub 2019 0.7829 ± 0.0044, pub 2020 0.7399 ± 0.0056, pub 2021 0.7130 ± 0.0061 |
| sage_cites | 5 | 0.7763 ± 0.0043 | 0.5111 ± 0.0056 | pub 2018 0.7800 ± 0.0033, pub 2019 0.8069 ± 0.0053, pub 2020 0.7657 ± 0.0039, pub 2021 0.7416 ± 0.0064 |
| stage2a_single | 5 | 0.7776 ± 0.0047 | 0.5140 ± 0.0050 | pub 2018 0.7780 ± 0.0056, pub 2019 0.8100 ± 0.0035, pub 2020 0.7619 ± 0.0089, pub 2021 0.7477 ± 0.0077 |
| stage2a_sage_cites | 5 | 0.7798 ± 0.0044 | 0.4937 ± 0.0047 | pub 2018 0.7866 ± 0.0053, pub 2019 0.8110 ± 0.0039, pub 2020 0.7671 ± 0.0037, pub 2021 0.7458 ± 0.0046 |
| gat | 5 | 0.7479 ± 0.0052 | 0.5716 ± 0.0168 | pub 2018 0.7379 ± 0.0072, pub 2019 0.7731 ± 0.0080, pub 2020 0.7431 ± 0.0129, pub 2021 0.7138 ± 0.0108 |
| tabemb_keyword | 5 | 0.7916 ± 0.0014 | 0.5296 ± 0.0009 | pub 2018 0.8083 ± 0.0022, pub 2019 0.8113 ± 0.0042, pub 2020 0.7815 ± 0.0036, pub 2021 0.7556 ± 0.0041 |
| tabemb_trajectory | 5 | 0.7923 ± 0.0018 | 0.5345 ± 0.0023 | pub 2018 0.8009 ± 0.0033, pub 2019 0.8198 ± 0.0027, pub 2020 0.7861 ± 0.0031, pub 2021 0.7501 ± 0.0040 |
| tabemb_both | 5 | 0.7926 ± 0.0009 | 0.5267 ± 0.0018 | pub 2018 0.8098 ± 0.0086, pub 2019 0.8156 ± 0.0016, pub 2020 0.7799 ± 0.0029, pub 2021 0.7537 ± 0.0029 |
| tabemb_title_abs | 5 | 0.7887 ± 0.0020 | 0.5202 ± 0.0020 | pub 2018 0.8043 ± 0.0056, pub 2019 0.8102 ± 0.0060, pub 2020 0.7803 ± 0.0033, pub 2021 0.7464 ± 0.0052 |
| emb_kw_sage | 5 | 0.7798 ± 0.0018 | 0.5122 ± 0.0098 | pub 2018 0.7771 ± 0.0060, pub 2019 0.8190 ± 0.0029, pub 2020 0.7668 ± 0.0019, pub 2021 0.7443 ± 0.0033 |
| emb_traj_sage | 5 | 0.7799 ± 0.0032 | 0.4987 ± 0.0132 | pub 2018 0.7880 ± 0.0054, pub 2019 0.8074 ± 0.0040, pub 2020 0.7667 ± 0.0030, pub 2021 0.7428 ± 0.0051 |
| emb_both_sage | 5 | 0.7768 ± 0.0039 | 0.5058 ± 0.0112 | pub 2018 0.7829 ± 0.0063, pub 2019 0.8118 ± 0.0023, pub 2020 0.7620 ± 0.0072, pub 2021 0.7375 ± 0.0036 |
| emb_title_sage | 5 | 0.7824 ± 0.0038 | 0.5003 ± 0.0104 | pub 2018 0.7845 ± 0.0053, pub 2019 0.8149 ± 0.0036, pub 2020 0.7714 ± 0.0070, pub 2021 0.7456 ± 0.0041 |
| gat_recency_control | 5 | 0.7744 ± 0.0077 | 0.5156 ± 0.0107 | pub 2018 0.7832 ± 0.0098, pub 2019 0.8024 ± 0.0092, pub 2020 0.7776 ± 0.0098, pub 2021 0.7361 ± 0.0091 |
| gat_recency_alpha | 5 | 0.7732 ± 0.0073 | 0.5255 ± 0.0133 | pub 2018 0.7802 ± 0.0112, pub 2019 0.8019 ± 0.0090, pub 2020 0.7758 ± 0.0107, pub 2021 0.7357 ± 0.0080 |
| gat_recency_t2v | 5 | 0.7727 ± 0.0062 | 0.5204 ± 0.0126 | pub 2018 0.7811 ± 0.0106, pub 2019 0.8010 ± 0.0065, pub 2020 0.7664 ± 0.0080, pub 2021 0.7360 ± 0.0054 |

## Paired bootstrap 95% CI, seed-0 AUC difference

| cohort | comparison | stratum | delta AUC | 95% CI |
|---|---|---|---:|---|
| track_a | lag_lightgbm - gnn | all | +0.0074 | [+0.0010, +0.0138] |
| track_a | lag_lightgbm - gnn | age_1y (pub 2024) | +0.0059 | [-0.0063, +0.0182] |
| track_a | lag_lightgbm - gnn | age_2y (pub 2023) | +0.0148 | [+0.0075, +0.0227] |
| track_a | lag_lightgbm - baseline_stageBC | all | +0.0067 | [+0.0038, +0.0099] |
| track_a | lag_lightgbm - baseline_stageBC | age_1y (pub 2024) | +0.0089 | [+0.0028, +0.0150] |
| track_a | lag_lightgbm - baseline_stageBC | age_2y (pub 2023) | +0.0083 | [+0.0042, +0.0123] |
| track_a | stage1_single_clean - gnn | all | -0.0061 | [-0.0107, -0.0009] |
| track_a | stage1_single_clean - gnn | age_1y (pub 2024) | -0.0041 | [-0.0135, +0.0061] |
| track_a | stage1_single_clean - gnn | age_2y (pub 2023) | -0.0068 | [-0.0116, -0.0020] |
| track_a | stage1_pooled - stage1_single_clean | all | -0.0130 | [-0.0174, -0.0088] |
| track_a | stage1_pooled - stage1_single_clean | age_1y (pub 2024) | -0.0009 | [-0.0087, +0.0065] |
| track_a | stage1_pooled - stage1_single_clean | age_2y (pub 2023) | -0.0165 | [-0.0219, -0.0110] |
| track_a | stage1_concat - stage1_single_clean | all | -0.0500 | [-0.0577, -0.0423] |
| track_a | stage1_concat - stage1_single_clean | age_1y (pub 2024) | -0.0597 | [-0.0724, -0.0472] |
| track_a | stage1_concat - stage1_single_clean | age_2y (pub 2023) | -0.0214 | [-0.0292, -0.0138] |
| track_a | stage3_recency - stage1_single_clean | all | -0.0011 | [-0.0060, +0.0041] |
| track_a | stage3_recency - stage1_single_clean | age_1y (pub 2024) | -0.0071 | [-0.0173, +0.0031] |
| track_a | stage3_recency - stage1_single_clean | age_2y (pub 2023) | +0.0035 | [-0.0016, +0.0088] |
| track_a | gcn - stage1_single_clean | all | -0.0368 | [-0.0448, -0.0285] |
| track_a | gcn - stage1_single_clean | age_1y (pub 2024) | -0.0481 | [-0.0623, -0.0327] |
| track_a | gcn - stage1_single_clean | age_2y (pub 2023) | -0.0240 | [-0.0328, -0.0149] |
| track_a | sage_cites - stage1_single_clean | all | +0.0087 | [+0.0032, +0.0140] |
| track_a | sage_cites - stage1_single_clean | age_1y (pub 2024) | +0.0257 | [+0.0149, +0.0371] |
| track_a | sage_cites - stage1_single_clean | age_2y (pub 2023) | +0.0041 | [-0.0014, +0.0094] |
| track_a | stage2a_degree - lag_lightgbm | all | -0.0031 | [-0.0060, -0.0002] |
| track_a | stage2a_degree - lag_lightgbm | age_1y (pub 2024) | -0.0021 | [-0.0084, +0.0040] |
| track_a | stage2a_degree - lag_lightgbm | age_2y (pub 2023) | -0.0039 | [-0.0073, -0.0005] |
| track_a | stage2a_single - stage1_single_clean | all | -0.0064 | [-0.0135, +0.0005] |
| track_a | stage2a_single - stage1_single_clean | age_1y (pub 2024) | -0.0167 | [-0.0306, -0.0025] |
| track_a | stage2a_single - stage1_single_clean | age_2y (pub 2023) | +0.0049 | [-0.0027, +0.0122] |
| track_a | stage2a_sage_cites - sage_cites | all | -0.0148 | [-0.0189, -0.0104] |
| track_a | stage2a_sage_cites - sage_cites | age_1y (pub 2024) | -0.0293 | [-0.0391, -0.0194] |
| track_a | stage2a_sage_cites - sage_cites | age_2y (pub 2023) | +0.0004 | [-0.0039, +0.0050] |
| track_a | gat - sage_cites | all | -0.0548 | [-0.0625, -0.0468] |
| track_a | gat - sage_cites | age_1y (pub 2024) | -0.0587 | [-0.0709, -0.0466] |
| track_a | gat - sage_cites | age_2y (pub 2023) | -0.0406 | [-0.0504, -0.0307] |
| track_a | gat - gcn | all | -0.0093 | [-0.0158, -0.0021] |
| track_a | gat - gcn | age_1y (pub 2024) | +0.0151 | [+0.0051, +0.0253] |
| track_a | gat - gcn | age_2y (pub 2023) | -0.0126 | [-0.0215, -0.0039] |
| track_a | tabemb_keyword - lag_lightgbm | all | -0.0006 | [-0.0048, +0.0037] |
| track_a | tabemb_keyword - lag_lightgbm | age_1y (pub 2024) | +0.0004 | [-0.0088, +0.0096] |
| track_a | tabemb_keyword - lag_lightgbm | age_2y (pub 2023) | -0.0033 | [-0.0078, +0.0012] |
| track_a | tabemb_trajectory - lag_lightgbm | all | -0.0029 | [-0.0059, +0.0000] |
| track_a | tabemb_trajectory - lag_lightgbm | age_1y (pub 2024) | -0.0060 | [-0.0125, +0.0005] |
| track_a | tabemb_trajectory - lag_lightgbm | age_2y (pub 2023) | -0.0019 | [-0.0049, +0.0011] |
| track_a | tabemb_both - lag_lightgbm | all | -0.0019 | [-0.0065, +0.0023] |
| track_a | tabemb_both - lag_lightgbm | age_1y (pub 2024) | -0.0024 | [-0.0124, +0.0075] |
| track_a | tabemb_both - lag_lightgbm | age_2y (pub 2023) | -0.0026 | [-0.0073, +0.0024] |
| track_a | tabemb_title_abs - lag_lightgbm | all | +0.0077 | [+0.0024, +0.0122] |
| track_a | tabemb_title_abs - lag_lightgbm | age_1y (pub 2024) | +0.0104 | [-0.0008, +0.0217] |
| track_a | tabemb_title_abs - lag_lightgbm | age_2y (pub 2023) | +0.0053 | [-0.0004, +0.0108] |
| track_a | emb_kw_sage - sage_cites | all | -0.0064 | [-0.0113, -0.0016] |
| track_a | emb_kw_sage - sage_cites | age_1y (pub 2024) | -0.0210 | [-0.0320, -0.0093] |
| track_a | emb_kw_sage - sage_cites | age_2y (pub 2023) | -0.0023 | [-0.0071, +0.0027] |
| track_a | emb_traj_sage - sage_cites | all | +0.0152 | [+0.0113, +0.0194] |
| track_a | emb_traj_sage - sage_cites | age_1y (pub 2024) | +0.0198 | [+0.0134, +0.0270] |
| track_a | emb_traj_sage - sage_cites | age_2y (pub 2023) | +0.0033 | [-0.0012, +0.0074] |
| track_a | emb_both_sage - sage_cites | all | +0.0078 | [+0.0033, +0.0124] |
| track_a | emb_both_sage - sage_cites | age_1y (pub 2024) | +0.0052 | [-0.0030, +0.0138] |
| track_a | emb_both_sage - sage_cites | age_2y (pub 2023) | -0.0019 | [-0.0070, +0.0031] |
| track_a | emb_title_sage - sage_cites | all | -0.0097 | [-0.0148, -0.0045] |
| track_a | emb_title_sage - sage_cites | age_1y (pub 2024) | -0.0227 | [-0.0337, -0.0116] |
| track_a | emb_title_sage - sage_cites | age_2y (pub 2023) | -0.0052 | [-0.0107, +0.0002] |
| track_a | gat_recency_alpha - gat_recency_control | all | +0.0028 | [+0.0024, +0.0032] |
| track_a | gat_recency_alpha - gat_recency_control | age_1y (pub 2024) | +0.0042 | [+0.0033, +0.0050] |
| track_a | gat_recency_alpha - gat_recency_control | age_2y (pub 2023) | +0.0026 | [+0.0021, +0.0032] |
| track_a | gat_recency_t2v - gat_recency_control | all | -0.0145 | [-0.0173, -0.0116] |
| track_a | gat_recency_t2v - gat_recency_control | age_1y (pub 2024) | -0.0308 | [-0.0369, -0.0249] |
| track_a | gat_recency_t2v - gat_recency_control | age_2y (pub 2023) | -0.0029 | [-0.0077, +0.0017] |
| track_a | gat_recency_control - sage_cites | all | -0.0127 | [-0.0191, -0.0064] |
| track_a | gat_recency_control - sage_cites | age_1y (pub 2024) | -0.0282 | [-0.0415, -0.0153] |
| track_a | gat_recency_control - sage_cites | age_2y (pub 2023) | -0.0116 | [-0.0177, -0.0051] |
| track_a_mature | lag_lightgbm - stage1_single_clean | all | +0.0163 | [+0.0068, +0.0262] |
| track_a_mature | sage_cites - stage1_single_clean | all | +0.0007 | [-0.0061, +0.0076] |
| track_a_mature | stage1_pooled - stage1_single_clean | all | -0.0160 | [-0.0230, -0.0090] |
| track_a_mature | stage1_concat - stage1_single_clean | all | -0.0108 | [-0.0187, -0.0029] |
| track_a_mature | stage3_recency - stage1_single_clean | all | +0.0039 | [-0.0029, +0.0112] |
| track_a_mature | gcn - stage1_single_clean | all | -0.0339 | [-0.0467, -0.0208] |
| track_a_mature | stage2a_single - stage1_single_clean | all | +0.0016 | [-0.0074, +0.0102] |
| track_a_mature | stage2a_sage_cites - sage_cites | all | +0.0035 | [-0.0018, +0.0092] |
| track_a_mature | gat - sage_cites | all | -0.0214 | [-0.0318, -0.0113] |
| track_a_mature | gat - gcn | all | +0.0131 | [+0.0029, +0.0237] |
| track_a_mature | tabemb_keyword - lag_lightgbm | all | -0.0010 | [-0.0069, +0.0048] |
| track_a_mature | tabemb_trajectory - lag_lightgbm | all | -0.0013 | [-0.0062, +0.0036] |
| track_a_mature | tabemb_both - lag_lightgbm | all | +0.0009 | [-0.0051, +0.0066] |
| track_a_mature | tabemb_title_abs - lag_lightgbm | all | -0.0050 | [-0.0125, +0.0020] |
| track_a_mature | emb_kw_sage - sage_cites | all | +0.0043 | [-0.0015, +0.0104] |
| track_a_mature | emb_traj_sage - sage_cites | all | +0.0025 | [-0.0031, +0.0088] |
| track_a_mature | emb_both_sage - sage_cites | all | +0.0034 | [-0.0046, +0.0114] |
| track_a_mature | emb_title_sage - sage_cites | all | +0.0064 | [+0.0002, +0.0125] |
| track_a_mature | gat_recency_alpha - gat_recency_control | all | -0.0002 | [-0.0012, +0.0010] |
| track_a_mature | gat_recency_t2v - gat_recency_control | all | -0.0040 | [-0.0114, +0.0031] |
| track_a_mature | gat_recency_control - sage_cites | all | +0.0001 | [-0.0070, +0.0073] |

## Five-seed paired tests (GROUND_RULES (o): improved / worse / no difference)

Total comparisons in this table: **47** (37 primary, 10 exploratory). Noise floor from same-device zero-column controls: **≈ 0.01 AUC** (Same-device CUDA ladder (seeds 0–2): parent seed std ≈ 0.01 AUC; zero/noise-control mean shifts vs parent ~0.006, inside that floor.)

| cohort | stage | parent | role | metric | delta | outcome |
|---|---|---|---|---|---|---|
| track_a | stage1_pooled | stage1_single_clean | primary | auc | -0.0256 ± 0.0076 | worse |
| track_a | stage1_concat | stage1_single_clean | primary | auc | -0.0232 ± 0.0382 | no difference |
| track_a | stage3_recency | stage1_single_clean | primary | auc | +0.0097 ± 0.0130 | no difference |
| track_a | gcn | stage1_single_clean | primary | auc | -0.0304 ± 0.0119 | worse |
| track_a | sage_cites | stage1_single_clean | primary | auc | +0.0134 ± 0.0065 | improved |
| track_a | stage2a_degree | lag_lightgbm | exploratory | auc | -0.0017 ± 0.0028 | no difference |
| track_a | stage2a_single | stage1_single_clean | primary | auc | -0.0050 ± 0.0115 | no difference |
| track_a | stage2a_sage_cites | stage1_sage_cites | primary | auc | -0.0043 ± 0.0100 | no difference |
| track_a | gat | stage1_sage_cites | primary | auc | -0.0850 ± 0.0186 | worse |
| track_a | gat | gcn | primary | auc | -0.0412 ± 0.0182 | worse |
| track_a | tabemb_keyword | lag_lightgbm | exploratory | auc | -0.0012 ± 0.0031 | no difference |
| track_a | tabemb_trajectory | lag_lightgbm | exploratory | auc | -0.0001 ± 0.0042 | no difference |
| track_a | tabemb_both | lag_lightgbm | exploratory | auc | +0.0007 ± 0.0038 | no difference |
| track_a | tabemb_title_abs | lag_lightgbm | primary | auc | +0.0061 ± 0.0033 | improved |
| track_a | emb_kw_sage | stage1_sage_cites | primary | auc | -0.0184 ± 0.0118 | worse |
| track_a | emb_traj_sage | stage1_sage_cites | primary | auc | +0.0075 ± 0.0086 | no difference |
| track_a | emb_both_sage | stage1_sage_cites | primary | auc | +0.0020 ± 0.0070 | no difference |
| track_a | emb_title_sage | stage1_sage_cites | primary | auc | -0.0143 ± 0.0114 | worse |
| track_a | gat_recency_alpha | stage1_gat_recency_control | primary | auc | +0.0008 ± 0.0015 | no difference |
| track_a | gat_recency_t2v | stage1_gat_recency_control | primary | auc | -0.0071 ± 0.0106 | no difference |
| track_a | gat_recency_control | stage1_sage_cites | exploratory | auc | -0.0089 ± 0.0137 | no difference |
| track_a_mature | lag_lightgbm | stage1_single_clean | exploratory | auc | +0.0152 ± 0.0038 | improved |
| track_a_mature | sage_cites | stage1_single_clean_mature | primary | auc | +0.0006 ± 0.0056 | no difference |
| track_a_mature | stage1_pooled | stage1_single_clean_mature | primary | auc | -0.0191 ± 0.0070 | worse |
| track_a_mature | stage1_concat | stage1_single_clean_mature | primary | auc | +0.0010 ± 0.0079 | no difference |
| track_a_mature | stage3_recency | stage1_single_clean_mature | primary | auc | +0.0001 ± 0.0036 | no difference |
| track_a_mature | gcn | stage1_single_clean_mature | primary | auc | -0.0316 ± 0.0036 | worse |
| track_a_mature | stage2a_single | stage1_single_clean_mature | primary | auc | +0.0019 ± 0.0050 | no difference |
| track_a_mature | stage2a_sage_cites | stage1_sage_cites_mature | primary | auc | +0.0035 ± 0.0062 | no difference |
| track_a_mature | gat | stage1_sage_cites_mature | primary | auc | -0.0284 ± 0.0065 | worse |
| track_a_mature | gat | gcn | primary | auc | +0.0038 ± 0.0094 | no difference |
| track_a_mature | tabemb_keyword | lag_lightgbm | exploratory | auc | +0.0008 ± 0.0010 | no difference |
| track_a_mature | tabemb_trajectory | lag_lightgbm | exploratory | auc | +0.0015 ± 0.0027 | no difference |
| track_a_mature | tabemb_both | lag_lightgbm | exploratory | auc | +0.0017 ± 0.0006 | improved |
| track_a_mature | tabemb_title_abs | lag_lightgbm | primary | auc | -0.0021 ± 0.0021 | worse |
| track_a_mature | emb_kw_sage | stage1_sage_cites_mature | primary | auc | +0.0035 ± 0.0057 | no difference |
| track_a_mature | emb_traj_sage | stage1_sage_cites_mature | primary | auc | +0.0035 ± 0.0069 | no difference |
| track_a_mature | emb_both_sage | stage1_sage_cites_mature | primary | auc | +0.0005 ± 0.0052 | no difference |
| track_a_mature | emb_title_sage | stage1_sage_cites_mature | primary | auc | +0.0061 ± 0.0057 | improved |
| track_a_mature | gat_recency_alpha | stage1_gat_recency_control_mature | primary | auc | -0.0012 ± 0.0017 | no difference |
| track_a_mature | gat_recency_t2v | stage1_gat_recency_control_mature | primary | auc | -0.0017 ± 0.0113 | no difference |
| track_a_mature | gat_recency_control | stage1_sage_cites_mature | exploratory | auc | -0.0019 ± 0.0107 | no difference |
| track_b | stage4_gnn | lag_lightgbm_multi | primary | rmsle | -0.0368 ± 0.0093 | worse |
| track_b | stage4_gnn_pooled | lag_lightgbm_multi | primary | rmsle | -0.0454 ± 0.0068 | worse |

## Track B (Stage 4; eval pub 2018–2019 at origin 2019; Y1–Y5; primary RMSLE)

Separate cohort from Track A. Parent = multi-output lag LightGBM. GNN predicts log1p counts with MSE; checkpoints on the tuning slice.

| model | seeds | overall RMSLE | overall MALE | paired vs parent (RMSLE) |
|---|---:|---|---|---|
| lag_lightgbm_multi | 5 | 0.7418 ± 0.0002 | 0.5985 ± 0.0002 | parent |
| stage4_gnn | 5 | 0.7786 ± 0.0091 | 0.6262 ± 0.0066 | -0.0368 ± 0.0093 (worse) |
| stage4_gnn_pooled | 5 | 0.7872 ± 0.0066 | 0.6323 ± 0.0049 | -0.0454 ± 0.0068 (worse) |

Track A Y1 (existing `sage_cites`, separate cohort — origin 2024 / label 2025): AUC 0.7285 ± 0.0049, RMSLE 0.5313 ± 0.0062, MALE 0.3304 ± 0.0065.

Details: `docs/results/stage4_baselines.md`, `docs/results/stage4_gnn.md`.

## Descoped

- **keyword clustering.** Plan: starts only after a recorded Stage 3 AUC lift. Stage 3 AUC was not accepted (+0.0097 ± 0.0130 on Track A). A tabular MiniLM+KMeans probe did run separately.

- **recency attention (hetero / author edges).** Hetero/author-edge learned recency stays descoped. A paper–paper root-skip GATv2 with alpha bias and Time2Vec did run (docs/results/recency_gat.md); primary tests vs control were no difference.

