# Stage 2a tabular probe (snapshot 2024, CPU)

Parent = lag LightGBM rebuilt from snapshot tensors. Seeds [0, 1, 2, 3, 4]. Primary metric AUC; accept a child if mean paired delta > std of the five paired deltas.

## Correlation gate (vs citation count through T)

| feature | all | val | val age_1y | val age_2y |
|---|---:|---:|---:|---:|
| core_in_deg_T | +0.821 | +0.611 | +0.335 | +0.699 |
| core_in_deg_over_count | -0.096 | -0.045 | -0.035 | -0.087 |
| auth_n_papers_mean | +0.105 | +0.069 | +0.024 | +0.091 |
| auth_n_papers_max | +0.097 | +0.063 | +0.025 | +0.093 |
| auth_cites_mean | +0.218 | +0.093 | +0.043 | +0.124 |
| auth_cites_max | +0.182 | +0.092 | +0.050 | +0.127 |
| auth_core_indeg_mean | +0.155 | +0.072 | +0.035 | +0.092 |
| auth_n_coauthors_mean | +0.132 | +0.090 | +0.027 | +0.139 |

Features above the 0.9 gate (|corr| on all papers): none.


### parent_lag

| stratum | n | auc | f1_at_0.5 | mae | rmsle | male |
|---|---:|---:|---:|---:|---:|---:|
| all | 12885 | 0.7330 ± 0.0036 | 0.6161 ± 0.0025 | 0.6787 ± 0.0071 | 0.5198 ± 0.0027 | 0.3423 ± 0.0041 |
| age_1y (pub 2024) | 6897 | 0.7149 ± 0.0056 | 0.5268 ± 0.0095 | 0.5433 ± 0.0069 | 0.4816 ± 0.0027 | 0.2783 ± 0.0041 |
| age_2y (pub 2023) | 5988 | 0.7383 ± 0.0026 | 0.6692 ± 0.0015 | 0.8346 ± 0.0087 | 0.5605 ± 0.0038 | 0.4161 ± 0.0048 |

### degree

| stratum | n | auc | f1_at_0.5 | mae | rmsle | male |
|---|---:|---:|---:|---:|---:|---:|
| all | 12885 | 0.7313 ± 0.0013 | 0.6098 ± 0.0056 | 0.6628 ± 0.0089 | 0.5152 ± 0.0027 | 0.3331 ± 0.0051 |
| age_1y (pub 2024) | 6897 | 0.7132 ± 0.0023 | 0.5095 ± 0.0166 | 0.5304 ± 0.0046 | 0.4800 ± 0.0023 | 0.2704 ± 0.0027 |
| age_2y (pub 2023) | 5988 | 0.7361 ± 0.0014 | 0.6672 ± 0.0010 | 0.8152 ± 0.0142 | 0.5530 ± 0.0055 | 0.4054 ± 0.0083 |

### author

| stratum | n | auc | f1_at_0.5 | mae | rmsle | male |
|---|---:|---:|---:|---:|---:|---:|
| all | 12885 | 0.7294 ± 0.0046 | 0.6041 ± 0.0044 | 0.6607 ± 0.0078 | 0.5171 ± 0.0031 | 0.3320 ± 0.0046 |
| age_1y (pub 2024) | 6897 | 0.7146 ± 0.0072 | 0.4950 ± 0.0109 | 0.5317 ± 0.0054 | 0.4841 ± 0.0025 | 0.2715 ± 0.0033 |
| age_2y (pub 2023) | 5988 | 0.7314 ± 0.0031 | 0.6663 ± 0.0037 | 0.8093 ± 0.0118 | 0.5526 ± 0.0049 | 0.4016 ± 0.0070 |

### degree_author

| stratum | n | auc | f1_at_0.5 | mae | rmsle | male |
|---|---:|---:|---:|---:|---:|---:|
| all | 12885 | 0.7302 ± 0.0033 | 0.6114 ± 0.0020 | 0.6685 ± 0.0037 | 0.5178 ± 0.0015 | 0.3364 ± 0.0021 |
| age_1y (pub 2024) | 6897 | 0.7133 ± 0.0076 | 0.5121 ± 0.0057 | 0.5365 ± 0.0029 | 0.4824 ± 0.0022 | 0.2738 ± 0.0018 |
| age_2y (pub 2023) | 5988 | 0.7338 ± 0.0023 | 0.6688 ± 0.0020 | 0.8205 ± 0.0062 | 0.5558 ± 0.0026 | 0.4086 ± 0.0036 |

## Paired deltas vs parent_lag (child minus parent)

| child | stratum/metric | mean delta | std | per seed | accept |
|---|---|---:|---:|---|---|
| degree | all/auc | -0.0017 | 0.0028 | -0.0031, -0.0037, -0.0043, +0.0017, +0.0008 | no |
| degree | all/rmsle | -0.0046 | 0.0020 | -0.0025, -0.0035, -0.0075, -0.0036, -0.0057 | YES |
| degree | age_1y (pub 2024)/auc | -0.0017 | 0.0045 | -0.0021, -0.0046, -0.0074, +0.0035, +0.0019 | no |
| degree | age_1y (pub 2024)/rmsle | -0.0017 | 0.0039 | -0.0007, +0.0043, -0.0021, -0.0035, -0.0064 | no |
| degree | age_2y (pub 2023)/auc | -0.0021 | 0.0018 | -0.0039, -0.0026, -0.0030, +0.0008, -0.0018 | no |
| degree | age_2y (pub 2023)/rmsle | -0.0075 | 0.0043 | -0.0043, -0.0114, -0.0128, -0.0038, -0.0050 | YES |
| author | all/auc | -0.0036 | 0.0051 | -0.0076, -0.0074, -0.0046, -0.0033, +0.0048 | no |
| author | all/rmsle | -0.0027 | 0.0046 | +0.0011, +0.0026, -0.0090, -0.0038, -0.0042 | no |
| author | age_1y (pub 2024)/auc | -0.0004 | 0.0074 | -0.0072, -0.0047, -0.0030, +0.0014, +0.0116 | no |
| author | age_1y (pub 2024)/rmsle | +0.0025 | 0.0046 | +0.0064, +0.0080, +0.0012, -0.0028, -0.0005 | no |
| author | age_2y (pub 2023)/auc | -0.0069 | 0.0034 | -0.0101, -0.0103, -0.0049, -0.0069, -0.0023 | no |
| author | age_2y (pub 2023)/rmsle | -0.0078 | 0.0067 | -0.0042, -0.0027, -0.0193, -0.0049, -0.0080 | YES |
| degree_author | all/auc | -0.0028 | 0.0012 | -0.0040, -0.0044, -0.0017, -0.0023, -0.0018 | no |
| degree_author | all/rmsle | -0.0019 | 0.0018 | -0.0018, +0.0012, -0.0029, -0.0030, -0.0032 | YES |
| degree_author | age_1y (pub 2024)/auc | -0.0017 | 0.0028 | +0.0000, -0.0038, +0.0005, -0.0056, +0.0005 | no |
| degree_author | age_1y (pub 2024)/rmsle | +0.0008 | 0.0035 | -0.0011, +0.0063, +0.0019, -0.0007, -0.0026 | no |
| degree_author | age_2y (pub 2023)/auc | -0.0045 | 0.0032 | -0.0081, -0.0057, -0.0029, +0.0002, -0.0061 | no |
| degree_author | age_2y (pub 2023)/rmsle | -0.0046 | 0.0019 | -0.0025, -0.0039, -0.0076, -0.0054, -0.0038 | YES |

## Classifier feature importance, degree_author (mean split count)

| feature | importance |
|---|---:|
| citation_count_through_T | 583.2 |
| core_in_deg_over_count | 533.2 |
| auth_n_coauthors_mean | 524.6 |
| paper_age_years | 479.4 |
| auth_cites_mean | 447.0 |
| auth_cites_max | 431.4 |
| auth_core_indeg_mean | 419.0 |
| auth_n_papers_mean | 417.6 |
| num_references_this_paper_makes | 323.2 |
| lag_ratio | 312.4 |
| lag_count_T | 270.6 |
| auth_n_papers_max | 258.0 |
| lag_count_Tm1 | 232.0 |
| core_in_deg_T | 198.4 |
| expected_growth_for_age | 173.8 |
| num_authors | 158.6 |
| venue__european journal of operational research | 75.8 |
| venue__applied mathematics and computation | 46.4 |
| venue__neurocomputing | 41.2 |
| venue__information sciences | 36.8 |
| venue__expert systems with applications | 36.0 |
| lag_ratio_missing | 1.2 |
| core_in_deg_ratio_missing | 0.2 |
| lag_tm1_missing | 0.0 |

## Decision

Accepted on all-ages AUC: none. Degree centrality is recorded as a null at the tabular level; Stage 2a in the GNN is not run on this evidence.
