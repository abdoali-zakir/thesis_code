# Lag LightGBM baseline (Track A, origin 2024, label 2025)

Config `configs/cdchgn_style/lag_lightgbm.yaml`. Train 74,872 papers (pub <= 2022), val 12,885 (pub in [2023, 2024]). Seeds [0, 1, 2, 3, 4]. Primary metric AUC. Values are mean ± std over seeds.

Leakage check: lag matrices identical after deleting every timeline year > origin (train True, val True). Val rows missing at T-1 (published 2024): 6897; val rows with undefined ratio: 10029.

corr(citation_count_by_2024, lag_count_T) on val: age_1y (pub 2024) 0.946, age_2y (pub 2023) 0.931, all 0.942

### Lag LightGBM (tabular + lags)

| stratum | n | auc | f1_at_0.5 | mae | rmsle | male |
|---|---:|---:|---:|---:|---:|---:|
| all | 12885 | 0.7330 ± 0.0036 | 0.6161 ± 0.0025 | 0.6787 ± 0.0071 | 0.5198 ± 0.0027 | 0.3423 ± 0.0041 |
| age_1y (pub 2024) | 6897 | 0.7149 ± 0.0056 | 0.5268 ± 0.0095 | 0.5433 ± 0.0069 | 0.4816 ± 0.0027 | 0.2783 ± 0.0041 |
| age_2y (pub 2023) | 5988 | 0.7383 ± 0.0026 | 0.6692 ± 0.0015 | 0.8346 ± 0.0087 | 0.5605 ± 0.0038 | 0.4161 ± 0.0048 |

### Ablation: same seeds, tabular only (no lag block)

| stratum | n | auc | f1_at_0.5 | mae | rmsle | male |
|---|---:|---:|---:|---:|---:|---:|
| all | 12885 | 0.7324 ± 0.0050 | 0.6093 ± 0.0108 | 0.6656 ± 0.0101 | 0.5146 ± 0.0030 | 0.3324 ± 0.0059 |
| age_1y (pub 2024) | 6897 | 0.7156 ± 0.0113 | 0.5075 ± 0.0274 | 0.5402 ± 0.0072 | 0.4849 ± 0.0063 | 0.2738 ± 0.0046 |
| age_2y (pub 2023) | 5988 | 0.7351 ± 0.0017 | 0.6684 ± 0.0023 | 0.8100 ± 0.0189 | 0.5469 ± 0.0062 | 0.3998 ± 0.0113 |

Paired AUC delta (lag minus no-lag) over seeds: all +0.0006 ± 0.0068 (accept if mean > std: False); age_1y (pub 2024) -0.0006 ± 0.0144; age_2y (pub 2023) +0.0032 ± 0.0027

### Thesis B reference on the same ids: baseline_stageBC (single run)

| stratum | n | auc | f1_at_0.5 | mae | rmsle | male |
|---|---:|---:|---:|---:|---:|---:|
| all | 12885 | 0.7270 | 0.6161 | 0.6969 | 0.5245 | 0.3517 |
| age_1y (pub 2024) | 6897 | 0.7066 | 0.5380 | 0.5609 | 0.4871 | 0.2867 |
| age_2y (pub 2023) | 5988 | 0.7314 | 0.6639 | 0.8535 | 0.5646 | 0.4265 |

### Thesis B reference on the same ids: gnn (single run)

| stratum | n | auc | f1_at_0.5 | mae | rmsle | male |
|---|---:|---:|---:|---:|---:|---:|
| all | 12885 | 0.7263 | 0.6206 | 0.6895 | 0.5118 | 0.3520 |
| age_1y (pub 2024) | 6897 | 0.7096 | 0.5581 | 0.5951 | 0.4909 | 0.3128 |
| age_2y (pub 2023) | 5988 | 0.7249 | 0.6682 | 0.7983 | 0.5349 | 0.3971 |

### Classifier feature importance (mean split count over seeds)

| feature | importance |
|---|---:|
| citation_count_by_2024 | 1404.2 |
| paper_age_years | 858.6 |
| num_references_this_paper_makes | 799.0 |
| lag_ratio | 611.0 |
| num_authors | 520.0 |
| lag_count_T | 465.8 |
| lag_count_Tm1 | 424.8 |
| expected_growth_for_age | 386.2 |
| venue__european journal of operational research | 148.0 |
| venue__applied mathematics and computation | 102.2 |
| venue__neurocomputing | 101.0 |
| venue__expert systems with applications | 92.2 |
| venue__information sciences | 84.6 |
| lag_ratio_missing | 2.4 |
| lag_tm1_missing | 0.0 |
