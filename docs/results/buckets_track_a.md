# Track A temporal buckets (origin 2024, history through 2024 only)

Rules in order: early_bloomer, late_bloomer, sudden, steady; zero-history papers kept separate. age_1y = published 2024, age_2y = published 2023. Predictions clipped at 0. See scripts/temporal/buckets.py for definitions.

Slice families (slice 2): actual-2025-growth tier is outcome-conditioned (it splits on the label) and is a diagnostic only; cites_2024 is history (calendar-2024 citations, zero vs non-zero); the acceleration tercile is for age-2 papers only, on cites_2024 minus cites_2023, with edges reported per table.

Where a CSV has one row per seed, MAE and RMSLE are the mean ± std across seeds (n is the paper count of one seed). A single shipped run (Thesis B, or a model with only seed 0 saved) has no ±.


**Skipped (no usable predictions on disk):**

- lag_lightgbm_leaves15_lr0p05 (metrics only under models/cdchgn_style/sensitivity/; no predictions CSV)


## baseline_stageBC

CSV `models/predictions_vs_actual.csv`, column `predicted_growth_stageC`.

| age stratum | bucket | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 1 | 0.9770 | 0.6059 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 1 | 0.8033 | 0.5943 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 1 | 1.7447 | 0.6821 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 1 | 1.3869 | 0.8628 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 1 | 0.2747 | 0.3825 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 1 | 0.5609 | 0.4871 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 1 | 0.9774 | 0.5971 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 1 | 1.3939 | 0.8816 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 1 | 0.9226 | 0.6665 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 1 | 0.2544 | 0.3602 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 1 | 0.8535 | 0.5646 | 0.861 |
| all ages | early_bloomer | 7610 | 1 | 0.9773 | 0.6002 | 1.044 |
| all ages | late_bloomer | 91 | 1 | 0.8033 | 0.5943 | 0.593 |
| all ages | sudden | 13 | 1 | 1.5828 | 0.7805 | 0.846 |
| all ages | steady | 64 | 1 | 1.0387 | 0.7206 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 1 | 0.2706 | 0.3781 | 0.237 |
| all ages | all buckets | 12885 | 1 | 0.6969 | 0.5245 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 1 | 0.2153 | 0.3347 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 1 | 0.6951 | 0.5415 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 1 | 1.7753 | 0.8470 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 1 | 6.5849 | 1.2947 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 1 | 0.7503 | 0.6330 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 1 | 0.5262 | 0.3726 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 1 | 1.2585 | 0.5254 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 1 | 5.3751 | 0.9615 | 7.976 |
| all ages | growth 0 | 7914 | 1 | 0.4368 | 0.4812 | 0.000 |
| all ages | growth 1 | 2822 | 1 | 0.6054 | 0.4596 | 1.000 |
| all ages | growth 2-5 | 2007 | 1 | 1.4841 | 0.6846 | 2.625 |
| all ages | growth 6+ | 142 | 1 | 5.8863 | 1.1145 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 1 | 0.2777 | 0.3846 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 1 | 0.9802 | 0.6080 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 1 | 0.3207 | 0.4014 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 1 | 1.0030 | 0.6025 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 1 | 0.2881 | 0.3887 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 1 | 0.9945 | 0.6045 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 1 | 0.5560 | 0.4983 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 1 | 0.7932 | 0.5921 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 1 | 1.2205 | 0.6002 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## gnn

CSV `models/gnn_predictions_vs_actual.csv`, column `predicted_growth_gnn`.

| age stratum | bucket | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 1 | 0.9716 | 0.5867 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 1 | 0.6831 | 0.5283 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 1 | 0.7026 | 0.4011 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 1 | 0.8174 | 0.6154 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 1 | 0.3427 | 0.4139 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 1 | 0.5951 | 0.4909 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 1 | 0.9215 | 0.5679 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 1 | 1.0986 | 0.7382 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 1 | 0.5100 | 0.4734 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 1 | 0.2204 | 0.3370 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 1 | 0.7983 | 0.5349 | 0.861 |
| all ages | early_bloomer | 7610 | 1 | 0.9393 | 0.5746 | 1.044 |
| all ages | late_bloomer | 91 | 1 | 0.6831 | 0.5283 | 0.593 |
| all ages | sudden | 13 | 1 | 0.8854 | 0.5815 | 0.846 |
| all ages | steady | 64 | 1 | 0.5869 | 0.5126 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 1 | 0.3181 | 0.3996 | 0.237 |
| all ages | all buckets | 12885 | 1 | 0.6895 | 0.5118 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 1 | 0.3051 | 0.3826 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 1 | 0.5267 | 0.4624 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 1 | 1.8078 | 0.8214 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 1 | 6.8097 | 1.3486 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 1 | 0.6195 | 0.5627 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 1 | 0.4603 | 0.3701 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 1 | 1.4002 | 0.5798 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 1 | 5.8185 | 1.0513 | 7.976 |
| all ages | growth 0 | 7914 | 1 | 0.4352 | 0.4656 | 0.000 |
| all ages | growth 1 | 2822 | 1 | 0.4914 | 0.4159 | 1.000 |
| all ages | growth 2-5 | 2007 | 1 | 1.5781 | 0.6957 | 2.625 |
| all ages | growth 6+ | 142 | 1 | 6.2373 | 1.1860 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 1 | 0.3437 | 0.4142 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 1 | 0.9673 | 0.5863 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 1 | 0.3054 | 0.3900 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 1 | 0.9366 | 0.5690 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 1 | 0.3344 | 0.4085 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 1 | 0.9480 | 0.5755 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 1 | 0.4998 | 0.4665 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 1 | 0.7120 | 0.5503 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 1 | 1.1918 | 0.5834 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## lag_lightgbm

CSV `models/cdchgn_style/lag_lightgbm_predictions_all_seeds.csv`, column `predicted_growth_lag`.

| age stratum | bucket | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 5 | 0.9640 ± 0.0082 | 0.6075 ± 0.0030 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 5 | 0.6155 ± 0.0251 | 0.5296 ± 0.0126 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 5 | 0.9470 ± 0.0419 | 0.5300 ± 0.0162 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 5 | 0.6706 ± 0.0756 | 0.5357 ± 0.0393 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 5 | 0.2620 ± 0.0063 | 0.3740 ± 0.0034 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 5 | 0.5433 ± 0.0069 | 0.4816 ± 0.0027 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 5 | 0.9636 ± 0.0090 | 0.5960 ± 0.0037 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 5 | 1.1543 ± 0.0099 | 0.7740 ± 0.0036 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 5 | 0.5861 ± 0.0259 | 0.5414 ± 0.0104 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 5 | 0.2277 ± 0.0098 | 0.3414 ± 0.0075 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 5 | 0.8346 ± 0.0087 | 0.5605 ± 0.0038 | 0.861 |
| all ages | early_bloomer | 7610 | 5 | 0.9637 ± 0.0081 | 0.6001 ± 0.0027 | 1.044 |
| all ages | late_bloomer | 91 | 5 | 0.6155 ± 0.0251 | 0.5296 ± 0.0126 | 0.593 |
| all ages | sudden | 13 | 5 | 1.0427 ± 0.0264 | 0.6541 ± 0.0089 | 0.846 |
| all ages | steady | 64 | 5 | 0.6073 ± 0.0188 | 0.5403 ± 0.0091 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 5 | 0.2551 ± 0.0069 | 0.3676 ± 0.0040 | 0.237 |
| all ages | all buckets | 12885 | 5 | 0.6787 ± 0.0071 | 0.5198 ± 0.0027 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 5 | 0.1845 ± 0.0172 | 0.3102 ± 0.0143 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 5 | 0.7374 ± 0.0168 | 0.5591 ± 0.0094 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 5 | 1.7579 ± 0.0236 | 0.8587 ± 0.0145 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 5 | 6.2742 ± 0.0359 | 1.2465 ± 0.0135 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 5 | 0.7383 ± 0.0188 | 0.6324 ± 0.0086 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 5 | 0.5961 ± 0.0040 | 0.4006 ± 0.0024 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 5 | 1.1587 ± 0.0111 | 0.4952 ± 0.0057 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 5 | 4.5729 ± 0.0265 | 0.8019 ± 0.0076 | 7.976 |
| all ages | growth 0 | 7914 | 5 | 0.4137 ± 0.0171 | 0.4712 ± 0.0099 | 0.000 |
| all ages | growth 1 | 2822 | 5 | 0.6624 ± 0.0071 | 0.4814 ± 0.0059 | 1.000 |
| all ages | growth 2-5 | 2007 | 5 | 1.4202 ± 0.0142 | 0.6783 ± 0.0098 | 2.625 |
| all ages | growth 6+ | 142 | 5 | 5.2918 ± 0.0234 | 1.0138 ± 0.0088 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 5 | 0.2631 ± 0.0064 | 0.3748 ± 0.0034 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 5 | 0.9583 ± 0.0079 | 0.6062 ± 0.0027 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 5 | 0.2868 ± 0.0090 | 0.3794 ± 0.0059 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 5 | 0.9883 ± 0.0093 | 0.6015 ± 0.0038 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 5 | 0.2689 ± 0.0069 | 0.3760 ± 0.0039 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 5 | 0.9771 ± 0.0081 | 0.6033 ± 0.0026 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 5 | 0.5151 ± 0.0106 | 0.4773 ± 0.0055 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 5 | 0.7699 ± 0.0148 | 0.5826 ± 0.0064 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 5 | 1.2287 ± 0.0057 | 0.6150 ± 0.0031 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## lag_lightgbm_nolag

CSV `models/cdchgn_style/lag_lightgbm_nolag_predictions_all_seeds.csv`, column `predicted_growth_nolag`.

| age stratum | bucket | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 5 | 0.9623 ± 0.0079 | 0.6154 ± 0.0096 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 5 | 0.7143 ± 0.0745 | 0.5674 ± 0.0323 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 5 | 1.5406 ± 0.0714 | 0.6536 ± 0.0119 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 5 | 1.3432 ± 0.0636 | 0.8498 ± 0.0213 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 5 | 0.2519 ± 0.0083 | 0.3685 ± 0.0047 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 5 | 0.5402 ± 0.0072 | 0.4849 ± 0.0063 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 5 | 0.9317 ± 0.0222 | 0.5796 ± 0.0067 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 5 | 1.3505 ± 0.0164 | 0.8619 ± 0.0067 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 5 | 0.8574 ± 0.0582 | 0.6435 ± 0.0232 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 5 | 0.2228 ± 0.0087 | 0.3385 ± 0.0058 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 5 | 0.8100 ± 0.0189 | 0.5469 ± 0.0062 | 0.861 |
| all ages | early_bloomer | 7610 | 5 | 0.9425 ± 0.0159 | 0.5926 ± 0.0026 | 1.044 |
| all ages | late_bloomer | 91 | 5 | 0.7143 ± 0.0745 | 0.5674 ± 0.0323 | 0.593 |
| all ages | sudden | 13 | 5 | 1.4529 ± 0.0424 | 0.7569 ± 0.0086 | 0.846 |
| all ages | steady | 64 | 5 | 0.9788 ± 0.0553 | 0.7008 ± 0.0205 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 5 | 0.2461 ± 0.0080 | 0.3627 ± 0.0047 | 0.237 |
| all ages | all buckets | 12885 | 5 | 0.6656 ± 0.0101 | 0.5146 ± 0.0030 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 5 | 0.1468 ± 0.0228 | 0.2766 ± 0.0209 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 5 | 0.7610 ± 0.0317 | 0.5757 ± 0.0165 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 5 | 1.8667 ± 0.0574 | 0.9029 ± 0.0325 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 5 | 6.7133 ± 0.0686 | 1.3642 ± 0.0399 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 5 | 0.6370 ± 0.0592 | 0.5828 ± 0.0273 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 5 | 0.5576 ± 0.0162 | 0.4070 ± 0.0173 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 5 | 1.3066 ± 0.0461 | 0.5544 ± 0.0328 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 5 | 5.4873 ± 0.0792 | 0.9815 ± 0.0183 | 7.976 |
| all ages | growth 0 | 7914 | 5 | 0.3497 ± 0.0372 | 0.4307 ± 0.0228 | 0.000 |
| all ages | growth 1 | 2822 | 5 | 0.6530 ± 0.0235 | 0.4933 ± 0.0166 | 1.000 |
| all ages | growth 2-5 | 2007 | 5 | 1.5511 ± 0.0509 | 0.7274 ± 0.0316 | 2.625 |
| all ages | growth 6+ | 142 | 5 | 6.0053 ± 0.0728 | 1.1587 ± 0.0276 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 5 | 0.2542 ± 0.0081 | 0.3701 ± 0.0046 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 5 | 0.9637 ± 0.0095 | 0.6168 ± 0.0088 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 5 | 0.2777 ± 0.0124 | 0.3753 ± 0.0079 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 5 | 0.9594 ± 0.0216 | 0.5860 ± 0.0062 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 5 | 0.2598 ± 0.0075 | 0.3714 ± 0.0044 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 5 | 0.9610 ± 0.0159 | 0.5977 ± 0.0026 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 5 | 0.5035 ± 0.0243 | 0.4732 ± 0.0108 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 5 | 0.7202 ± 0.0312 | 0.5651 ± 0.0089 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 5 | 1.2154 ± 0.0030 | 0.5972 ± 0.0016 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## stage2a_probe_degree

CSV `models/cdchgn_style/stage2a_probe_degree_predictions_all_seeds.csv`, column `predicted_growth`.

| age stratum | bucket | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 5 | 0.9531 ± 0.0085 | 0.6115 ± 0.0045 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 5 | 0.6213 ± 0.0363 | 0.5374 ± 0.0165 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 5 | 0.9819 ± 0.0392 | 0.5380 ± 0.0130 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 5 | 0.6706 ± 0.0417 | 0.5344 ± 0.0222 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 5 | 0.2472 ± 0.0032 | 0.3656 ± 0.0017 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 5 | 0.5304 ± 0.0046 | 0.4800 ± 0.0023 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 5 | 0.9415 ± 0.0161 | 0.5881 ± 0.0058 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 5 | 1.1464 ± 0.0114 | 0.7701 ± 0.0072 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 5 | 0.5832 ± 0.0686 | 0.5373 ± 0.0340 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 5 | 0.2201 ± 0.0040 | 0.3364 ± 0.0027 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 5 | 0.8152 ± 0.0142 | 0.5530 ± 0.0055 | 0.861 |
| all ages | early_bloomer | 7610 | 5 | 0.9456 ± 0.0131 | 0.5965 ± 0.0032 | 1.044 |
| all ages | late_bloomer | 91 | 5 | 0.6213 ± 0.0363 | 0.5374 ± 0.0165 | 0.593 |
| all ages | sudden | 13 | 5 | 1.0578 ± 0.0210 | 0.6555 ± 0.0063 | 0.846 |
| all ages | steady | 64 | 5 | 0.6051 ± 0.0588 | 0.5367 ± 0.0292 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 5 | 0.2417 ± 0.0033 | 0.3600 ± 0.0018 | 0.237 |
| all ages | all buckets | 12885 | 5 | 0.6628 ± 0.0089 | 0.5152 ± 0.0027 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 5 | 0.1441 ± 0.0184 | 0.2740 ± 0.0178 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 5 | 0.7675 ± 0.0254 | 0.5771 ± 0.0127 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 5 | 1.8204 ± 0.0308 | 0.8931 ± 0.0200 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 5 | 6.3293 ± 0.0391 | 1.2887 ± 0.0168 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 5 | 0.6858 ± 0.0386 | 0.6087 ± 0.0172 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 5 | 0.6106 ± 0.0168 | 0.4181 ± 0.0133 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 5 | 1.1912 ± 0.0198 | 0.5167 ± 0.0139 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 5 | 4.5395 ± 0.0570 | 0.7997 ± 0.0077 | 7.976 |
| all ages | growth 0 | 7914 | 5 | 0.3683 ± 0.0268 | 0.4443 ± 0.0161 | 0.000 |
| all ages | growth 1 | 2822 | 5 | 0.6842 ± 0.0206 | 0.4990 ± 0.0127 | 1.000 |
| all ages | growth 2-5 | 2007 | 5 | 1.4658 ± 0.0237 | 0.7061 ± 0.0162 | 2.625 |
| all ages | growth 6+ | 142 | 5 | 5.2958 ± 0.0477 | 1.0349 ± 0.0115 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 5 | 0.2484 ± 0.0031 | 0.3666 ± 0.0016 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 5 | 0.9481 ± 0.0090 | 0.6104 ± 0.0040 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 5 | 0.2787 ± 0.0060 | 0.3762 ± 0.0039 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 5 | 0.9657 ± 0.0173 | 0.5932 ± 0.0063 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 5 | 0.2557 ± 0.0030 | 0.3689 ± 0.0015 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 5 | 0.9592 ± 0.0139 | 0.5997 ± 0.0035 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 5 | 0.5052 ± 0.0114 | 0.4734 ± 0.0061 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 5 | 0.7360 ± 0.0279 | 0.5711 ± 0.0097 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 5 | 1.2137 ± 0.0073 | 0.6084 ± 0.0034 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## stage2a_probe_author

CSV `models/cdchgn_style/stage2a_probe_author_predictions_all_seeds.csv`, column `predicted_growth`.

| age stratum | bucket | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 5 | 0.9488 ± 0.0052 | 0.6164 ± 0.0043 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 5 | 0.5983 ± 0.0155 | 0.5309 ± 0.0132 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 5 | 0.9513 ± 0.0599 | 0.5489 ± 0.0227 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 5 | 0.6577 ± 0.0296 | 0.5281 ± 0.0141 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 5 | 0.2529 ± 0.0069 | 0.3696 ± 0.0043 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 5 | 0.5317 ± 0.0054 | 0.4841 ± 0.0025 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 5 | 0.9344 ± 0.0129 | 0.5877 ± 0.0051 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 5 | 1.2014 ± 0.0353 | 0.7992 ± 0.0132 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 5 | 0.5339 ± 0.0360 | 0.5149 ± 0.0162 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 5 | 0.2214 ± 0.0067 | 0.3376 ± 0.0050 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 5 | 0.8093 ± 0.0118 | 0.5526 ± 0.0049 | 0.861 |
| all ages | early_bloomer | 7610 | 5 | 0.9395 ± 0.0092 | 0.5981 ± 0.0033 | 1.044 |
| all ages | late_bloomer | 91 | 5 | 0.5983 ± 0.0155 | 0.5309 ± 0.0132 | 0.593 |
| all ages | sudden | 13 | 5 | 1.0668 ± 0.0452 | 0.6761 ± 0.0162 | 0.846 |
| all ages | steady | 64 | 5 | 0.5648 ± 0.0316 | 0.5182 ± 0.0145 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 5 | 0.2466 ± 0.0067 | 0.3634 ± 0.0043 | 0.237 |
| all ages | all buckets | 12885 | 5 | 0.6607 ± 0.0078 | 0.5171 ± 0.0031 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 5 | 0.1359 ± 0.0166 | 0.2666 ± 0.0166 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 5 | 0.7827 ± 0.0129 | 0.5838 ± 0.0080 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 5 | 1.8524 ± 0.0322 | 0.9160 ± 0.0169 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 5 | 6.3153 ± 0.0626 | 1.2873 ± 0.0285 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 5 | 0.6632 ± 0.0279 | 0.6003 ± 0.0126 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 5 | 0.6325 ± 0.0107 | 0.4305 ± 0.0069 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 5 | 1.2006 ± 0.0222 | 0.5290 ± 0.0144 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 5 | 4.4816 ± 0.0464 | 0.8060 ± 0.0189 | 7.976 |
| all ages | growth 0 | 7914 | 5 | 0.3542 ± 0.0204 | 0.4369 ± 0.0126 | 0.000 |
| all ages | growth 1 | 2822 | 5 | 0.7029 ± 0.0087 | 0.5082 ± 0.0066 | 1.000 |
| all ages | growth 2-5 | 2007 | 5 | 1.4851 ± 0.0264 | 0.7238 ± 0.0150 | 2.625 |
| all ages | growth 6+ | 142 | 5 | 5.2564 ± 0.0212 | 1.0372 ± 0.0142 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 5 | 0.2538 ± 0.0069 | 0.3703 ± 0.0043 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 5 | 0.9433 ± 0.0054 | 0.6151 ± 0.0044 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 5 | 0.2787 ± 0.0119 | 0.3751 ± 0.0085 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 5 | 0.9582 ± 0.0125 | 0.5930 ± 0.0049 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 5 | 0.2598 ± 0.0078 | 0.3715 ± 0.0052 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 5 | 0.9526 ± 0.0088 | 0.6013 ± 0.0035 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 5 | 0.5009 ± 0.0155 | 0.4714 ± 0.0079 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 5 | 0.7274 ± 0.0178 | 0.5705 ± 0.0070 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 5 | 1.2087 ± 0.0063 | 0.6096 ± 0.0026 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## stage2a_probe_degree_author

CSV `models/cdchgn_style/stage2a_probe_degree_author_predictions_all_seeds.csv`, column `predicted_growth`.

| age stratum | bucket | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 5 | 0.9630 ± 0.0052 | 0.6139 ± 0.0036 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 5 | 0.6270 ± 0.0249 | 0.5456 ± 0.0131 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 5 | 0.9265 ± 0.0333 | 0.5294 ± 0.0100 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 5 | 0.6880 ± 0.0417 | 0.5428 ± 0.0201 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 5 | 0.2508 ± 0.0028 | 0.3681 ± 0.0022 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 5 | 0.5365 ± 0.0029 | 0.4824 ± 0.0022 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 5 | 0.9483 ± 0.0073 | 0.5916 ± 0.0029 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 5 | 1.2215 ± 0.0393 | 0.8034 ± 0.0155 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 5 | 0.5409 ± 0.0361 | 0.5172 ± 0.0178 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 5 | 0.2196 ± 0.0023 | 0.3357 ± 0.0019 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 5 | 0.8205 ± 0.0062 | 0.5558 ± 0.0026 | 0.861 |
| all ages | early_bloomer | 7610 | 5 | 0.9535 ± 0.0054 | 0.5996 ± 0.0018 | 1.044 |
| all ages | late_bloomer | 91 | 5 | 0.6270 ± 0.0249 | 0.5456 ± 0.0131 | 0.593 |
| all ages | sudden | 13 | 5 | 1.0626 ± 0.0283 | 0.6699 ± 0.0112 | 0.846 |
| all ages | steady | 64 | 5 | 0.5777 ± 0.0302 | 0.5238 ± 0.0157 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 5 | 0.2446 ± 0.0021 | 0.3618 ± 0.0017 | 0.237 |
| all ages | all buckets | 12885 | 5 | 0.6685 ± 0.0037 | 0.5178 ± 0.0015 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 5 | 0.1558 ± 0.0063 | 0.2858 ± 0.0061 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 5 | 0.7633 ± 0.0041 | 0.5734 ± 0.0021 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 5 | 1.8125 ± 0.0254 | 0.8891 ± 0.0120 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 5 | 6.3368 ± 0.0490 | 1.2829 ± 0.0121 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 5 | 0.7038 ± 0.0159 | 0.6178 ± 0.0074 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 5 | 0.6105 ± 0.0047 | 0.4140 ± 0.0032 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 5 | 1.1731 ± 0.0136 | 0.5070 ± 0.0092 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 5 | 4.4543 ± 0.0954 | 0.7934 ± 0.0157 | 7.976 |
| all ages | growth 0 | 7914 | 5 | 0.3826 ± 0.0101 | 0.4537 ± 0.0063 | 0.000 |
| all ages | growth 1 | 2822 | 5 | 0.6822 ± 0.0030 | 0.4952 ± 0.0018 | 1.000 |
| all ages | growth 2-5 | 2007 | 5 | 1.4522 ± 0.0182 | 0.6999 ± 0.0099 | 2.625 |
| all ages | growth 6+ | 142 | 5 | 5.2497 ± 0.0722 | 1.0291 ± 0.0120 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 5 | 0.2518 ± 0.0028 | 0.3689 ± 0.0022 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 5 | 0.9581 ± 0.0047 | 0.6131 ± 0.0033 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 5 | 0.2846 ± 0.0038 | 0.3787 ± 0.0033 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 5 | 0.9708 ± 0.0074 | 0.5961 ± 0.0029 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 5 | 0.2598 ± 0.0028 | 0.3713 ± 0.0021 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 5 | 0.9660 ± 0.0052 | 0.6025 ± 0.0017 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 5 | 0.5125 ± 0.0063 | 0.4766 ± 0.0036 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 5 | 0.7501 ± 0.0095 | 0.5772 ± 0.0029 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 5 | 1.2081 ± 0.0055 | 0.6078 ± 0.0027 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## stage1_single_compat

CSV `models/cdchgn_style/stage1_single_compat_valsel/predictions.csv`, column `predicted_growth`.

| age stratum | bucket | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 1 | 1.0382 | 0.6217 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 1 | 0.8807 | 0.6396 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 1 | 0.6934 | 0.3918 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 1 | 0.8918 | 0.6579 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 1 | 0.4610 | 0.4836 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 1 | 0.6939 | 0.5444 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 1 | 0.9958 | 0.6119 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 1 | 0.8583 | 0.6273 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 1 | 0.6974 | 0.5786 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 1 | 0.2733 | 0.3777 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 1 | 0.8695 | 0.5783 | 0.861 |
| all ages | early_bloomer | 7610 | 1 | 1.0108 | 0.6154 | 1.044 |
| all ages | late_bloomer | 91 | 1 | 0.8807 | 0.6396 | 0.593 |
| all ages | sudden | 13 | 1 | 0.7695 | 0.5140 | 0.846 |
| all ages | steady | 64 | 1 | 0.7460 | 0.5994 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 1 | 0.4233 | 0.4643 | 0.237 |
| all ages | all buckets | 12885 | 1 | 0.7755 | 0.5604 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 1 | 0.4646 | 0.4970 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 1 | 0.6342 | 0.4661 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 1 | 1.5982 | 0.7646 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 1 | 6.5369 | 1.2836 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 1 | 0.7291 | 0.6310 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 1 | 0.6299 | 0.4211 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 1 | 1.2526 | 0.5581 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 1 | 5.5695 | 0.9885 | 7.976 |
| all ages | growth 0 | 7914 | 1 | 0.5741 | 0.5564 | 0.000 |
| all ages | growth 1 | 2822 | 1 | 0.6319 | 0.4428 | 1.000 |
| all ages | growth 2-5 | 2007 | 1 | 1.4035 | 0.6563 | 2.625 |
| all ages | growth 6+ | 142 | 1 | 5.9782 | 1.1227 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 1 | 0.4637 | 0.4852 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 1 | 1.0348 | 0.6218 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 1 | 0.3516 | 0.4235 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 1 | 1.0148 | 0.6148 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 1 | 0.4366 | 0.4710 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 1 | 1.0222 | 0.6174 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 1 | 0.5558 | 0.5049 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 1 | 0.8239 | 0.6115 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 1 | 1.2384 | 0.6145 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## stage1_single_clean

CSV `models/cdchgn_style/stage1_single_clean/predictions_all_seeds.csv`, column `predicted_growth`.

| age stratum | bucket | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 5 | 1.0075 ± 0.0237 | 0.6515 ± 0.0326 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 5 | 0.6866 ± 0.0804 | 0.5637 ± 0.0392 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 5 | 0.8301 ± 0.1024 | 0.4656 ± 0.0632 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 5 | 0.8331 ± 0.0895 | 0.6413 ± 0.0383 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 5 | 0.3224 ± 0.1312 | 0.4056 ± 0.0654 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 5 | 0.5973 ± 0.0829 | 0.5207 ± 0.0191 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 5 | 0.9173 ± 0.0538 | 0.5945 ± 0.0190 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 5 | 0.8313 ± 0.1073 | 0.6559 ± 0.0423 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 5 | 0.4804 ± 0.0641 | 0.4765 ± 0.0257 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 5 | 0.2275 ± 0.0288 | 0.3414 ± 0.0187 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 5 | 0.7955 ± 0.0467 | 0.5586 ± 0.0163 | 0.861 |
| all ages | early_bloomer | 7610 | 5 | 0.9493 ± 0.0430 | 0.6155 ± 0.0190 | 1.044 |
| all ages | late_bloomer | 91 | 5 | 0.6866 ± 0.0804 | 0.5637 ± 0.0392 | 0.593 |
| all ages | sudden | 13 | 5 | 0.8306 ± 0.0623 | 0.5629 ± 0.0330 | 0.846 |
| all ages | steady | 64 | 5 | 0.5686 ± 0.0613 | 0.5228 ± 0.0237 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 5 | 0.3033 ± 0.1106 | 0.3938 ± 0.0573 | 0.237 |
| all ages | all buckets | 12885 | 5 | 0.6894 ± 0.0606 | 0.5387 ± 0.0134 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 5 | 0.2179 ± 0.2123 | 0.3109 ± 0.1524 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 5 | 0.7949 ± 0.1664 | 0.5730 ± 0.0943 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 5 | 1.8856 ± 0.2391 | 0.9297 ± 0.1504 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 5 | 6.7550 ± 0.1819 | 1.4124 ± 0.1187 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 5 | 0.4836 ± 0.1563 | 0.5094 ± 0.0810 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 5 | 0.7272 ± 0.1155 | 0.4994 ± 0.0645 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 5 | 1.4382 ± 0.1110 | 0.6856 ± 0.0859 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 5 | 5.6379 ± 0.0946 | 1.0202 ± 0.0308 | 7.976 |
| all ages | growth 0 | 7914 | 5 | 0.3279 ± 0.1814 | 0.4094 ± 0.1091 | 0.000 |
| all ages | growth 1 | 2822 | 5 | 0.7590 ± 0.1379 | 0.5354 ± 0.0784 | 1.000 |
| all ages | growth 2-5 | 2007 | 5 | 1.6335 ± 0.1613 | 0.8017 ± 0.1152 | 2.625 |
| all ages | growth 6+ | 142 | 5 | 6.1099 ± 0.1171 | 1.2022 ± 0.0684 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 5 | 0.3239 ± 0.1310 | 0.4067 ± 0.0651 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 5 | 1.0022 ± 0.0240 | 0.6500 ± 0.0324 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 5 | 0.2802 ± 0.0424 | 0.3786 ± 0.0244 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 5 | 0.9401 ± 0.0501 | 0.5994 ± 0.0181 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 5 | 0.3133 ± 0.1087 | 0.4003 ± 0.0556 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 5 | 0.9632 ± 0.0402 | 0.6189 ± 0.0195 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 5 | 0.4804 ± 0.0492 | 0.4734 ± 0.0205 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 5 | 0.6934 ± 0.0732 | 0.5681 ± 0.0244 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 5 | 1.2217 ± 0.0275 | 0.6259 ± 0.0208 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## stage1_pooled

CSV `models/cdchgn_style/stage1_pooled/predictions_all_seeds.csv`, column `predicted_growth`.

| age stratum | bucket | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 5 | 1.1383 ± 0.0468 | 0.6574 ± 0.0143 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 5 | 0.9700 ± 0.0776 | 0.6628 ± 0.0314 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 5 | 0.8467 ± 0.1674 | 0.5113 ± 0.0696 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 5 | 1.0128 ± 0.1200 | 0.7092 ± 0.0474 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 5 | 0.7805 ± 0.0998 | 0.6299 ± 0.0463 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 5 | 0.9238 ± 0.0767 | 0.6416 ± 0.0324 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 5 | 1.0701 ± 0.0299 | 0.6489 ± 0.0117 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 5 | 1.0265 ± 0.0808 | 0.7435 ± 0.0391 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 5 | 0.8059 ± 0.1378 | 0.6289 ± 0.0565 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 5 | 0.4911 ± 0.0578 | 0.5036 ± 0.0279 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 5 | 0.9687 ± 0.0264 | 0.6264 ± 0.0110 | 0.861 |
| all ages | early_bloomer | 7610 | 5 | 1.0943 ± 0.0353 | 0.6519 ± 0.0124 | 1.044 |
| all ages | late_bloomer | 91 | 5 | 0.9700 ± 0.0776 | 0.6628 ± 0.0314 | 0.593 |
| all ages | sudden | 13 | 5 | 0.9297 ± 0.0810 | 0.6304 ± 0.0369 | 0.846 |
| all ages | steady | 64 | 5 | 0.8576 ± 0.0896 | 0.6509 ± 0.0367 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 5 | 0.7224 ± 0.0809 | 0.6069 ± 0.0391 | 0.237 |
| all ages | all buckets | 12885 | 5 | 0.9447 ± 0.0524 | 0.6346 ± 0.0222 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 5 | 0.8706 ± 0.1174 | 0.6902 ± 0.0531 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 5 | 0.6294 ± 0.0587 | 0.4084 ± 0.0074 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 5 | 1.2872 ± 0.0848 | 0.6065 ± 0.0460 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 5 | 6.2174 ± 0.1604 | 1.1558 ± 0.0484 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 5 | 0.8950 ± 0.0600 | 0.7088 ± 0.0266 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 5 | 0.7007 ± 0.0352 | 0.4284 ± 0.0139 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 5 | 1.1982 ± 0.0586 | 0.5490 ± 0.0327 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 5 | 5.6490 ± 0.1239 | 1.0192 ± 0.0374 | 7.976 |
| all ages | growth 0 | 7914 | 5 | 0.8807 ± 0.0915 | 0.6981 ± 0.0412 | 0.000 |
| all ages | growth 1 | 2822 | 5 | 0.6673 ± 0.0451 | 0.4191 ± 0.0104 | 1.000 |
| all ages | growth 2-5 | 2007 | 5 | 1.2370 ± 0.0683 | 0.5749 ± 0.0372 | 2.625 |
| all ages | growth 6+ | 142 | 5 | 5.8892 ± 0.1325 | 1.0792 ± 0.0386 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 5 | 0.7814 ± 0.0994 | 0.6302 ± 0.0462 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 5 | 1.1347 ± 0.0464 | 0.6576 ± 0.0143 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 5 | 0.5724 ± 0.0483 | 0.5413 ± 0.0224 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 5 | 1.0799 ± 0.0292 | 0.6482 ± 0.0114 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 5 | 0.7309 ± 0.0786 | 0.6101 ± 0.0378 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 5 | 1.1003 ± 0.0351 | 0.6517 ± 0.0122 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 5 | 0.7402 ± 0.0358 | 0.5922 ± 0.0170 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 5 | 0.8988 ± 0.0369 | 0.6463 ± 0.0144 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 5 | 1.2738 ± 0.0184 | 0.6406 ± 0.0074 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## stage1_concat

CSV `models/cdchgn_style/stage1_concat/predictions_all_seeds.csv`, column `predicted_growth`.

| age stratum | bucket | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 5 | 1.0606 ± 0.0344 | 0.7461 ± 0.0397 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 5 | 0.5715 ± 0.0217 | 0.5382 ± 0.0288 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 5 | 1.0049 ± 0.2528 | 0.4989 ± 0.2420 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 5 | 1.0988 ± 0.1056 | 0.7953 ± 0.0197 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 5 | 0.2437 ± 0.0010 | 0.3642 ± 0.0004 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 5 | 0.5708 ± 0.0131 | 0.5498 ± 0.0215 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 5 | 0.8885 ± 0.0227 | 0.5753 ± 0.0078 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 5 | 0.4054 ± 0.2562 | 0.4045 ± 0.1388 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 5 | 0.3691 ± 0.0595 | 0.4158 ± 0.0298 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 5 | 0.2513 ± 0.0700 | 0.3542 ± 0.0426 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 5 | 0.7747 ± 0.0308 | 0.5427 ± 0.0109 | 0.861 |
| all ages | early_bloomer | 7610 | 5 | 0.9496 ± 0.0221 | 0.6414 ± 0.0165 | 1.044 |
| all ages | late_bloomer | 91 | 5 | 0.5715 ± 0.0217 | 0.5382 ± 0.0288 | 0.593 |
| all ages | sudden | 13 | 5 | 0.7282 ± 0.2338 | 0.4602 ± 0.1941 | 0.846 |
| all ages | steady | 64 | 5 | 0.5515 ± 0.0258 | 0.5369 ± 0.0134 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 5 | 0.2452 ± 0.0138 | 0.3626 ± 0.0087 | 0.237 |
| all ages | all buckets | 12885 | 5 | 0.6655 ± 0.0180 | 0.5466 ± 0.0132 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 5 | 0.0118 ± 0.0100 | 0.0673 ± 0.0288 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 5 | 0.9661 ± 0.0307 | 0.6755 ± 0.0159 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 5 | 2.4684 ± 0.0895 | 1.1969 ± 0.0548 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 5 | 7.3622 ± 0.2879 | 1.8300 ± 0.1794 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 5 | 0.4864 ± 0.0977 | 0.5070 ± 0.0450 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 5 | 0.6392 ± 0.0815 | 0.4684 ± 0.0440 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 5 | 1.4330 ± 0.0286 | 0.6650 ± 0.0327 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 5 | 5.6847 ± 0.0224 | 1.0141 ± 0.0136 | 7.976 |
| all ages | growth 0 | 7914 | 5 | 0.2083 ± 0.0373 | 0.3310 ± 0.0266 | 0.000 |
| all ages | growth 1 | 2822 | 5 | 0.7925 ± 0.0355 | 0.5755 ± 0.0153 | 1.000 |
| all ages | growth 2-5 | 2007 | 5 | 1.8849 ± 0.0287 | 0.9358 ± 0.0224 | 2.625 |
| all ages | growth 6+ | 142 | 5 | 6.3935 ± 0.1309 | 1.4182 ± 0.1037 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 5 | 0.2448 ± 0.0011 | 0.3651 ± 0.0005 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 5 | 1.0536 ± 0.0339 | 0.7432 ± 0.0397 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 5 | 0.2980 ± 0.0701 | 0.3858 ± 0.0379 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 5 | 0.9084 ± 0.0202 | 0.5789 ± 0.0075 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 5 | 0.2576 ± 0.0165 | 0.3705 ± 0.0098 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 5 | 0.9625 ± 0.0203 | 0.6453 ± 0.0167 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 5 | 0.4628 ± 0.0546 | 0.4577 ± 0.0236 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 5 | 0.6728 ± 0.0359 | 0.5537 ± 0.0108 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 5 | 1.1974 ± 0.0069 | 0.6084 ± 0.0046 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## sage_cites

CSV `models/cdchgn_style/stage1_sage_cites/predictions_all_seeds.csv`, column `predicted_growth`.

| age stratum | bucket | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 5 | 1.0097 ± 0.0113 | 0.6687 ± 0.0101 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 5 | 0.6354 ± 0.0480 | 0.5423 ± 0.0229 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 5 | 0.7649 ± 0.0539 | 0.4662 ± 0.0236 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 5 | 0.7677 ± 0.0709 | 0.6055 ± 0.0288 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 5 | 0.2432 ± 0.0003 | 0.3638 ± 0.0002 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 5 | 0.5504 ± 0.0050 | 0.5084 ± 0.0054 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 5 | 0.9156 ± 0.0279 | 0.5938 ± 0.0105 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 5 | 0.8404 ± 0.1399 | 0.6518 ± 0.0619 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 5 | 0.4008 ± 0.0293 | 0.4318 ± 0.0173 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 5 | 0.2108 ± 0.0006 | 0.3300 ± 0.0005 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 5 | 0.7906 ± 0.0229 | 0.5564 ± 0.0092 | 0.861 |
| all ages | early_bloomer | 7610 | 5 | 0.9490 ± 0.0211 | 0.6215 ± 0.0089 | 1.044 |
| all ages | late_bloomer | 91 | 5 | 0.6354 ± 0.0480 | 0.5423 ± 0.0229 | 0.593 |
| all ages | sudden | 13 | 5 | 0.7998 ± 0.0493 | 0.5605 ± 0.0278 | 0.846 |
| all ages | steady | 64 | 5 | 0.4925 ± 0.0377 | 0.4811 ± 0.0201 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 5 | 0.2367 ± 0.0003 | 0.3573 ± 0.0001 | 0.237 |
| all ages | all buckets | 12885 | 5 | 0.6621 ± 0.0128 | 0.5313 ± 0.0062 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 5 | 0.1043 ± 0.0193 | 0.2359 ± 0.0222 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 5 | 0.8586 ± 0.0299 | 0.6178 ± 0.0142 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 5 | 2.0096 ± 0.0581 | 1.0036 ± 0.0261 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 5 | 6.9358 ± 0.0792 | 1.4990 ± 0.0371 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 5 | 0.4771 ± 0.0711 | 0.5082 ± 0.0368 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 5 | 0.6989 ± 0.0418 | 0.4962 ± 0.0243 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 5 | 1.4583 ± 0.0600 | 0.6922 ± 0.0317 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 5 | 5.7829 ± 0.0898 | 1.0593 ± 0.0383 | 7.976 |
| all ages | growth 0 | 7914 | 5 | 0.2586 ± 0.0402 | 0.3736 ± 0.0286 | 0.000 |
| all ages | growth 1 | 2822 | 5 | 0.7738 ± 0.0346 | 0.5566 ± 0.0185 | 1.000 |
| all ages | growth 2-5 | 2007 | 5 | 1.6989 ± 0.0584 | 0.8424 ± 0.0277 | 2.625 |
| all ages | growth 6+ | 142 | 5 | 6.2701 ± 0.0842 | 1.2639 ± 0.0366 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 5 | 0.2449 ± 0.0006 | 0.3651 ± 0.0002 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 5 | 1.0030 ± 0.0120 | 0.6662 ± 0.0102 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 5 | 0.2653 ± 0.0155 | 0.3711 ± 0.0095 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 5 | 0.9380 ± 0.0250 | 0.5982 ± 0.0095 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 5 | 0.2498 ± 0.0041 | 0.3665 ± 0.0024 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 5 | 0.9622 ± 0.0192 | 0.6245 ± 0.0085 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 5 | 0.4694 ± 0.0210 | 0.4687 ± 0.0089 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 5 | 0.6864 ± 0.0386 | 0.5643 ± 0.0134 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 5 | 1.2253 ± 0.0118 | 0.6276 ± 0.0088 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## sage_cites_h128

CSV `models/cdchgn_style/stage1_sage_sens_h128_lr0p001_d0p0/predictions_all_seeds.csv`, column `predicted_growth`.

| age stratum | bucket | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 5 | 0.9778 ± 0.0209 | 0.5894 ± 0.0127 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 5 | 0.6961 ± 0.0387 | 0.5423 ± 0.0082 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 5 | 0.8777 ± 0.0527 | 0.5076 ± 0.0258 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 5 | 0.8842 ± 0.0530 | 0.6401 ± 0.0188 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 5 | 0.3336 ± 0.1367 | 0.4004 ± 0.0495 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 5 | 0.5926 ± 0.0874 | 0.4868 ± 0.0198 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 5 | 0.9095 ± 0.0222 | 0.5709 ± 0.0061 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 5 | 1.1385 ± 0.1158 | 0.7649 ± 0.0444 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 5 | 0.4698 ± 0.0234 | 0.4673 ± 0.0087 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 5 | 0.2339 ± 0.0456 | 0.3437 ± 0.0259 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 5 | 0.7905 ± 0.0240 | 0.5384 ± 0.0063 | 0.861 |
| all ages | early_bloomer | 7610 | 5 | 0.9338 ± 0.0216 | 0.5776 ± 0.0061 | 1.044 |
| all ages | late_bloomer | 91 | 5 | 0.6961 ± 0.0387 | 0.5423 ± 0.0082 | 0.593 |
| all ages | sudden | 13 | 5 | 0.9981 ± 0.0388 | 0.6399 ± 0.0193 | 0.846 |
| all ages | steady | 64 | 5 | 0.5734 ± 0.0284 | 0.5160 ± 0.0106 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 5 | 0.3136 ± 0.1183 | 0.3897 ± 0.0452 | 0.237 |
| all ages | all buckets | 12885 | 5 | 0.6846 ± 0.0570 | 0.5115 ± 0.0124 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 5 | 0.3010 ± 0.1875 | 0.3709 ± 0.0964 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 5 | 0.5732 ± 0.1487 | 0.4624 ± 0.1116 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 5 | 1.7450 ± 0.0971 | 0.7967 ± 0.0862 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 5 | 6.7353 ± 0.0440 | 1.3329 ± 0.0192 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 5 | 0.5773 ± 0.0830 | 0.5487 ± 0.0360 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 5 | 0.5435 ± 0.0612 | 0.4151 ± 0.0417 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 5 | 1.3777 ± 0.0439 | 0.5928 ± 0.0395 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 5 | 5.7223 ± 0.0464 | 1.0291 ± 0.0140 | 7.976 |
| all ages | growth 0 | 7914 | 5 | 0.4154 ± 0.1427 | 0.4546 ± 0.0648 | 0.000 |
| all ages | growth 1 | 2822 | 5 | 0.5574 ± 0.1013 | 0.4392 ± 0.0735 | 1.000 |
| all ages | growth 2-5 | 2007 | 5 | 1.5380 ± 0.0659 | 0.6894 ± 0.0620 | 2.625 |
| all ages | growth 6+ | 142 | 5 | 6.1503 ± 0.0446 | 1.1672 ± 0.0150 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 5 | 0.3356 ± 0.1363 | 0.4016 ± 0.0492 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 5 | 0.9731 ± 0.0202 | 0.5889 ± 0.0127 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 5 | 0.2834 ± 0.0442 | 0.3769 ± 0.0214 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 5 | 0.9328 ± 0.0204 | 0.5755 ± 0.0057 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 5 | 0.3230 ± 0.1140 | 0.3959 ± 0.0428 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 5 | 0.9478 ± 0.0202 | 0.5806 ± 0.0062 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 5 | 0.4791 ± 0.0341 | 0.4618 ± 0.0127 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 5 | 0.7071 ± 0.0372 | 0.5583 ± 0.0085 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 5 | 1.1944 ± 0.0042 | 0.5893 ± 0.0040 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## gcn

CSV `models/cdchgn_style/stage1_gcn/predictions_all_seeds.csv`, column `predicted_growth`.

| age stratum | bucket | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 5 | 1.0689 ± 0.0416 | 0.6506 ± 0.0182 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 5 | 0.7680 ± 0.0774 | 0.5774 ± 0.0307 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 5 | 1.1074 ± 0.0563 | 0.6522 ± 0.0306 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 5 | 0.7915 ± 0.0632 | 0.5892 ± 0.0329 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 5 | 0.5412 ± 0.1651 | 0.5148 ± 0.0801 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 5 | 0.7521 ± 0.1132 | 0.5742 ± 0.0455 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 5 | 1.0077 ± 0.0367 | 0.6279 ± 0.0105 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 5 | 1.2100 ± 0.1508 | 0.8141 ± 0.0478 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 5 | 0.5106 ± 0.1011 | 0.4831 ± 0.0536 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 5 | 0.3220 ± 0.0898 | 0.4013 ± 0.0571 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 5 | 0.8864 ± 0.0456 | 0.5947 ± 0.0154 | 0.861 |
| all ages | early_bloomer | 7610 | 5 | 1.0294 ± 0.0377 | 0.6361 ± 0.0121 | 1.044 |
| all ages | late_bloomer | 91 | 5 | 0.7680 ± 0.0774 | 0.5774 ± 0.0307 | 0.593 |
| all ages | sudden | 13 | 5 | 1.1548 ± 0.0605 | 0.7320 ± 0.0195 | 0.846 |
| all ages | steady | 64 | 5 | 0.5808 ± 0.0798 | 0.5122 ± 0.0422 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 5 | 0.4972 ± 0.1497 | 0.4941 ± 0.0758 | 0.237 |
| all ages | all buckets | 12885 | 5 | 0.8145 ± 0.0814 | 0.5840 ± 0.0312 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 5 | 0.5424 ± 0.2149 | 0.5295 ± 0.1124 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 5 | 0.6566 ± 0.1050 | 0.4746 ± 0.0655 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 5 | 1.5929 ± 0.1470 | 0.7682 ± 0.0924 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 5 | 6.7871 ± 0.0995 | 1.3722 ± 0.0655 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 5 | 0.6837 ± 0.1211 | 0.6143 ± 0.0542 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 5 | 0.7451 ± 0.0446 | 0.4754 ± 0.0350 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 5 | 1.3181 ± 0.0725 | 0.6276 ± 0.0548 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 5 | 5.6142 ± 0.0270 | 1.0271 ± 0.0240 | 7.976 |
| all ages | growth 0 | 7914 | 5 | 0.6009 ± 0.1750 | 0.5671 ± 0.0849 | 0.000 |
| all ages | growth 1 | 2822 | 5 | 0.7036 ± 0.0717 | 0.4753 ± 0.0488 | 1.000 |
| all ages | growth 2-5 | 2007 | 5 | 1.4380 ± 0.1034 | 0.6926 ± 0.0718 | 2.625 |
| all ages | growth 6+ | 142 | 5 | 6.1098 ± 0.0554 | 1.1853 ± 0.0426 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 5 | 0.5418 ± 0.1643 | 0.5151 ± 0.0796 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 5 | 1.0635 ± 0.0411 | 0.6493 ± 0.0176 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 5 | 0.3771 ± 0.0878 | 0.4329 ± 0.0511 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 5 | 1.0293 ± 0.0346 | 0.6323 ± 0.0098 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 5 | 0.5020 ± 0.1457 | 0.4965 ± 0.0733 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 5 | 1.0421 ± 0.0363 | 0.6387 ± 0.0118 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 5 | 0.5779 ± 0.0683 | 0.5187 ± 0.0306 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 5 | 0.7894 ± 0.0543 | 0.6007 ± 0.0173 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 5 | 1.3009 ± 0.0193 | 0.6584 ± 0.0091 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## gat

CSV `models/cdchgn_style/stage1_gat/predictions_all_seeds.csv`, column `predicted_growth`.

| age stratum | bucket | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 5 | 1.2458 ± 0.0697 | 0.6950 ± 0.0270 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 5 | 1.0519 ± 0.1186 | 0.6963 ± 0.0440 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 5 | 1.1144 ± 0.1481 | 0.6565 ± 0.0799 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 5 | 1.2161 ± 0.2347 | 0.7624 ± 0.0813 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 5 | 1.1829 ± 0.2098 | 0.7922 ± 0.0751 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 5 | 1.2058 ± 0.1505 | 0.7544 ± 0.0563 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 5 | 1.1500 ± 0.0703 | 0.6768 ± 0.0288 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 5 | 1.4402 ± 0.1069 | 0.8958 ± 0.0491 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 5 | 0.7660 ± 0.1683 | 0.6100 ± 0.0746 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 5 | 0.7084 ± 0.1889 | 0.6100 ± 0.0855 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 5 | 1.0715 ± 0.0870 | 0.6660 ± 0.0360 | 0.861 |
| all ages | early_bloomer | 7610 | 5 | 1.1840 ± 0.0698 | 0.6833 ± 0.0281 | 1.044 |
| all ages | late_bloomer | 91 | 5 | 1.0519 ± 0.1186 | 0.6963 ± 0.0440 | 0.593 |
| all ages | sudden | 13 | 5 | 1.2648 ± 0.1100 | 0.7770 ± 0.0553 | 0.846 |
| all ages | steady | 64 | 5 | 0.8785 ± 0.1805 | 0.6516 ± 0.0743 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 5 | 1.0875 ± 0.2048 | 0.7592 ± 0.0761 | 0.237 |
| all ages | all buckets | 12885 | 5 | 1.1434 ± 0.1195 | 0.7147 ± 0.0468 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 5 | 1.3160 ± 0.2290 | 0.8648 ± 0.0797 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 5 | 0.6814 ± 0.0959 | 0.3618 ± 0.0301 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 5 | 1.0552 ± 0.1215 | 0.4627 ± 0.0734 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 5 | 6.4474 ± 0.1262 | 1.1878 ± 0.0423 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 5 | 1.1094 ± 0.1729 | 0.7931 ± 0.0673 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 5 | 0.6782 ± 0.0854 | 0.3847 ± 0.0255 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 5 | 1.1250 ± 0.1184 | 0.4836 ± 0.0583 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 5 | 6.0112 ± 0.0932 | 1.1021 ± 0.0344 | 7.976 |
| all ages | growth 0 | 7914 | 5 | 1.2305 ± 0.2035 | 0.8359 ± 0.0740 | 0.000 |
| all ages | growth 1 | 2822 | 5 | 0.6797 ± 0.0897 | 0.3742 ± 0.0273 | 1.000 |
| all ages | growth 2-5 | 2007 | 5 | 1.0945 ± 0.1181 | 0.4748 ± 0.0634 | 2.625 |
| all ages | growth 6+ | 142 | 5 | 6.1955 ± 0.1056 | 1.1391 ± 0.0372 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 5 | 1.1829 ± 0.2089 | 0.7920 ± 0.0748 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 5 | 1.2397 ± 0.0713 | 0.6943 ± 0.0275 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 5 | 0.7634 ± 0.1744 | 0.6309 ± 0.0764 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 5 | 1.1580 ± 0.0675 | 0.6751 ± 0.0278 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 5 | 1.0815 ± 0.1998 | 0.7563 ± 0.0745 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 5 | 1.1884 ± 0.0686 | 0.6823 ± 0.0276 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 5 | 0.8701 ± 0.1339 | 0.6507 ± 0.0563 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 5 | 1.0361 ± 0.1015 | 0.6954 ± 0.0390 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 5 | 1.3146 ± 0.0324 | 0.6510 ± 0.0168 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## gat_recency_control

CSV `models/cdchgn_style/stage1_gat_recency_control/predictions_all_seeds.csv`, column `predicted_growth`.

| age stratum | bucket | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 5 | 1.0056 ± 0.0116 | 0.6778 ± 0.0097 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 5 | 0.6218 ± 0.0290 | 0.5474 ± 0.0169 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 5 | 0.7480 ± 0.0857 | 0.4638 ± 0.0455 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 5 | 0.7671 ± 0.0921 | 0.6136 ± 0.0430 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 5 | 0.2431 ± 0.0000 | 0.3640 ± 0.0000 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 5 | 0.5485 ± 0.0047 | 0.5133 ± 0.0051 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 5 | 0.8908 ± 0.0123 | 0.5870 ± 0.0102 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 5 | 0.9036 ± 0.2042 | 0.6857 ± 0.0794 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 5 | 0.3917 ± 0.0488 | 0.4232 ± 0.0301 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 5 | 0.2105 ± 0.0000 | 0.3298 ± 0.0000 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 5 | 0.7703 ± 0.0100 | 0.5504 ± 0.0088 | 0.861 |
| all ages | early_bloomer | 7610 | 5 | 0.9316 ± 0.0119 | 0.6207 ± 0.0099 | 1.044 |
| all ages | late_bloomer | 91 | 5 | 0.6218 ± 0.0290 | 0.5474 ± 0.0169 | 0.593 |
| all ages | sudden | 13 | 5 | 0.8198 ± 0.1306 | 0.5775 ± 0.0561 | 0.846 |
| all ages | steady | 64 | 5 | 0.4855 ± 0.0515 | 0.4782 ± 0.0282 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 5 | 0.2365 ± 0.0000 | 0.3574 ± 0.0000 | 0.237 |
| all ages | all buckets | 12885 | 5 | 0.6516 ± 0.0071 | 0.5308 ± 0.0068 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 5 | 0.0797 ± 0.0080 | 0.2033 ± 0.0111 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 5 | 0.8674 ± 0.0161 | 0.6299 ± 0.0062 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 5 | 2.1052 ± 0.0394 | 1.0433 ± 0.0169 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 5 | 7.0302 ± 0.0949 | 1.5603 ± 0.0511 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 5 | 0.4058 ± 0.0185 | 0.4652 ± 0.0113 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 5 | 0.7126 ± 0.0334 | 0.5164 ± 0.0152 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 5 | 1.5290 ± 0.0456 | 0.7309 ± 0.0270 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 5 | 5.9197 ± 0.1337 | 1.1054 ± 0.0456 | 7.976 |
| all ages | growth 0 | 7914 | 5 | 0.2147 ± 0.0105 | 0.3374 ± 0.0090 | 0.000 |
| all ages | growth 1 | 2822 | 5 | 0.7851 ± 0.0246 | 0.5724 ± 0.0099 | 1.000 |
| all ages | growth 2-5 | 2007 | 5 | 1.7805 ± 0.0410 | 0.8810 ± 0.0205 | 2.625 |
| all ages | growth 6+ | 142 | 5 | 6.3889 ± 0.1159 | 1.3170 ± 0.0464 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 5 | 0.2443 ± 0.0002 | 0.3649 ± 0.0001 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 5 | 0.9991 ± 0.0114 | 0.6755 ± 0.0096 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 5 | 0.2558 ± 0.0079 | 0.3638 ± 0.0052 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 5 | 0.9146 ± 0.0121 | 0.5923 ± 0.0100 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 5 | 0.2471 ± 0.0020 | 0.3647 ± 0.0013 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 5 | 0.9461 ± 0.0117 | 0.6246 ± 0.0097 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 5 | 0.4496 ± 0.0015 | 0.4581 ± 0.0022 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 5 | 0.6532 ± 0.0141 | 0.5536 ± 0.0096 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 5 | 1.2170 ± 0.0154 | 0.6290 ± 0.0135 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## gat_recency_alpha

CSV `models/cdchgn_style/stage1_gat_recency_alpha/predictions_all_seeds.csv`, column `predicted_growth`.

| age stratum | bucket | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 5 | 1.0096 ± 0.0136 | 0.6834 ± 0.0168 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 5 | 0.6213 ± 0.0239 | 0.5489 ± 0.0134 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 5 | 0.6877 ± 0.1269 | 0.4374 ± 0.0739 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 5 | 0.7617 ± 0.0895 | 0.6093 ± 0.0407 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 5 | 0.2431 ± 0.0000 | 0.3640 ± 0.0000 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 5 | 0.5500 ± 0.0053 | 0.5162 ± 0.0088 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 5 | 0.8879 ± 0.0134 | 0.5895 ± 0.0109 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 5 | 0.8427 ± 0.1876 | 0.6658 ± 0.0700 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 5 | 0.3897 ± 0.0513 | 0.4231 ± 0.0330 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 5 | 0.2105 ± 0.0000 | 0.3298 ± 0.0000 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 5 | 0.7678 ± 0.0113 | 0.5526 ± 0.0095 | 0.861 |
| all ages | early_bloomer | 7610 | 5 | 0.9311 ± 0.0105 | 0.6245 ± 0.0129 | 1.044 |
| all ages | late_bloomer | 91 | 5 | 0.6213 ± 0.0239 | 0.5489 ± 0.0134 | 0.593 |
| all ages | sudden | 13 | 5 | 0.7593 ± 0.1320 | 0.5562 ± 0.0545 | 0.846 |
| all ages | steady | 64 | 5 | 0.4827 ± 0.0519 | 0.4769 ± 0.0286 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 5 | 0.2365 ± 0.0000 | 0.3574 ± 0.0000 | 0.237 |
| all ages | all buckets | 12885 | 5 | 0.6512 ± 0.0063 | 0.5334 ± 0.0089 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 5 | 0.0745 ± 0.0190 | 0.1959 ± 0.0257 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 5 | 0.8776 ± 0.0372 | 0.6339 ± 0.0155 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 5 | 2.1284 ± 0.0729 | 1.0558 ± 0.0362 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 5 | 7.0421 ± 0.1237 | 1.5699 ± 0.0660 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 5 | 0.3829 ± 0.0680 | 0.4515 ± 0.0402 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 5 | 0.7335 ± 0.0720 | 0.5267 ± 0.0375 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 5 | 1.5533 ± 0.0766 | 0.7491 ± 0.0552 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 5 | 5.9376 ± 0.1387 | 1.1140 ± 0.0532 | 7.976 |
| all ages | growth 0 | 7914 | 5 | 0.2021 ± 0.0388 | 0.3270 ± 0.0316 | 0.000 |
| all ages | growth 1 | 2822 | 5 | 0.8011 ± 0.0552 | 0.5795 ± 0.0258 | 1.000 |
| all ages | growth 2-5 | 2007 | 5 | 1.8043 ± 0.0744 | 0.8961 ± 0.0444 | 2.625 |
| all ages | growth 6+ | 142 | 5 | 6.4043 ± 0.1310 | 1.3259 ± 0.0581 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 5 | 0.2443 ± 0.0003 | 0.3649 ± 0.0002 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 5 | 1.0028 ± 0.0131 | 0.6809 ± 0.0165 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 5 | 0.2535 ± 0.0090 | 0.3623 ± 0.0056 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 5 | 0.9121 ± 0.0129 | 0.5951 ± 0.0112 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 5 | 0.2465 ± 0.0023 | 0.3643 ± 0.0014 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 5 | 0.9459 ± 0.0101 | 0.6285 ± 0.0130 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 5 | 0.4457 ± 0.0083 | 0.4573 ± 0.0029 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 5 | 0.6446 ± 0.0216 | 0.5519 ± 0.0085 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 5 | 1.2221 ± 0.0121 | 0.6367 ± 0.0194 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## gat_recency_t2v

CSV `models/cdchgn_style/stage1_gat_recency_t2v/predictions_all_seeds.csv`, column `predicted_growth`.

| age stratum | bucket | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 5 | 0.9993 ± 0.0197 | 0.6670 ± 0.0256 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 5 | 0.6215 ± 0.0159 | 0.5405 ± 0.0215 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 5 | 0.7200 ± 0.1322 | 0.4517 ± 0.0450 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 5 | 0.7492 ± 0.0977 | 0.6037 ± 0.0414 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 5 | 0.2436 ± 0.0012 | 0.3640 ± 0.0003 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 5 | 0.5463 ± 0.0071 | 0.5076 ± 0.0131 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 5 | 0.8925 ± 0.0159 | 0.5852 ± 0.0117 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 5 | 0.8708 ± 0.2207 | 0.6619 ± 0.0797 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 5 | 0.3985 ± 0.0566 | 0.4283 ± 0.0321 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 5 | 0.2105 ± 0.0000 | 0.3298 ± 0.0000 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 5 | 0.7716 ± 0.0131 | 0.5489 ± 0.0100 | 0.861 |
| all ages | early_bloomer | 7610 | 5 | 0.9304 ± 0.0120 | 0.6156 ± 0.0159 | 1.044 |
| all ages | late_bloomer | 91 | 5 | 0.6215 ± 0.0159 | 0.5405 ± 0.0215 | 0.593 |
| all ages | sudden | 13 | 5 | 0.7896 ± 0.1632 | 0.5590 ± 0.0597 | 0.846 |
| all ages | steady | 64 | 5 | 0.4862 ± 0.0571 | 0.4784 ± 0.0312 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 5 | 0.2370 ± 0.0009 | 0.3574 ± 0.0003 | 0.237 |
| all ages | all buckets | 12885 | 5 | 0.6510 ± 0.0071 | 0.5272 ± 0.0109 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 5 | 0.0897 ± 0.0286 | 0.2134 ± 0.0335 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 5 | 0.8451 ± 0.0665 | 0.6175 ± 0.0291 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 5 | 2.0688 ± 0.0921 | 1.0205 ± 0.0505 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 5 | 7.0227 ± 0.1514 | 1.5434 ± 0.0859 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 5 | 0.4227 ± 0.0690 | 0.4736 ± 0.0355 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 5 | 0.6910 ± 0.0849 | 0.5038 ± 0.0416 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 5 | 1.5162 ± 0.0692 | 0.7182 ± 0.0499 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 5 | 5.9166 ± 0.1208 | 1.0941 ± 0.0447 | 7.976 |
| all ages | growth 0 | 7914 | 5 | 0.2276 ± 0.0450 | 0.3459 ± 0.0321 | 0.000 |
| all ages | growth 1 | 2822 | 5 | 0.7633 ± 0.0753 | 0.5601 ± 0.0347 | 1.000 |
| all ages | growth 2-5 | 2007 | 5 | 1.7574 ± 0.0786 | 0.8633 ± 0.0493 | 2.625 |
| all ages | growth 6+ | 142 | 5 | 6.3840 ± 0.1326 | 1.3030 ± 0.0644 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 5 | 0.2451 ± 0.0013 | 0.3650 ± 0.0004 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 5 | 0.9925 ± 0.0190 | 0.6647 ± 0.0252 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 5 | 0.2579 ± 0.0115 | 0.3651 ± 0.0067 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 5 | 0.9158 ± 0.0162 | 0.5902 ± 0.0127 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 5 | 0.2481 ± 0.0037 | 0.3651 ± 0.0019 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 5 | 0.9444 ± 0.0131 | 0.6191 ± 0.0167 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 5 | 0.4510 ± 0.0124 | 0.4581 ± 0.0044 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 5 | 0.6533 ± 0.0311 | 0.5510 ± 0.0138 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 5 | 1.2197 ± 0.0147 | 0.6271 ± 0.0174 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## stage2a_single

CSV `models/cdchgn_style/stage1_stage2a_single/predictions_all_seeds.csv`, column `predicted_growth`.

| age stratum | bucket | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 5 | 1.0225 ± 0.0347 | 0.6356 ± 0.0216 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 5 | 0.7210 ± 0.0979 | 0.5686 ± 0.0325 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 5 | 0.8643 ± 0.0993 | 0.4889 ± 0.0581 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 5 | 0.9469 ± 0.1495 | 0.6752 ± 0.0634 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 5 | 0.4162 ± 0.1917 | 0.4528 ± 0.0930 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 5 | 0.6594 ± 0.1281 | 0.5365 ± 0.0442 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 5 | 0.9347 ± 0.0427 | 0.5940 ± 0.0125 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 5 | 1.1447 ± 0.1483 | 0.7832 ± 0.0496 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 5 | 0.5052 ± 0.0948 | 0.4829 ± 0.0460 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 5 | 0.2461 ± 0.0515 | 0.3525 ± 0.0330 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 5 | 0.8135 ± 0.0436 | 0.5596 ± 0.0136 | 0.861 |
| all ages | early_bloomer | 7610 | 5 | 0.9659 ± 0.0396 | 0.6092 ± 0.0117 | 1.044 |
| all ages | late_bloomer | 91 | 5 | 0.7210 ± 0.0979 | 0.5686 ± 0.0325 | 0.593 |
| all ages | sudden | 13 | 5 | 0.9937 ± 0.0662 | 0.6430 ± 0.0297 | 0.846 |
| all ages | steady | 64 | 5 | 0.6156 ± 0.1029 | 0.5378 ± 0.0462 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 5 | 0.3820 ± 0.1634 | 0.4348 ± 0.0828 | 0.237 |
| all ages | all buckets | 12885 | 5 | 0.7310 ± 0.0879 | 0.5476 ± 0.0291 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 5 | 0.3703 ± 0.2838 | 0.4145 ± 0.1689 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 5 | 0.6841 ± 0.1695 | 0.5093 ± 0.1054 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 5 | 1.7375 ± 0.2614 | 0.8350 ± 0.1603 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 5 | 6.7209 ± 0.1969 | 1.3473 ± 0.1280 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 5 | 0.5860 ± 0.1389 | 0.5624 ± 0.0636 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 5 | 0.6872 ± 0.1002 | 0.4643 ± 0.0605 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 5 | 1.3099 ± 0.0739 | 0.6117 ± 0.0670 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 5 | 5.3643 ± 0.2183 | 0.9517 ± 0.0407 | 7.976 |
| all ages | growth 0 | 7914 | 5 | 0.4596 ± 0.2223 | 0.4854 ± 0.1156 | 0.000 |
| all ages | growth 1 | 2822 | 5 | 0.6857 ± 0.1310 | 0.4863 ± 0.0813 | 1.000 |
| all ages | growth 2-5 | 2007 | 5 | 1.4966 ± 0.1536 | 0.7185 ± 0.1118 | 2.625 |
| all ages | growth 6+ | 142 | 5 | 5.9375 ± 0.0808 | 1.1376 ± 0.0530 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 5 | 0.4180 ± 0.1920 | 0.4538 ± 0.0930 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 5 | 1.0170 ± 0.0346 | 0.6343 ± 0.0211 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 5 | 0.2982 ± 0.0634 | 0.3869 ± 0.0360 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 5 | 0.9581 ± 0.0397 | 0.5990 ± 0.0118 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 5 | 0.3890 ± 0.1609 | 0.4389 ± 0.0807 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 5 | 0.9800 ± 0.0374 | 0.6125 ± 0.0119 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 5 | 0.4978 ± 0.0579 | 0.4777 ± 0.0252 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 5 | 0.7310 ± 0.0623 | 0.5759 ± 0.0185 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 5 | 1.2210 ± 0.0171 | 0.6181 ± 0.0124 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## stage2a_sage_cites

CSV `models/cdchgn_style/stage1_stage2a_sage_cites/predictions_all_seeds.csv`, column `predicted_growth`.

| age stratum | bucket | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 5 | 0.9960 ± 0.0181 | 0.6571 ± 0.0169 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 5 | 0.6224 ± 0.0195 | 0.5381 ± 0.0086 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 5 | 0.8873 ± 0.0241 | 0.5149 ± 0.0205 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 5 | 0.7790 ± 0.1174 | 0.6027 ± 0.0516 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 5 | 0.2431 ± 0.0002 | 0.3638 ± 0.0004 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 5 | 0.5450 ± 0.0069 | 0.5024 ± 0.0085 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 5 | 0.9137 ± 0.0190 | 0.5903 ± 0.0097 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 5 | 1.0528 ± 0.1506 | 0.7453 ± 0.0561 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 5 | 0.4437 ± 0.0694 | 0.4577 ± 0.0403 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 5 | 0.2110 ± 0.0011 | 0.3302 ± 0.0009 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 5 | 0.7897 ± 0.0155 | 0.5536 ± 0.0083 | 0.861 |
| all ages | early_bloomer | 7610 | 5 | 0.9430 ± 0.0174 | 0.6148 ± 0.0110 | 1.044 |
| all ages | late_bloomer | 91 | 5 | 0.6224 ± 0.0195 | 0.5381 ± 0.0086 | 0.593 |
| all ages | sudden | 13 | 5 | 0.9637 ± 0.0717 | 0.6324 ± 0.0264 | 0.846 |
| all ages | steady | 64 | 5 | 0.5275 ± 0.0793 | 0.4980 ± 0.0417 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 5 | 0.2367 ± 0.0003 | 0.3573 ± 0.0003 | 0.237 |
| all ages | all buckets | 12885 | 5 | 0.6587 ± 0.0102 | 0.5268 ± 0.0074 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 5 | 0.1061 ± 0.0204 | 0.2357 ± 0.0245 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 5 | 0.8273 ± 0.0249 | 0.6075 ± 0.0141 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 5 | 2.0034 ± 0.0795 | 0.9909 ± 0.0358 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 5 | 6.9524 ± 0.1490 | 1.4810 ± 0.0829 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 5 | 0.5144 ± 0.0356 | 0.5292 ± 0.0197 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 5 | 0.6984 ± 0.0212 | 0.4868 ± 0.0115 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 5 | 1.3716 ± 0.0519 | 0.6542 ± 0.0310 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 5 | 5.4341 ± 0.1330 | 0.9681 ± 0.0472 | 7.976 |
| all ages | growth 0 | 7914 | 5 | 0.2751 ± 0.0263 | 0.3854 ± 0.0198 | 0.000 |
| all ages | growth 1 | 2822 | 5 | 0.7588 ± 0.0205 | 0.5467 ± 0.0122 | 1.000 |
| all ages | growth 2-5 | 2007 | 5 | 1.6474 ± 0.0633 | 0.8184 ± 0.0323 | 2.625 |
| all ages | growth 6+ | 142 | 5 | 6.0756 ± 0.1229 | 1.2117 ± 0.0610 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 5 | 0.2444 ± 0.0005 | 0.3648 ± 0.0005 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 5 | 0.9901 ± 0.0172 | 0.6551 ± 0.0163 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 5 | 0.2570 ± 0.0061 | 0.3654 ± 0.0043 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 5 | 0.9392 ± 0.0190 | 0.5958 ± 0.0096 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 5 | 0.2475 ± 0.0016 | 0.3649 ± 0.0010 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 5 | 0.9582 ± 0.0172 | 0.6186 ± 0.0109 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 5 | 0.4614 ± 0.0098 | 0.4636 ± 0.0060 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 5 | 0.6988 ± 0.0269 | 0.5665 ± 0.0119 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 5 | 1.2185 ± 0.0126 | 0.6219 ± 0.0099 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## tabemb_title_abs

CSV `models/cdchgn_style/tabemb_title_abs_predictions_all_seeds.csv`, column `predicted_growth`.

| age stratum | bucket | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 5 | 0.9441 ± 0.0037 | 0.6149 ± 0.0034 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 5 | 0.6018 ± 0.0284 | 0.5337 ± 0.0130 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 5 | 0.8364 ± 0.0836 | 0.4756 ± 0.0499 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 5 | 0.6599 ± 0.0171 | 0.5316 ± 0.0139 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 5 | 0.2514 ± 0.0036 | 0.3692 ± 0.0026 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 5 | 0.5289 ± 0.0006 | 0.4832 ± 0.0020 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 5 | 0.9132 ± 0.0089 | 0.5770 ± 0.0035 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 5 | 1.0094 ± 0.1075 | 0.7181 ± 0.0409 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 5 | 0.4861 ± 0.0406 | 0.4878 ± 0.0223 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 5 | 0.2142 ± 0.0034 | 0.3322 ± 0.0028 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 5 | 0.7901 ± 0.0080 | 0.5424 ± 0.0034 | 0.861 |
| all ages | early_bloomer | 7610 | 5 | 0.9242 ± 0.0056 | 0.5908 ± 0.0019 | 1.044 |
| all ages | late_bloomer | 91 | 5 | 0.6018 ± 0.0284 | 0.5337 ± 0.0130 | 0.593 |
| all ages | sudden | 13 | 5 | 0.9162 ± 0.0422 | 0.6008 ± 0.0256 | 0.846 |
| all ages | steady | 64 | 5 | 0.5296 ± 0.0302 | 0.4993 ± 0.0154 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 5 | 0.2439 ± 0.0028 | 0.3621 ± 0.0019 | 0.237 |
| all ages | all buckets | 12885 | 5 | 0.6503 ± 0.0037 | 0.5116 ± 0.0015 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 5 | 0.1251 ± 0.0058 | 0.2571 ± 0.0058 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 5 | 0.8036 ± 0.0087 | 0.5926 ± 0.0034 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 5 | 1.8582 ± 0.0192 | 0.9171 ± 0.0111 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 5 | 6.2795 ± 0.0954 | 1.3031 ± 0.0245 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 5 | 0.6310 ± 0.0198 | 0.5846 ± 0.0091 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 5 | 0.6126 ± 0.0067 | 0.4246 ± 0.0046 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 5 | 1.2063 ± 0.0179 | 0.5295 ± 0.0129 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 5 | 4.6528 ± 0.1207 | 0.8166 ± 0.0176 | 7.976 |
| all ages | growth 0 | 7914 | 5 | 0.3345 ± 0.0114 | 0.4245 ± 0.0071 | 0.000 |
| all ages | growth 1 | 2822 | 5 | 0.7022 ± 0.0067 | 0.5103 ± 0.0036 | 1.000 |
| all ages | growth 2-5 | 2007 | 5 | 1.4909 ± 0.0161 | 0.7247 ± 0.0110 | 2.625 |
| all ages | growth 6+ | 142 | 5 | 5.3401 ± 0.1072 | 1.0500 ± 0.0191 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 5 | 0.2525 ± 0.0037 | 0.3701 ± 0.0026 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 5 | 0.9383 ± 0.0043 | 0.6135 ± 0.0034 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 5 | 0.2673 ± 0.0100 | 0.3676 ± 0.0065 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 5 | 0.9368 ± 0.0076 | 0.5821 ± 0.0030 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 5 | 0.2561 ± 0.0035 | 0.3695 ± 0.0024 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 5 | 0.9374 ± 0.0046 | 0.5940 ± 0.0016 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 5 | 0.4889 ± 0.0122 | 0.4653 ± 0.0064 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 5 | 0.6992 ± 0.0112 | 0.5579 ± 0.0032 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 5 | 1.1911 ± 0.0068 | 0.5981 ± 0.0031 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## tabemb_keyword

CSV `models/cdchgn_style/tabemb_keyword_predictions_all_seeds.csv`, column `predicted_growth`.

| age stratum | bucket | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 5 | 0.9551 ± 0.0090 | 0.6142 ± 0.0042 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 5 | 0.5974 ± 0.0315 | 0.5230 ± 0.0143 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 5 | 0.7665 ± 0.0538 | 0.4349 ± 0.0359 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 5 | 0.6433 ± 0.0255 | 0.5200 ± 0.0159 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 5 | 0.2547 ± 0.0023 | 0.3713 ± 0.0016 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 5 | 0.5351 ± 0.0050 | 0.4836 ± 0.0027 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 5 | 0.9322 ± 0.0080 | 0.5856 ± 0.0033 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 5 | 1.1142 ± 0.0487 | 0.7583 ± 0.0229 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 5 | 0.5211 ± 0.0274 | 0.5067 ± 0.0141 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 5 | 0.2227 ± 0.0037 | 0.3391 ± 0.0027 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 5 | 0.8075 ± 0.0068 | 0.5509 ± 0.0029 | 0.861 |
| all ages | early_bloomer | 7610 | 5 | 0.9403 ± 0.0069 | 0.5959 ± 0.0022 | 1.044 |
| all ages | late_bloomer | 91 | 5 | 0.5974 ± 0.0315 | 0.5230 ± 0.0143 | 0.593 |
| all ages | sudden | 13 | 5 | 0.9270 ± 0.0239 | 0.6066 ± 0.0059 | 0.846 |
| all ages | steady | 64 | 5 | 0.5517 ± 0.0228 | 0.5101 ± 0.0123 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 5 | 0.2483 ± 0.0024 | 0.3651 ± 0.0016 | 0.237 |
| all ages | all buckets | 12885 | 5 | 0.6617 ± 0.0049 | 0.5159 ± 0.0019 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 5 | 0.1480 ± 0.0142 | 0.2782 ± 0.0133 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 5 | 0.7717 ± 0.0122 | 0.5795 ± 0.0068 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 5 | 1.8290 ± 0.0284 | 0.8993 ± 0.0132 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 5 | 6.3453 ± 0.1004 | 1.2906 ± 0.0347 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 5 | 0.6747 ± 0.0206 | 0.6040 ± 0.0094 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 5 | 0.6065 ± 0.0048 | 0.4165 ± 0.0053 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 5 | 1.1902 ± 0.0146 | 0.5224 ± 0.0094 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 5 | 4.5102 ± 0.0836 | 0.8017 ± 0.0148 | 7.976 |
| all ages | growth 0 | 7914 | 5 | 0.3660 ± 0.0160 | 0.4432 ± 0.0097 | 0.000 |
| all ages | growth 1 | 2822 | 5 | 0.6840 ± 0.0075 | 0.4996 ± 0.0059 | 1.000 |
| all ages | growth 2-5 | 2007 | 5 | 1.4690 ± 0.0196 | 0.7119 ± 0.0104 | 2.625 |
| all ages | growth 6+ | 142 | 5 | 5.2856 ± 0.0846 | 1.0368 ± 0.0240 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 5 | 0.2556 ± 0.0024 | 0.3720 ± 0.0016 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 5 | 0.9489 ± 0.0093 | 0.6125 ± 0.0041 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 5 | 0.2798 ± 0.0078 | 0.3763 ± 0.0045 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 5 | 0.9556 ± 0.0070 | 0.5906 ± 0.0029 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 5 | 0.2615 ± 0.0035 | 0.3731 ± 0.0021 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 5 | 0.9531 ± 0.0063 | 0.5989 ± 0.0021 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 5 | 0.5027 ± 0.0081 | 0.4723 ± 0.0038 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 5 | 0.7262 ± 0.0134 | 0.5670 ± 0.0054 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 5 | 1.2028 ± 0.0028 | 0.6072 ± 0.0018 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## tabemb_trajectory

CSV `models/cdchgn_style/tabemb_trajectory_predictions_all_seeds.csv`, column `predicted_growth`.

| age stratum | bucket | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 5 | 0.9638 ± 0.0060 | 0.6100 ± 0.0035 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 5 | 0.5953 ± 0.0116 | 0.5171 ± 0.0079 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 5 | 0.9416 ± 0.0574 | 0.5248 ± 0.0174 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 5 | 0.6447 ± 0.0100 | 0.5230 ± 0.0083 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 5 | 0.2565 ± 0.0115 | 0.3706 ± 0.0055 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 5 | 0.5396 ± 0.0078 | 0.4811 ± 0.0025 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 5 | 0.9599 ± 0.0039 | 0.5938 ± 0.0017 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 5 | 1.1284 ± 0.0200 | 0.7634 ± 0.0096 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 5 | 0.5867 ± 0.0646 | 0.5418 ± 0.0279 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 5 | 0.2302 ± 0.0125 | 0.3429 ± 0.0087 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 5 | 0.8320 ± 0.0045 | 0.5587 ± 0.0021 | 0.861 |
| all ages | early_bloomer | 7610 | 5 | 0.9613 ± 0.0034 | 0.5996 ± 0.0011 | 1.044 |
| all ages | late_bloomer | 91 | 5 | 0.5953 ± 0.0116 | 0.5171 ± 0.0079 | 0.593 |
| all ages | sudden | 13 | 5 | 1.0278 ± 0.0314 | 0.6460 ± 0.0102 | 0.846 |
| all ages | steady | 64 | 5 | 0.6012 ± 0.0477 | 0.5373 ± 0.0220 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 5 | 0.2512 ± 0.0116 | 0.3652 ± 0.0060 | 0.237 |
| all ages | all buckets | 12885 | 5 | 0.6755 ± 0.0061 | 0.5186 ± 0.0020 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 5 | 0.1687 ± 0.0219 | 0.2966 ± 0.0182 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 5 | 0.7531 ± 0.0217 | 0.5669 ± 0.0101 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 5 | 1.7806 ± 0.0274 | 0.8704 ± 0.0166 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 5 | 6.3866 ± 0.1136 | 1.2785 ± 0.0296 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 5 | 0.7233 ± 0.0130 | 0.6257 ± 0.0055 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 5 | 0.5966 ± 0.0078 | 0.4036 ± 0.0046 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 5 | 1.1734 ± 0.0071 | 0.5007 ± 0.0039 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 5 | 4.7710 ± 0.0860 | 0.8437 ± 0.0172 | 7.976 |
| all ages | growth 0 | 7914 | 5 | 0.3983 ± 0.0178 | 0.4623 ± 0.0098 | 0.000 |
| all ages | growth 1 | 2822 | 5 | 0.6700 ± 0.0123 | 0.4870 ± 0.0069 | 1.000 |
| all ages | growth 2-5 | 2007 | 5 | 1.4384 ± 0.0147 | 0.6870 ± 0.0104 | 2.625 |
| all ages | growth 6+ | 142 | 5 | 5.4537 ± 0.0947 | 1.0496 ± 0.0228 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 5 | 0.2574 ± 0.0114 | 0.3713 ± 0.0056 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 5 | 0.9576 ± 0.0057 | 0.6084 ± 0.0033 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 5 | 0.2903 ± 0.0072 | 0.3821 ± 0.0047 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 5 | 0.9840 ± 0.0043 | 0.5989 ± 0.0020 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 5 | 0.2653 ± 0.0102 | 0.3739 ± 0.0051 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 5 | 0.9742 ± 0.0037 | 0.6025 ± 0.0011 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 5 | 0.5177 ± 0.0062 | 0.4785 ± 0.0033 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 5 | 0.7506 ± 0.0103 | 0.5748 ± 0.0047 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 5 | 1.2372 ± 0.0028 | 0.6164 ± 0.0013 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## tabemb_both

CSV `models/cdchgn_style/tabemb_both_predictions_all_seeds.csv`, column `predicted_growth`.

| age stratum | bucket | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 5 | 0.9501 ± 0.0067 | 0.6116 ± 0.0032 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 5 | 0.5609 ± 0.0293 | 0.5044 ± 0.0152 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 5 | 0.7952 ± 0.1592 | 0.4514 ± 0.1031 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 5 | 0.6366 ± 0.0528 | 0.5227 ± 0.0301 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 5 | 0.2490 ± 0.0036 | 0.3676 ± 0.0020 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 5 | 0.5292 ± 0.0042 | 0.4803 ± 0.0010 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 5 | 0.9368 ± 0.0159 | 0.5875 ± 0.0053 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 5 | 1.0587 ± 0.1049 | 0.7363 ± 0.0392 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 5 | 0.4846 ± 0.0577 | 0.4883 ± 0.0288 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 5 | 0.2184 ± 0.0085 | 0.3358 ± 0.0065 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 5 | 0.8102 ± 0.0142 | 0.5520 ± 0.0052 | 0.861 |
| all ages | early_bloomer | 7610 | 5 | 0.9415 ± 0.0117 | 0.5961 ± 0.0028 | 1.044 |
| all ages | late_bloomer | 91 | 5 | 0.5609 ± 0.0293 | 0.5044 ± 0.0152 | 0.593 |
| all ages | sudden | 13 | 5 | 0.9168 ± 0.1041 | 0.6029 ± 0.0449 | 0.846 |
| all ages | steady | 64 | 5 | 0.5226 ± 0.0524 | 0.4973 ± 0.0266 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 5 | 0.2429 ± 0.0046 | 0.3614 ± 0.0029 | 0.237 |
| all ages | all buckets | 12885 | 5 | 0.6598 ± 0.0083 | 0.5148 ± 0.0025 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 5 | 0.1396 ± 0.0171 | 0.2709 ± 0.0168 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 5 | 0.7828 ± 0.0167 | 0.5819 ± 0.0096 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 5 | 1.8128 ± 0.0375 | 0.8938 ± 0.0185 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 5 | 6.3183 ± 0.0649 | 1.3006 ± 0.0279 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 5 | 0.6732 ± 0.0378 | 0.6042 ± 0.0174 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 5 | 0.6174 ± 0.0090 | 0.4200 ± 0.0104 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 5 | 1.1919 ± 0.0228 | 0.5230 ± 0.0174 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 5 | 4.5445 ± 0.0522 | 0.8089 ± 0.0125 | 7.976 |
| all ages | growth 0 | 7914 | 5 | 0.3605 ± 0.0251 | 0.4406 ± 0.0156 | 0.000 |
| all ages | growth 1 | 2822 | 5 | 0.6949 ± 0.0124 | 0.5024 ± 0.0098 | 1.000 |
| all ages | growth 2-5 | 2007 | 5 | 1.4630 ± 0.0291 | 0.7091 ± 0.0169 | 2.625 |
| all ages | growth 6+ | 142 | 5 | 5.2940 ± 0.0532 | 1.0453 ± 0.0169 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 5 | 0.2500 ± 0.0036 | 0.3684 ± 0.0020 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 5 | 0.9428 ± 0.0073 | 0.6094 ± 0.0029 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 5 | 0.2743 ± 0.0102 | 0.3738 ± 0.0065 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 5 | 0.9606 ± 0.0158 | 0.5924 ± 0.0053 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 5 | 0.2559 ± 0.0047 | 0.3697 ± 0.0029 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 5 | 0.9540 ± 0.0118 | 0.5988 ± 0.0028 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 5 | 0.4966 ± 0.0187 | 0.4699 ± 0.0080 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 5 | 0.7340 ± 0.0186 | 0.5699 ± 0.0067 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 5 | 1.2095 ± 0.0089 | 0.6095 ± 0.0033 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## emb_kw_sage

CSV `models/cdchgn_style/stage1_emb_kw_sage/predictions_all_seeds.csv`, column `predicted_growth`.

| age stratum | bucket | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 5 | 1.0134 ± 0.0059 | 0.6594 ± 0.0124 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 5 | 0.6708 ± 0.0589 | 0.5494 ± 0.0204 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 5 | 0.6063 ± 0.0232 | 0.3455 ± 0.0143 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 5 | 0.9141 ± 0.0697 | 0.6728 ± 0.0267 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 5 | 0.2561 ± 0.0251 | 0.3710 ± 0.0130 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 5 | 0.5601 ± 0.0170 | 0.5070 ± 0.0037 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 5 | 0.9448 ± 0.0179 | 0.6024 ± 0.0053 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 5 | 0.9009 ± 0.1830 | 0.6711 ± 0.0615 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 5 | 0.4252 ± 0.0221 | 0.4456 ± 0.0097 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 5 | 0.2129 ± 0.0053 | 0.3314 ± 0.0035 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 5 | 0.8152 ± 0.0157 | 0.5642 ± 0.0049 | 0.861 |
| all ages | early_bloomer | 7610 | 5 | 0.9692 ± 0.0127 | 0.6232 ± 0.0043 | 1.044 |
| all ages | late_bloomer | 91 | 5 | 0.6708 ± 0.0589 | 0.5494 ± 0.0204 | 0.593 |
| all ages | sudden | 13 | 5 | 0.7423 ± 0.0894 | 0.5220 ± 0.0377 | 0.846 |
| all ages | steady | 64 | 5 | 0.5474 ± 0.0298 | 0.5120 ± 0.0127 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 5 | 0.2474 ± 0.0211 | 0.3634 ± 0.0113 | 0.237 |
| all ages | all buckets | 12885 | 5 | 0.6787 ± 0.0161 | 0.5343 ± 0.0038 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 5 | 0.1453 ± 0.0523 | 0.2765 ± 0.0437 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 5 | 0.8331 ± 0.0413 | 0.5987 ± 0.0242 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 5 | 1.9168 ± 0.0870 | 0.9617 ± 0.0456 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 5 | 6.7956 ± 0.0851 | 1.4403 ± 0.0548 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 5 | 0.5553 ± 0.0570 | 0.5508 ± 0.0279 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 5 | 0.6877 ± 0.0298 | 0.4781 ± 0.0208 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 5 | 1.3845 ± 0.0564 | 0.6519 ± 0.0355 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 5 | 5.6785 ± 0.0692 | 1.0171 ± 0.0244 | 7.976 |
| all ages | growth 0 | 7914 | 5 | 0.3150 ± 0.0538 | 0.4132 ± 0.0328 | 0.000 |
| all ages | growth 1 | 2822 | 5 | 0.7559 ± 0.0329 | 0.5381 ± 0.0220 | 1.000 |
| all ages | growth 2-5 | 2007 | 5 | 1.6169 ± 0.0697 | 0.8020 ± 0.0398 | 2.625 |
| all ages | growth 6+ | 142 | 5 | 6.1505 ± 0.0729 | 1.2141 ± 0.0385 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 5 | 0.2582 ± 0.0257 | 0.3724 ± 0.0134 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 5 | 1.0072 ± 0.0061 | 0.6573 ± 0.0118 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 5 | 0.2824 ± 0.0127 | 0.3818 ± 0.0070 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 5 | 0.9647 ± 0.0172 | 0.6055 ± 0.0054 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 5 | 0.2641 ± 0.0223 | 0.3747 ± 0.0117 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 5 | 0.9805 ± 0.0124 | 0.6254 ± 0.0047 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 5 | 0.4890 ± 0.0135 | 0.4761 ± 0.0048 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 5 | 0.7394 ± 0.0322 | 0.5857 ± 0.0117 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 5 | 1.2271 ± 0.0055 | 0.6232 ± 0.0062 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## emb_traj_sage

CSV `models/cdchgn_style/stage1_emb_traj_sage/predictions_all_seeds.csv`, column `predicted_growth`.

| age stratum | bucket | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 5 | 1.0289 ± 0.0096 | 0.6788 ± 0.0056 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 5 | 0.6814 ± 0.0288 | 0.5667 ± 0.0122 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 5 | 0.9323 ± 0.0723 | 0.5223 ± 0.0202 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 5 | 0.9341 ± 0.0519 | 0.6944 ± 0.0239 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 5 | 0.2431 ± 0.0000 | 0.3640 ± 0.0000 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 5 | 0.5590 ± 0.0041 | 0.5143 ± 0.0029 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 5 | 0.9405 ± 0.0164 | 0.6078 ± 0.0066 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 5 | 0.6971 ± 0.1126 | 0.5987 ± 0.0537 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 5 | 0.4515 ± 0.0487 | 0.4600 ± 0.0314 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 5 | 0.2105 ± 0.0000 | 0.3298 ± 0.0000 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 5 | 0.8112 ± 0.0137 | 0.5688 ± 0.0059 | 0.861 |
| all ages | early_bloomer | 7610 | 5 | 0.9719 ± 0.0130 | 0.6339 ± 0.0052 | 1.044 |
| all ages | late_bloomer | 91 | 5 | 0.6814 ± 0.0288 | 0.5667 ± 0.0122 | 0.593 |
| all ages | sudden | 13 | 5 | 0.8237 ± 0.0839 | 0.5593 ± 0.0314 | 0.846 |
| all ages | steady | 64 | 5 | 0.5722 ± 0.0403 | 0.5287 ± 0.0218 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 5 | 0.2365 ± 0.0000 | 0.3574 ± 0.0000 | 0.237 |
| all ages | all buckets | 12885 | 5 | 0.6762 ± 0.0080 | 0.5403 ± 0.0036 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 5 | 0.1244 ± 0.0159 | 0.2640 ± 0.0178 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 5 | 0.8943 ± 0.0256 | 0.6198 ± 0.0112 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 5 | 1.9315 ± 0.0478 | 0.9931 ± 0.0175 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 5 | 6.7195 ± 0.0477 | 1.4573 ± 0.0350 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 5 | 0.5313 ± 0.0397 | 0.5459 ± 0.0205 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 5 | 0.7796 ± 0.0442 | 0.5083 ± 0.0175 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 5 | 1.3283 ± 0.0412 | 0.6621 ± 0.0198 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 5 | 5.4436 ± 0.0658 | 0.9638 ± 0.0173 | 7.976 |
| all ages | growth 0 | 7914 | 5 | 0.2929 ± 0.0240 | 0.4053 ± 0.0171 | 0.000 |
| all ages | growth 1 | 2822 | 5 | 0.8334 ± 0.0345 | 0.5633 ± 0.0134 | 1.000 |
| all ages | growth 2-5 | 2007 | 5 | 1.5916 ± 0.0425 | 0.8231 ± 0.0174 | 2.625 |
| all ages | growth 6+ | 142 | 5 | 5.9827 ± 0.0448 | 1.1975 ± 0.0218 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 5 | 0.2441 ± 0.0000 | 0.3648 ± 0.0000 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 5 | 1.0254 ± 0.0102 | 0.6776 ± 0.0055 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 5 | 0.2556 ± 0.0062 | 0.3643 ± 0.0038 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 5 | 0.9672 ± 0.0166 | 0.6140 ± 0.0069 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 5 | 0.2469 ± 0.0015 | 0.3647 ± 0.0009 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 5 | 0.9889 ± 0.0133 | 0.6385 ± 0.0054 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 5 | 0.4479 ± 0.0080 | 0.4593 ± 0.0033 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 5 | 0.7427 ± 0.0281 | 0.5908 ± 0.0101 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 5 | 1.2542 ± 0.0175 | 0.6438 ± 0.0091 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## emb_both_sage

CSV `models/cdchgn_style/stage1_emb_both_sage/predictions_all_seeds.csv`, column `predicted_growth`.

| age stratum | bucket | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 5 | 1.0365 ± 0.0189 | 0.6651 ± 0.0131 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 5 | 0.7003 ± 0.0375 | 0.5679 ± 0.0180 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 5 | 0.8721 ± 0.1143 | 0.4944 ± 0.0762 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 5 | 0.9658 ± 0.0583 | 0.7118 ± 0.0220 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 5 | 0.2431 ± 0.0000 | 0.3640 ± 0.0000 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 5 | 0.5623 ± 0.0080 | 0.5074 ± 0.0069 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 5 | 0.9801 ± 0.0225 | 0.6184 ± 0.0124 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 5 | 0.7722 ± 0.2004 | 0.6127 ± 0.0863 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 5 | 0.5243 ± 0.0405 | 0.5019 ± 0.0238 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 5 | 0.2105 ± 0.0000 | 0.3298 ± 0.0000 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 5 | 0.8444 ± 0.0183 | 0.5783 ± 0.0107 | 0.861 |
| all ages | early_bloomer | 7610 | 5 | 1.0001 ± 0.0208 | 0.6354 ± 0.0120 | 1.044 |
| all ages | late_bloomer | 91 | 5 | 0.7003 ± 0.0375 | 0.5679 ± 0.0180 | 0.593 |
| all ages | sudden | 13 | 5 | 0.8260 ± 0.0988 | 0.5554 ± 0.0443 | 0.846 |
| all ages | steady | 64 | 5 | 0.6347 ± 0.0425 | 0.5619 ± 0.0206 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 5 | 0.2365 ± 0.0000 | 0.3574 ± 0.0000 | 0.237 |
| all ages | all buckets | 12885 | 5 | 0.6934 ± 0.0125 | 0.5415 ± 0.0084 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 5 | 0.1630 ± 0.0292 | 0.3015 ± 0.0276 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 5 | 0.8644 ± 0.0438 | 0.5977 ± 0.0188 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 5 | 1.8101 ± 0.0896 | 0.9348 ± 0.0404 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 5 | 6.5476 ± 0.1017 | 1.3619 ± 0.0532 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 5 | 0.6391 ± 0.0325 | 0.5990 ± 0.0187 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 5 | 0.7572 ± 0.0510 | 0.4814 ± 0.0151 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 5 | 1.2271 ± 0.0459 | 0.6007 ± 0.0208 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 5 | 5.3603 ± 0.0636 | 0.9275 ± 0.0243 | 7.976 |
| all ages | growth 0 | 7914 | 5 | 0.3601 ± 0.0293 | 0.4494 ± 0.0202 | 0.000 |
| all ages | growth 1 | 2822 | 5 | 0.8074 ± 0.0470 | 0.5391 ± 0.0164 | 1.000 |
| all ages | growth 2-5 | 2007 | 5 | 1.4816 ± 0.0627 | 0.7647 ± 0.0305 | 2.625 |
| all ages | growth 6+ | 142 | 5 | 5.8620 ± 0.0719 | 1.1317 ± 0.0355 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 5 | 0.2441 ± 0.0001 | 0.3647 ± 0.0001 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 5 | 1.0334 ± 0.0198 | 0.6645 ± 0.0130 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 5 | 0.2733 ± 0.0069 | 0.3764 ± 0.0045 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 5 | 1.0046 ± 0.0231 | 0.6233 ± 0.0127 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 5 | 0.2512 ± 0.0017 | 0.3675 ± 0.0011 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 5 | 1.0154 ± 0.0216 | 0.6390 ± 0.0122 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 5 | 0.4748 ± 0.0099 | 0.4705 ± 0.0045 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 5 | 0.8167 ± 0.0325 | 0.6181 ± 0.0158 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 5 | 1.2535 ± 0.0238 | 0.6358 ± 0.0160 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## emb_title_sage

CSV `models/cdchgn_style/stage1_emb_title_sage/predictions_all_seeds.csv`, column `predicted_growth`.

| age stratum | bucket | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 5 | 1.0049 ± 0.0130 | 0.6563 ± 0.0168 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 5 | 0.6721 ± 0.0549 | 0.5537 ± 0.0215 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 5 | 0.6561 ± 0.0852 | 0.3825 ± 0.0472 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 5 | 0.7556 ± 0.0420 | 0.5984 ± 0.0195 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 5 | 0.2575 ± 0.0190 | 0.3717 ± 0.0101 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 5 | 0.5573 ± 0.0115 | 0.5056 ± 0.0053 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 5 | 0.9245 ± 0.0220 | 0.5926 ± 0.0098 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 5 | 0.9362 ± 0.1574 | 0.6817 ± 0.0655 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 5 | 0.3841 ± 0.0499 | 0.4161 ± 0.0233 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 5 | 0.2128 ± 0.0043 | 0.3309 ± 0.0021 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 5 | 0.7982 ± 0.0184 | 0.5554 ± 0.0085 | 0.861 |
| all ages | early_bloomer | 7610 | 5 | 0.9530 ± 0.0170 | 0.6160 ± 0.0097 | 1.044 |
| all ages | late_bloomer | 91 | 5 | 0.6721 ± 0.0549 | 0.5537 ± 0.0215 | 0.593 |
| all ages | sudden | 13 | 5 | 0.7854 ± 0.1085 | 0.5419 ± 0.0519 | 0.846 |
| all ages | steady | 64 | 5 | 0.4769 ± 0.0434 | 0.4685 ± 0.0186 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 5 | 0.2485 ± 0.0158 | 0.3639 ± 0.0085 | 0.237 |
| all ages | all buckets | 12885 | 5 | 0.6693 ± 0.0144 | 0.5294 ± 0.0062 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 5 | 0.1454 ± 0.0479 | 0.2753 ± 0.0436 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 5 | 0.8137 ± 0.0562 | 0.5921 ± 0.0289 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 5 | 1.9237 ± 0.0891 | 0.9634 ± 0.0460 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 5 | 6.7961 ± 0.0801 | 1.4471 ± 0.0477 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 5 | 0.5261 ± 0.0557 | 0.5338 ± 0.0301 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 5 | 0.6752 ± 0.0395 | 0.4790 ± 0.0209 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 5 | 1.3954 ± 0.0571 | 0.6524 ± 0.0314 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 5 | 5.6844 ± 0.0589 | 1.0178 ± 0.0165 | 7.976 |
| all ages | growth 0 | 7914 | 5 | 0.3030 ± 0.0504 | 0.4033 ± 0.0336 | 0.000 |
| all ages | growth 1 | 2822 | 5 | 0.7401 ± 0.0436 | 0.5350 ± 0.0240 | 1.000 |
| all ages | growth 2-5 | 2007 | 5 | 1.6260 ± 0.0708 | 0.8031 ± 0.0383 | 2.625 |
| all ages | growth 6+ | 142 | 5 | 6.1541 ± 0.0675 | 1.2178 ± 0.0316 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 5 | 0.2592 ± 0.0194 | 0.3730 ± 0.0104 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 5 | 0.9988 ± 0.0123 | 0.6542 ± 0.0161 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 5 | 0.2752 ± 0.0093 | 0.3748 ± 0.0042 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 5 | 0.9450 ± 0.0217 | 0.5963 ± 0.0097 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 5 | 0.2631 ± 0.0168 | 0.3734 ± 0.0087 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 5 | 0.9651 ± 0.0167 | 0.6186 ± 0.0096 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 5 | 0.4761 ± 0.0118 | 0.4681 ± 0.0046 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 5 | 0.7134 ± 0.0358 | 0.5716 ± 0.0156 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 5 | 1.2147 ± 0.0139 | 0.6186 ± 0.0095 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## keyword_k20

CSV `models/cdchgn_style/keyword_k20_predictions_all_seeds.csv`, column `predicted_growth`.

| age stratum | bucket | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 5 | 0.9576 ± 0.0057 | 0.6111 ± 0.0036 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 5 | 0.6172 ± 0.0319 | 0.5340 ± 0.0176 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 5 | 0.7744 ± 0.0394 | 0.4398 ± 0.0252 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 5 | 0.7133 ± 0.0631 | 0.5672 ± 0.0547 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 5 | 0.2531 ± 0.0030 | 0.3699 ± 0.0023 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 5 | 0.5355 ± 0.0036 | 0.4816 ± 0.0026 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 5 | 0.9455 ± 0.0088 | 0.5893 ± 0.0039 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 5 | 1.1262 ± 0.0208 | 0.7603 ± 0.0103 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 5 | 0.5496 ± 0.0575 | 0.5232 ± 0.0292 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 5 | 0.2215 ± 0.0038 | 0.3375 ± 0.0023 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 5 | 0.8185 ± 0.0077 | 0.5540 ± 0.0036 | 0.861 |
| all ages | early_bloomer | 7610 | 5 | 0.9498 ± 0.0063 | 0.5971 ± 0.0027 | 1.044 |
| all ages | late_bloomer | 91 | 5 | 0.6172 ± 0.0319 | 0.5340 ± 0.0176 | 0.593 |
| all ages | sudden | 13 | 5 | 0.9368 ± 0.0241 | 0.6093 ± 0.0109 | 0.846 |
| all ages | steady | 64 | 5 | 0.5905 ± 0.0481 | 0.5350 ± 0.0281 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 5 | 0.2468 ± 0.0020 | 0.3636 ± 0.0017 | 0.237 |
| all ages | all buckets | 12885 | 5 | 0.6670 ± 0.0042 | 0.5165 ± 0.0021 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 5 | 0.1536 ± 0.0051 | 0.2835 ± 0.0042 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 5 | 0.7649 ± 0.0120 | 0.5751 ± 0.0044 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 5 | 1.8098 ± 0.0087 | 0.8866 ± 0.0068 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 5 | 6.3952 ± 0.0666 | 1.2971 ± 0.0232 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 5 | 0.6992 ± 0.0128 | 0.6156 ± 0.0056 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 5 | 0.6036 ± 0.0051 | 0.4100 ± 0.0037 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 5 | 1.1728 ± 0.0063 | 0.5062 ± 0.0035 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 5 | 4.6226 ± 0.0347 | 0.8163 ± 0.0070 | 7.976 |
| all ages | growth 0 | 7914 | 5 | 0.3795 ± 0.0064 | 0.4516 ± 0.0037 | 0.000 |
| all ages | growth 1 | 2822 | 5 | 0.6793 ± 0.0075 | 0.4943 ± 0.0031 | 1.000 |
| all ages | growth 2-5 | 2007 | 5 | 1.4508 ± 0.0023 | 0.6982 ± 0.0032 | 2.625 |
| all ages | growth 6+ | 142 | 5 | 5.3716 ± 0.0369 | 1.0468 ± 0.0124 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 5 | 0.2543 ± 0.0031 | 0.3708 ± 0.0023 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 5 | 0.9520 ± 0.0054 | 0.6099 ± 0.0036 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 5 | 0.2838 ± 0.0074 | 0.3786 ± 0.0040 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 5 | 0.9685 ± 0.0091 | 0.5940 ± 0.0041 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 5 | 0.2614 ± 0.0025 | 0.3727 ± 0.0017 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 5 | 0.9624 ± 0.0064 | 0.6000 ± 0.0027 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 5 | 0.5093 ± 0.0071 | 0.4752 ± 0.0034 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 5 | 0.7342 ± 0.0149 | 0.5684 ± 0.0072 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 5 | 1.2210 ± 0.0029 | 0.6122 ± 0.0012 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## keyword_k50

CSV `models/cdchgn_style/keyword_k50_predictions_all_seeds.csv`, column `predicted_growth`.

| age stratum | bucket | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 5 | 0.9557 ± 0.0041 | 0.6104 ± 0.0082 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 5 | 0.6191 ± 0.0229 | 0.5330 ± 0.0095 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 5 | 0.7603 ± 0.0533 | 0.4274 ± 0.0320 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 5 | 0.6720 ± 0.0899 | 0.5343 ± 0.0473 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 5 | 0.2585 ± 0.0126 | 0.3723 ± 0.0066 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 5 | 0.5379 ± 0.0084 | 0.4823 ± 0.0019 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 5 | 0.9492 ± 0.0157 | 0.5916 ± 0.0052 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 5 | 1.1189 ± 0.0112 | 0.7597 ± 0.0042 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 5 | 0.5711 ± 0.0418 | 0.5356 ± 0.0206 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 5 | 0.2288 ± 0.0125 | 0.3428 ± 0.0086 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 5 | 0.8229 ± 0.0149 | 0.5567 ± 0.0054 | 0.861 |
| all ages | early_bloomer | 7610 | 5 | 0.9515 ± 0.0113 | 0.5984 ± 0.0015 | 1.044 |
| all ages | late_bloomer | 91 | 5 | 0.6191 ± 0.0229 | 0.5330 ± 0.0095 | 0.593 |
| all ages | sudden | 13 | 5 | 0.9258 ± 0.0245 | 0.6042 ± 0.0100 | 0.846 |
| all ages | steady | 64 | 5 | 0.5963 ± 0.0507 | 0.5354 ± 0.0260 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 5 | 0.2525 ± 0.0125 | 0.3666 ± 0.0069 | 0.237 |
| all ages | all buckets | 12885 | 5 | 0.6703 ± 0.0113 | 0.5182 ± 0.0024 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 5 | 0.1668 ± 0.0346 | 0.2943 ± 0.0301 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 5 | 0.7483 ± 0.0384 | 0.5663 ± 0.0199 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 5 | 1.7891 ± 0.0636 | 0.8787 ± 0.0392 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 5 | 6.3140 ± 0.0561 | 1.2749 ± 0.0098 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 5 | 0.7116 ± 0.0374 | 0.6213 ± 0.0159 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 5 | 0.6094 ± 0.0116 | 0.4104 ± 0.0093 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 5 | 1.1553 ± 0.0179 | 0.5011 ± 0.0165 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 5 | 4.5904 ± 0.0508 | 0.8107 ± 0.0055 | 7.976 |
| all ages | growth 0 | 7914 | 5 | 0.3923 ± 0.0356 | 0.4590 ± 0.0201 | 0.000 |
| all ages | growth 1 | 2822 | 5 | 0.6745 ± 0.0237 | 0.4897 ± 0.0148 | 1.000 |
| all ages | growth 2-5 | 2007 | 5 | 1.4319 ± 0.0377 | 0.6917 ± 0.0284 | 2.625 |
| all ages | growth 6+ | 142 | 5 | 5.3187 ± 0.0519 | 1.0326 ± 0.0066 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 5 | 0.2594 ± 0.0125 | 0.3730 ± 0.0065 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 5 | 0.9502 ± 0.0047 | 0.6091 ± 0.0081 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 5 | 0.2873 ± 0.0205 | 0.3811 ± 0.0128 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 5 | 0.9732 ± 0.0137 | 0.5967 ± 0.0043 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 5 | 0.2661 ± 0.0143 | 0.3750 ± 0.0079 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 5 | 0.9646 ± 0.0100 | 0.6014 ± 0.0017 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 5 | 0.5193 ± 0.0187 | 0.4804 ± 0.0095 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 5 | 0.7402 ± 0.0221 | 0.5716 ± 0.0070 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 5 | 1.2183 ± 0.0044 | 0.6124 ± 0.0011 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## stage1_decay

CSV `models/cdchgn_style/stage1_decay_alpha0.1/predictions_all_seeds.csv`, column `predicted_growth`.

| age stratum | bucket | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 5 | 0.9931 ± 0.0279 | 0.6582 ± 0.0209 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 5 | 0.6348 ± 0.0169 | 0.5462 ± 0.0146 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 5 | 0.8607 ± 0.2064 | 0.4866 ± 0.0656 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 5 | 0.8610 ± 0.0963 | 0.6553 ± 0.0480 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 5 | 0.2468 ± 0.0033 | 0.3662 ± 0.0019 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 5 | 0.5464 ± 0.0110 | 0.5043 ± 0.0103 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 5 | 0.8972 ± 0.0288 | 0.5876 ± 0.0164 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 5 | 0.9886 ± 0.2920 | 0.7178 ± 0.1238 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 5 | 0.4490 ± 0.0546 | 0.4579 ± 0.0348 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 5 | 0.2105 ± 0.0000 | 0.3298 ± 0.0000 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 5 | 0.7761 ± 0.0237 | 0.5512 ± 0.0142 | 0.861 |
| all ages | early_bloomer | 7610 | 5 | 0.9313 ± 0.0275 | 0.6136 ± 0.0175 | 1.044 |
| all ages | late_bloomer | 91 | 5 | 0.6348 ± 0.0169 | 0.5462 ± 0.0146 | 0.593 |
| all ages | sudden | 13 | 5 | 0.9198 ± 0.1727 | 0.6074 ± 0.0695 | 0.846 |
| all ages | steady | 64 | 5 | 0.5520 ± 0.0637 | 0.5145 ± 0.0376 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 5 | 0.2395 ± 0.0026 | 0.3592 ± 0.0015 | 0.237 |
| all ages | all buckets | 12885 | 5 | 0.6531 ± 0.0164 | 0.5266 ± 0.0118 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 5 | 0.1028 ± 0.0247 | 0.2340 ± 0.0295 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 5 | 0.8621 ± 0.0361 | 0.6172 ± 0.0148 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 5 | 1.9867 ± 0.0650 | 0.9929 ± 0.0350 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 5 | 6.8402 ± 0.0434 | 1.4635 ± 0.0473 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 5 | 0.4406 ± 0.0574 | 0.4906 ± 0.0311 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 5 | 0.7344 ± 0.0638 | 0.5111 ± 0.0286 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 5 | 1.4462 ± 0.0405 | 0.6951 ± 0.0378 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 5 | 5.6978 ± 0.0992 | 1.0414 ± 0.0240 | 7.976 |
| all ages | growth 0 | 7914 | 5 | 0.2426 ± 0.0368 | 0.3631 ± 0.0279 | 0.000 |
| all ages | growth 1 | 2822 | 5 | 0.7943 ± 0.0501 | 0.5634 ± 0.0206 | 1.000 |
| all ages | growth 2-5 | 2007 | 5 | 1.6822 ± 0.0482 | 0.8382 ± 0.0347 | 2.625 |
| all ages | growth 6+ | 142 | 5 | 6.1805 ± 0.0695 | 1.2375 ± 0.0319 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 5 | 0.2483 ± 0.0035 | 0.3673 ± 0.0020 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 5 | 0.9878 ± 0.0272 | 0.6565 ± 0.0203 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 5 | 0.2536 ± 0.0082 | 0.3627 ± 0.0050 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 5 | 0.9227 ± 0.0282 | 0.5934 ± 0.0162 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 5 | 0.2496 ± 0.0034 | 0.3662 ± 0.0020 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 5 | 0.9469 ± 0.0268 | 0.6177 ± 0.0173 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 5 | 0.4567 ± 0.0157 | 0.4624 ± 0.0093 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 5 | 0.6647 ± 0.0366 | 0.5571 ± 0.0157 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 5 | 1.2160 ± 0.0234 | 0.6248 ± 0.0195 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]

