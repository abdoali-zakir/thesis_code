# Track A temporal buckets (origin 2024, history through 2024 only)

Rules in order: early_bloomer, late_bloomer, sudden, steady; zero-history papers kept separate. age_1y = published 2024, age_2y = published 2023. Predictions clipped at 0. See scripts/temporal/buckets.py for definitions.

Slice families (slice 2): actual-2025-growth tier is outcome-conditioned (it splits on the label) and is a diagnostic only; cites_2024 is history (calendar-2024 citations, zero vs non-zero); the acceleration tercile is for age-2 papers only, on cites_2024 minus cites_2023, with edges reported per table.

Where a CSV has one row per seed, MAE and RMSLE are the mean ± std across seeds (n is the paper count of one seed). A single shipped run (Thesis B, or a model with only seed 0 saved) has no ±.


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
| age_1y (pub 2024) | early_bloomer | 2702 | 5 | 1.0059 ± 0.0225 | 0.6503 ± 0.0304 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 5 | 0.6906 ± 0.0938 | 0.5653 ± 0.0444 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 5 | 0.8453 ± 0.1058 | 0.4784 ± 0.0624 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 5 | 0.8398 ± 0.0945 | 0.6444 ± 0.0405 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 5 | 0.3248 ± 0.1287 | 0.4076 ± 0.0656 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 5 | 0.5982 ± 0.0832 | 0.5210 ± 0.0203 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 5 | 0.9141 ± 0.0488 | 0.5931 ± 0.0150 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 5 | 0.8375 ± 0.1139 | 0.6593 ± 0.0477 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 5 | 0.4815 ± 0.0669 | 0.4772 ± 0.0278 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 5 | 0.2278 ± 0.0274 | 0.3419 ± 0.0183 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 5 | 0.7930 ± 0.0432 | 0.5574 ± 0.0132 | 0.861 |
| all ages | early_bloomer | 7610 | 5 | 0.9467 ± 0.0391 | 0.6141 ± 0.0158 | 1.044 |
| all ages | late_bloomer | 91 | 5 | 0.6906 ± 0.0938 | 0.5653 ± 0.0444 | 0.593 |
| all ages | sudden | 13 | 5 | 0.8417 ± 0.0768 | 0.5702 ± 0.0398 | 0.846 |
| all ages | steady | 64 | 5 | 0.5710 ± 0.0632 | 0.5243 ± 0.0249 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 5 | 0.3053 ± 0.1083 | 0.3955 ± 0.0574 | 0.237 |
| all ages | all buckets | 12885 | 5 | 0.6887 ± 0.0610 | 0.5383 ± 0.0139 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 5 | 0.2201 ± 0.2111 | 0.3127 ± 0.1536 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 5 | 0.7927 ± 0.1562 | 0.5728 ± 0.0902 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 5 | 1.8855 ± 0.2381 | 0.9294 ± 0.1474 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 5 | 6.7372 ± 0.1865 | 1.4011 ± 0.1208 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 5 | 0.4798 ± 0.1521 | 0.5074 ± 0.0787 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 5 | 0.7257 ± 0.1036 | 0.4999 ± 0.0603 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 5 | 1.4388 ± 0.1095 | 0.6847 ± 0.0877 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 5 | 5.6276 ± 0.1022 | 1.0184 ± 0.0310 | 7.976 |
| all ages | growth 0 | 7914 | 5 | 0.3276 ± 0.1811 | 0.4092 ± 0.1096 | 0.000 |
| all ages | growth 1 | 2822 | 5 | 0.7571 ± 0.1265 | 0.5355 ± 0.0742 | 1.000 |
| all ages | growth 2-5 | 2007 | 5 | 1.6338 ± 0.1621 | 0.8011 ± 0.1149 | 2.625 |
| all ages | growth 6+ | 142 | 5 | 6.0964 ± 0.1242 | 1.1957 ± 0.0702 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 5 | 0.3263 ± 0.1285 | 0.4087 ± 0.0654 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 5 | 1.0008 ± 0.0229 | 0.6489 ± 0.0302 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 5 | 0.2801 ± 0.0423 | 0.3787 ± 0.0247 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 5 | 0.9369 ± 0.0450 | 0.5979 ± 0.0143 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 5 | 0.3152 ± 0.1071 | 0.4019 ± 0.0560 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 5 | 0.9607 ± 0.0365 | 0.6175 ± 0.0165 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | seeds | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 5 | 0.4792 ± 0.0483 | 0.4727 ± 0.0194 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 5 | 0.6893 ± 0.0673 | 0.5661 ± 0.0200 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 5 | 1.2196 ± 0.0230 | 0.6250 ± 0.0188 | 1.595 |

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

