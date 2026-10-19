# Track A temporal buckets (origin 2024, history through 2024 only)

Rules in order: early_bloomer, late_bloomer, sudden, steady; zero-history papers kept separate. age_1y = published 2024, age_2y = published 2023. Predictions clipped at 0. See scripts/temporal/buckets.py for definitions.

Slice families (slice 2): actual-2025-growth tier is outcome-conditioned (it splits on the label) and is a diagnostic only; cites_2024 is history (calendar-2024 citations, zero vs non-zero); the acceleration tercile is for age-2 papers only, on cites_2024 minus cites_2023, with edges reported per table.


## baseline_stageBC

CSV `models/predictions_vs_actual.csv`, column `predicted_growth_stageC`.

| age stratum | bucket | n | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 0.9770 | 0.6059 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 0.8033 | 0.5943 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 1.7447 | 0.6821 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 1.3869 | 0.8628 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 0.2747 | 0.3825 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 0.5609 | 0.4871 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 0.9774 | 0.5971 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 1.3939 | 0.8816 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 0.9226 | 0.6665 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 0.2544 | 0.3602 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 0.8535 | 0.5646 | 0.861 |
| all ages | early_bloomer | 7610 | 0.9773 | 0.6002 | 1.044 |
| all ages | late_bloomer | 91 | 0.8033 | 0.5943 | 0.593 |
| all ages | sudden | 13 | 1.5828 | 0.7805 | 0.846 |
| all ages | steady | 64 | 1.0387 | 0.7206 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 0.2706 | 0.3781 | 0.237 |
| all ages | all buckets | 12885 | 0.6969 | 0.5245 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 0.2153 | 0.3347 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 0.6951 | 0.5415 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 1.7753 | 0.8470 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 6.5849 | 1.2947 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 0.7503 | 0.6330 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 0.5262 | 0.3726 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 1.2585 | 0.5254 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 5.3751 | 0.9615 | 7.976 |
| all ages | growth 0 | 7914 | 0.4368 | 0.4812 | 0.000 |
| all ages | growth 1 | 2822 | 0.6054 | 0.4596 | 1.000 |
| all ages | growth 2-5 | 2007 | 1.4841 | 0.6846 | 2.625 |
| all ages | growth 6+ | 142 | 5.8863 | 1.1145 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 0.2777 | 0.3846 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 0.9802 | 0.6080 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 0.3207 | 0.4014 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 1.0030 | 0.6025 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 0.2881 | 0.3887 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 0.9945 | 0.6045 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 0.5560 | 0.4983 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 0.7932 | 0.5921 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 1.2205 | 0.6002 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## gnn

CSV `models/gnn_predictions_vs_actual.csv`, column `predicted_growth_gnn`.

| age stratum | bucket | n | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 0.9716 | 0.5867 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 0.6831 | 0.5283 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 0.7026 | 0.4011 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 0.8174 | 0.6154 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 0.3427 | 0.4139 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 0.5951 | 0.4909 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 0.9215 | 0.5679 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 1.0986 | 0.7382 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 0.5100 | 0.4734 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 0.2204 | 0.3370 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 0.7983 | 0.5349 | 0.861 |
| all ages | early_bloomer | 7610 | 0.9393 | 0.5746 | 1.044 |
| all ages | late_bloomer | 91 | 0.6831 | 0.5283 | 0.593 |
| all ages | sudden | 13 | 0.8854 | 0.5815 | 0.846 |
| all ages | steady | 64 | 0.5869 | 0.5126 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 0.3181 | 0.3996 | 0.237 |
| all ages | all buckets | 12885 | 0.6895 | 0.5118 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 0.3051 | 0.3826 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 0.5267 | 0.4624 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 1.8078 | 0.8214 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 6.8097 | 1.3486 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 0.6195 | 0.5627 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 0.4603 | 0.3701 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 1.4002 | 0.5798 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 5.8185 | 1.0513 | 7.976 |
| all ages | growth 0 | 7914 | 0.4352 | 0.4656 | 0.000 |
| all ages | growth 1 | 2822 | 0.4914 | 0.4159 | 1.000 |
| all ages | growth 2-5 | 2007 | 1.5781 | 0.6957 | 2.625 |
| all ages | growth 6+ | 142 | 6.2373 | 1.1860 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 0.3437 | 0.4142 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 0.9673 | 0.5863 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 0.3054 | 0.3900 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 0.9366 | 0.5690 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 0.3344 | 0.4085 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 0.9480 | 0.5755 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 0.4998 | 0.4665 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 0.7120 | 0.5503 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 1.1918 | 0.5834 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## lag_lightgbm

CSV `models/cdchgn_style/lag_lightgbm_predictions.csv`, column `predicted_growth_lag`.

| age stratum | bucket | n | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 0.9618 | 0.6075 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 0.6359 | 0.5376 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 0.9396 | 0.5237 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 0.5704 | 0.4821 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 0.2580 | 0.3719 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 0.5401 | 0.4807 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 0.9619 | 0.5955 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 1.1543 | 0.7737 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 0.6296 | 0.5583 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 0.2214 | 0.3363 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 0.8325 | 0.5596 | 0.861 |
| all ages | early_bloomer | 7610 | 0.9618 | 0.5998 | 1.044 |
| all ages | late_bloomer | 91 | 0.6359 | 0.5376 | 0.593 |
| all ages | sudden | 13 | 1.0387 | 0.6511 | 0.846 |
| all ages | steady | 64 | 0.6148 | 0.5403 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 0.2506 | 0.3650 | 0.237 |
| all ages | all buckets | 12885 | 0.6760 | 0.5188 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 0.1762 | 0.3033 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 0.7405 | 0.5618 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 1.7697 | 0.8634 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 6.3033 | 1.2651 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 0.7356 | 0.6309 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 0.5905 | 0.3989 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 1.1622 | 0.4967 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 4.5832 | 0.8061 | 7.976 |
| all ages | growth 0 | 7914 | 0.4077 | 0.4677 | 0.000 |
| all ages | growth 1 | 2822 | 0.6608 | 0.4822 | 1.000 |
| all ages | growth 2-5 | 2007 | 1.4273 | 0.6815 | 2.625 |
| all ages | growth 6+ | 142 | 5.3100 | 1.0254 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 0.2589 | 0.3726 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 0.9566 | 0.6063 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 0.2800 | 0.3750 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 0.9876 | 0.6013 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 0.2640 | 0.3732 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 0.9760 | 0.6031 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 0.5129 | 0.4759 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 0.7752 | 0.5860 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 1.2194 | 0.6106 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]


## lag_lightgbm_nolag

CSV `models/cdchgn_style/lag_lightgbm_nolag_predictions.csv`, column `predicted_growth_nolag`.

| age stratum | bucket | n | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|
| age_1y (pub 2024) | early_bloomer | 2702 | 0.9567 | 0.6085 | 1.118 |
| age_1y (pub 2024) | late_bloomer | 91 | 0.7215 | 0.5702 | 0.593 |
| age_1y (pub 2024) | sudden | 7 | 1.5411 | 0.6526 | 1.429 |
| age_1y (pub 2024) | steady | 16 | 1.3271 | 0.8446 | 0.438 |
| age_1y (pub 2024) | no_cites_through_2024 | 4081 | 0.2488 | 0.3666 | 0.243 |
| age_1y (pub 2024) | all buckets | 6897 | 0.5362 | 0.4805 | 0.592 |
| age_2y (pub 2023) | early_bloomer | 4908 | 0.9390 | 0.5808 | 1.004 |
| age_2y (pub 2023) | late_bloomer | 0 | - | - | - |
| age_2y (pub 2023) | sudden | 6 | 1.3391 | 0.8557 | 0.167 |
| age_2y (pub 2023) | steady | 48 | 0.8615 | 0.6447 | 0.271 |
| age_2y (pub 2023) | no_cites_through_2024 | 1026 | 0.2144 | 0.3328 | 0.211 |
| age_2y (pub 2023) | all buckets | 5988 | 0.8146 | 0.5473 | 0.861 |
| all ages | early_bloomer | 7610 | 0.9453 | 0.5908 | 1.044 |
| all ages | late_bloomer | 91 | 0.7215 | 0.5702 | 0.593 |
| all ages | sudden | 13 | 1.4479 | 0.7532 | 0.846 |
| all ages | steady | 64 | 0.9779 | 0.7000 | 0.312 |
| all ages | no_cites_through_2024 | 5107 | 0.2419 | 0.3600 | 0.237 |
| all ages | all buckets | 12885 | 0.6656 | 0.5127 | 0.717 |

Independent rule hits (a paper can satisfy several; the first in rule order wins):

| age stratum | n | zero history | early | late | sudden | early and late |
|---|---:|---:|---:|---:|---:|---:|
| age_1y (pub 2024) | 6897 | 4081 | 2702 | 2793 | 12 | 2702 |
| age_2y (pub 2023) | 5988 | 1026 | 4908 | 4908 | 115 | 4908 |

**Actual 2025 growth tier (outcome-conditioned diagnostic)**

| age stratum | slice | n | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|
| age_1y (pub 2024) | growth 0 | 4638 | 0.1474 | 0.2777 | 0.000 |
| age_1y (pub 2024) | growth 1 | 1323 | 0.7525 | 0.5719 | 1.000 |
| age_1y (pub 2024) | growth 2-5 | 876 | 1.8452 | 0.8892 | 2.586 |
| age_1y (pub 2024) | growth 6+ | 60 | 6.7071 | 1.3534 | 8.283 |
| age_2y (pub 2023) | growth 0 | 3276 | 0.6534 | 0.5906 | 0.000 |
| age_2y (pub 2023) | growth 1 | 1499 | 0.5544 | 0.4030 | 1.000 |
| age_2y (pub 2023) | growth 2-5 | 1131 | 1.2906 | 0.5404 | 2.655 |
| age_2y (pub 2023) | growth 6+ | 82 | 5.4453 | 0.9722 | 7.976 |
| all ages | growth 0 | 7914 | 0.3569 | 0.4354 | 0.000 |
| all ages | growth 1 | 2822 | 0.6473 | 0.4895 | 1.000 |
| all ages | growth 2-5 | 2007 | 1.5326 | 0.7139 | 2.625 |
| all ages | growth 6+ | 142 | 5.9784 | 1.1488 | 8.106 |

**Citations received in calendar 2024: zero vs non-zero**

| age stratum | slice | n | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|
| age_1y (pub 2024) | cites_2024 = 0 | 4117 | 0.2508 | 0.3680 | 0.244 |
| age_1y (pub 2024) | cites_2024 > 0 | 2780 | 0.9588 | 0.6102 | 1.108 |
| age_2y (pub 2023) | cites_2024 = 0 | 1312 | 0.2727 | 0.3717 | 0.236 |
| age_2y (pub 2023) | cites_2024 > 0 | 4676 | 0.9667 | 0.5873 | 1.036 |
| all ages | cites_2024 = 0 | 5429 | 0.2561 | 0.3689 | 0.242 |
| all ages | cites_2024 > 0 | 7456 | 0.9637 | 0.5959 | 1.063 |

**Age-2 papers: acceleration tercile (cites 2024 minus cites 2023)**

| age stratum | slice | n | MAE | RMSLE | mean actual |
|---|---|---:|---:|---:|---:|
| age_2y (pub 2023) | accel low | 2049 | 0.5101 | 0.4747 | 0.418 |
| age_2y (pub 2023) | accel mid | 1956 | 0.7294 | 0.5671 | 0.582 |
| age_2y (pub 2023) | accel high | 1983 | 1.2133 | 0.5954 | 1.595 |

Acceleration tercile edges (age 2): accel low: (-inf, 0.0], accel mid: (0.0, 2.0], accel high: (2.0, inf]

