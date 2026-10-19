# Track A temporal buckets (origin 2024, history through 2024 only)

Rules in order: early_bloomer, late_bloomer, sudden, steady; zero-history papers kept separate. age_1y = published 2024, age_2y = published 2023. Predictions clipped at 0. See scripts/temporal/buckets.py for definitions.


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
