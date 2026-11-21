# Paired bootstrap (requested): title_abs vs lag; sage_cites vs lag

Resample validation papers (2000 draws, seed 0). Seed-0 / single-run probabilities. Difference = child − parent.

| cohort | comparison | stratum | delta AUC | 95% CI | P(Δ≤0) |
|---|---|---|---:|---|---:|
| track_a | tabemb_title_abs - lag_lightgbm | all | +0.0077 | [+0.0027, +0.0128] | 0.001 |
| track_a | tabemb_title_abs - lag_lightgbm | age_1y (pub 2024) | +0.0104 | [-0.0005, +0.0213] | 0.033 |
| track_a | tabemb_title_abs - lag_lightgbm | age_2y (pub 2023) | +0.0053 | [-0.0002, +0.0109] | 0.030 |
| track_a | sage_cites - lag_lightgbm | all | -0.0048 | [-0.0113, +0.0014] | 0.933 |
| track_a | sage_cites - lag_lightgbm | age_1y (pub 2024) | +0.0157 | [+0.0044, +0.0268] | 0.004 |
| track_a | sage_cites - lag_lightgbm | age_2y (pub 2023) | -0.0176 | [-0.0257, -0.0097] | 1.000 |
| track_a_mature | tabemb_title_abs - lag_lightgbm | all | -0.0050 | [-0.0123, +0.0027] | 0.911 |
| track_a_mature | tabemb_title_abs - lag_lightgbm | pub 2021 | -0.0084 | [-0.0212, +0.0042] | 0.900 |
| track_a_mature | tabemb_title_abs - lag_lightgbm | pub 2020 | -0.0089 | [-0.0246, +0.0070] | 0.865 |
| track_a_mature | tabemb_title_abs - lag_lightgbm | pub 2019 | -0.0051 | [-0.0227, +0.0099] | 0.753 |
| track_a_mature | tabemb_title_abs - lag_lightgbm | pub 2018 | -0.0006 | [-0.0220, +0.0215] | 0.526 |
| track_a_mature | sage_cites - lag_lightgbm | all | -0.0156 | [-0.0271, -0.0049] | 0.997 |
| track_a_mature | sage_cites - lag_lightgbm | pub 2021 | -0.0108 | [-0.0313, +0.0080] | 0.860 |
| track_a_mature | sage_cites - lag_lightgbm | pub 2020 | -0.0208 | [-0.0411, -0.0004] | 0.977 |
| track_a_mature | sage_cites - lag_lightgbm | pub 2019 | -0.0107 | [-0.0332, +0.0133] | 0.807 |
| track_a_mature | sage_cites - lag_lightgbm | pub 2018 | -0.0242 | [-0.0529, +0.0045] | 0.957 |
