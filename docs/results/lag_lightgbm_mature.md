# Lag LightGBM, mature cohort (origin 2024, label 2025)

Train 64,955 (pub ≤ 2022, minus the 2,700 holdout and the 7,217 tuning-slice papers). Val 2,700 of 18,003 papers published 2018–2021 (seed 18212, sha256/16 `761fd71838163f64`). Seeds [0, 1, 2, 3, 4].

Leakage: lag matrices identical after deleting timeline years > 2024 (train True, val True). Age lookup fit on the training rows only. Every validation label equals the 2025 timeline bucket.

### Lag LightGBM

| stratum | n | auc | f1_at_0.5 | mae | rmsle | male |
|---|---:|---:|---:|---:|---:|---:|
| all | 2700 | 0.7909 ± 0.0012 | 0.5825 ± 0.0029 | 0.6848 ± 0.0045 | 0.5363 ± 0.0019 | 0.3816 ± 0.0026 |
| pub 2018 | 580 | 0.8011 ± 0.0027 | 0.5138 ± 0.0085 | 0.5122 ± 0.0085 | 0.4789 ± 0.0045 | 0.2985 ± 0.0057 |
| pub 2019 | 617 | 0.8116 ± 0.0059 | 0.5941 ± 0.0143 | 0.6110 ± 0.0148 | 0.5021 ± 0.0078 | 0.3312 ± 0.0090 |
| pub 2020 | 676 | 0.7879 ± 0.0026 | 0.5841 ± 0.0032 | 0.7536 ± 0.0070 | 0.5630 ± 0.0025 | 0.4244 ± 0.0043 |
| pub 2021 | 827 | 0.7507 ± 0.0028 | 0.6039 ± 0.0064 | 0.8047 ± 0.0098 | 0.5754 ± 0.0043 | 0.4425 ± 0.0063 |

