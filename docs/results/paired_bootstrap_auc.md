# Paired bootstrap: AUC differences on Track A validation

Paired bootstrap over validation papers, 2000 resamples, same resample for every model.

### all (n = 12885)

| model | AUC | bootstrap SE |
|---|---:|---:|
| baseline_stageBC | 0.7270 | 0.0047 |
| gnn | 0.7263 | 0.0046 |
| lag_lightgbm | 0.7337 | 0.0046 |
| lag_lightgbm_nolag | 0.7373 | 0.0046 |

| difference | delta AUC | SE | 95% CI | P(delta <= 0) |
|---|---:|---:|---|---:|
| baseline_stageBC - gnn | +0.0007 | 0.0034 | [-0.0059, +0.0077] | 0.407 |
| baseline_stageBC - lag_lightgbm | -0.0067 | 0.0015 | [-0.0098, -0.0036] * | 1.000 |
| baseline_stageBC - lag_lightgbm_nolag | -0.0104 | 0.0016 | [-0.0135, -0.0072] * | 1.000 |
| gnn - lag_lightgbm | -0.0074 | 0.0032 | [-0.0138, -0.0010] * | 0.989 |
| gnn - lag_lightgbm_nolag | -0.0111 | 0.0032 | [-0.0179, -0.0049] * | 1.000 |
| lag_lightgbm - lag_lightgbm_nolag | -0.0037 | 0.0016 | [-0.0067, -0.0007] * | 0.991 |

### age_1y (pub 2024) (n = 6897)

| model | AUC | bootstrap SE |
|---|---:|---:|
| baseline_stageBC | 0.7066 | 0.0071 |
| gnn | 0.7096 | 0.0069 |
| lag_lightgbm | 0.7155 | 0.0070 |
| lag_lightgbm_nolag | 0.7273 | 0.0068 |

| difference | delta AUC | SE | 95% CI | P(delta <= 0) |
|---|---:|---:|---|---:|
| baseline_stageBC - gnn | -0.0029 | 0.0066 | [-0.0161, +0.0097] | 0.661 |
| baseline_stageBC - lag_lightgbm | -0.0089 | 0.0032 | [-0.0154, -0.0028] * | 0.998 |
| baseline_stageBC - lag_lightgbm_nolag | -0.0207 | 0.0037 | [-0.0280, -0.0135] * | 1.000 |
| gnn - lag_lightgbm | -0.0059 | 0.0063 | [-0.0182, +0.0063] | 0.836 |
| gnn - lag_lightgbm_nolag | -0.0178 | 0.0060 | [-0.0292, -0.0058] * | 0.997 |
| lag_lightgbm - lag_lightgbm_nolag | -0.0118 | 0.0033 | [-0.0182, -0.0051] * | 1.000 |

### age_2y (pub 2023) (n = 5988)

| model | AUC | bootstrap SE |
|---|---:|---:|
| baseline_stageBC | 0.7314 | 0.0066 |
| gnn | 0.7249 | 0.0065 |
| lag_lightgbm | 0.7397 | 0.0065 |
| lag_lightgbm_nolag | 0.7351 | 0.0064 |

| difference | delta AUC | SE | 95% CI | P(delta <= 0) |
|---|---:|---:|---|---:|
| baseline_stageBC - gnn | +0.0066 | 0.0041 | [-0.0011, +0.0147] | 0.051 |
| baseline_stageBC - lag_lightgbm | -0.0083 | 0.0020 | [-0.0122, -0.0043] * | 1.000 |
| baseline_stageBC - lag_lightgbm_nolag | -0.0037 | 0.0016 | [-0.0068, -0.0005] * | 0.990 |
| gnn - lag_lightgbm | -0.0148 | 0.0038 | [-0.0227, -0.0075] * | 1.000 |
| gnn - lag_lightgbm_nolag | -0.0102 | 0.0040 | [-0.0182, -0.0030] * | 0.997 |
| lag_lightgbm - lag_lightgbm_nolag | +0.0046 | 0.0019 | [+0.0009, +0.0084] * | 0.009 |

`*` = 95% CI excludes 0. Differences are first-minus-second. Validation-sample variance only; LightGBM seed variance is not included (Thesis B models are single runs).
