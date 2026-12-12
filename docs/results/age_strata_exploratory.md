# Age strata (exploratory)

Labelled **exploratory** (GROUND_RULES (c)). Track A. Binary label = `actual_growth > 0`. `paper_age_years` 0 = age_1y (pub 2024), 1 = age_2y (pub 2023). Five-seed paired AUC Δ; bootstrap = 2,000 paper resamples on seed-0 probs.

| comparison | age | n | child AUC | parent AUC | Δ five-seed | outcome | bootstrap Δ [95% CI] |
|---|---|---:|---|---|---|---|---|
| sage_cites − lag_lightgbm | age_1y (pub 2024) | 6897 | 0.7283 ± 0.0054 | 0.7149 ± 0.0056 | +0.0133 ± 0.0099 | improved | +0.0158 [+0.0041, +0.0274] |
| sage_cites − lag_lightgbm | age_2y (pub 2023) | 5988 | 0.7218 ± 0.0054 | 0.7383 ± 0.0026 | -0.0165 ± 0.0075 | worse | -0.0175 [-0.0253, -0.0098] |
| tabemb_title_abs − lag_lightgbm | age_1y (pub 2024) | 6897 | 0.7257 ± 0.0012 | 0.7149 ± 0.0056 | +0.0108 ± 0.0054 | improved | +0.0103 [-0.0007, +0.0214] |
| tabemb_title_abs − lag_lightgbm | age_2y (pub 2023) | 5988 | 0.7420 ± 0.0021 | 0.7383 ± 0.0026 | +0.0037 ± 0.0021 | improved | +0.0053 [-0.0003, +0.0107] |
| emb_traj_sage − sage_cites | age_1y (pub 2024) | 6897 | 0.7321 ± 0.0151 | 0.7283 ± 0.0054 | +0.0039 ± 0.0139 | no difference | +0.0198 [+0.0126, +0.0267] |
| emb_traj_sage − sage_cites | age_2y (pub 2023) | 5988 | 0.7213 ± 0.0051 | 0.7218 ± 0.0054 | -0.0005 ± 0.0090 | no difference | +0.0033 [-0.0009, +0.0077] |
