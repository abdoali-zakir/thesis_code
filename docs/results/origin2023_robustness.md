# Origin-2023 robustness (label = 2024 bucket)

Papers existing at origin 2023 (pub ≤ 2023). Train cohort pub ≤ 2021; **pub-2023 cohort reported separately** from the train cohort. Features/labels use only data consistent with origin 2023 (lags truncated; snapshot 2023 for GNNs).

## Tabular

| model | AUC all | AUC train-cohort | AUC pub 2023 | RMSLE all |
|---|---|---|---|---|
| lag_lightgbm | 0.8896 ± 0.0015 | 0.8952 ± 0.0001 | 0.7294 ± 0.0028 | 0.5341 ± 0.0044 |
| nolag_lightgbm | 0.8774 ± 0.0020 | 0.8861 ± 0.0002 | 0.7251 ± 0.0073 | 0.5727 ± 0.0053 |
| lag_title_abs | 0.9127 ± 0.0011 | 0.9216 ± 0.0003 | 0.7301 ± 0.0024 | 0.5096 ± 0.0040 |

## GNN (snapshot 2023; Track A masks at T=2023)

| model | stage | AUC all | AUC age_1y (pub 2023) | AUC age_2y (pub 2022) |
|---|---|---|---|---|
| sage_cites | stage1 paper–paper | 0.7327 ± 0.0321 | 0.6824 ± 0.0470 | 0.7837 ± 0.0241 |
| single_clean | stage1 hetero | 0.7120 ± 0.0111 | 0.6587 ± 0.0143 | 0.7659 ± 0.0086 |
| stage2a_sage_cites | stage2a | 0.7339 ± 0.0040 | 0.6889 ± 0.0146 | 0.7872 ± 0.0076 |
| decay | stage3 weighted-mean | 0.7198 ± 0.0184 | 0.6736 ± 0.0188 | 0.7679 ± 0.0175 |
| emb_title_sage | embed GNN | 0.7158 ± 0.0133 | 0.6598 ± 0.0225 | 0.7703 ± 0.0042 |
| gat_recency_control | recency GAT control | 0.7336 ± 0.0086 | 0.6774 ± 0.0101 | 0.7892 ± 0.0102 |

Artefacts: `models/cdchgn_style/origin2023/` and `models/cdchgn_style/stage1_o2023_*`.
