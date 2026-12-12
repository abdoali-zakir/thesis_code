# Origin-2023 robustness (label = 2024 bucket)

Papers existing at origin 2023 (pub ≤ 2023). Train cohort pub ≤ 2021; features/labels use only data consistent with origin 2023.
Two reporting cohorts used for every model: **pub-2023 only**, and **all papers scored on that model**.
Tabular all-existing = every paper with pub ≤ 2023 (n=80,860). GNN rows use Track A val at T=2023 (pub 2022–2023, n=11,083); pub-2023 within that is age 0 (n=5,988).

## Tabular (5 seeds)

| model | AUC all existing | n | AUC pub 2023 | n |
|---|---|---:|---|---:|
| lag_lightgbm | 0.8896 ± 0.0015 | 80860 | 0.7294 ± 0.0028 | 5988 |
| nolag_lightgbm | 0.8774 ± 0.0020 | 80860 | 0.7251 ± 0.0073 | 5988 |
| lag_title_abs | 0.9127 ± 0.0011 | 80860 | 0.7301 ± 0.0024 | 5988 |

## GNN snapshot 2023 (Track A val; 5 seeds)

| model | AUC Track A val (pub 2022–2023) | n | AUC pub 2023 | n |
|---|---|---:|---|---:|
| sage_cites | 0.7327 ± 0.0321 | 11083 | 0.6824 ± 0.0470 | 5988 |
| single_clean | 0.7120 ± 0.0111 | 11083 | 0.6587 ± 0.0143 | 5988 |
| stage2a_sage_cites | 0.7339 ± 0.0040 | 11083 | 0.6889 ± 0.0146 | 5988 |
| decay | 0.7198 ± 0.0184 | 11083 | 0.6736 ± 0.0188 | 5988 |
| emb_title_sage | 0.7158 ± 0.0133 | 11083 | 0.6598 ± 0.0225 | 5988 |
| gat_recency_control | 0.7336 ± 0.0086 | 11083 | 0.6774 ± 0.0101 | 5988 |

## Paired five-seed AUC deltas (GROUND_RULES (o))

| comparison | cohort | n | child AUC | parent AUC | Δ | outcome |
|---|---|---:|---|---|---|---|
| sage_cites - single_clean | pub_2023 | 5988 | 0.6824 ± 0.0470 | 0.6587 ± 0.0143 | +0.0238 ± 0.0531 | no difference |
| sage_cites - single_clean | track_a_val_at_T2023 | 11083 | 0.7327 ± 0.0321 | 0.7120 ± 0.0111 | +0.0208 ± 0.0380 | no difference |
| sage_cites - lag_lightgbm | pub_2023 | 5988 | 0.6824 ± 0.0470 | 0.7294 ± 0.0028 | -0.0469 ± 0.0445 | worse |
| sage_cites - lag_lightgbm | track_a_val_at_T2023 | 11083 | 0.7327 ± 0.0321 | 0.7650 ± 0.0019 | -0.0322 ± 0.0307 | worse |
| single_clean - lag_lightgbm | pub_2023 | 5988 | 0.6587 ± 0.0143 | 0.7294 ± 0.0028 | -0.0707 ± 0.0159 | worse |
| single_clean - lag_lightgbm | track_a_val_at_T2023 | 11083 | 0.7120 ± 0.0111 | 0.7650 ± 0.0019 | -0.0530 ± 0.0127 | worse |
| stage2a_sage_cites - lag_lightgbm | pub_2023 | 5988 | 0.6889 ± 0.0146 | 0.7294 ± 0.0028 | -0.0405 ± 0.0166 | worse |
| stage2a_sage_cites - lag_lightgbm | track_a_val_at_T2023 | 11083 | 0.7339 ± 0.0040 | 0.7650 ± 0.0019 | -0.0311 ± 0.0056 | worse |
| decay - lag_lightgbm | pub_2023 | 5988 | 0.6736 ± 0.0188 | 0.7294 ± 0.0028 | -0.0558 ± 0.0188 | worse |
| decay - lag_lightgbm | track_a_val_at_T2023 | 11083 | 0.7198 ± 0.0184 | 0.7650 ± 0.0019 | -0.0452 ± 0.0187 | worse |
| emb_title_sage - lag_lightgbm | pub_2023 | 5988 | 0.6598 ± 0.0225 | 0.7294 ± 0.0028 | -0.0696 ± 0.0251 | worse |
| emb_title_sage - lag_lightgbm | track_a_val_at_T2023 | 11083 | 0.7158 ± 0.0133 | 0.7650 ± 0.0019 | -0.0491 ± 0.0150 | worse |
| gat_recency_control - lag_lightgbm | pub_2023 | 5988 | 0.6774 ± 0.0101 | 0.7294 ± 0.0028 | -0.0520 ± 0.0123 | worse |
| gat_recency_control - lag_lightgbm | track_a_val_at_T2023 | 11083 | 0.7336 ± 0.0086 | 0.7650 ± 0.0019 | -0.0313 ± 0.0101 | worse |

Artefacts: `models/cdchgn_style/origin2023/` (incl. `paired_deltas.json`) and `models/cdchgn_style/stage1_o2023_*`.
