# Report numbers (read from disk by make_all_figures.py)

## Five-seed models in docs/results/ablation.json (22)

TA = Track A, M = mature holdout. Δ AUC is child − parent, paired over seeds 0–4 (mean ± sample std). Rows vs Thesis B are the seed-0 bootstrap because Thesis B is a single run. Single-run models in ablation.json, not counted here: Thesis B LightGBM, Thesis B GraphSAGE.

| # | id | name | parent | TA AUC | M AUC | TA RMSLE | M RMSLE | Δ AUC TA | Δ AUC M | outcome TA / M | role |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | lag_lightgbm | lag LightGBM | Thesis B GraphSAGE | 0.7330 ± 0.0036 | 0.7909 ± 0.0012 | 0.5198 ± 0.0027 | 0.5363 ± 0.0019 | +0.0074 (seed-0 boot) | — | bootstrap only / — | primary |
|  |  |  | Thesis B LightGBM |  |  |  |  | +0.0067 (seed-0 boot) | — | bootstrap only / — | primary |
|  |  |  | single_clean (hetero SAGE) |  |  |  |  | — | +0.0152 ± 0.0038 | — / improved | exploratory |
| 2 | stage1_single_clean | single_clean (hetero SAGE) | Thesis B GraphSAGE | 0.7153 ± 0.0091 | 0.7757 ± 0.0036 | 0.5387 ± 0.0134 | 0.5138 ± 0.0136 | -0.0061 (seed-0 boot) | — | bootstrap only / — | primary |
| 3 | stage1_pooled | pooled snapshots | single_clean (hetero SAGE) | 0.6895 ± 0.0137 | 0.7566 ± 0.0100 | 0.6346 ± 0.0222 | 0.5678 ± 0.0138 | -0.0256 ± 0.0076 | -0.0191 ± 0.0070 | worse / worse | primary |
| 4 | stage1_concat | concat (1b) | single_clean (hetero SAGE) | 0.6919 ± 0.0327 | 0.7767 ± 0.0103 | 0.5466 ± 0.0132 | 0.5233 ± 0.0115 | -0.0232 ± 0.0382 | +0.0010 ± 0.0079 | no difference / no difference | primary |
| 5 | stage3_recency | recency decay α | single_clean (hetero SAGE) | 0.7248 ± 0.0072 | 0.7757 ± 0.0027 | 0.5266 ± 0.0118 | 0.5225 ± 0.0146 | +0.0097 ± 0.0130 | +0.0001 ± 0.0036 | no difference / no difference | primary |
| 6 | gcn | GCN | single_clean (hetero SAGE) | 0.6847 ± 0.0139 | 0.7441 ± 0.0047 | 0.5840 ± 0.0312 | 0.5724 ± 0.0161 | -0.0304 ± 0.0119 | -0.0316 ± 0.0036 | worse / worse | primary |
| 7 | sage_cites | sage_cites (paper-paper) | single_clean (hetero SAGE) | 0.7285 ± 0.0049 | 0.7763 ± 0.0043 | 0.5313 ± 0.0062 | 0.5111 ± 0.0056 | +0.0134 ± 0.0065 | +0.0006 ± 0.0056 | improved / no difference | primary |
| 8 | stage2a_degree | Δ degree (LightGBM probe) | lag LightGBM | 0.7313 ± 0.0013 | — | 0.5152 ± 0.0027 | — | -0.0017 ± 0.0028 | — | no difference / — | exploratory |
| 9 | stage2a_single | Δ centrality, hetero SAGE | single_clean (hetero SAGE) | 0.7101 ± 0.0040 | 0.7776 ± 0.0047 | 0.5476 ± 0.0291 | 0.5140 ± 0.0050 | -0.0050 ± 0.0115 | +0.0019 ± 0.0050 | no difference / no difference | primary |
| 10 | stage2a_sage_cites | Δ centrality, sage_cites | sage_cites (paper-paper) | 0.7242 ± 0.0068 | 0.7798 ± 0.0044 | 0.5268 ± 0.0074 | 0.4937 ± 0.0047 | -0.0043 ± 0.0100 | +0.0035 ± 0.0062 | no difference / no difference | primary |
| 11 | gat | GAT (plain) | sage_cites (paper-paper) | 0.6436 ± 0.0211 | 0.7479 ± 0.0052 | 0.7147 ± 0.0468 | 0.5716 ± 0.0168 | -0.0850 ± 0.0186 | -0.0284 ± 0.0065 | worse / worse | primary |
|  |  |  | GCN |  |  |  |  | -0.0412 ± 0.0182 | +0.0038 ± 0.0094 | worse / no difference | primary |
| 12 | tabemb_keyword | LightGBM + keyword | lag LightGBM | 0.7318 ± 0.0018 | 0.7916 ± 0.0014 | 0.5159 ± 0.0019 | 0.5296 ± 0.0009 | -0.0012 ± 0.0031 | +0.0008 ± 0.0010 | no difference / no difference | exploratory |
| 13 | tabemb_trajectory | LightGBM + trajectory | lag LightGBM | 0.7330 ± 0.0020 | 0.7923 ± 0.0018 | 0.5186 ± 0.0020 | 0.5345 ± 0.0023 | -0.0001 ± 0.0042 | +0.0015 ± 0.0027 | no difference / no difference | exploratory |
| 14 | tabemb_both | LightGBM + keyword+traj | lag LightGBM | 0.7337 ± 0.0018 | 0.7926 ± 0.0009 | 0.5148 ± 0.0025 | 0.5267 ± 0.0018 | +0.0007 ± 0.0038 | +0.0017 ± 0.0006 | no difference / improved | exploratory |
| 15 | tabemb_title_abs | LightGBM + title/abstract | lag LightGBM | 0.7391 ± 0.0014 | 0.7887 ± 0.0020 | 0.5116 ± 0.0015 | 0.5202 ± 0.0020 | +0.0061 ± 0.0033 | -0.0021 ± 0.0021 | improved / worse | primary |
| 16 | emb_kw_sage | sage_cites + keyword | sage_cites (paper-paper) | 0.7101 ± 0.0097 | 0.7798 ± 0.0018 | 0.5343 ± 0.0038 | 0.5122 ± 0.0098 | -0.0184 ± 0.0118 | +0.0035 ± 0.0057 | worse / no difference | primary |
| 17 | emb_traj_sage | sage_cites + trajectory | sage_cites (paper-paper) | 0.7360 ± 0.0069 | 0.7799 ± 0.0032 | 0.5403 ± 0.0036 | 0.4987 ± 0.0132 | +0.0075 ± 0.0086 | +0.0035 ± 0.0069 | no difference / no difference | primary |
| 18 | emb_both_sage | sage_cites + keyword+traj | sage_cites (paper-paper) | 0.7305 ± 0.0039 | 0.7768 ± 0.0039 | 0.5415 ± 0.0084 | 0.5058 ± 0.0112 | +0.0020 ± 0.0070 | +0.0005 ± 0.0052 | no difference / no difference | primary |
| 19 | emb_title_sage | sage_cites + title/abstract | sage_cites (paper-paper) | 0.7142 ± 0.0067 | 0.7824 ± 0.0038 | 0.5294 ± 0.0062 | 0.5003 ± 0.0104 | -0.0143 ± 0.0114 | +0.0061 ± 0.0057 | worse / improved | primary |
| 20 | gat_recency_control | GATv2 root-skip (control) | sage_cites (paper-paper) | 0.7197 ± 0.0097 | 0.7744 ± 0.0077 | 0.5308 ± 0.0068 | 0.5156 ± 0.0107 | -0.0089 ± 0.0137 | -0.0019 ± 0.0107 | no difference / no difference | exploratory |
| 21 | gat_recency_alpha | GATv2 + learned α | GATv2 root-skip (control) | 0.7205 ± 0.0091 | 0.7732 ± 0.0073 | 0.5334 ± 0.0089 | 0.5255 ± 0.0133 | +0.0008 ± 0.0015 | -0.0012 ± 0.0017 | no difference / no difference | primary |
| 22 | gat_recency_t2v | GATv2 + Time2Vec | GATv2 root-skip (control) | 0.7126 ± 0.0162 | 0.7727 ± 0.0062 | 0.5272 ± 0.0109 | 0.5204 ± 0.0126 | -0.0071 ± 0.0106 | -0.0017 ± 0.0113 | no difference / no difference | primary |

## Requested models that are NOT in ablation.json

| requested | where the five-seed numbers are | values |
|---|---|---|
| LightGBM light grid | models/cdchgn_style/sensitivity/lag_leaves15_lr0p05_*.json | TA AUC 0.7452 ± 0.0020, M AUC 0.7941 ± 0.0005 |
| keyword k20 | models/cdchgn_style/keyword_probe_metrics.json | TA AUC 0.7341 ± 0.0031, Δ vs lag +0.0011 ± 0.0050; M AUC 0.7915 ± 0.0025, Δ vs lag +0.0006 ± 0.0028 |
| keyword k50 | models/cdchgn_style/keyword_probe_metrics.json | TA AUC 0.7355 ± 0.0025, Δ vs lag +0.0025 ± 0.0033; M AUC 0.7897 ± 0.0003, Δ vs lag -0.0012 ± 0.0009 |
| author | models/cdchgn_style/stage2a_probe_metrics.json | TA AUC 0.7294 ± 0.0046, Δ vs lag -0.0036 ± 0.0051 (Track A only) |
| degree+author | models/cdchgn_style/stage2a_probe_metrics.json | TA AUC 0.7302 ± 0.0033, Δ vs lag -0.0028 ± 0.0012 (Track A only) |
| sage_cites h128 | models/cdchgn_style/stage1_sage_sens_h128_lr0p001_d0p0{,_mature}/metrics.json | TA AUC 0.7357 ± 0.0082, M AUC 0.7833 ± 0.0013 |

Models in ablation.json that were not on the requested list: LightGBM + keyword (`tabemb_keyword`), LightGBM + keyword+traj (`tabemb_both`), sage_cites + keyword (`emb_kw_sage`), sage_cites + trajectory (`emb_traj_sage`), sage_cites + keyword+traj (`emb_both_sage`), sage_cites + title/abstract (`emb_title_sage`), GATv2 + Time2Vec (`gat_recency_t2v`). Note: `tabemb_keyword` is the keyword block of the tabular-embedding probe, not the k20/k50 keyword probe.

## Comparison counts

- Total paired comparisons: **47**
- Primary: **37**, exploratory: **10**
- AUC: **45** (35 primary) = 42 five-seed paired + 3 vs single-run Thesis B (seed-0 bootstrap)
- RMSLE (Track B, Stage 4): **2** (both primary)

The earlier pipeline.png quoted 47/37 (all comparisons) while forest_plot.png quoted 42/32: the forest plot left out the 3 Thesis B bootstrap rows (all primary) and the 2 Track B RMSLE rows (both primary), i.e. 47 − 3 − 2 = 42 and 37 − 3 − 2 = 32. Both figures now state 47 comparisons (37 primary, 10 exploratory); the forest plot shows all 45 AUC comparisons, including the Thesis B rows with bootstrap CIs.

## Data check

- Track A validation papers with citation events dated before their publication year: **545 of 12885**.
