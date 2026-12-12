# Embed / cluster blocks on sage_cites (GNN)

Same feature blocks as the tabular probe (`docs/results/tabular_embed_probe.md`), concatenated onto `paper.x` for **sage_cites only**. Train-cohort KMeans/PCA; train-mask standardisation; |z|≤20. Zero-column controls match each block width (GROUND_RULES i–j). Seeds 0–4, both cohorts, tuning-slice selection. Primary AUC. Parent: `sage_cites` / `sage_cites_mature`. Device: CUDA. Leakage tests: `tests/test_embed_blocks_leakage.py` (7 passed).

Blocks:

| block | construction |
|---|---|
| keyword | MiniLM keywords → KMeans k=20 and 50 → 16-d cluster embeddings each (32 cols) |
| trajectory | L1-normalised cites/year since pub up to T → KMeans k=8 and 16 → 16-d each (32 cols) |
| both | keyword + trajectory (64 cols) |
| title_abs | MiniLM(title+abstract, 256 tokens) → PCA 32 → standardise |

No variant moved more than 0.05 AUC from its parent → no sanity ladder (rule k).

## Track A

| model | AUC | Δ vs sage_cites | accept |
|---|---|---|---|
| emb_kw_zeros_sage | 0.7256 | −0.0029 ± 0.0099 | no |
| emb_kw_sage | 0.7101 | −0.0184 ± 0.0118 | no |
| emb_traj_zeros_sage | 0.7256 | −0.0029 ± 0.0099 | no |
| emb_traj_sage | 0.7360 | +0.0075 ± 0.0086 | no |
| emb_both_zeros_sage | 0.7193 | −0.0093 ± 0.0089 | no |
| emb_both_sage | 0.7305 | +0.0020 ± 0.0070 | no |
| emb_title_zeros_sage | 0.7256 | −0.0029 ± 0.0101 | no |
| emb_title_sage | 0.7142 | −0.0143 ± 0.0114 | no |

## Mature holdout

| model | AUC | Δ vs sage_cites_mature | accept |
|---|---|---|---|
| emb_kw_zeros_sage_mature | 0.7815 | +0.0052 ± 0.0043 | yes* |
| emb_kw_sage_mature | 0.7798 | +0.0035 ± 0.0057 | no |
| emb_traj_zeros_sage_mature | 0.7815 | +0.0052 ± 0.0043 | yes* |
| emb_traj_sage_mature | 0.7799 | +0.0035 ± 0.0069 | no |
| emb_both_zeros_sage_mature | 0.7789 | +0.0026 ± 0.0063 | no |
| emb_both_sage_mature | 0.7768 | +0.0005 ± 0.0052 | no |
| emb_title_zeros_sage_mature | 0.7816 | +0.0053 ± 0.0043 | yes* |
| emb_title_sage_mature | 0.7824 | +0.0061 ± 0.0057 | yes |

\*Zero-control “accept” on mature is seed noise vs parent (rule j: zeros must match parent within noise; they do). Do not treat zero-control accepts as feature lifts.

## Decision

Primary real-block AUC tests are nulls except mature **emb_title_sage** (+0.0061 ± 0.0057, accepted). Keep `sage_cites` as the GNN parent for further work unless the report explicitly adopts title/abstract. Outputs under `models/cdchgn_style/stage1_emb_*`.
