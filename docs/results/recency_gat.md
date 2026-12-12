# Recency GATv2 (paper–paper cites, root skip)

Scope choice: **paper–paper cites only, no author edges**, based on the paper–paper control (`sage_cites` / `gat`) result. Backbone: 2-layer GATv2 with explicit root skip  
`h = W_root x + AttentionAggregate(neighbours)` (`add_self_loops=False`).  
Age = T − citing paper publication year.

Variants:

| id | name | time term |
|---|---|---|
| (0) | `gat_recency_control` | none (α frozen at 0 on the alpha-bias backbone) |
| (i) | `gat_recency_alpha` | logit bias −α·age; α per head, init 0.1 |
| (ii) | `gat_recency_t2v` | Time2Vec(age) edge features, dim 8 |

Primary parent for (i)/(ii): **control (0)**. Exploratory parents: `sage_cites`, weighted-mean decay (`stage1_decay_alpha0.1`). Outcomes per GROUND_RULES (o). Five seeds, both cohorts, tuning-slice checkpoints, CUDA (`2.11.0+cu128`, RTX 2050).

Leakage tests (`tests/test_recency_gat_leakage.py`, 4 passed): attention logits use only edges present at snapshot T; control equals α-bias with α fixed at 0.

All six variant×cohort runs finished inside the 4h budget (~15 min total). Status: `docs/results/recency_gat_status.json`.

## Track A (primary metric AUC)

| model | AUC all | RMSLE all | vs control (primary) | vs sage_cites (expl.) | vs decay α=0.1 (expl.) |
|---|---|---|---|---|---|
| gat_recency_control (0) | 0.7197 ± 0.0097 | 0.5309 ± 0.0065 | — | −0.0089 ± 0.0137 (no difference) | −0.0051 ± 0.0133 (no difference) |
| gat_recency_alpha (i) | 0.7205 ± 0.0091 | 0.5300 ± 0.0065 | +0.0008 ± 0.0015 (**no difference**) | −0.0080 ± 0.0133 (no difference) | −0.0043 ± 0.0130 (no difference) |
| gat_recency_t2v (ii) | 0.7126 ± 0.0162 | 0.5415 ± 0.0144 | −0.0071 ± 0.0106 (**no difference**) | −0.0160 ± 0.0181 (no difference) | −0.0122 ± 0.0170 (no difference) |

Keep the control. Neither time term is **improved** on the primary test.

## Mature holdout

| model | AUC all | RMSLE all | vs control (primary) | vs sage_cites (expl.) | vs decay α=0.1 (expl.) |
|---|---|---|---|---|---|
| gat_recency_control (0) | 0.7744 ± 0.0077 | 0.5139 ± 0.0060 | — | −0.0019 ± 0.0107 (no difference) | −0.0013 ± 0.0071 (no difference) |
| gat_recency_alpha (i) | 0.7732 ± 0.0073 | 0.5150 ± 0.0058 | −0.0012 ± 0.0017 (**no difference**) | −0.0031 ± 0.0101 (no difference) | −0.0025 ± 0.0064 (no difference) |
| gat_recency_t2v (ii) | 0.7727 ± 0.0062 | 0.5206 ± 0.0145 | −0.0017 ± 0.0113 (**no difference**) | −0.0036 ± 0.0094 (no difference) | −0.0030 ± 0.0084 (no difference) |

## Runtime

~23–31 s/seed, peak ~2 GiB. Device and torch recorded in each `runtime.json`.

Artefacts: `models/cdchgn_style/stage1_gat_recency_{control,alpha,t2v}[_mature]/`.
