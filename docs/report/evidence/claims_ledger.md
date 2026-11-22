# Claims ledger

One row per report claim. `verified` is **yes** only when the cited artefact supports the wording as written. Age-strata and Stage 4 rows below are exploratory or Track B as labelled; primary Track A/mature outcomes follow GROUND_RULES (o).

| # | claim | source | verified |
|---:|---|---|---|
| 1 | Primary metric for Stages 2–3 is AUC; for Stage 4 is RMSLE. | `docs/GROUND_RULES.md` (c); `docs/cdchgn_plan.md` | yes |
| 2 | Paired five-seed outcomes use exactly **improved** / **worse** / **no difference** (never “null” for a reliably worse child). | `docs/GROUND_RULES.md` (o) | yes |
| 3 | Thesis B baseline UI labels say **LightGBM** (not Random Forest); frontend production build succeeds. | `frontend/src/components/prediction/ModelToggle.jsx`; `frontend/src/views/CitationGrowthPrediction.jsx`; `npm run build` exit 0 | yes |
| 4 | Paper–paper `sage_cites` **improved** vs `single_clean` on Track A AUC (+0.0134 ± 0.0065). | `docs/results/headline.md`; `docs/results/ablation.json` | yes |
| 5 | Tabular `tabemb_title_abs` **improved** vs `lag_lightgbm` on Track A AUC (+0.0061 ± 0.0033). | `docs/results/headline.md`; `docs/results/tabular_embed_probe.md` | yes |
| 6 | GNN `emb_title_sage` **improved** vs `sage_cites` on mature AUC (+0.0061 ± 0.0057). | `docs/results/headline.md`; `docs/results/embed_blocks_gnn.md` | yes |
| 7 | Among 37 primary five-seed comparisons: 3 improved, 12 worse, 19 no difference (plus 3 Thesis-B bootstrap-only rows). | `docs/cdchgn_plan.md` Amendments (audit); `docs/results/ablation.json` | yes |
| 8 | Paper–paper GCN is **worse** than `single_clean` on Track A (−0.0304 ± 0.0119) and mature (−0.0316 ± 0.0036); parent kept. | `docs/results/headline.md`; `docs/cdchgn_plan.md` | yes |
| 9 | Paper–paper GATv2 is **worse** than `sage_cites` on Track A (−0.0850 ± 0.0186) and mature (−0.0284 ± 0.0065); parent kept. | `docs/results/gat.md`; `docs/results/headline.md` | yes |
| 10 | GAT Track A and mature runs used **cuda** / torch **2.11.0+cu128** (no CPU fallback for the shipped entries). | `models/cdchgn_style/stage1_gat/runtime.json`; `models/cdchgn_style/stage1_gat_mature/runtime.json`; `docs/results/gat.md` | yes |
| 11 | **GCN and GAT lack a SAGE-style root weight** (`root_weight` / `lin_r`): `PaperGCN` uses `GCNConv` (self-loops + symmetric norm, no `root_weight`); `PaperGATv2` uses default `GATv2Conv` (no `root_weight` parameter). SAGE / `WeightedMeanSAGEConv` keep an explicit root term. | `scripts/temporal/models.py` (`PaperGCN`, `PaperGATv2`, `WeightedMeanSAGEConv`); PyG `SAGEConv(root_weight=True)` vs `GCNConv` / `GATv2Conv` signatures | yes |
| 12 | Stage 3 weighted-mean decay vs `single_clean` is **no difference** on Track A AUC (+0.0097 ± 0.0130); parent kept. | `docs/results/headline.md`; `docs/cdchgn_plan.md` | yes |
| 13 | Recency GATv2 alpha / Time2Vec vs control are **no difference** on primary AUC (both cohorts); control kept. | `docs/results/recency_gat.md`; `docs/results/headline.md` | yes |
| 14 | Stage 4 stacked GNN overall RMSLE **worse** vs multi-output lag LightGBM (−0.0368 ± 0.0093); Y5 alone **improved**; parent kept. | `docs/results/stage4_gnn.md`; `models/cdchgn_style/stage4_gnn/metrics.json` | yes |
| 15 | Stage 4 pooled GNN overall RMSLE **worse** vs lag LightGBM (−0.0454 ± 0.0068); Y5 **improved**; parent kept. | `docs/results/stage4_gnn.md`; `models/cdchgn_style/stage4_gnn_pooled/metrics.json` | yes |
| 16 | On every horizon Y1–Y5 and overall, lag LightGBM, stage4_gnn, and stage4_gnn_pooled beat persistence on RMSLE; mean-by-age does not on Y1 or Y5. | `docs/results/stage4_gnn.md` (beats-persistence table); recomputed from `models/cdchgn_style/stage4_*/` metrics | yes |
| 17 | Stage 4 prediction-scale sanity: GNN mean predicted counts sit below mean true counts on every horizon (under-prediction on count scale); lag LightGBM closer on most horizons. | `docs/results/stage4_gnn.md` sanity table; `metrics.json` `sanity_log1p` | yes |
| 18 | Sensitivity selection uses **only the train-cohort tuning slice** (never validation); LGB selected leaves=15/lr=0.05 (tune AUC 0.8653); sage_cites selected hidden=128/lr=1e-3/drop=0 (tune AUC 0.8553). | `docs/results/sensitivity.md`; `docs/results/sensitivity_status.json` | yes |
| 19 | Sensitivity selected LGB and sage_cites, re-run five seeds on both cohorts, sit beside defaults; headline defaults unchanged. | `docs/results/sensitivity.md` | yes |
| 20 | Origin-2023: every listed GNN is **worse** than lag LightGBM on pub-2023 and Track A val at T=2023; sage_cites vs single_clean is **no difference** on both cohorts. | `docs/results/origin2023_robustness.md` | yes |
| 21 | Exploratory age strata: sage_cites − lag is **improved** on age_1y and **worse** on age_2y; tabemb_title_abs − lag **improved** on both ages; emb_traj_sage − sage_cites **no difference** on both ages (five-seed rule). | `docs/results/age_strata_exploratory.md` | yes |
| 22 | Same-device CUDA zero/noise floor ≈ 0.01 AUC; used as headline noise-floor note. | `docs/results/cuda_ladder.md`; `docs/results/headline.md` | yes |
| 23 | Keyword clustering stays descoped (no accepted Stage 3 AUC lift; tabular MiniLM probe also not accepted on primary). | `docs/results/headline.md` Descoped; `docs/cdchgn_plan.md` | yes |
| 24 | Raw Stage 2a-in-GNN without train-cohort standardisation is **invalid** (implementation bug, ~0.14 AUC drop), not a scientific null. | `docs/cdchgn_plan.md` Amendments; archived `models/cdchgn_style/stage1_stage2a_*_invalid_raw_*` | yes |
| 25 | Fixed Stage 2a-in-GNN vs parents is **no difference** on both cohorts (parents kept). | `docs/results/stage2a_gnn.md`; `docs/results/headline.md` | yes |
