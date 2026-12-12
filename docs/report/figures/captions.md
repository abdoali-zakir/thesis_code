# Figure captions

Figure 1. Track A (left) and mature-holdout (right) AUC means with seed standard-deviation error bars from docs/results/ablation.json. Grey bars are Thesis B single shipped runs (std shown as zero).

Figure 2. Five-seed AUC for headline defaults versus tune-slice selected LightGBM (leaves=15, lr=0.05) and sage_cites (hidden=128), from sensitivity metrics JSON and ablation.json. Headline defaults remain the primary protocol.

Figure 3. Primary AUC paired deltas (mean ± std across seeds 0–4) from docs/results/ablation.json. Acceptance requires the signed mean to exceed the sample std in the good direction (GROUND_RULES (o)). Yellow band marks the same-device zero-column noise floor when recorded in ablation.json.

Figure 4. Track A AUC by paper age for lag LightGBM, sage_cites, and title/abstract LightGBM (ablation.json strata age_1y / age_2y).

Figure 5. Mature-holdout AUC (mean ± std over five seeds) by publication year 2018–2021 from docs/results/ablation.json.

Figure 6. Stage 4 eval-cohort RMSLE by horizon Y1–Y5 from models/cdchgn_style/stage4_* metrics (five-seed mean ± std for learned models; single curve for persistence and mean-by-age).

Figure 7. Citation-event counts by calendar year 2020–2025 from data/true_citation_timeline.json. 2025 (Track A label year) has 29126 events versus 163337 in 2024.
