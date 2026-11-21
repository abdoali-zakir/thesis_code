# Tabular embedding / cluster probe

Blocks on lag LightGBM. Clusterers and PCA fit on train-cohort only. Keyword: MiniLM → KMeans k=20 and 50 → 16-d cluster embeddings. Trajectory: L1-normalised citations per year since publication up to T → KMeans k=8 and 16 → 16-d. Title+abstract: MiniLM (256 tokens) → PCA 32 → train-cohort standardise. Zero-column controls match each block width. Seeds 0–4. Primary AUC. Parent: lag_lightgbm.

## track_a

- **zeros_keyword**: AUC 0.7330 ± 0.0036, RMSLE 0.5198 ± 0.0027, ΔAUC +0.0000 ± 0.0000, accept=False
- **keyword**: AUC 0.7318 ± 0.0018, RMSLE 0.5159 ± 0.0019, ΔAUC -0.0012 ± 0.0031, accept=False
- **zeros_trajectory**: AUC 0.7330 ± 0.0036, RMSLE 0.5198 ± 0.0027, ΔAUC +0.0000 ± 0.0000, accept=False
- **trajectory**: AUC 0.7330 ± 0.0020, RMSLE 0.5186 ± 0.0020, ΔAUC -0.0001 ± 0.0042, accept=False
- **zeros_both**: AUC 0.7330 ± 0.0036, RMSLE 0.5198 ± 0.0027, ΔAUC +0.0000 ± 0.0000, accept=False
- **both**: AUC 0.7337 ± 0.0018, RMSLE 0.5148 ± 0.0025, ΔAUC +0.0007 ± 0.0038, accept=False
- **zeros_title_abs**: AUC 0.7330 ± 0.0036, RMSLE 0.5198 ± 0.0027, ΔAUC +0.0000 ± 0.0000, accept=False
- **title_abs**: AUC 0.7391 ± 0.0014, RMSLE 0.5116 ± 0.0015, ΔAUC +0.0061 ± 0.0033, accept=True

## track_a_mature

- **zeros_keyword**: AUC 0.7909 ± 0.0012, RMSLE 0.5363 ± 0.0019, ΔAUC +0.0000 ± 0.0000, accept=False
- **keyword**: AUC 0.7916 ± 0.0014, RMSLE 0.5296 ± 0.0009, ΔAUC +0.0008 ± 0.0010, accept=False
- **zeros_trajectory**: AUC 0.7909 ± 0.0012, RMSLE 0.5363 ± 0.0019, ΔAUC +0.0000 ± 0.0000, accept=False
- **trajectory**: AUC 0.7923 ± 0.0018, RMSLE 0.5345 ± 0.0023, ΔAUC +0.0015 ± 0.0027, accept=False
- **zeros_both**: AUC 0.7909 ± 0.0012, RMSLE 0.5363 ± 0.0019, ΔAUC +0.0000 ± 0.0000, accept=False
- **both**: AUC 0.7926 ± 0.0009, RMSLE 0.5267 ± 0.0018, ΔAUC +0.0017 ± 0.0006, accept=True
- **zeros_title_abs**: AUC 0.7909 ± 0.0012, RMSLE 0.5363 ± 0.0019, ΔAUC +0.0000 ± 0.0000, accept=False
- **title_abs**: AUC 0.7887 ± 0.0020, RMSLE 0.5202 ± 0.0020, ΔAUC -0.0021 ± 0.0021, accept=False

