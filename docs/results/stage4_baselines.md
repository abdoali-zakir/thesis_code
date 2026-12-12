# Stage 4 Track B baselines

No GNN in this run. Primary metric: **RMSLE** (MALE reported alongside).

- Origins: [2015, 2016, 2017, 2018, 2019]; horizons k=[1, 2, 3, 4, 5]; assert T+k ≤ 2024 for every row (fully observed).
- Train: pub ≤ 2017, stacked over origins where the paper exists (247,304 rows / 51,774 ids; fit 222,586 after holding out tune).
- Tune: 10% of train-cohort ids, seed 20241 (sha256/16 `ee414d84f5e2adc1`).
- Eval: pub ∈ [2018, 2019] at origin 2019 only (8,172 rows / 8,172 ids; sha256/16 `18a70a194104e122`). Eval ids absent from all training rows.

## Leakage

Passed: Yk equals the timeline bucket for year T+k; no target year after 2024; eval ids absent from training; features at each origin identical after truncating timeline years > origin; mean-by-age / expected_Y1 lookups fit on train (fit) ids only.

## Scores on eval cohort

### Persistence (count in year T)

| set | n | MALE | RMSLE |
|---|---:|---:|---:|
| Y1 | 8172 | 0.642155 | 0.858012 |
| Y2 | 8172 | 0.732285 | 0.980489 |
| Y3 | 8172 | 0.706968 | 0.952695 |
| Y4 | 8172 | 0.719844 | 0.973594 |
| Y5 | 8172 | 0.670668 | 0.916592 |
| overall | 40860 | 0.694384 | 0.937358 |

### Mean-by-age (train-only, one lookup per horizon)

| set | n | MALE | RMSLE |
|---|---:|---:|---:|
| Y1 | 8172 | 0.724850 | 0.886169 |
| Y2 | 8172 | 0.757231 | 0.925438 |
| Y3 | 8172 | 0.778725 | 0.943320 |
| Y4 | 8172 | 0.773805 | 0.936525 |
| Y5 | 8172 | 0.773827 | 0.917791 |
| overall | 40860 | 0.761688 | 0.922063 |

### Multi-output lag LightGBM (five regressors, five seeds)

Features: Thesis B tabular at origin T plus lag block (15 columns). Seeds [0, 1, 2, 3, 4]. Table shows seed-0 scores; mean±std overall RMSLE = 0.741823 ± 0.000229.

### Lag LightGBM (seed 0)

| set | n | MALE | RMSLE |
|---|---:|---:|---:|
| Y1 | 8172 | 0.514613 | 0.639230 |
| Y2 | 8172 | 0.579834 | 0.719725 |
| Y3 | 8172 | 0.621218 | 0.769114 |
| Y4 | 8172 | 0.625102 | 0.775241 |
| Y5 | 8172 | 0.650006 | 0.793597 |
| overall | 40860 | 0.598155 | 0.741479 |

| set | RMSLE mean±std | MALE mean±std |
|---|---|---|
| Y1 | 0.639977 ± 0.000544 | 0.515859 ± 0.000639 |
| Y2 | 0.719913 ± 0.000387 | 0.579112 ± 0.000489 |
| Y3 | 0.769794 ± 0.000532 | 0.621641 ± 0.000354 |
| Y4 | 0.775782 ± 0.000391 | 0.625735 ± 0.000399 |
| Y5 | 0.793246 ± 0.000382 | 0.650152 ± 0.000406 |
| overall | 0.741823 ± 0.000229 | 0.598500 ± 0.000178 |

## Artefacts

- `models/cdchgn_style/stage4_baselines/metrics.json`
- `models/cdchgn_style/stage4_baselines/persistence_metrics.json`
- `models/cdchgn_style/stage4_baselines/mean_by_age_metrics.json`
- `models/cdchgn_style/stage4_baselines/lag_lightgbm_metrics.json`
- `models/cdchgn_style/stage4_baselines/lag_lightgbm_predictions_all_seeds.csv`

## Seed hygiene

LightGBM heads set `random_state`, `bagging_seed`, and `feature_fraction_seed` to the per-head seed (re-run 21 Nov 2026). Overall RMSLE 0.7418 ± 0.0002 over seeds 0–4.
