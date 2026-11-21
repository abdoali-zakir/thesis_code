# Stage 4 Track B GNN (five-horizon sage_cites)

Validity: **ok**. Device `cuda` / torch `2.11.0+cu128`. Variant `stacked`. Parent: multi-output lag LightGBM (primary RMSLE).

- Origins [2015, 2016, 2017, 2018, 2019]; horizons [1, 2, 3, 4, 5]; fully observed (T+5 ≤ 2024).
- Train pub ≤ 2017 stacked over origins; tune 10% ids seed 20241 (sha `ee414d84f5e2adc1`).
- Eval pub ∈ [2018, 2019] at origin 2019.
- Loss: MSE on log1p(Yk); checkpoint = best tuning-slice overall RMSLE.

## Track B scores (eval cohort)

| set | RMSLE mean±std | MALE mean±std |
|---|---|---|
| Y1 | 0.747128 ± 0.014757 | 0.611801 ± 0.011878 |
| Y2 | 0.802266 ± 0.013116 | 0.649667 ± 0.009566 |
| Y3 | 0.767825 ± 0.011912 | 0.614837 ± 0.008935 |
| Y4 | 0.809455 ± 0.010856 | 0.645422 ± 0.008367 |
| Y5 | 0.764458 ± 0.004731 | 0.609435 ± 0.003520 |
| overall | 0.778615 ± 0.009081 | 0.626232 ± 0.006568 |

## Paired vs lag LightGBM (RMSLE; accept if mean(parent−child) > std)

- Y1: Δ -0.106960 ± 0.014694 accept=False (child 0.747128, parent 0.640168)
- Y2: Δ -0.082634 ± 0.013523 accept=False (child 0.802266, parent 0.719632)
- Y3: Δ +0.001950 ± 0.011746 accept=False (child 0.767825, parent 0.769775)
- Y4: Δ -0.033736 ± 0.011205 accept=False (child 0.809455, parent 0.775719)
- Y5: Δ +0.028430 ± 0.004450 accept=True (child 0.764458, parent 0.792888)
- overall: Δ -0.036907 ± 0.009323 accept=False (child 0.778615, parent 0.741708)

## Track A Y1 (existing model; separate cohort)

- `sage_cites` Track A: AUC 0.7285 ± 0.0049, RMSLE 0.5313 ± 0.0062, MALE 0.3304 ± 0.0065.
  Track A origin 2024 / label 2025 Y1 from existing sage_cites; not the Stage 4 head

## Runtime

Seconds per seed: [14.825719860999982, 12.914550776000056, 11.399809796999989, 11.538485250999997, 11.531587154000022]. Peak MiB: [196.060546875, 196.060546875, 196.060546875, 196.060546875, 196.060546875].

Artefacts: `models/cdchgn_style/stage4_gnn/`.

## Pooled variant (origins T-4…T)

See `docs/results/stage4_gnn_pooled.md`. Overall RMSLE 0.7872 ± 0.0066 vs lag LightGBM parent; paired overall Δ −0.0455 ± 0.0068, accept=False (null). No OOM (peak ~467 MiB).

