# Stage 4 Track B GNN pooled variant (T-4…T mean-pool)

Validity: **ok**. Device `cuda` / torch `2.11.0+cu128`. Variant `pooled`. Parent: multi-output lag LightGBM (primary RMSLE).

- Mean-pools paper states over origins 2015–2019; five-output log1p head on origin 2019.
- Same Track B cohorts / tune seed as the stacked run.

## Track B scores (eval cohort)

| set | RMSLE mean±std | MALE mean±std |
|---|---|---|
| Y1 | 0.750900 ± 0.012317 | 0.613923 ± 0.009289 |
| Y2 | 0.810438 ± 0.010885 | 0.655907 ± 0.008143 |
| Y3 | 0.777352 ± 0.010476 | 0.621957 ± 0.008294 |
| Y4 | 0.823056 ± 0.008116 | 0.655024 ± 0.006461 |
| Y5 | 0.772116 ± 0.003417 | 0.614607 ± 0.002654 |
| overall | 0.787237 ± 0.006610 | 0.632284 ± 0.004900 |

## Paired vs lag LightGBM (RMSLE)

- Y1: Δ -0.110732 ± 0.012230 accept=False (child 0.750900, parent 0.640168)
- Y2: Δ -0.090806 ± 0.011183 accept=False (child 0.810438, parent 0.719632)
- Y3: Δ -0.007577 ± 0.010348 accept=False (child 0.777352, parent 0.769775)
- Y4: Δ -0.047336 ± 0.008479 accept=False (child 0.823056, parent 0.775719)
- Y5: Δ +0.020772 ± 0.003212 accept=True (child 0.772116, parent 0.792888)
- overall: Δ -0.045529 ± 0.006848 accept=False (child 0.787237, parent 0.741708)

## Runtime

Seconds per seed: [33.22130093399994, 31.025928155999964, 31.202906903999974, 31.671491837000076, 31.35534260700001]. Peak MiB: [466.84375, 466.84375, 466.84375, 466.84375, 466.84375].

Artefacts: `models/cdchgn_style/stage4_gnn_pooled/`.

No OOM.
