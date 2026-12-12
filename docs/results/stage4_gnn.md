# Stage 4 Track B GNN (five-horizon sage_cites)

Parent: multi-output lag LightGBM (`lag_lightgbm_multi`), with `random_state` / `bagging_seed` / `feature_fraction_seed` all set per seed. Primary metric RMSLE (lower better). Outcome wording per GROUND_RULES (o): **improved** / **worse** / **no difference**.

- Stacked GNN validity: **ok**. Pooled validity: **ok**.
- Device/torch (stacked): `cuda` / `2.11.0+cu128`.
- Device/torch (pooled): `cuda` / `2.11.0+cu128`.
- Baselines runtime: see `models/cdchgn_style/stage4_baselines/runtime.json` (device cpu; torch_build recorded).

## Per-horizon RMSLE (mean ± std)

| set | persistence | mean_by_age | lag_lightgbm_multi | stage4_gnn | stage4_gnn_pooled |
|---|---:|---:|---:|---:|---:|
| Y1 | 0.858012 | 0.886169 | 0.639977 ± 0.000544 | 0.747128 ± 0.014757 | 0.750900 ± 0.012317 |
| Y2 | 0.980489 | 0.925438 | 0.719913 ± 0.000387 | 0.802266 ± 0.013116 | 0.810438 ± 0.010885 |
| Y3 | 0.952695 | 0.943320 | 0.769794 ± 0.000532 | 0.767825 ± 0.011912 | 0.777352 ± 0.010476 |
| Y4 | 0.973594 | 0.936525 | 0.775782 ± 0.000391 | 0.809455 ± 0.010856 | 0.823056 ± 0.008116 |
| Y5 | 0.916592 | 0.917791 | 0.793246 ± 0.000382 | 0.764458 ± 0.004731 | 0.772116 ± 0.003417 |
| overall | 0.937358 | 0.922063 | 0.741823 ± 0.000229 | 0.778615 ± 0.009081 | 0.787237 ± 0.006610 |

## Per-horizon MALE (mean ± std)

| set | persistence | mean_by_age | lag_lightgbm_multi | stage4_gnn | stage4_gnn_pooled |
|---|---:|---:|---:|---:|---:|
| Y1 | 0.642155 | 0.724850 | 0.515859 ± 0.000639 | 0.611801 ± 0.011878 | 0.613923 ± 0.009289 |
| Y2 | 0.732285 | 0.757231 | 0.579112 ± 0.000489 | 0.649667 ± 0.009566 | 0.655907 ± 0.008143 |
| Y3 | 0.706968 | 0.778725 | 0.621641 ± 0.000354 | 0.614837 ± 0.008935 | 0.621957 ± 0.008294 |
| Y4 | 0.719844 | 0.773805 | 0.625735 ± 0.000399 | 0.645422 ± 0.008367 | 0.655024 ± 0.006461 |
| Y5 | 0.670668 | 0.773827 | 0.650152 ± 0.000406 | 0.609435 ± 0.003520 | 0.614607 ± 0.002654 |
| overall | 0.694384 | 0.761688 | 0.598500 ± 0.000178 | 0.626232 ± 0.006568 | 0.632284 ± 0.004900 |

## Beats persistence on RMSLE?

| set | mean_by_age | lag_lightgbm_multi | stage4_gnn | stage4_gnn_pooled |
|---|---|---|---|---|
| Y1 | no | yes | yes | yes |
| Y2 | yes | yes | yes | yes |
| Y3 | yes | yes | yes | yes |
| Y4 | yes | yes | yes | yes |
| Y5 | no | yes | yes | yes |
| overall | yes | yes | yes | yes |

## Paired vs lag_lightgbm_multi (RMSLE; Δ = parent − child)

### stage4_gnn

| set | child RMSLE | parent RMSLE | Δ mean ± std | outcome |
|---|---:|---:|---|---|
| Y1 | 0.747128 | 0.639977 | -0.107151 ± 0.015097 | **worse** |
| Y2 | 0.802266 | 0.719913 | -0.082353 ± 0.013069 | **worse** |
| Y3 | 0.767825 | 0.769794 | +0.001969 ± 0.012447 | **no difference** |
| Y4 | 0.809455 | 0.775782 | -0.033673 ± 0.010886 | **worse** |
| Y5 | 0.764458 | 0.793246 | +0.028788 ± 0.004755 | **improved** |
| overall | 0.778615 | 0.741823 | -0.036792 ± 0.009307 | **worse** |

### stage4_gnn_pooled

| set | child RMSLE | parent RMSLE | Δ mean ± std | outcome |
|---|---:|---:|---|---|
| Y1 | 0.750900 | 0.639977 | -0.110923 ± 0.012647 | **worse** |
| Y2 | 0.810438 | 0.719913 | -0.090525 ± 0.010995 | **worse** |
| Y3 | 0.777352 | 0.769794 | -0.007558 ± 0.010972 | **no difference** |
| Y4 | 0.823056 | 0.775782 | -0.047274 ± 0.008148 | **worse** |
| Y5 | 0.772116 | 0.793246 | +0.021130 ± 0.003568 | **improved** |
| overall | 0.787237 | 0.741823 | -0.045414 ± 0.006839 | **worse** |


## Sanity: mean predicted vs mean actual log1p count

| model | set | mean log1p(pred) | mean log1p(true) | mean pred | mean true |
|---|---|---:|---:|---:|---:|
| persistence | Y1 | 0.738250 | 1.173899 | 2.169236 | 3.962555 |
| persistence | Y2 | 0.738250 | 1.213095 | 2.169236 | 4.257097 |
| persistence | Y3 | 0.738250 | 1.087692 | 2.169236 | 3.634484 |
| persistence | Y4 | 0.738250 | 1.081675 | 2.169236 | 3.720142 |
| persistence | Y5 | 0.738250 | 0.897605 | 2.169236 | 2.798948 |
| persistence | overall | 0.738250 | 1.090793 | 2.169236 | 3.674645 |
| mean_by_age | Y1 | 1.302433 | 1.173899 | 2.691231 | 3.962555 |
| mean_by_age | Y2 | 1.437575 | 1.213095 | 3.210638 | 4.257097 |
| mean_by_age | Y3 | 1.441453 | 1.087692 | 3.230674 | 3.634484 |
| mean_by_age | Y4 | 1.372800 | 1.081675 | 2.956580 | 3.720142 |
| mean_by_age | Y5 | 1.263550 | 0.897605 | 2.543621 | 2.798948 |
| mean_by_age | overall | 1.363562 | 1.090793 | 2.926549 | 3.674645 |
| lag_lightgbm_multi | Y1 | 1.273912 | 1.173899 | 3.562131 | 3.962555 |
| lag_lightgbm_multi | Y2 | 1.408657 | 1.213095 | 4.149601 | 4.257097 |
| lag_lightgbm_multi | Y3 | 1.409179 | 1.087692 | 4.138178 | 3.634484 |
| lag_lightgbm_multi | Y4 | 1.340873 | 1.081675 | 3.748017 | 3.720142 |
| lag_lightgbm_multi | Y5 | 1.235307 | 0.897605 | 3.181722 | 2.798948 |
| lag_lightgbm_multi | overall | 1.333586 | 1.090793 | 3.755930 | 3.674645 |
| stage4_gnn | Y1 | 0.880189 | 1.173899 | 1.743622 | 3.962555 |
| stage4_gnn | Y2 | 0.915066 | 1.213095 | 1.780747 | 4.257097 |
| stage4_gnn | Y3 | 0.889325 | 1.087692 | 1.695500 | 3.634484 |
| stage4_gnn | Y4 | 0.826883 | 1.081675 | 1.495464 | 3.720142 |
| stage4_gnn | Y5 | 0.728945 | 0.897605 | 1.231336 | 2.798948 |
| stage4_gnn | overall | 0.848082 | 1.090793 | 1.589334 | 3.674645 |
| stage4_gnn_pooled | Y1 | 0.892439 | 1.173899 | 1.761361 | 3.962555 |
| stage4_gnn_pooled | Y2 | 0.909317 | 1.213095 | 1.734293 | 4.257097 |
| stage4_gnn_pooled | Y3 | 0.874950 | 1.087692 | 1.633118 | 3.634484 |
| stage4_gnn_pooled | Y4 | 0.802658 | 1.081675 | 1.418109 | 3.720142 |
| stage4_gnn_pooled | Y5 | 0.710053 | 0.897605 | 1.176322 | 2.798948 |
| stage4_gnn_pooled | overall | 0.837883 | 1.090793 | 1.544641 | 3.674645 |

## Track A Y1 (existing sage_cites; separate cohort)

- `sage_cites` Track A: AUC 0.7285 ± 0.0049, RMSLE 0.5313 ± 0.0062, MALE 0.3304 ± 0.0065.

## Runtime

- stage4_gnn seconds/seed: [14.825719860999982, 12.914550776000056, 11.399809796999989, 11.538485250999997, 11.531587154000022]
- stage4_gnn_pooled seconds/seed: [33.22130093399994, 31.025928155999964, 31.202906903999974, 31.671491837000076, 31.35534260700001]

Artefacts under `models/cdchgn_style/stage4_gnn/` and `stage4_gnn_pooled/`. Baselines under `models/cdchgn_style/stage4_baselines/`.

