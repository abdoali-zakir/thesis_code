# Stage 4 Track B GNN pooled variant (T-4…T mean-pool)

Validity: **ok**. Device `cuda` / torch `2.11.0+cu128`. Variant `pooled`. Parent: multi-output lag LightGBM (primary RMSLE). Outcomes per GROUND_RULES (o).

Full per-horizon tables (including persistence / mean-by-age / parent) live in `docs/results/stage4_gnn.md`.

## Overall

| metric | mean ± std |
|---|---|
| RMSLE | 0.787237 ± 0.006610 |
| MALE | 0.632284 ± 0.004900 |

## Paired vs lag_lightgbm_multi (RMSLE; Δ = parent − child)

| set | Δ mean ± std | outcome |
|---|---|---|
| Y1 | −0.110923 ± 0.012647 | **worse** |
| Y2 | −0.090525 ± 0.010995 | **worse** |
| Y3 | −0.007558 ± 0.010972 | **no difference** |
| Y4 | −0.047274 ± 0.008148 | **worse** |
| Y5 | +0.021130 ± 0.003568 | **improved** |
| overall | −0.045414 ± 0.006839 | **worse** |

Beats persistence on every horizon (and overall). No OOM (peak ~467 MiB). Artefacts: `models/cdchgn_style/stage4_gnn_pooled/`.
