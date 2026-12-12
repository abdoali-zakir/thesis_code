# Same-device CUDA sanity ladder (Track A)

Re-run on **cuda** / torch **2.11.0+cu128** (RTX 2050) outside the Cursor sandbox. Seeds **0, 1, 2**. Parent: `single_clean` (same device). Replaces the mixed-device ladder (zeros/noise/log_deg on CPU; delta/author on CUDA).

| variant | mean AUC (3 seeds) | per-seed AUC | mean Δ vs parent seeds 0–2 |
|---|---|---|---|
| single_clean (parent) | 0.7142 | 0.7202, 0.7001, 0.7224 | — |
| stage2a_zeros | 0.7205 | 0.7230, 0.7187, 0.7200 | +0.0063 |
| stage2a_noise | 0.7199 | 0.7264, 0.7084, 0.7249 | +0.0057 |
| stage2a_delta | 0.7170 | 0.7062, 0.7196, 0.7252 | +0.0028 |
| stage2a_author | 0.7219 | 0.7175, 0.7262, 0.7221 | +0.0077 |

**Noise floor (same device):** parent seed std (population, seeds 0–2) ≈ **0.010 AUC**. Zero- and noise-control mean shifts vs parent are **~0.006**, inside that floor. Delta and author blocks are also within ~0.01 of the parent — no |Δ|>0.05; no bug ladder beyond this control set.

`single_clean` was restored afterward to the full five-seed CUDA run for headline pairing.
