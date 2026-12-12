# Freeze check (22 Nov 2026)

No training. No model/config/seed edits. Tag `thesis-c-freeze` points at this commit after the freeze-report append.

## Step 1 — Git

| item | value |
|---|---|
| HEAD / `thesis-c-freeze` | this commit (tag moved with the freeze report) |
| branch | `thesis-c-final-train` (= origin) |
| remote | `https://github.com/abdoali-zakir/thesis_code.git` |
| visibility | **PRIVATE** (`gh repo view --json visibility`) |
| uncommitted | only untracked `logs/` (not committed) |

Exact `git ls-remote --tags origin` after freeze push (earlier tags unchanged; `thesis-c-freeze` = HEAD of this docs-only freeze commit):

```
b812e446ddd6af13576ceb813efff410fbf1240e	refs/tags/thesis-b-final
0a06e8218662cb09bcb5c66d15d0849b6a3f4af8	refs/tags/thesis-b-final^{}
36078daa588cf5fb7bb8e53bb15942b6868000a5	refs/tags/thesis-c-demo
d67df303a183b6ab245fd5919c83f458bce086c0	refs/tags/thesis-c-demo-final
3e328cfe635b249e2ace1e678f0dac8c2cebad1d	refs/tags/thesis-c-final
2036fa5636a12518dfd19bb9e91d3d23e83ba4a0	refs/tags/thesis-c-final-train
8a2b61bbf1c5b42f07b92a6f96835fcf3ccafa17	refs/tags/thesis-c-final2
<HEAD>	refs/tags/thesis-c-freeze
```

Live paste of freeze tip: run `git ls-remote --tags origin | grep freeze` (reported in chat after push).

## Step 2 — Ledger vs sources

Numeric claims in `claims_ledger.md` were re-read against `docs/results/ablation.json`, `sensitivity.md` / `sensitivity_status.json`, Stage 4 metrics, GAT `runtime.json`, and `age_strata_exploratory.*`.

**Result: no ledger wording changes.** Apparent MISMATCH flags were unicode minus (`−`) vs ASCII hyphen (`-`) only; values agree to 4 decimals.

Special-attention mature AUCs (ablation / headline):

| model | mature AUC |
|---|---|
| pooled (`stage1_pooled`) | 0.7566 ± 0.0100 |
| recency decay α=0.1 (`stage3_recency`) | 0.7757 ± 0.0027 |
| GCN | 0.7441 ± 0.0047 |
| GAT | 0.7479 ± 0.0052 |
| GATv2 root-skip control | 0.7744 ± 0.0077 |
| GATv2 alpha | 0.7732 ± 0.0073 |
| sage_cites | 0.7763 ± 0.0043 |
| sage_cites h=128 (sensitivity) | 0.7833 ± 0.0013 |
| lag LightGBM default | 0.7909 ± 0.0012 |
| lag LightGBM light grid (15/0.05) | 0.7941 ± 0.0005 |
| tabemb_title_abs | 0.7887 ± 0.0020 |

## Step 3 — Report numbers (from disk only)

### Keyword probe k=20 / k=50 vs lag (`docs/results/keyword_probe.md`)

| cohort | k | AUC | Δ vs lag | accepted |
|---|---:|---|---|---|
| Track A | 20 | 0.7341 ± 0.0031 | +0.0011 ± 0.0050 | no |
| Track A | 50 | 0.7355 ± 0.0025 | +0.0025 ± 0.0033 | no |
| mature | 20 | 0.7915 ± 0.0025 | +0.0006 ± 0.0028 | no |
| mature | 50 | 0.7897 ± 0.0003 | −0.0012 ± 0.0009 | no |

### Trajectory probe (tabular embed block) vs lag (`docs/results/tabular_embed_probe.md` / headline)

| cohort | AUC | Δ vs lag | outcome |
|---|---|---|---|
| Track A | 0.7330 ± 0.0020 | −0.0001 ± 0.0042 | no difference |
| mature | 0.7923 ± 0.0018 | +0.0015 ± 0.0027 | no difference |

### Learned-alpha recency GATv2

- Shipped primary parent is **`gat_recency_control`**, not `single_clean` (`docs/results/recency_gat.md`, ablation).
- vs control: Track A +0.0008 ± 0.0015 (no difference); mature −0.0012 ± 0.0017 (no difference).
- vs `single_clean` (computed from saved per-seed AUCs only): Track A +0.0052 ± 0.0174 (no difference); mature −0.0025 ± 0.0063 (no difference). **Not a pre-registered primary comparison.**
- Learned α per seed: **only `seed0.pt` on disk** for Track A and mature. Seeds 1–4 checkpoints **MISSING** — cannot print α for those seeds without retraining/re-saving.
  - Track A seed 0: conv1 α ≈ [0.103, 0.083, 0.070, 0.101]; conv2 α ≈ [0.098, 0.105, 0.098, 0.080]
  - Mature seed 0: conv1 α ≈ [0.102, 0.081, 0.069, 0.100]; conv2 α ≈ [0.098, 0.104, 0.100, 0.080]

### title/abstract LightGBM

| parent | Track A Δ | mature Δ |
|---|---|---|
| default lag (31/0.1) | +0.0061 ± 0.0033 **improved** | −0.0021 ± 0.0021 **worse** |
| light-grid lag (15/0.05) | −0.0061 ± 0.0025 **worse** | −0.0053 ± 0.0024 **worse** |

Child AUCs: Track A 0.7391 ± 0.0014; mature 0.7887 ± 0.0020. Light-grid parent AUCs: Track A 0.7452 ± 0.0020; mature 0.7941 ± 0.0005.

### sage_cites

| parent | Track A | mature |
|---|---|---|
| single_clean | +0.0134 ± 0.0065 **improved** (ablation; recompute ≈ +0.0133) | +0.0006 ± 0.0056 no difference |
| lag LightGBM | −0.0045 ± 0.0084 no difference (five-seed from metrics; not primary ablation row) | −0.0146 ± 0.0041 **worse** |

Seed-0 bootstrap sage − lag: Track A all −0.0048 [−0.0113, +0.0014]; mature −0.0156 [−0.0271, −0.0049] (`paired_bootstrap_requested.md`).

### Stage 4 per-horizon (RMSLE / MALE)

See `docs/results/stage4_gnn.md`. Recomputed from `models/cdchgn_style/stage4_*` metrics — matches shipped tables (overall GNN RMSLE 0.7786 ± 0.0091; pooled 0.7872 ± 0.0066).

## Step 4 — emb_traj_sage inconsistency

| quantity | file | comparison | parent | seed set | stratum |
|---|---|---|---|---|---|
| five-seed Δ **+0.0039 ± 0.0139** | `docs/results/age_strata_exploratory.md` | emb_traj_sage − sage_cites | sage_cites | seeds 0–4 mean of (AUC_age1,seed) | **age_1y only** |
| bootstrap CI **[+0.0126, +0.0267]** (point +0.0198) | same file, bootstrap column | same | same | **seed-0 probs only**, 2000 paper resamples | **age_1y only** |

Related headline numbers (not stale):

- five-seed primary **all** Track A: +0.0075 ± 0.0086 (`headline.md` / `embed_blocks_gnn.md`)
- seed-0 bootstrap age_1y: +0.0198 [+0.0134, +0.0270] (`headline.md`; CI endpoints differ slightly from age-strata file due to independent RNG path, same estimator class)

**Both can be right.** They are different estimators: mean of five seed-wise age AUCs vs paper-bootstrap of one seed’s probabilities. Neither is stale. The five-seed age_1y test is **no difference**; the seed-0 bootstrap CI on age_1y excludes 0.

## Step 5 — Origin-2023 robustness split

**Was run.** Results: `docs/results/origin2023_robustness.md` (+ `models/cdchgn_style/origin2023/paired_deltas.json`). Predict 2024 bucket at origin 2023; pub-2023 reported separately; train pub ≤ 2021.

Summary: on pub-2023 and Track A val at T=2023, every listed GNN is **worse** than lag LightGBM; sage_cites vs single_clean is **no difference** on both cohorts.

## Retraining needed?

| gap | needs retrain? |
|---|---|
| gat_recency_alpha α for seeds 1–4 | **yes**, if those α values must appear in the report (checkpoints not saved) |
| everything else requested above | **no** — present on disk |

**STOP for report text that needs per-seed learned α for seeds 1–4** unless you accept seed-0 only or re-run/save checkpoints.
