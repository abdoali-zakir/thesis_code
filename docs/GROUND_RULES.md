# Ground rules (thesis-c-final-train and later)

These rules apply to all new Thesis C work on this branch and its descendants. They implement `docs/cdchgn_plan.md` without rewriting it.

## (a) Thesis B scripts are read-only

Do not modify `scripts/02_subset_dblp.py`, `scripts/03_load_neo4j.py`, `scripts/04_train_baseline.py`, `scripts/05_train_gnn.py`, or `scripts/06_true_citation_counts.py`. Import helpers from them if needed; never edit.

## (b) Every new stage must ship the full protocol

For each new stage or variant:

1. A config under `configs/cdchgn_style/`.
2. A leakage test (extend `tests/` as needed; existing snapshot/lag leakage suites stay green).
3. Seeds **0, 1, 2, 3, 4**.
4. Both cohorts: Track A and the mature holdout (`track_a_mature`).
5. Tuning-slice checkpoint selection (fixed 10% train-cohort slice; seed 20241 unless the config records another).
6. A paired test against a **named parent**, using the plan acceptance rule: accept if the mean of the five paired differences on the primary metric favours the child by more than the standard deviation of those differences; otherwise record a null and keep the parent.

## (c) Tag comparisons primary or exploratory before running

In the config, label every child-vs-parent comparison as `primary` or `exploratory` before the run starts.

- **Primary metric:** AUC for Stages 2–3; RMSLE for Stage 4.
- Exploratory metrics (RMSLE/MALE/AUC age strata, etc.) may be reported but do not override a failed primary test.

## (d) Required outputs per model

Under the model output directory:

- `metrics.json`
- `predictions_all_seeds.csv`
- `runtime.json`

## (e) Record nulls and failures

Every null acceptance result and every failed run must be written down with the error text (and traceback when available), in the stage results doc and/or `oom.json` / metrics error fields as appropriate. Do not silently drop a run.

## (f) After each stage

1. Regenerate `docs/results/headline.md` and `docs/results/ablation.json`.
2. Append a dated note to the Amendments section of `docs/cdchgn_plan.md` (do not rewrite text above Amendments).
3. Commit.
4. Push.

## (g) Training hygiene

- One training job at a time.
- Neo4j stopped while training.
- Use `venv-cuda` for GPU runs.

## (h) Language: tabular baseline

Never use the word **“tuned”** for the tabular baseline (Thesis B stage B/C or lag LightGBM). Reserve “tuning slice” / “tune-selected” for GNN checkpoint and threshold selection only.

## (i) Standardise added feature blocks

Every feature block concatenated onto a GNN input is standardised with **train-cohort** mean and std only (fit after cohort masks are applied). Heavy-tailed counts get `log1p` first. NaNs use an explicit fill plus an indicator column. After scaling, absolute values must not exceed 20.

## (j) Zero-column control

Every new GNN variant that adds features needs a zero-column control of the same width. Trained with the same seeds, it must match its parent within seed noise on the primary metric before the real features are trusted.

## (k) Suspected bugs vs nulls

If a variant differs from its parent by more than **0.05 AUC** on the primary metric, treat it as a suspected implementation bug: run the sanity ladder (zeros → noise → single blocks → full) before recording a scientific result. Label confirmed bug outcomes **invalid**, not **null**. Keep the run files.

## (l) Record device and torch build

Every training script prints and writes the **device** and **torch build** (`torch.__version__`) to `runtime.json`. If the requested device is `cuda` and `torch.cuda.is_available()` is False, **fail fast** (do not silently fall back to CPU).

## (m) Same-device comparisons

Controls and parents in the same comparison must run on the **same device**. Do not pair a CUDA parent with a CPU control (or the reverse).

## (n) GPU runs outside the Cursor sandbox

GPU runs must be executed **outside the Cursor sandbox**. The sandbox blocks GPU/NVML access, so `torch.cuda.is_available()` can be False even when a working CUDA wheel and driver are present.

## (o) Outcome wording

When reporting a paired seed test against a named parent on the primary metric, use exactly one of:

- **improved** — the signed mean of the five paired deltas exceeds the sample standard deviation of those deltas **in the good direction** (higher AUC, or lower RMSLE/MALE).
- **worse** — the signed mean exceeds the sample standard deviation **in the bad direction**.
- **no difference** — otherwise (including when the mean favouring the child does not clear the std bar).

Never call a reliably worse result **“null”**. Reserve “null” only as a legacy synonym for **no difference** when quoting older text; new prose uses the three words above. Keep the parent whenever the child is not **improved**.
