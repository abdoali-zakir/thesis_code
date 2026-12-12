
# CDCHGN-style temporal citation prediction (Thesis C)

Saved from the approved Cursor plan on 19 Oct 2026. Do not edit the CDCHGN repo. Label this work CDCHGN-style, not a CDCHGN reproduction. Do not use APS/AMiner result.md numbers as baselines.

## Budget

Weekly hours available: **24 hours per week for 3 implementation weeks** (72 hours). That is above 15 hours per week, so CORE and STRETCH marks are not downgraded for the hours rule. The calendar is shorter than the old 5-week sketch. Stretch work that does not fit by 9 Nov is dropped. It is not moved into 10–23 Nov or into the report window.

- Week 1 (20–26 Oct): snapshots, extended leakage tests, RMSLE unit test, bucket table, and lag LightGBM. CORE. No GPU required for the scoring or the lag model
- Week 2 (27 Oct–2 Nov): Stage 1 full-batch model and a 2-layer GCN on the snapshot-2024 paper–paper graph. Both are CORE. A 2-layer GAT on that same graph runs only if week 2 still has hours, and it is the first item dropped inside this week
- End of 2 Nov, go/no-go: Stage 1 and the 0.005 AUC reproduction must both be done. If either is not, Stage 3 is dropped and is not started in week 3
- Week 3 (3–9 Nov): Stage 2a centrality. CORE. Stage 3 weighted aggregation only if the week-2 gate passed. Keyword clustering remains STRETCH and starts only after Stage 3, and only if hours remain
- 10–23 Nov: unused. No new models, no catch-up stages, no Stage 3 if the gate failed
- Report window (24 Nov–10 Dec 2026): re-score whatever models exist, and write-up. No new architectures

Laptop VRAM was not readable from this environment. Assume an RTX 2060 Ti with 6–8 GB until `nvidia-smi` says otherwise. Snapshots are cached on disk. Neighbour sampling is not the default. Move a stage to UNSW ICML1 only after a recorded laptop OOM at the Thesis B full-batch setting, or if one seed exceeds 12 hours. ICML1 is a config change: one GPU via CUDA_VISIBLE_DEVICES, artifacts under /data1/Abdoali, sync by git or sshfs, jobs under 24 hours.

## Rewrite, do not port

CDCHGN main.py is DGL, requires CUDA, and expects APS/AMiner pickles that are not here. Reimplement the ideas in thesis_code with PyTorch Geometric. Copy only MALE and RMSLE from THESIS_CODE_BASE/CDCHGN/DGNI/DGNI.py:

- MALE = mean of abs(log1p(pred) - log1p(true))
- RMSLE = sqrt of mean of (log1p(pred) - log1p(true))^2

Clip predictions at 0. Score the existing LightGBM baseline and GraphSAGE with these metrics too.

## What stays untouched

- scripts/02_subset_dblp.py, scripts/03_load_neo4j.py, scripts/06_true_citation_counts.py
- scripts/04_train_baseline.py and scripts/05_train_gnn.py stay the Thesis B commands
- Neo4j Author Explorer and model ids baseline_stageBC and gnn
- The CDCHGN repository

Training keeps reading data/subset.jsonl and data/true_citation_timeline.json. Do not build snapshots from Neo4j. Those CITES edges have no year and include 2025 citers.

## Labels and split

Ignore the single 2026 timeline event. The 2025 bucket is the official Track A label even though it is much thinner than 2024 (about 29k events vs about 163k). Say that in the report. Track B does not use 2025 as a target.

One-year label at origin T is the citation count in calendar year T+1 only.

This split is a **cohort holdout**, not forward-chaining. A paper's cohort is its publication year. Train cohort is publication year at most 2022. Validation cohort is publication year in {2023, 2024}. We do not roll the training cutoff forward after each origin.

Track A (Stages 1–3). Score the validation cohort at origin 2024. Label is the 2025 bucket. A validation paper's 2025 count is never a training target. Edges at origin 2024 use citer year at most 2024, matching scripts/05_train_gnn.py.

Robustness run, still a cohort check, not a chain: at origin 2023, predict the 2024 citation bucket. Score papers that exist at origin 2023 (publication year at most 2023). Report the 2023 publication cohort separately from the train cohort. Do not fit on those 2024 labels for the papers being scored.

Track B (Stage 4 only). This is still a cohort holdout, not a time cut. Train cohort: publication year at most **2017**. Eval cohort: publication year in **{2018, 2019}**, scored at origin **2019**. For that eval origin, Y1 through Y5 are calendar years 2020 through 2024.

Training rows are stacked `(paper, origin, horizon)` triples for the train cohort only. Drop a row only when its target year is **after 2024**. Earlier target years are allowed. Do not claim that Track B uses only 2020–2024 targets. **There is no masked loss:** a row past 2024 is removed, not zero-weighted. Every row that remains is fully observed, so "no masked loss" stays consistent.

Train targets overlap eval years in calendar time. A 2017 paper can have a 2020 citation count in the training loss in the same year that a 2018 paper's Y1 (origin 2019) is an eval label. The holdout is the paper cohort, not the calendar year. Eval-cohort papers never contribute training rows.

Papers from 2023–2024 did not exist in 2019, so they cannot be the 5-year test. Still report Track A Y1 beside Track B.

At snapshot T, cites and writes include only papers with publication year at most T. Author-level aggregates (coauthor degree, mean citations of an author's papers, author centrality) use only papers and citation events with year at most T. Do not reuse citation_count_by_2024 inside earlier snapshots.

## Leakage tests

tests/test_snapshot_leakage.py must assert all of the following at snapshot T:

- No cites edge whose source paper has publication year greater than T
- No node (paper or author-incident paper) has publication year greater than T
- The one-year label equals the timeline bucket T+1
- Several features rebuilt from subset.jsonl and the timeline, using only papers with year at most T, match the snapshot tensors (age, citation count through T, core-to-core out-references to papers with year at most T, and any author-level aggregate)
- Scalers and clusterers that are persisted with the snapshot were fit on train-cohort ids only. A test feeds a held-out id and checks it was absent from the fit index

## Metrics and buckets in weeks 1–2

CORE, no GPU. In week 1, score models/predictions_vs_actual.csv and models/gnn_predictions_vs_actual.csv with the copied MALE and RMSLE. A unit test must reproduce the known RMSLE values: baseline **0.525** and GraphSAGE **0.512** (absolute tolerance 0.001, matching the rounded figures already reported). If either value is not reproduced within 0.001, stop. Reconcile the metric definition or the row subset with the saved CSVs before any new result is reported. Start the temporal bucket table in week 1 and finish it in week 2.

Also in weeks 1–2, CORE, no GPU: fit LightGBM on the Track A train cohort at origin 2024 with timeline lag features (citation count in 2024, citation count in 2023, and their ratio), plus the existing tabular features. Leakage check: those lags use only citer years at most 2024. If the paper did not exist in 2023, the 2023 count and the ratio are missing, with an indicator, and are not filled from `citation_count_by_2024`. This model is an additional baseline for Stage 1, beside Thesis B GraphSAGE and the Thesis B two-stage LightGBM. It does not replace scripts/04_train_baseline.py.

Buckets use history through 2024 only, not the 2025 label year:

- Early bloomer: at least 60% of cites with year at most 2024 fall in the first two years after publication
- Late bloomer: at least 60% fall in 2023–2024
- Sudden: the largest single year in 2020–2024 is at least twice the median non-zero year in that window
- Steady: the rest

Report MAE and RMSLE per bucket for every Track A CSV that exists. Re-run this script in the report window when new CSVs appear. Week 3 does not block on it.

## Stage 1 done when

- data/snapshots/2020 through 2024 each hold a PyG HeteroData plus a JSON sidecar
- The leakage tests above pass
- Debug config (5k papers, snapshots 2023–2024, 2 epochs, CPU) finishes
- Hetero GraphSAGE on the 2024 snapshot alone uses Thesis B settings: **hidden 64** and **full-batch** `model(data)`, as in scripts/05_train_gnn.py (verified: `--hidden` default 64, the epoch loop calls `model(data)` with no NeighborLoader). Primary metric is **AUC**. Reproduction tolerance is **0.005 AUC** versus 0.726 on the same validation ids, unless a 5-seed spread of this run is wider, in which case the tolerance is that observed spread
- Neighbour sampling is introduced only after an OOM is written down (config, hidden, batch mode, error text)
- The Stage 1 model mean-pools SAGE states across snapshots where the paper exists, trained on Track A, same hidden size and full batch. Its baselines are Thesis B GraphSAGE, Thesis B two-stage LightGBM, and the lag LightGBM

## Young validation cohort

Track A validation papers were published in 2023 or 2024. At the snapshot range 2020–2024 a 2023 paper appears in at most two snapshots (2023 and 2024). A 2024 paper appears in one (2024). Multi-snapshot mean pooling is then a copy of the latest state, or the mean of two states. It is a weak test of temporal pooling for the cohort the thesis reports.

Degree delta is degenerate for the same papers. A 2024 paper is absent at the 2023 snapshot, so degree at T−1 is missing, not zero. Treating it as zero makes delta degree equal in-degree at 2024. **Not verified:** that this in-degree equals `citation_count_by_2024`. The stored feature is a full-DBLP cumulative count (scripts/04_train_baseline.py). Snapshot degree counts only core-to-core cites. Both are "2024-only" for a 2024 paper only if no earlier citer year exists. That was not checked paper by paper.

Stage 2a must handle the undefined case in the feature itself: if the paper is absent at T−1, or degree at T−1 is 0, do not divide. Store delta as missing and set an indicator column to 1. Do not impute delta with `citation_count_by_2024`. The normalised delta (delta / degree at T−1) is undefined in that case and is not used for those papers.

Every Track A table (Stage 1 onward, including GCN, GAT, lag LightGBM, and buckets) reports the primary metric separately for paper age 1 year (published 2024) and paper age 2 years (published 2023), at origin 2024. State the train versus validation feature-distribution mismatch: train papers (published 2022 or earlier) have longer histories and more snapshots than the validation cohort. A gain on the pooled train loss can be invisible on the young validation cohort.

## Later stages

Seeds for every reported run: **0, 1, 2, 3, 4**. One primary metric is fixed before the run. Comparison to the parent is **paired across those seeds** (same seed index). Accept if the mean of the five paired differences on that metric favours the child by more than the standard deviation of those differences. Otherwise record a null and keep the parent. Do not quote a single seed.

Stage 2a (CORE, week 3). Primary metric: **AUC**. Degree-centrality at T minus degree-centrality at T-1, concatenated onto paper features. Baseline is Stage 1.

Before training, compute Pearson correlation between that delta and the citation feature. **Verified:** the feature matrix in scripts/04_train_baseline.py has `citation_count_by_2024` (cumulative count through 2024). There is **no last-year citation feature**. **Unverified:** the numeric correlation, which has not been computed. Correlate delta degree with (i) that cumulative count on the 2024 snapshot and (ii) the single-year bucket at T, which the snapshot code will build. If either correlation is above **0.9**, do not train the raw delta. Switch to delta divided by degree at T−1 only for papers where degree at T−1 is positive, with the missing indicator from the young-cohort rule, or to an author-level centrality that is T-limited. If those are also above 0.9, skip the training run and record the expected null. Expect a null, or a very high correlation, on the 2024 publication slice even if older papers look different. The age-1 versus age-2 stratification is required in the Stage 2a table.

PageRank is not in this stage.

Stage 3 (STRETCH, week 3, only if the 2 Nov gate passed, after 2a is recorded, before any keyword work). Primary metric: **AUC**. First version is aggregation with edge weight `exp(-alpha * age)`, where age is `T - citer_year`, alpha in {0.1, 0.5, 1.0}. Author edges stay unweighted SAGE. Choose alpha on a tuning slice of about 10% of Track A train-cohort ids, drawn once and saved in the config. Do not look at the 2023–2024 validation cohort while choosing alpha. Freeze that alpha, then run the five-seed paired test against the parent on the validation cohort.

**Verified:** installed `SAGEConv.forward` takes `(x, edge_index, size)` only. `message` returns `x_j` and does not read an edge weight (`venv/.../torch_geometric/nn/conv/sage_conv.py`). The first version is therefore a small weighted-mean message pass, not a flag on the existing SAGEConv. Effort: about **8–12 hours**. Custom recency attention (GATv2 or TransformerConv) is a follow-up of about **1–2 days**, and it starts only if the weighted-mean version shows a paired AUC lift. It is the first attention work to drop.

Stage 2 keywords (STRETCH, after Stage 3, first item to cut). Primary metric: **AUC**. Embed keyword strings with all-MiniLM-L6-v2, KMeans at k=20 and k=50, fit only on train-cohort papers with publication year at most T. Stage 2b title/abstract embeddings start only after a recorded Stage 2 lift.

Stage 4 head (STRETCH). Primary metric: **RMSLE** on the eval cohort (publication years 2018–2019) at origin 2019. Five outputs. Drop a training row only when its target year is after 2024. Also report Track A Y1 so the young-cohort holdout remains.

Extra baselines. A 2-layer GCN on the snapshot-2024 paper–paper graph is CORE in week 2. A 2-layer GAT on that same graph is week 2 only if hours remain. No HGT. Primary metric for both: **AUC**, paired against single-snapshot SAGE, and reported for age 1 and age 2. The lag LightGBM is the other CORE baseline. Thesis B LightGBM and Thesis B GraphSAGE stay in the comparison.

## Files

New: configs/cdchgn_style/*.yaml, scripts/temporal/{snapshots,leakage,metrics,centrality,keywords,models,buckets,train}.py, scripts/07_build_snapshots.py, tests/test_snapshot_leakage.py, tests/test_rmsle_thesis_b.py.

Modified only behind a registry file: backend/data_store.py, ModelToggle.jsx, MetricCards.jsx, MethodologyNote.jsx. If models/cdchgn_style/registry.json is missing, the demo stays on baseline_stageBC and gnn.

## Cut order and risks

If a stage loses its paired test, report the null and keep the parent. Cut first: Stage 2b, keyword clustering, custom recency attention, GAT, weighted-mean Stage 3, Stage 4 head. GCN is CORE and is not on that list. Stage 3 is also dropped automatically if the 2 Nov gate fails. The schedule still runs Stage 3 before keyword clustering when the gate passes. Never cut leakage tests, the 0.005 AUC reproduction check, the lag LightGBM, MALE/RMSLE on existing CSVs, or the bucket table.

Risks: thin 2025 labels on Track A, unverified 6–8 GB VRAM, leakage if Neo4j or citation_count_by_2024 is reused, KMeans and embedding versions, and stretch stages in a 3-week budget. Mitigations are the leakage tests, the debug config, full-batch until a recorded OOM, pinned yaml, and the cut order.

## Commands

python scripts/07_build_snapshots.py --config configs/cdchgn_style/stage1.yaml

python -m pytest tests/test_snapshot_leakage.py tests/test_rmsle_thesis_b.py

python scripts/temporal/buckets.py --holdout track_a

python scripts/temporal/train.py --config configs/cdchgn_style/lag_lightgbm.yaml

python scripts/temporal/train.py --config configs/cdchgn_style/stage1.yaml

Same train command with stage2a.yaml, stage3.yaml, stage2.yaml, stage4.yaml. Later stages refuse to run until the parent metrics.json exists.

## Verification notes for this revision

- Point 4, verified in scripts/05_train_gnn.py: default `--hidden` is 64, and each epoch runs `cls_logit, reg_pred = model(data)` on the full graph. No neighbour sampler is present. The 0.005 tolerance is a new bar, not something the current script checks. Seed-to-seed AUC spread of Thesis B was not re-measured here.
- Point 7, verified: features are `paper_age_years`, `citation_count_by_2024`, `num_authors`, `num_references_this_paper_makes`, `expected_growth_for_age`, and venue one-hots. Cumulative count through 2024 is not a last-year delta. The correlation itself is unverified until the snapshot script computes it.
- Point 9, verified: this environment's PyG SAGEConv cannot apply `exp(-alpha * age)` as an edge weight. Effort above is for a separate weighted aggregator, not a one-line SAGEConv change.
- VRAM and the CUDA wheel were not verified in this session. The 2025 and 2026 event counts come from an earlier timeline pass.
- Young-cohort equality of a 2024 paper's in-degree with `citation_count_by_2024` was not computed. The two quantities use different citer sets (core-to-core edges versus the full-DBLP timeline).
- Counts of validation papers with exactly one versus two snapshots were not re-counted from subset.jsonl in this revision. The "at most two" bound follows from publication year and the 2020–2024 snapshot range.

## Amendments (slice 4, 23 Oct 2026)

Recorded after the runs in `docs/results/stage1.md`, `docs/results/stage2a_probe.md`, and `docs/results/lag_lightgbm_mature.md`. Nothing above this section is rewritten.

- Stage 2a stays a tabular null, so there is no GNN run. Paired against lag LightGBM, five seeds: degree AUC −0.0017 ± 0.0028, author −0.0036 ± 0.0051, both −0.0028 ± 0.0012. None clears the acceptance rule. The correlation gate did not block the features (core in-degree versus citation count through T is 0.821).
- The 2 Nov reproduction gate is treated as passed. Validation-selected `single_clean` AUC is 0.7206 ± 0.0045 against the Thesis B GNN's 0.726. The mean misses the 0.005 band by 0.0004. The seed standard deviation is 0.0045 and the best seed reaches 0.7269, so 0.726 sits inside the seed range rather than above it. Adding the 3,208 post-2024 shell nodes changes AUC by +0.0001, so the miss is not the missing shell. Stage 3 was therefore run.
- From slice 4 on, GNN checkpoints and the will-gain threshold are chosen on a fixed 10% tuning slice of the cohort's training papers (seed 20241 in `configs/cdchgn_style/stage1.yaml`), not on the validation cohort. On Track A that slice is 7,487 papers and the loss sees the other 67,385. `expected_growth_for_age` is refit on those training rows. Side by side with the validation-selected runs, tune-selected `single_clean` is 0.7151 ± 0.0091 (Δ −0.0055) and pooled is 0.6895 ± 0.0137 (Δ −0.0165). The same tune-trained models, scored at the epoch validation selection would have picked, recover 0.7214 and 0.7075, so the drop is the checkpoint rule.
- A mature-cohort holdout is added (`track_a_mature`). A fixed 15% of papers published 2018–2021 (seed 18212; 2,700 of 18,003) is validation at origin 2024 with the 2025 label, and those papers are excluded from training and from the lookup fit. Lag LightGBM, `single_clean`, pooled, and variant 1b were re-run, five seeds, stratified by publication year. Leakage tests cover the masks and the lookup fit, and the snapshot suite still passes. On this holdout lag LightGBM beats `single_clean` on AUC (+0.0152 ± 0.0038, accepted) and is worse on RMSLE (+0.0226 ± 0.0148, not accepted). Pooled and variant 1b are not accepted against `single_clean`.
- Stage 3 ran on the snapshot-2024 graph only. Cites edges use a weighted-mean aggregation with weight `exp(-alpha * age)`, where age is T minus the citing paper's publication year (the snapshot has reference edges, not a separate citation-event year). Author edges stay unweighted SAGE. Alpha in {0.1, 0.5, 1.0} was chosen on the Track A tuning slice only; frozen alpha is 0.1 (tune AUC 0.8475, 0.8447, 0.8439). Paired against `single_clean`, Track A AUC Δ is +0.0097 ± 0.0130 (not accepted; RMSLE Δ −0.0117 ± 0.0116 is accepted, and RMSLE is secondary). On the mature holdout AUC Δ is +0.0001 ± 0.0036 (not accepted). The parent is kept.
- Keyword clustering is cut. It was specified to start only after a recorded Stage 3 lift, and that lift did not happen. It is not started in the time that remains.

## Amendments (demo, 29 Oct 2026)

Recorded from `docs/results/headline.md` and `docs/results/stage1.md`. Nothing above this section is rewritten. `models/` is gitignored, so the same ablation payload is also stored at `docs/results/ablation.json` for the static demo page.

- The week-2 2-layer GCN ran on the snapshot-2024 paper–paper cites graph only (no author nodes), hidden 64, full batch, tuning-slice checkpoint selection, five seeds. Paired against `single_clean` on AUC: Track A −0.0304 ± 0.0119 (age 1 −0.0251 ± 0.0197, age 2 −0.0292 ± 0.0080); mature holdout −0.0316 ± 0.0036. None accepted. Mean AUC is 0.6847 ± 0.0139 on Track A and 0.7441 ± 0.0047 on the mature holdout. The parent stays `single_clean`. Neo4j (`neo4j-dblp`, `jarvis-neo4j`) was already stopped.
- The headline table covers Thesis B (one run each), lag LightGBM, `single_clean`, pooled, concat, Stage 3 weighted-mean decay (alpha 0.1), the GCN, and the Stage 2a degree probe, on both cohorts where that model was run. AUC and RMSLE are mean ± std. Main comparisons also have a 2,000-resample paired bootstrap 95% CI on seed-0 probabilities. The only accepted primary-metric comparison remains mature-holdout lag LightGBM versus `single_clean` (+0.0152 ± 0.0038).
- Recency attention and the five-horizon head stay descoped, for the reasons already recorded: Stage 3 had no accepted AUC lift, and the five-horizon head is the Stage 4 stretch that is not carried into the report window.
- The 3-hour tabular keyword probe ran (about 10 minutes). all-MiniLM-L6-v2 encodes the keyword string; KMeans k=20 and k=50 are fit on that cohort's training papers only; the one-hot cluster id is added to lag LightGBM; five paired seeds; both cohorts. None is accepted on AUC. Track A k=20 +0.0011 ± 0.0050, k=50 +0.0025 ± 0.0033. Mature holdout k=20 +0.0006 ± 0.0028, k=50 −0.0012 ± 0.0009. The keyword-clustering stage stays descoped. The parent stays lag LightGBM. 1,022 of 87,757 encoded papers had an empty keyword string.

## Amendments (final-train, 17 Nov 2026)

Recorded after Stage 2a-in-GNN and paper–paper GATv2 runs on branch `thesis-c-final-train`. Nothing above this section is rewritten. Training used `venv-cuda` with torch 2.11.0+cu128; CUDA was unavailable in this environment so all six jobs ran on CPU. Neo4j was not running. Ground rules: `docs/GROUND_RULES.md`.

- Stage 2a inside the GNN (first ship, **invalid**): concatenated features onto `paper.x` **without train-cohort standardisation**. Track A: vs single_clean −0.1396 ± 0.0493; vs sage_cites −0.1396 ± 0.0261. Mature: vs single_clean_mature −0.1602 ± 0.0502; vs sage_cites_mature −0.1193 ± 0.0343. ~0.14 AUC drop vs tabular probe move <0.005 → implementation bug, not null. Archived `models/cdchgn_style/stage1_stage2a_*_invalid_raw_20261117`. Cause: raw `auth_cites_max` train max ~1.17e4 vs base `paper.x` std ~16.
- Stage 2a inside the GNN (fixed re-run, CUDA): train-mask mean/std standardisation, `log1p` heavy tails, NaN fill + missing indicator, clip |z|≤20; GROUND_RULES (i)(j)(k). **Mixed-device ladder (superseded):** zeros/noise/log_deg on CPU then delta/author on CUDA — do not use for same-device noise floor. Full both parents × both cohorts × 5 seeds (CUDA). Track A: stage2a_single 0.7101 ± 0.0040, Δ −0.0050 ± 0.0115 vs single_clean (null); stage2a_sage_cites 0.7242 ± 0.0068, Δ −0.0043 ± 0.0100 vs sage_cites (null). Mature: stage2a_single 0.7776 ± 0.0047, Δ +0.0019 ± 0.0050 (null); stage2a_sage_cites 0.7798 ± 0.0044, Δ +0.0035 ± 0.0062 (null). Parents kept. Leakage/control tests: 6 passed. Details: `docs/results/stage2a_gnn.md`.
- Paper–paper GATv2 baseline (first ship, CPU — superseded by CUDA re-run below): Track A AUC 0.6436 ± 0.0212; Mature 0.7473 ± 0.0049. Details historically in `docs/results/gat.md` before the CUDA replace.
- Headline and ablation regenerated with the fixed Stage 2a GNN numbers (scientific nulls). Learned recency attention remains descoped (distinct from this GATv2 baseline).

## Amendments (embed blocks, 20–21 Nov 2026)

Recorded after tabular-then-GNN embedding / cluster blocks on branch `thesis-c-final-train`. Nothing above this section is rewritten. Ground rules (i)(j)(k). Leakage tests: `tests/test_embed_blocks_leakage.py` (7 passed). Embeddings cached under `models/cdchgn_style/cache/`.

- **Tabular first** (parent `lag_lightgbm`, both cohorts, 5 seeds): keyword (MiniLM→KMeans 20+50→16-d), trajectory (norm cites/year→KMeans 8+16→16-d), both, title+abstract (MiniLM 256 tok→PCA 32), plus zero controls. Track A: zeros match parent exactly (Δ 0); keyword −0.0012 ± 0.0031 (null); trajectory −0.0001 ± 0.0042 (null); both +0.0007 ± 0.0038 (null); **title_abs +0.0061 ± 0.0033 (accepted)**. Mature: keyword +0.0008 ± 0.0010 (null); trajectory +0.0015 ± 0.0027 (null); **both +0.0017 ± 0.0006 (accepted)**; title_abs −0.0021 ± 0.0021 (null). No |Δ|>0.05. Details: `docs/results/tabular_embed_probe.md`.
- **GNN on sage_cites only** (same blocks + zeros, both cohorts, CUDA): Track A all real-block primary tests null (largest move keyword −0.0184 ± 0.0118). Mature: emb_title_sage +0.0061 ± 0.0057 (accepted); others null. Zero controls within seed noise of parent. No |Δ|>0.05 → no sanity ladder. Keep sage_cites. Details: `docs/results/embed_blocks_gnn.md`.

## Amendments (device hygiene, 21 Nov 2026)

Nothing above this section is rewritten. GROUND_RULES (l)(m)(n) added: record device+torch in `runtime.json`, fail fast if cuda requested but unavailable, same-device comparisons, GPU outside Cursor sandbox. UI Thesis B label corrected to LightGBM (`ModelToggle.jsx`, `CitationGrowthPrediction.jsx`); baseline pickles unchanged.

- **Same-device CUDA ladder** (Track A, seeds 0–2, all on cuda / 2.11.0+cu128): parent `single_clean` mean3 0.7142; zeros 0.7205 (Δ +0.0063); noise 0.7199 (Δ +0.0057); delta 0.7170 (Δ +0.0028); author 0.7219 (Δ +0.0077). Noise floor ≈ parent seed std **0.01 AUC**; zero/noise shifts ~0.006 inside that floor. Replaces the mixed-device ladder. Details: `docs/results/cuda_ladder.md`.
- **GAT CUDA replace** (five seeds, both cohorts): Track A 0.6436 ± 0.0211; seeds 0.6741, 0.6196, 0.6284, 0.6497, 0.6461; vs sage_cites −0.0850 ± 0.0186 (null); vs gcn −0.0412 ± 0.0182 (null). Mature 0.7479 ± 0.0052; seeds 0.7541, 0.7495, 0.7507, 0.7443, 0.7411; vs sage_cites_mature −0.0284 ± 0.0065 (null); vs gcn_mature +0.0038 ± 0.0094 (null). Parents kept. Details: `docs/results/gat.md`.

## Amendments (Stage 4 Track B, 21 Nov 2026)

Nothing above this section is rewritten. Ground rules: `docs/GROUND_RULES.md`. CUDA outside the Cursor sandbox (`venv-cuda`, torch 2.11.0+cu128, RTX 2050). Neo4j not required. Leakage: `tests/test_stage4_leakage.py` + `tests/test_stage4_gnn_leakage.py` (14 passed). Tune seed 20241 (sha `ee414d84f5e2adc1`), matching the Stage 4 baselines.

- **Baselines (no GNN):** persistence / mean-by-age / multi-output lag LightGBM on origins 2015–2019, Yk = cites in T+k (fully observed; T+5 ≤ 2024). Eval pub ∈ {2018,2019} at origin 2019. Lag LightGBM overall RMSLE **0.7418 ± 0.0002** after the seed fix below. Details: `docs/results/stage4_baselines.md`.
- **Five-horizon sage_cites GNN (stacked):** paper–paper cites, hidden 64, MSE on log1p(Y1..Y5), tune-slice checkpoint, five seeds, CUDA. Overall RMSLE **0.7786 ± 0.0091**, MALE 0.6262 ± 0.0066. Paired vs lag LightGBM (RMSLE): overall Δ −0.0368 ± 0.0093, outcome **worse** (GROUND_RULES (o)); keep the LightGBM parent. Y5 alone is **improved**; Y3 **no difference**; Y1/Y2/Y4 **worse**. |Δ| < 0.2 → no sanity ladder. Validity **ok**. Details: `docs/results/stage4_gnn.md`.
- **Pooled stretch (T-4…T mean-pool):** overall RMSLE 0.7872 ± 0.0066; paired Δ −0.0454 ± 0.0068, outcome **worse**. Y5 **improved**; Y3 **no difference**. No OOM (peak ~467 MiB). Details: `docs/results/stage4_gnn_pooled.md`.
- Track A Y1 reported beside Track B from existing `sage_cites` (AUC 0.7285 ± 0.0049, RMSLE 0.5313 ± 0.0062) as a separate cohort. Five-horizon head removed from the descoped list (ran).

## Amendments (outcome wording + LightGBM seeds, 21 Nov 2026)

Nothing above this section is rewritten. GROUND_RULES **(o)** added: paired outcomes are **improved** / **worse** / **no difference**; never call a reliably worse result “null”.

- **Parent seed fix:** Stage 4 `lag_lightgbm_multi` had been setting only `random_state`. LightGBM 4.7 booster params left `bagging_seed` / `feature_fraction_seed` unset. Fixed in `scripts/temporal/stage4_baselines.py` to set all three per head seed; re-ran five seeds. Overall RMSLE 0.7418 ± 0.0002 (five distinct seeds). Paired tests that use this parent were recomputed; GNN weights unchanged.
- **Runtime recorded:** baselines `runtime.json` has `device=cpu`, `torch_build=2.13.0+cpu`; Stage 4 GNN runs keep `device=cuda`, `torch=2.11.0+cu128`.
- Headline / ablation / Stage 4 docs relabeled under (o). Earlier Amendments that said “null” for a child whose signed mean delta already exceeded the std in the bad direction are to be read as **worse** (e.g. GAT vs sage_cites Track A −0.0850 ± 0.0186; Stage 2a raw concat **invalid** unchanged). Cases that failed the accept bar without clearing the bad-direction bar stay **no difference**.

## Amendments (recency GATv2, 21 Nov 2026)

Nothing above this section is rewritten. Paper–paper cites only (no author edges; scope from the paper–paper control result). Backbone: 2-layer GATv2 with root skip `h = W_root x + attn`. Age = T − citing-paper year. Variants: (0) control, (i) learned α logit bias init 0.1, (ii) Time2Vec dim 8. Primary parent = control. Exploratory: sage_cites, weighted-mean decay. Leakage: `tests/test_recency_gat_leakage.py` (4 passed). Five seeds, both cohorts, tune checkpoints, CUDA. All six runs finished in ~15 min (4h budget unused).

- Track A AUC: control 0.7197 ± 0.0097; alpha 0.7205 ± 0.0091 (vs control +0.0008 ± 0.0015, **no difference**); t2v 0.7126 ± 0.0162 (vs control −0.0071 ± 0.0106, **no difference**).
- Mature: control 0.7744 ± 0.0077; alpha 0.7732 ± 0.0073 (**no difference**); t2v 0.7727 ± 0.0062 (**no difference**).
- Keep the control. Learned recency attention remains without an accepted primary lift. Details: `docs/results/recency_gat.md`.

## Amendments (origin-2023, sensitivity, bootstrap, headline, 22 Nov 2026)

Nothing above this section is rewritten. Ground rules: `docs/GROUND_RULES.md`. CUDA outside the Cursor sandbox (`venv-cuda`, torch 2.11.0+cu128). Neo4j stopped. Tag `thesis-c-final-train`.

- **Origin-2023 robustness** (label = 2024 bucket; train pub ≤ 2021; **pub-2023 reported separately**). Tabular: lag 0.8896 ± 0.0015 all / **0.7294 ± 0.0028 pub-2023**; no-lag 0.8774 ± 0.0020 / 0.7251 ± 0.0073; lag+title_abs 0.9127 ± 0.0011 / 0.7301 ± 0.0024. GNN snapshot 2023 (Track A masks at T=2023): sage_cites 0.7327 ± 0.0321 (age1y/pub2023 0.6824 ± 0.0470); single_clean 0.7120 ± 0.0111; stage2a_sage_cites 0.7339 ± 0.0040; decay α0.1 0.7198 ± 0.0184; emb_title_sage 0.7158 ± 0.0133; gat_recency_control 0.7336 ± 0.0086. Details: `docs/results/origin2023_robustness.md`.
- **Sensitivity grid** (tuning-slice only; ≤2h; **headline defaults unchanged**; tabular baseline **not** called tuned). lag LightGBM: selected leaves=15 lr=0.05 (tune AUC 0.8653) vs default 31/0.1 (0.8617). Five-seed re-run beside default: Track A 0.7452 ± 0.0020 (default 0.7330); mature 0.7941 ± 0.0005 (default 0.7909). sage_cites: selected hidden=128 lr=1e-3 drop=0 (tune 0.8553) vs default 64/1e-3/0 (0.8499). Five-seed re-run: Track A 0.7357 ± 0.0082 (default 0.7285); mature 0.7833 ± 0.0013 (default 0.7763). First sensitivity attempt with `venv-cuda` alone was **invalid** for the LGB half (`ModuleNotFoundError: lightgbm`); re-ran LGB with `venv` then SAGE with `venv-cuda`. Details: `docs/results/sensitivity.md`.
- **Paired bootstrap** (2,000 paper resamples, seed-0 probs): title_abs − lag Track A all +0.0077 [+0.0027, +0.0128]; mature −0.0050 [−0.0123, +0.0027]. sage_cites − lag Track A −0.0048 [−0.0113, +0.0014]; mature −0.0156 [−0.0271, −0.0049]. Details: `docs/results/paired_bootstrap_requested.md`.
- **Headline / ablation regenerated**: every shipped model; paired table marks **primary vs exploratory** (47 comparisons: 37 primary, 10 exploratory); noise floor ≈ **0.01 AUC** from same-device zero-column CUDA ladder. Also wired `bagging_seed` / `feature_fraction_seed` into Track A `lag_lightgbm.lgb_params`, and optional dropout on `PaperSAGE` for the sensitivity grid.

## Amendments (audit + origin-2023 paired, 22 Nov 2026)

Nothing above this section is rewritten. Audit against GROUND_RULES; fix only gaps; tag `thesis-c-final` (does not move `thesis-c-final-train`).

- **Audit DONE:** Run 1b UI LightGBM labels (`frontend/src/components/prediction/ModelToggle.jsx`, `CitationGrowthPrediction.jsx`); same-device CUDA zero/noise/delta/author (`docs/results/cuda_ladder.md`, seeds 0–2); GAT CUDA five seeds (`docs/results/gat.md`, `models/cdchgn_style/stage1_gat/runtime.json`). Stage 4 seed fix + Y1–Y5 tables + beats-persistence + prediction-scale + (o) wording (`docs/results/stage4_baselines.md`, `stage4_gnn.md`, `stage4_gnn_pooled.md`). Recency (0)/(i)/(ii), both cohorts, primary vs control + exploratory vs sage_cites/decay, control≡α@0 test (`docs/results/recency_gat.md`, `tests/test_recency_gat_leakage.py`); no partial/failed variants.
- **Audit gap fixed — sensitivity:** Documented that selection uses only the train-cohort tuning slice (never val) and which venv ran which model (`docs/results/sensitivity.md`). LGB selected leaves=15/lr=0.05 on both cohorts (5 seeds) already beside defaults.
- **Audit gap fixed — origin-2023 paired:** Same cohorts for every model (pub-2023; tabular all-existing / GNN Track A val at T=2023). Five-seed paired Δ: sage_cites vs single_clean **no difference** on both cohorts; every GNN vs lag LightGBM **worse** on both cohorts. Details: `docs/results/origin2023_robustness.md`, `models/cdchgn_style/origin2023/paired_deltas.json`.
- **Primary comparisons (37):** among five-seed (o) outcomes: **3 improved**, **12 worse**, **19 no difference**; **3** Thesis B single-run bootstrap rows have no five-seed (o) label. Improved: Track A `sage_cites` vs `single_clean` (+0.0134 ± 0.0065); Track A `tabemb_title_abs` vs `lag_lightgbm` (+0.0061 ± 0.0033); mature `emb_title_sage` vs `sage_cites` (+0.0061 ± 0.0057).

## Amendments (evidence pack + age strata, 22 Nov 2026)

Nothing above this section is rewritten. Tag `thesis-c-final2` (does not move `thesis-c-final` or `thesis-c-final-train`).

- **Stage 4 (from saved metrics):** Per-horizon Y1–Y5 + overall RMSLE/MALE for persistence, mean-by-age, lag_lightgbm_multi, stage4_gnn, stage4_gnn_pooled; paired vs lag per horizon; beats-persistence; prediction-scale sanity. Details: `docs/results/stage4_gnn.md`.
- **GAT device:** `stage1_gat` and `stage1_gat_mature` already **cuda** / `2.11.0+cu128` — no CPU re-run. Runtime: `models/cdchgn_style/stage1_gat/runtime.json`, `stage1_gat_mature/runtime.json`.
- **Sensitivity:** Full tune-slice grids + both-cohort selected vs defaults in `docs/results/sensitivity.md` / `sensitivity_status.json` (selection never uses val).
- **Age strata (exploratory):** five-seed + bootstrap CIs for sage_cites vs lag, tabemb_title_abs vs lag, emb_traj_sage vs sage_cites on age 1 and age 2 — `docs/results/age_strata_exploratory.md`.
- **UI:** LightGBM labels confirmed; `frontend` `npm run build` succeeded.
- **Claims ledger:** `docs/report/evidence/claims_ledger.md` (includes GCN/GAT lack SAGE-style root weight, verified in `scripts/temporal/models.py`).
- Headline / ablation regenerated for tag `thesis-c-final2`.

