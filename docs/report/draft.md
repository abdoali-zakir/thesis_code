# Future Citation Prediction on Academic Graphs: Testing CDCHGN-Style Temporal Additions on DBLP

**Abdoali Zakir (z5541754)**, School of Computer Science and Engineering, UNSW Sydney
COMP4951 / COMP4952, Honours thesis report

*Draft status: sections 1, 2, 8 to 11 and the abstract contain [CITE] and [FILL] markers. Section 7 is the verified results draft. Delete all italic draft notes before submitting.*

---

## Abstract

Predicting which papers will keep gaining citations is useful for funders, publishers and researchers, and recent work proposes graph neural networks that add centrality, clustering and time-aware attention to the citation graph (CDCHGN). This thesis asks whether CDCHGN-style additions help on a different dataset, a curated DBLP V18 subset of about 91,000 papers, under a leakage-controlled protocol. I rebuild the graph as yearly snapshots and test, one stage at a time, multi-snapshot pooling, degree-centrality change, keyword and text clustering, recency weighting and attention, and a five-horizon prediction head, against a tuned tabular LightGBM baseline with lag features. Every model is run with five seeds on two cohorts: a young validation cohort (papers published 2023 to 2024, label 2025 citations) and a mature holdout (a fixed 15% of papers published 2018 to 2021). The tuned tabular model is the strongest on both cohorts (AUC 0.7452 ± 0.0020 and 0.7941 ± 0.0005). The best graph model, a paper-paper GraphSAGE with hidden size 128, reaches 0.7357 ± 0.0082 and 0.7833 ± 0.0013. No temporal addition improved on its parent under a paired acceptance rule, and multi-snapshot pooling was worse. Removing author edges did not hurt. The results do not show whether the original CDCHGN would work on DBLP, since these are reimplementations of three of its ideas, but they show that on this dataset a tuned tabular baseline is hard to beat. I also describe the full-stack system (Neo4j, FastAPI, React) used to inspect the models.

---

## 1. Introduction

About 3.3 million papers are published every year, and funders, researchers and publishers need early signals of which ones will matter [CITE: source from Thesis A]. Citation counts are heavy-tailed and often described as log-normal, and most papers gain their citations over several years [CITE: Wang, Song and Barabasi 2013, or the Thesis A source]. Predicting future citations is therefore hard, especially for papers that have only just appeared.

Graph neural networks (GNNs) are a natural fit because papers, authors and citations form a graph. My Thesis A proposed CDCHGN, a centrality-guided, dual clustering-driven heterogeneous graph network with three ideas: node importance from centrality, time-injected attention, and multi-step trajectory prediction [CITE: CDCHGN paper]. In Thesis B I instead shipped a simpler, working system on DBLP: a two-stage tabular baseline and a Hetero GraphSAGE model, which performed about equally (AUC 0.727 and 0.726, one run each).

Thesis C asks the question left open by Thesis B: do CDCHGN-style additions improve on those models, and under what conditions?

**Research questions.**
- RQ1. Does building the graph as yearly snapshots and combining them improve on a single snapshot?
- RQ2. Do centrality change, keyword or text clustering, and recency weighting or attention improve on their parent models?
- RQ3. Do paper-author edges help, compared with a paper-paper graph?
- RQ4. How do the models compare with a tuned tabular baseline on a young and a mature cohort, and on a five-horizon prediction task?

**Contributions.**
1. A leakage-controlled yearly-snapshot pipeline for DBLP, with a negative control that detects an injected leak.
2. A staged, paired ablation of CDCHGN-style additions with five seeds, a tuning slice for model selection, and a mature holdout.
3. An honest finding: no addition beat its parent, and a tuned tabular baseline led on every task tested.
4. A full-stack demonstration (Neo4j, FastAPI, React) that exposes the models and the ablation.

**Scope.** This is a CDCHGN-style reimplementation in PyTorch Geometric. It is not a reproduction of CDCHGN, and I do not use the APS or AMiner numbers as baselines.

**Report structure.** Section 2 reviews related work. Section 3 describes the data. Section 4 gives the evaluation protocol. Section 5 describes the models and stages. Section 6 describes the system. Section 7 reports results. Sections 8 to 11 discuss, state limitations, give future work and conclude.

---

## 2. Related Work

*Draft note: this section is a skeleton. Replace the [CITE] markers with the references from your Thesis A bibliography and check each one.*

**Citation prediction.** Early work models citation counts with preferential attachment and aging, and shows that long-term impact is predictable from a small number of parameters [CITE: Wang, Song and Barabasi 2013]. Feature-based machine learning approaches predict future counts from author, venue, content and early-citation features [CITE]. Gradient-boosted trees remain strong baselines on tabular features [CITE: Ke et al. 2017, LightGBM].

**Graph neural networks.** GCN aggregates neighbour features with a fixed normalisation [CITE: Kipf and Welling 2017]. GraphSAGE learns an aggregator and keeps a separate weight for the node's own features, and supports sampling on large graphs [CITE: Hamilton et al. 2017]. GAT learns attention weights over neighbours [CITE: Velickovic et al. 2018], and GATv2 makes that attention more expressive [CITE: Brody et al. 2022]. Heterogeneous variants handle several node and edge types [CITE].

**Temporal and heterogeneous citation graphs.** Several methods add time to graph models through snapshots, time encodings or recency-aware attention [CITE: e.g. Time2Vec, Kazemi et al. 2019]. CDCHGN combines a dynamic node-importance module based on centrality, clustering, time-injected attention and multi-step prediction, and is evaluated on APS and AMiner with MALE and RMSLE [CITE: CDCHGN].

**Datasets.** The DBLP citation network is a widely used bibliographic dataset [CITE: Tang et al. 2008, ArnetMiner / DBLP V18]. It differs from APS and AMiner in coverage and field, so CDCHGN results cannot be assumed to transfer.

**Gap.** I did not find a leakage-controlled, paired, multi-seed comparison of such temporal additions against a tuned tabular baseline on DBLP [VERIFY with your literature search before claiming this].

---

## 3. Data and Task

**Dataset.** I use the DBLP Citation Network, version 18. I ingested the full dump and curated a core subset of about 91,000 papers from 5 journals, spanning 2000 to 2025, and trimmed citations so that they reference only papers inside the core set. Papers, authors, AUTHORED and CITES relations are loaded into Neo4j for the demonstration system. The experiments do not read Neo4j. They read `data/subset.jsonl` and `data/true_citation_timeline.json`, because the Neo4j CITES edges carry no year and include 2025 citers.

**Labels.** True per-year citation timelines were built from the full DBLP, so the label for a paper at origin T is its citation count in calendar year T+1 only. The 2025 bucket is the official label, even though it is much thinner than earlier years (29,126 citation events against about 163,000 in 2024). A single 2026 event is ignored.

**Tasks.**
- *Track A (one-year prediction).* A will-gain classifier (does the paper gain any citations in 2025?) and a growth regressor (how many?), following the two-stage design from Thesis B. AUC on the will-gain label is the primary metric.
- *Track B (five horizons).* Predict citation counts for Y1 to Y5 after an origin, with masked loss where a horizon falls beyond 2025.

**Cohorts.** The cohort definitions are in Section 4.

---

## 4. Evaluation Protocol

**Track A split.** Train papers are those published in 2022 or earlier (74,872). Validation papers are those published in 2023 and 2024 (12,885, of which 6,897 are at age 1 and 5,988 at age 2). The origin is 2024 and the label is the 2025 citation count. A validation paper's 2025 count is never a training target.

**Tuning slice.** To avoid selecting epochs and thresholds on the validation set, a fixed 10% slice of the training papers (seed 20241, 7,487 papers) is used to choose the epoch and the will-gain threshold. 67,385 papers remain in the loss. Under this rule the single-snapshot SAGE AUC falls by 0.0055 compared with selecting on validation, which is the cost of the stricter rule.

**Mature holdout.** Because the Track A cohort is very young, a fixed 15% of papers published 2018 to 2021 (seed 18212, 2,700 of 18,003) is removed from training and scored separately. The training set then has 64,955 papers after removing both the holdout and the tuning slice.

**Track B split.** Train papers are those published in 2017 or earlier with stacked origins 2015 to 2019. Evaluation papers are those published in 2018 and 2019, scored at origin 2019 on Y1 to Y5 (2020 to 2024).

**Snapshots.** Yearly snapshots for 2020 to 2024 are built from `data/subset.jsonl`. At snapshot T the graph contains only papers published by T and the citations among them, and the cumulative citation count uses only events up to T.

**Leakage control.**
- Tests assert that every cites source at snapshot T has a publication year at most T and that the one-year label matches the timeline bucket for T+1.
- A negative control injects a leak and must be caught.
- A truncation invariance test checks that removing later years does not change earlier snapshots.
- Scalers, the clusterer and the age lookup are fit on training ids only. The holdout id hash is identical for the LightGBM and GNN pipelines.
- The full test suite has 79 tests and passes at the freeze tag.

**Metrics.** AUC is primary. MALE is the mean of |log1p(pred) − log1p(true)| and RMSLE is the square root of the mean of the squared difference, with predictions clipped at 0. Both follow CDCHGN's definitions, copied from its code.

**Seeds and acceptance rule.** Every model uses seeds 0 to 4 and is reported as mean ± sample standard deviation. For a comparison against a parent model, I compute the paired difference per seed and accept the change if sign × mean(Δ) exceeds the sample standard deviation of Δ. Outcomes are worded *improved*, *worse* or *no difference*. This is a screening rule, not a significance test. The study contains 37 primary comparisons, so one or two passes are expected by chance.

**Ground rules.** Rules recorded in `docs/GROUND_RULES.md` include: no result is quoted from a debug run; a stage that loses to its parent is reported and the parent is kept; features are scaled with training statistics only; and invalid runs are marked and not used.

---

## 5. Models and Stages

**Tabular models.**
- *Lag LightGBM.* LightGBM on the paper's own history: citations per year up to the origin, age, and basic paper features. Default settings and a light grid (15 leaves, learning rate 0.05) were run.
- *Extra tabular probes.* Degree and author centrality, keyword clusters (MiniLM embeddings with KMeans at k = 20 and 50), trajectory features, and title and abstract embeddings (MiniLM with PCA) were added to lag LightGBM.

**Graph models (PyTorch Geometric).**
- *Hetero GraphSAGE (`single_clean`).* The Thesis B model rebuilt on the 2024 snapshot, hidden size 64, full batch, with training-statistic scaling. This is the Stage 1 parent.
- *Paper-paper SAGE (`sage_cites`).* The same idea on citation edges only, at hidden sizes 64 and 128.
- *Pooled and concatenation variants.* A shared SAGE over snapshots 2020 to 2024, with states mean-pooled (pooled) or combined as [h_T, mean of earlier states, missing flag] (variant 1b).
- *Recency decay.* Citation edges are weighted by exp(−alpha × age), with age equal to T minus the citing paper's publication year. Alpha was chosen on the tuning slice and frozen at 0.1.
- *Learned recency attention.* A GATv2 layer with a learned alpha, compared against a GATv2 control with the same root skip but no recency term.
- *Time2Vec edge features.* [VERIFY: include the result from `docs/results/` or remove this line.]
- *GCN and GAT.* Two-layer baselines on the paper-paper graph of the 2024 snapshot.

**Stage 4 head.** A five-output head with masked loss, compared with persistence, mean-by-age and a multi-output lag LightGBM, plus a pooled variant.

**Stage order.** Stage 1 (snapshots), Stage 2a (centrality change), Stage 2 (keyword and text clustering), Stage 3 (recency), Stage 4 (five-horizon head), plus the GCN, GAT and author-edge controls. Each stage is compared with its parent, and a stage that loses is reported and not carried forward.

**Hardware.** Runs used an RTX 2050 (4 GB) laptop GPU in WSL with 5 GB RAM, with torch 2.11 and CUDA 12.8. Hidden size 64 full batch used about 0.5 GB for the single snapshot and about 1.5 GB for the pooled model, so neighbour sampling was not needed.

---

## 6. System

The data layer is the Neo4j graph of the 91,000-paper subset. The model layer holds the Thesis B baseline and GraphSAGE, plus the Thesis C variants registered through `models/cdchgn_style/registry.json`. The API layer is FastAPI and serves graph statistics, author search, neighbourhood queries and model predictions. The app layer is a React frontend with an Author Explorer, a Citation Growth Prediction view with a model toggle, and an Ablation page that shows each stage with its status. If the registry file is missing, the app falls back to the Thesis B models. The system is for inspecting the models. All reported numbers come from the experiment pipeline, not from the app.

---

# 7. Results


## 7.1 Reading guide

All Thesis C models were run with five seeds (0 to 4) and are reported as mean ± sample standard deviation. Two evaluation cohorts are used throughout.

**Track A (young cohort).** The holdout is the Thesis B holdout. Models train on papers published in 2022 or earlier (74,872 papers, of which 67,385 enter the loss after a 10% tuning slice is removed). They are scored on 12,885 papers published in 2023 and 2024 (6,897 at age 1 and 5,988 at age 2), at a fixed origin of 2024. The label is the paper's citation count in 2025.

**Mature holdout.** Because the Track A cohort is very young, I also scored a fixed 15% sample of papers published 2018 to 2021 (seed 18212, 2,700 of 18,003 papers). These papers are removed from training, and the tuning slice is removed as well.

**Primary and secondary metrics.** AUC on the will-gain label is the primary metric. RMSLE and MALE on the log1p scale (predictions clipped at 0) are secondary.

**Outcome wording.** A change relative to a parent model is called *improved* if sign × mean(paired Δ) exceeds the sample standard deviation of the paired Δ over five seeds, *worse* if the same test holds in the wrong direction, and *no difference* otherwise. This rule is deliberately loose. It is a screening rule and not a significance test.

**Noise floor.** Seed-to-seed standard deviation is about 0.01 AUC for the GNNs and about 0.004 for LightGBM. Differences smaller than these should not be read as ordering.

**Multiple comparisons.** The study contains 37 primary comparisons. At this threshold one or two would be expected to pass by chance alone, so isolated passes are treated as suggestive, not conclusive.

## 7.2 Overall ranking

Table 7.1 ranks every model by Track A AUC and shows the mature-holdout AUC beside it.

| Model | Track A AUC | Mature AUC |
|---|---|---|
| LightGBM, light grid (leaves 15, lr 0.05) | 0.7452 ± 0.0020 | 0.7941 ± 0.0005 |
| LightGBM + title/abstract embeddings | 0.7391 ± 0.0014 | 0.7887 ± 0.0020 |
| Paper-paper SAGE, hidden 128 | 0.7357 ± 0.0082 | 0.7833 ± 0.0013 |
| Lag LightGBM (default) | 0.7330 ± 0.0036 | 0.7909 ± 0.0012 |
| Paper-paper SAGE (default) | 0.7285 ± 0.0049 | 0.7763 ± 0.0043 |
| Thesis B baseline (single run) | 0.7270 | not run |
| Thesis B GNN (single run) | 0.7263 | not run |
| Recency decay (alpha 0.1) | 0.7248 ± 0.0072 | 0.7757 ± 0.0027 |
| GATv2 with root skip (control) | 0.7197 ± 0.0097 | 0.7744 ± 0.0077 |
| Hetero SAGE, single snapshot (`single_clean`) | 0.7153 ± 0.0091 | 0.7757 ± 0.0036 |
| Pooled snapshots | 0.6895 ± 0.0137 | 0.7566 ± 0.0100 |
| GCN | 0.6847 ± 0.0139 | 0.7441 ± 0.0047 |
| GAT, plain | 0.6436 ± 0.0211 | 0.7479 ± 0.0052 |

*Table 7.1. Five-seed AUC for each model on both cohorts. Thesis B rows are single shipped runs, so they carry no ±. They have no mature-holdout score because those models were trained on papers that now form the mature holdout, so scoring them there would not be a fair held-out test.*

Three points stand out. First, the best model on both cohorts is a tabular LightGBM model. Second, the best graph model (paper-paper SAGE at hidden size 128, 0.7357) sits between the default and the tuned LightGBM on Track A, but the gap to the tuned LightGBM (about 0.0095 AUC) is about the size of one GNN seed standard deviation. Third, none of the temporal additions (multi-snapshot pooling, recency weighting, attention) improved on the single-snapshot graph model in a way that survives the acceptance rule.

**Tuned versus default.** A light hyperparameter grid raised LightGBM from 0.7330 to 0.7452 on Track A (about +0.012) and from 0.7909 to 0.7941 on the mature holdout. This matters for fairness. The default GNNs were also not tuned, but the single GNN size change I did try (hidden 128) moved the paper-paper SAGE from 0.7285 to 0.7357. Tuning therefore shifts every model by roughly the size of the differences I am trying to interpret, and the ranking should be read with that in mind.

## 7.3 Stage 1: yearly snapshots

Stage 1 asks whether building the graph as yearly snapshots (2020 to 2024) and combining them helps compared with a single 2024 snapshot.

The reference model is the single-snapshot Hetero GraphSAGE (`single_clean`). With the epoch chosen on the tuning slice it reaches 0.7153 ± 0.0091 on Track A. With the epoch chosen on the validation set, as in Thesis B, the same model reaches 0.7206 ± 0.0045, and the shipped Thesis B run reached 0.7263 (seed 42). The reproduction gate required the new model to land within 0.005 AUC of Thesis B. The validation-selected mean misses by 0.0004, and the best single seed (0.7269) exceeds the Thesis B value, so I treat Thesis B as reproduced within seed noise. Adding the 2025 shell nodes that the Thesis B graph contained changes AUC by +0.0001, so they explain nothing. The drop from 0.7206 to 0.7151 is caused by the stricter checkpoint rule: scoring the same tuned models at the epoch the old rule would have picked gives 0.7214 ± 0.0050.

Two ways of using the earlier snapshots were tested against this parent.

- **Pooled (mean of states across 2020 to 2024).** 0.6895 ± 0.0137 on Track A, which is worse than the parent. On the mature holdout it is 0.7566 ± 0.0100 against 0.7757, a paired Δ of −0.0191 ± 0.0070, also worse.
- **Concatenation (variant 1b: the 2024 state, the mean of earlier states, and a missing flag).** 0.6919 ± 0.0327 on Track A, paired Δ −0.0232 ± 0.0382, no difference. On the mature holdout it is 0.7767 ± 0.0103, paired Δ +0.0010 ± 0.0079, no difference.

The single 2024 snapshot is therefore kept as the Stage 1 parent. A possible explanation for the pooled result is that mean-pooling mixes in states from years in which a paper has few or no neighbours, which dilutes the informative last snapshot. I did not test this directly.

## 7.4 Stage 2: centrality and keyword or text clustering

**Centrality.** A degree-centrality change (centrality at T minus centrality at T−1) was tested first as a tabular probe on top of lag LightGBM, which acts as the parent here (0.7330 ± 0.0036). The paired AUC changes were: degree −0.0017 ± 0.0028, author features −0.0036 ± 0.0051, both −0.0028 ± 0.0012. None of these is an improvement. Degree improved RMSLE slightly (−0.0046 ± 0.0020), which I report as a secondary note only. [VERIFY: the original plan did not train a GNN version of Stage 2a after the tabular probe showed no difference, but the later full-training runs may include one (the version with z-scored author features). Check `docs/results/` and, if it exists, report its five-seed AUC and paired change against `single_clean` here, and delete this bracket.] This was a correlation question as well as a performance one: in-degree within the core subset correlates 0.821 with the cumulative citation count, which suggests that the lag features already carry most of what centrality would add.

**Keyword clustering and text embeddings.** Under the original plan these started only after Stage 3 showed a lift. I ran a cheap tabular version anyway. The keyword and trajectory probes (MiniLM embeddings with KMeans, k = 20 and 50) did not improve AUC over lag LightGBM. The paired AUC changes were +0.0011 ± 0.0050 (k = 20) and +0.0025 ± 0.0033 (k = 50) on Track A, and +0.0006 ± 0.0028 and −0.0012 ± 0.0009 on the mature holdout. None was accepted. A trajectory-feature probe was also no difference (−0.0001 ± 0.0042 on Track A, +0.0015 ± 0.0027 on the mature holdout).

LightGBM with title and abstract embeddings (PCA of MiniLM vectors) reached 0.7391 ± 0.0014 on Track A and 0.7887 ± 0.0020 on the mature holdout. Against default lag LightGBM it improved on Track A (+0.0061 ± 0.0033) and was worse on the mature holdout (−0.0021 ± 0.0021). Against the stronger tuned LightGBM (light grid) it was worse on both cohorts (Track A −0.0061 ± 0.0025, mature −0.0053 ± 0.0024). The embedding gain therefore appears only on the young cohort and only against the untuned parent. It disappears once the tabular model is tuned. See section 7.8 for how this splits by age.

## 7.5 Stage 3: recency weighting and attention

**Weighted-mean recency decay.** Citing edges are weighted by exp(−alpha × age), where age is T minus the citing paper's publication year. The snapshot stores reference edges, not a citation-event year, so this age is the citer's publication age, not the time of the citation. Alpha was chosen on the tuning slice only (0.1: 0.8475, 0.5: 0.8447, 1.0: 0.8439, all tuning-slice AUC) and frozen at 0.1. On Track A the model reached 0.7248 ± 0.0072 against 0.7153 for `single_clean`. In the paired comparison run at the time this was +0.0097 ± 0.0130, no difference. RMSLE improved (−0.0117 ± 0.0116), but RMSLE is the secondary metric. On the mature holdout the AUC change was +0.0001 ± 0.0036, no difference. The parent is kept on both cohorts.

The tuning-slice AUC (0.84 to 0.85) is much higher than the Track A validation AUC (0.72). This is probably because the tuning slice is drawn from older training papers, which have longer histories and are easier to rank, though I did not test this separately.

**Learned recency attention.** A GATv2 layer with a learned alpha on citation edges was also tested. The fair parent for this comparison is the GATv2 control with the same root skip but no recency term (0.7197 ± 0.0097 on Track A, 0.7744 ± 0.0077 on the mature holdout), so that any change comes from the recency term and not from the switch of aggregator. Against that control the paired AUC change was +0.0008 ± 0.0015 on Track A and −0.0012 ± 0.0017 on the mature holdout, which is no difference on both. I report the learned alpha for seed 0 only [FILL: seed-0 alpha from `seed0.pt`], because the checkpoints for seeds 1 to 4 were not saved.

**GCN and GAT.** The 2-layer GCN (0.6847 ± 0.0139) and the plain 2-layer GAT (0.6436 ± 0.0211) are well below SAGE on Track A. Both lack a separate weight for the node's own features, which SAGE has. This is consistent with the missing root weight being the reason, and the GATv2 control with a root skip (0.7197) recovering most of the gap supports that reading. I did not run the matching ablation on GCN.

## 7.6 Author edges

To test whether the author nodes in the heterogeneous graph help, I trained a paper-paper SAGE on citation edges only (`sage_cites`). It reached 0.7285 ± 0.0049 on Track A and 0.7763 ± 0.0043 on the mature holdout. Paired against the heterogeneous model, the change was +0.0134 ± 0.0065 on Track A (improved) and no difference on the mature holdout. Removing author edges therefore did not hurt, and on the young cohort it improved AUC. In this setup author edges did not help.

Against lag LightGBM, the paper-paper SAGE is no different on Track A (−0.0045 ± 0.0084) and worse on the mature holdout (−0.0146 ± 0.0041).

I do not know why. One explanation, which I have not tested, is that author nodes let the model memorise training-paper labels through shared authors, which does not transfer to new papers. This control was designed after seeing the earlier results, so I label it exploratory and not confirmatory.

## 7.7 Stage 4: five-horizon prediction

Stage 4 is evaluated on its own split (Track B). Models train on papers published in 2017 or earlier with stacked origins 2015 to 2019. They are evaluated on papers published in 2018 and 2019 at origin 2019, predicting citation counts for Y1 to Y5 (2020 to 2024). The baselines are persistence, mean-by-age, and a multi-output lag LightGBM.

Overall RMSLE across the five horizons:

| Model | Overall RMSLE |
|---|---|
| Persistence | 0.9374 |
| Mean-by-age | 0.9221 |
| Lag LightGBM (multi-output) | 0.7418 ± 0.0003 |
| Stage 4 GNN | 0.7786 ± 0.0091 |
| Stage 4 GNN, pooled | 0.7872 ± 0.0066 |

*Table 7.2. Track B overall RMSLE. Lower is better.* [FILL: add the per-horizon Y1 to Y5 columns from `docs/results/stage4_gnn.md`.]

The multi-output lag LightGBM is the best model on this task as well, ahead of both GNN variants by about 0.04 to 0.05 RMSLE, which is several standard deviations. Persistence and mean-by-age are clearly worse than all learned models. The two GNN variants are within one standard deviation of each other, so no ordering between them is claimed.

## 7.8 Age strata

Track A pools two age groups, and the pooled AUC hides a pattern. Table 7.3 shows paired differences against lag LightGBM for the two models where the split is informative.

| Comparison | Age 1 (published 2024) | Age 2 (published 2023) |
|---|---|---|
| `sage_cites` minus lag | +0.0133 ± 0.0099, CI [+0.0041, +0.0274] | −0.0165 ± 0.0075, CI [−0.0253, −0.0098] |
| Title/abstract LightGBM minus lag | +0.0108 ± 0.0054, CI [−0.0007, +0.0214] | +0.0037 ± 0.0021, CI [−0.0003, +0.0107] |

*Table 7.3. Paired AUC differences by paper age. The intervals are seed-0 bootstrap intervals over papers and are descriptive.*

The paper-paper SAGE is better than lag LightGBM for the youngest papers and worse for papers one year older. One reading is that the graph adds information when a paper has almost no history of its own, and loses to explicit lag features once some history exists. The title/abstract model shows the same sign at both ages, but both intervals touch zero. These are post-hoc strata, so I treat them as a hypothesis for future work, not as a result.

On the mature holdout the pattern by publication year is different. Lag LightGBM wins AUC for publication years 2018 and 2020 and is worse on RMSLE (+0.0226 ± 0.0148, no difference). AUC falls with youth: 0.8116 for papers published in 2019 and 0.7507 for 2021, which is consistent with the lower AUC on Track A.

## 7.9 Robustness and summary

**What the checks support.** The full test suite (79 tests) passes at the freeze tag. It includes the snapshot leakage and cohort tests, among them a negative control that detects an injected leak and a truncation invariance test. Scalers, the clusterer and the age lookup are fit on training ids only. The holdout id hash is identical for the LightGBM and GNN pipelines. Stage 4's parent standard deviation was initially reported as 0.000 because the seed was not reaching LightGBM. This was fixed, and the parent standard deviation is now 0.0002 to 0.0003.

**Origin 2023 robustness split.** I repeated the comparison at origin 2023, predicting the 2024 citation bucket, with the 2023 publication cohort reported separately from the training cohort. Every graph model listed was worse than lag LightGBM on both cohorts, and the paper-paper SAGE showed no difference from `single_clean`. This matches the main result, so the ranking is not specific to the 2024 origin. [FILL: add one or two numbers from `docs/results/origin2023_robustness.md`.]

**Summary of findings.**

1. A tuned tabular LightGBM model with lag features is the strongest model on both cohorts and on the five-horizon task.
2. No CDCHGN-style addition (multi-snapshot pooling, concatenation, centrality, keyword or text clustering, recency weighting) improved on its parent under the acceptance rule. Pooling was worse.
3. Removing author edges did not hurt, and improved AUC on the young cohort.
4. GCN and GAT underperform SAGE, consistent with a missing root weight.
5. The paper-paper SAGE may add value for papers with almost no history (age 1). This is exploratory.

**Limits of these results.** The 2025 label bucket is thin (about 29,000 citation events against about 163,000 in 2024), the Track A cohort is very young, and the 37 comparisons mean a few passes are expected by chance. These models are PyG reimplementations of CDCHGN ideas on DBLP and do not show whether the original CDCHGN would work on this data.


---

## 8. Discussion

**A tuned tabular model is hard to beat.** On both cohorts and on the five-horizon task, LightGBM with lag features led. The best graph model was within about 0.01 AUC of the tuned model on Track A, which is about one GNN seed standard deviation, but on the mature holdout the gap is larger (0.7833 against 0.7941). A likely reason is that most of the predictive signal is in the paper's own citation history, and the graph adds little once that history is available. This fits the age pattern in Section 7.8, where the paper-paper SAGE did better than lag LightGBM only for the youngest papers. This is an interpretation. I did not run an experiment that isolates it.

**Temporal additions did not help.** Multi-snapshot pooling was worse than the single snapshot, and concatenation, centrality change, keyword and text clustering, recency weighting and learned recency attention showed no difference against their parents. One possible reason for pooling is that mean-pooling mixes in states from years when a paper has few neighbours. A second is that yearly snapshots add little new information for papers in the young cohort, which have only one or two years of history. I did not test either explanation directly.

**Author edges did not help.** Removing them improved AUC on the young cohort and tied on the mature one. One untested explanation is that author nodes let the model memorise training-paper labels through shared authors, which does not transfer to new papers. Since this control was designed after the first results, I treat it as exploratory.

**GCN and GAT.** Both are well below SAGE, consistent with the missing root weight. GATv2 with a root skip recovers most of the gap, which supports that reading, though I did not run the matching ablation on GCN.

**Tuning matters as much as the architectures.** A light grid raised LightGBM by about 0.012 AUC on Track A, and doubling the SAGE hidden size raised it by about 0.007. These shifts are as large as the differences between several of the models. The title and abstract embeddings improved on default lag LightGBM but not on the tuned one, which shows how an untuned parent can make an addition look useful.

**Relation to CDCHGN.** These results do not say whether CDCHGN works on DBLP. The three ideas I tested are reimplementations, not the original, and CDCHGN was developed and evaluated on different datasets and with a different task framing. What the results do say is that on this dataset, and under this protocol, simple temporal additions to a GraphSAGE model do not close the gap to a tuned tabular baseline.

**Relation to Thesis B.** Thesis B reported AUC 0.727 for the baseline and 0.726 for GraphSAGE from single runs. Under five seeds and the tuning-slice rule, single-snapshot SAGE is 0.7153 ± 0.0091 (0.7206 ± 0.0045 under the Thesis B selection rule), which is within seed noise of 0.726. The Thesis B conclusion, that the GNN is on par with and not clearly better than the baseline, still holds, and the tuned baseline now widens the gap slightly.

---

## 9. Limitations

1. **Thin label.** The 2025 bucket holds about 29,000 citation events against about 163,000 in 2024. Track A AUC is therefore measured on a sparse, noisy label.
2. **Young cohort.** Most Track A papers have one or two years of history. The mature holdout addresses this only partially, and it is small (2,700 papers).
3. **Multiple comparisons.** With 37 primary comparisons, one or two passes are expected by chance. The acceptance rule (mean larger than the standard deviation over five seeds) is loose, and a few cells passed by a small margin. I treat only the primary AUC comparisons as headline results.
4. **Five seeds.** The noise floor is about 0.01 AUC for GNNs, so differences smaller than that are not ordered.
5. **Unequal tuning.** Only a light grid for LightGBM and one hidden-size change for SAGE were tried. A larger search could change the ranking.
6. **Reimplementation, not reproduction.** The models are CDCHGN-style, evaluated on DBLP, a single dataset covering 5 journals.
7. **Recency age.** The snapshot stores reference edges, not a citation-event year, so edge age is the citing paper's publication age and not the time of the citation.
8. **Post-hoc analyses.** The age strata and the author-edge control were designed after seeing results and are exploratory. Intervals in the age-strata table are bootstrap intervals over papers for one seed and ignore seed variance.
9. **Learned alpha.** The learned recency parameter was saved for seed 0 only.
10. **Hardware.** Experiments used a 4 GB laptop GPU, which limited model size to hidden 64 for most stages.
11. **Thesis B models on the mature holdout.** These were trained on papers that now form the holdout, so no mature score is reported for them.

---

## 10. Future Work

Each item below has a milestone and a way to check it.

1. **Event-time recency.** Store citation-event years so edge age is the age of the citation. *Baseline:* the current decay model. *Metric:* paired AUC change against it. *Milestone:* rebuild the snapshots with event years and re-run Stage 3.
2. **Larger tuning budget.** A fair joint search for LightGBM and the SAGE models. *Metric:* whether the 0.0095 AUC gap on Track A changes. *Contingency:* if the gap stays within seed noise, report the two as tied on the young cohort.
3. **Cold-start focus.** The age-1 result suggests the graph helps papers with almost no history. *Test:* a pre-registered age-1 comparison with more seeds and a larger validation set.
4. **More datasets.** Repeat the protocol on APS or AMiner, where CDCHGN was developed, to separate dataset effects from method effects. *Contingency:* if data access is limited, use a different DBLP field.
5. **Original CDCHGN.** Run the original code on DBLP with the same splits, which would answer the question this thesis cannot.
6. **Stronger label.** Use a window of two or more years, or a longer-running dataset, to reduce the label noise from the thin 2025 bucket.
7. **Explain the author-edge effect.** A planned ablation that removes shared-author paths between train and validation papers to test the memorisation explanation.

---

## 11. Conclusion

I tested CDCHGN-style temporal additions on a curated DBLP subset under a leakage-controlled, paired, five-seed protocol. A tuned LightGBM model with lag features was the strongest model on the young cohort (0.7452 ± 0.0020 AUC), on the mature holdout (0.7941 ± 0.0005) and on the five-horizon task. The best graph model came close on the young cohort (0.7357 ± 0.0082) but not on the mature one. No temporal addition improved on its parent, multi-snapshot pooling was worse, and author edges did not help. These results do not show whether the original CDCHGN would work on DBLP, but they do show that on this dataset a tuned tabular baseline is a demanding comparison, and that careful validation, tuning and seed control change the conclusions drawn from single runs.

---

## References

*[CITE] Insert the bibliography from Thesis A and add: Wang, Song and Barabasi (2013); Ke et al. (2017); Kipf and Welling (2017); Hamilton et al. (2017); Velickovic et al. (2018); Brody et al. (2022); Kazemi et al. (2019); Tang et al. (2008); the CDCHGN paper. Check each entry before submitting.*

## Appendix A. Reproducibility

*See `docs/report/appendix_reproducibility.md` once Prompt 2 has run. Paste its content here.*
