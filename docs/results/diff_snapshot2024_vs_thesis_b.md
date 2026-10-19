# Snapshot 2024 vs Thesis B graph (scripts/05_train_gnn.py)

Both built from the same data/subset.jsonl and data/true_citation_timeline.json in one process.

## Paper nodes

| | Thesis B | snapshot 2024 |
|---|---:|---:|
| papers | 90,965 | 87,757 |
| only in Thesis B | 3,208 (publication years: {2025: 3208}) | |
| only in snapshot | | 0 |

Thesis B keeps every paper in the subset as a node, including those published after 2024. Those 3,208 papers have an all-zero feature row and NaN label in Thesis B, send no cites edges (citer year filter), but DO connect to authors through writes edges. The snapshot excludes them entirely.

## Author nodes

| | Thesis B | snapshot 2024 |
|---|---:|---:|
| authors | 153,599 | 146,141 |
| only in Thesis B | 7,458 (authors whose only subset papers are published after 2024) | |
| only in snapshot | | 0 |

## Edges

| edge type | Thesis B | snapshot 2024 | only Thesis B | only snapshot |
|---|---:|---:|---:|---:|
| paper cites paper | 283,066 | 283,059 | 7 | 0 |
| author writes paper | 297,338 | 283,177 | 14,161 | 0 |

Cites edges only in Thesis B: 7, of which 7 point to a paper published after 2024 (Thesis B filters the citer year only; the snapshot requires both endpoints <= 2024). Writes edges only in Thesis B: 14,161, of which 14,161 attach a paper published after 2024.

Duplicate cites edges: Thesis B 0, snapshot 0.

## Feature columns on the common papers

Columns identical and in the same order after the sidecar name map {'citation_count_by_2024': 'citation_count_through_T'}: **True**. Thesis B: ['paper_age_years', 'citation_count_by_2024', 'num_authors', 'num_references_this_paper_makes', 'expected_growth_for_age', 'venue__applied mathematics and computation', 'venue__european journal of operational research', 'venue__expert systems with applications', 'venue__information sciences', 'venue__neurocomputing']; snapshot: ['paper_age_years', 'citation_count_through_T', 'num_authors', 'num_references_this_paper_makes', 'expected_growth_for_age', 'venue__applied mathematics and computation', 'venue__european journal of operational research', 'venue__expert systems with applications', 'venue__information sciences', 'venue__neurocomputing']

| column | n differing rows | max abs diff | note |
|---|---:|---:|---|
| paper_age_years | 0 | 0 |  |
| citation_count_by_2024 | 0 | 0 | both: cumulative count of timeline events with year <= 2024, full-DBLP citers (not core in-degree) |
| num_authors | 0 | 0 |  |
| num_references_this_paper_makes | 0 | 0 | both: all reference ids in the record (not core-only; see core_out_refs_T below) |
| expected_growth_for_age | 0 | 0 | both: mean 2025 bucket by age, fit on train cohort (pub <= 2022) |
| venue__applied mathematics and computation | 0 | 0 |  |
| venue__european journal of operational research | 0 | 0 |  |
| venue__expert systems with applications | 0 | 0 |  |
| venue__information sciences | 0 | 0 |  |
| venue__neurocomputing | 0 | 0 |  |

## Labels and masks on the common papers

- Thesis B labels NaN on 0 common papers (all should be 0 since common papers are <= 2024); max |label diff| on the rest: 0
- train_mask: Thesis B 74,872, snapshot 74,872, disagreements 0
- val_mask: Thesis B 12,885, snapshot 12,885, disagreements 0

## Source of `citation_count_by_2024`

Both graphs take it from the timeline (full-DBLP citers through 2024), not from the core graph. The snapshot additionally stores core in-degree from its own cites edges:

| slice | n | mean timeline count | mean core in-degree | corr | rows where they are equal |
|---|---:|---:|---:|---:|---:|
| all | 87,757 | 17.227 | 3.225 | 0.821 | 13,848 |
| pub 2024 | 6,897 | 1.222 | 0.237 | 0.335 | 4,450 |
| pub 2023 | 5,988 | 5.103 | 1.335 | 0.699 | 1,454 |
| pub <= 2022 | 74,872 | 19.671 | 3.652 | 0.818 | 7,944 |

For papers published 2024: timeline count through 2024 equals the single-year 2024 bucket on 6,650 of 6,897 rows (the rest have citer years before publication); it equals core in-degree on 4,450 rows. So 'delta degree for a 2024 paper equals citation_count_by_2024' holds only if degree means the full-DBLP timeline count, not core in-degree.

## Only in the snapshot

`paper.cites_year_T`, `paper.core_in_deg_T`, `paper.core_out_refs_T`, `paper.lookup_fit_mask`, `paper.global_idx`, `author.global_idx`. None are in `paper.x`, so Stage 1 inputs stay Thesis B's 10 columns.

## Summary

- Feature matrix on common papers identical: **True**
- Labels identical on common papers: **True**
- Masks identical: **True**
- Structural differences: 3,208 post-2024 paper nodes, 7,458 authors, 14,161 writes edges and 7 cites edges exist only in Thesis B. The GraphSAGE reproduction on snapshot 2024 therefore runs on a graph without post-2024 papers and their author links; any AUC gap beyond the 0.005 tolerance must be read with that in mind.
