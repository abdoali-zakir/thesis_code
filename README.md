# Thesis C — citation-growth prediction (DBLP V18)

CDCHGN-style temporal graph and tabular models for **next-year citation growth** on a CS subset of DBLP V18, with a small FastAPI + React demo. Not a CDCHGN reproduction. Protocol and acceptance rules: `docs/GROUND_RULES.md`, plan: `docs/cdchgn_plan.md`.

**Version used in the report:** tag [`thesis-c-public`](https://github.com/abdoali-zakir/thesis_code/releases/tag/thesis-c-public).

## Headline result

On Track A (papers published 2023–2024, label = 2025 citations), paper–paper `sage_cites` **improved** vs `single_clean` on AUC (+0.0134 ± 0.0065), and tabular `tabemb_title_abs` **improved** vs lag LightGBM (+0.0061 ± 0.0033). Across 37 primary five-seed comparisons, only **3** improved, **12** worse, **19** no difference — most graph variants do not beat their named parent; Stage 4 stacked/pooled GNNs are **worse** than multi-output lag LightGBM on overall RMSLE. Full tables: `docs/results/headline.md`.

## Folder map

| path | what |
|---|---|
| `configs/cdchgn_style/` | Stage configs (yaml) |
| `scripts/temporal/` | Train / eval / buckets / headline |
| `scripts/report/` | Report figures |
| `docs/results/` | Metric tables (headline, Stage 4, sensitivity, …) |
| `docs/report/` | Appendix, evidence, figures |
| `docs/ICML1_RUNBOOK.md` | Optional remote GPU (unused for reported numbers) |
| `tests/` | Leakage and metric tests |
| `backend/` | FastAPI demo API |
| `frontend/` | React demo UI |
| `data/` | `subset.jsonl`, `true_citation_timeline.json` (gitignored) |
| `models/` | Checkpoints / preds (mostly gitignored) |
| `venv/` | CPU + LightGBM |
| `venv-cuda/` | CUDA torch `2.11.0+cu128` |

## Quick start (demo)

Needs `data/subset.jsonl`, Neo4j loaded from that subset (Thesis B `scripts/03_load_neo4j.py`), and a `.env` with `NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASSWORD` (defaults: `bolt://localhost:7687`).

```bash
# 1) Neo4j (example: Docker container neo4j-dblp already used on this machine)
#    Ensure bolt://localhost:7687 is up and the CS subset is loaded.

# 2) Backend (from repo root)
./venv/bin/pip install -r backend/requirements.txt   # once
./venv/bin/uvicorn backend.main:app --reload --port 8000

# 3) Frontend
cd frontend && npm install && npm start
# UI defaults to http://localhost:3000 → API http://localhost:8000
```

Stop Neo4j before any training run (GROUND_RULES (g)).

## Reproduce results

1. Read **`docs/report/appendix_reproducibility.md`** (env, seeds, command sequence, claim→file→tag map, known limits).
2. Use **`./venv`** for LightGBM / pytest / buckets; **`./venv-cuda`** for GNN **outside** the Cursor sandbox (RTX 2050, 4 GB; ~5 GB WSL RAM ceiling).
3. Do **not** retrain to match the frozen report — check out tag **`thesis-c-report-ready`** (packaging) or **`thesis-c-freeze`** (scientific freeze) and read `docs/results/`.
4. Tests: `./venv/bin/python -m pytest -q` → 79 tests; without the private data, 38 pass and 41 skip with a message.

Optional cluster: `docs/ICML1_RUNBOOK.md`. **No reported result depends on ICML1.**

## Data notes

- Source: the DBLP-Citation-network **V18** dump from the AMiner citation dataset page, <https://www.aminer.org/citation>. The dump and everything derived from it (`data/`, snapshots, `models/`) are **not included** in this repository.
- Inputs: `data/subset.jsonl` + `data/true_citation_timeline.json` only.
- **Snapshots are never built from Neo4j.**
- Track A 2025 labels are thin (~29k citation events vs ~163k in 2024).
- Thesis B models have **no mature-holdout** scores (those papers were in their training set).

## How to cite

Cite the thesis: Abdoali Zakir, *Future Citation Prediction on Academic Graphs: Testing CDCHGN-Style Temporal Additions on DBLP*, thesis, UNSW Sydney, 2026. Machine-readable metadata is in [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this repository" button reads it). Code version: tag `thesis-c-public`.

License: MIT (see [`LICENSE`](LICENSE)).
