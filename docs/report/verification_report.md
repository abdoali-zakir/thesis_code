# Report draft verification

**Date:** 24 Nov 2026  
**Draft path checked:** `docs/report/draft.md`  
**Constraint:** no training; draft not rewritten.

## Blocker

**`docs/report/draft.md` does not exist** on branch `thesis-c-final-train` (tag `thesis-c-report-ready` / HEAD `1c0d2e8`). Searched the report tree, git history (`draft.md` never added), and common alternate locations — no draft found.

Without the draft text, items 1–6 of the verification brief cannot be executed:

| # | check | status |
|---:|---|---|
| 1 | Extract every number | **BLOCKED** — no draft |
| 2 | MATCH / MISMATCH vs `docs/results/`, `models/`, `claims_ledger.md` | **BLOCKED** |
| 3 | Causal / explanatory sentences → support or Needs hedging | **BLOCKED** |
| 4 | Wording rules (worse/null, improved/worse/no difference, CDCHGN-style, test count) | **BLOCKED** |
| 5 | Unsupported CDCHGN-itself claims | **BLOCKED** |
| 6 | Figure / table references resolve; figure files exist | **PARTIAL** — figure files on disk (below); draft refs unknown |

## Figure files present (for when the draft lands)

Under `docs/report/figures/`:

- `fig1_auc_ranking.png` / `.pdf`
- `fig2_tuned_vs_default.png` / `.pdf`
- `fig3_paired_forest.png` / `.pdf`
- `fig4_age_strata.png` / `.pdf`
- `fig5_mature_by_year.png` / `.pdf`
- `fig6_stage4_rmsle.png` / `.pdf`
- `fig7_citation_events.png` / `.pdf`
- `captions.md`

Evidence already available for a future pass: `docs/report/evidence/claims_ledger.md` (25 claims), `docs/results/*`, `docs/report/appendix_reproducibility.md`.

## Number audit table

| location in draft | value in draft | source value | MATCH / MISMATCH |
|---|---|---|---|
| — | — | — | **N/A (draft missing)** |

## MISMATCH rows

*(none — draft missing)*

## Needs hedging

*(none extracted — draft missing)*

## Recommended edits

1. **Add** `docs/report/draft.md` (or point this verifier at the correct path if the draft lives elsewhere).
2. Re-run this verification brief on the real draft: number audit with fourth-decimal rounding tolerance; causal-sentence support check; wording rules; CDCHGN-scope claims; figure/table resolution.
3. Do not treat figure PNGs/PDFs alone as a substitute for a prose draft.

## Wording / CDCHGN / test-count (repo norms for the future draft)

When the draft appears, enforce against:

- Outcomes: **improved** / **worse** / **no difference** only as in `docs/GROUND_RULES.md` (o); never call a reliably worse child “null”.
- Naming: **CDCHGN-style**, never a CDCHGN reproduction (`docs/results/headline.md` opening line).
- Tests: full suite **79** collected / passed (`pytest --collect-only -q`); do not quote obsolete “32 passed”.
- CDCHGN paper claims: only what this repo’s experiments support; do not attribute CDCHGN’s published numbers or design choices as verified here unless measured.
