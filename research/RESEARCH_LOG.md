# Research log: where the Temporal GNN paper stands after the generalisation study

Written for future recall. Everything here was run in one working session (Nov-Dec 2026). Branch: `research/exposure-prediction`, stacked on `research/group-coverage-pilot` (PR #2).

## Why we did this

The submitted paper (silo forecasting on Enron with a temporal GNN) felt too specific to one dataset. We asked: is there a stronger or more general direction? We tried four things, in order. Negative results are kept because they bound what the paper can claim.

## What we did and what happened

### 1. Missing-records pilot (`research/group_coverage/`, PR #2)
- Question: if about 30% of past events are hidden, how much worse is forecasting whether the same group appears again?
- Two ways of hiding, with exactly the same number of events removed: random events, or all events linked to chosen people.
- Enron (6 test periods): person-linked loss is worse in every period. Brier .0930 vs .0864 (random). Average precision .304 vs .356.
- DBLP (9 test years): no difference (Brier .03887 vs .03888).
- Takeaway: a real but narrow Enron effect. Not enough for a paper alone.

### 2. First-time team prediction on DBLP (`research/first_teams/experiment.py`)
- Question: for three authors who have coauthored in pairs, can timing of past collaborations predict a first joint paper?
- Rule fixed in advance: continue only if timing wins in at least 3 of 4 periods and overall.
- Result: timing 28 hits vs baseline 25 in 400 shortlist places; won 2, tied 1, lost 1. Rule missed, line stopped.

### 3. Collaborator recommender (`research/first_teams/recommend.py`)
- Given a pair of authors, suggests five people to join them using past coauthorship.
- 2.81% of 244,499 lists contained someone who later joined (63.4% when someone eligible existed, known only afterwards).
- Not novel: co-author recommenders and hyperedge prediction are established research. Kept as a baseline or demo, not a contribution.

### 4. Pre-registered explanation test on a third dataset (`research/exposure/`)
- Hypothesis (committed before scoring, see `PREREGISTRATION.md`): the penalty is larger when person-linked loss erases all history of recurring groups.
- Dataset: email-Eu (Cornell archive; SHA-256 of download `cf6632df...e17`), 45-day bins.
- All three predictions failed. Within-Eu Spearman +0.22 (needed 0.5). Eu penalty +.00345 (needed .004). Penalty ordering did not follow exposure ordering. Within Enron the correlation was negative (−0.83).
- Exploratory only: the penalty has the same sign on Eu email and is absent in DBLP coauthorship. Two email archives, one institution each, no mechanism.

### 5. The paper's own forecasting experiments on email-Eu (`outputs/revision2_eu/results.json`)
- Same code as the paper (`src/training/revision2_experiments.py`), new environment options `TGNN_DATA_DIR`, `TGNN_OUT_DIR`, `TGNN_MIN_ORIGIN`, `TGNN_WINDOW_DAYS`. First 18 contiguous 30-day windows (the archive has an 8-month gap afterward). 9 test periods, 104 surviving groups.
- Graph and recurrent models do not beat persistence (ratios 0.93 to 1.08, residual GCN 1.02, GCN+GRU 1.05).
- Hazard survival model times persistence cuts Protocol A error by 8% (Enron: 17%).
- Ridge AR and recalibration beat persistence by about 25% on Eu (Holm p = .12, suggestive only).
- The paper's central conclusion generalises to a second email archive.

### 6. The same experiments on DBLP (`outputs/revision2_dblp/results.json`)
- 1975-1998, papers with at least three authors, yearly windows, 11 test periods.
- Only 3.3% of groups persist year to year. 17 survivor observations in total, so the survivors-only comparison cannot be tested. The all-groups forecast shows nothing beats persistence because almost all targets are zero.
- It does not confirm or contradict the email results. It shows the method's scope: it applies where small groups recur.

## Overall conclusions

1. The paper's main negative finding (graph and temporal structure add nothing over persistence; survival prediction is what helps) holds on Enron and EU email.
2. The method is only meaningful for data with recurring groups. Yearly coauthorship fails that condition.
3. Person-linked record loss hurts email forecasts and not coauthorship forecasts. The mechanism we proposed was rejected.
4. A general recommender or first-team predictor is not a new contribution.

## What is worth taking into a preprint or paper extension

Strongest option: **extend the existing paper with a generalisation section.**
- Core result: the persistence finding replicates on a second email archive (item 5).
- Scope statement: why DBLP does not fit (item 6). This shows we tested the claim instead of assuming it.
- Optional secondary result: the missing-records pattern, framed descriptively as email versus coauthorship, with the rejected exposure hypothesis stated openly (items 1 and 4).

What would make it stronger, in order of value:
1. Two or three more datasets with recurring groups (other organisational email archives, contact or meeting data). Currently only two.
2. Re-run Eu with 15-day windows to get roughly 18 test periods instead of 9.
3. For the missing-records result, repeat on more email archives before claiming an email-versus-papers split.
4. Independent seeds or time slices of one dataset do not count as new datasets.

Not worth pursuing: a general collaborator recommender, first-team timing models, or the exposure explanation as the main claim.

## Reproduce

Commands are in each folder's README. Eu data: `https://www.cs.cornell.edu/~arb/data/email-Eu/` (Google Drive files linked from that page; Eu timestamps are in seconds, so multiply by 1000 for the paper pipeline). DBLP: `https://www.cs.cornell.edu/~arb/data/coauth-DBLP/` (SHA-256 `0cf134f8...071`). Tests: `python -m pytest -q` (58 passed).

## Caveats

- Eu has 9 test periods and one institution; intervals are wide.
- Pre-registered thresholds were lenient by design and were still missed.
- The DBLP run for the paper pipeline dropped two-author papers and stopped at the last (Louvain) comparison because it had no usable test periods.
- Nothing here has been checked by an outside reviewer.
