# Pre-registration: do the same few features predict small-group survival in every domain?

Written and committed before any survival model was fitted. The dataset survey (`survey.py`, run before this file) used only the share of groups that reappear, not any model.

## Question
In recurring-group data (email, forums, legislative cosponsorship, coauthorship), which features predict whether a small group will still exist in the next window, and do they transfer between domains?

## Unit and label
- Unit: a distinct group of 3 to 8 people seen in at least one event in window k.
- Label: 1 if some group in window k+1 has Jaccard similarity of at least 0.5 with it. A transition counts only if windows k and k+1 both contain groups.
- Windows (fixed now): Enron 30 days (44 windows); email-Eu 30 days, first 18 contiguous windows; congress-bills, threads-math-sx and threads-ask-ubuntu 30 equal-width bins over their span; coauth-DBLP calendar years 1975-1998.
- Survey result motivating the set (next-window reappearance, 30-40 bins): congress 0.22-0.26, math-sx 0.11-0.12, ask-ubuntu 0.04; Enron about 0.4 and DBLP about 0.03 in earlier runs. Contact (school) datasets are excluded: they span 2 to 5 days with overnight gaps.

## Models (trained only on earlier windows, rolling origin, first test window = 10)
1. Base rate.
2. Hazard-2: logistic regression on log(1+age) and log(1+events in window). Age is the number of consecutive earlier windows in which the group had a Jaccard-0.5 match.
3. Rich: gradient-boosted trees on size, age, events in window, events of the previous match, mean member activity in k and k-1, mean prior pair co-occurrence windows, and fraction of members present in k-1.
Training is capped at 100,000 rows (seeded subsample).

## Measures
Per-origin AUROC and Brier; dataset summary is the mean over origins. Uncertainty is a circular moving-block bootstrap (block 3, 2,000 draws) over origins.

## Hypotheses
- H1: Rich beats Hazard-2 by at least +0.02 mean AUROC with a bootstrap 95% lower bound above 0, on at least 4 of the 6 datasets.
- H2 (transfer): training Rich on the other five datasets pooled and testing on the held-out dataset's origins gives AUROC within 0.03 of the in-dataset Rich model and at least 0.60, on at least 4 of the 6 datasets.
- Also reported, no threshold: Hazard-2 versus base rate.

## Decision rule
- H1 and H2 hold: a paper on transferable survival predictors is justified.
- H2 holds, H1 fails: age and group activity explain survival everywhere. Smaller result, possibly a short paper or a section of the extension.
- H2 fails: survival is domain-specific. No cross-domain paper; a case study or a section only.

## Risks stated in advance
- Features are on different scales across datasets; transfer uses log counts and within-dataset rank normalisation of activity, which is a modelling choice.
- Dependent windows and about 20 to 40 origins per dataset limit inference.
- Group identity is by exact member set, so large event streams can inflate group counts.
