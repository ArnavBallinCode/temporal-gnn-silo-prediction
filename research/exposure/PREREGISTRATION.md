# Pre-registered prediction: erased recurring groups explain the person-versus-random penalty

Written and committed before any forecast was scored on the third dataset.

**Third dataset.** email-Eu (Cornell hypergraph archive, from SNAP), emails at a European research institution, 2003-2005. Archive SHA-256 cf6632dfffd64739ed252ea8c0fbf29bf450fd3119bf9ac7358477ec832f0e17. Emails with at least three participants form groups. Because the stream spans about 26 months, bins are 45 days (Enron used 90). Everything else (four-bin history, 30% loss, 20 seeds, logistic baseline, Brier) is the pilot in `research/group_coverage/pilot.py`, unchanged.

**Exposure** (outcome-free, `exposure.py`): at each forecast origin, the share of recurring groups (at least two events in the visible history) whose entire history the person-linked mask erases, minus the same share under the equal-size random mask. Computed already for all three datasets without touching future events (`exposure_*.csv`). Mean exposure: Enron 0.242, DBLP 0.206, Eu 0.250.

**Penalty**: person-linked Brier minus random Brier, per origin, from the pilot's primary model.

**Predictions**
1. Within Eu, the Spearman correlation between origin exposure and origin penalty is at least 0.5.
2. The mean Eu penalty is positive and at least +.004. Enron's pilot gap is +.0066 (.09302 vs .08641), so the threshold is roughly 60% of it.
3. Across datasets the ordering of mean penalty matches the ordering of mean exposure (Eu >= Enron > DBLP).

**Verdict rule.** All three hold: exposure explains the penalty, and a paper is justified. Prediction 1 or 2 fails: the Enron effect is not shown to travel, and the work becomes a case study. Only prediction 3 fails while 1 and 2 hold: report that exposure ranks origins within a dataset but not datasets.

**Known risk, stated in advance.** Enron and DBLP differ in exposure by only about 18% yet in penalty by two orders of magnitude, so prediction 3 and the cross-dataset story are the most likely to fail.
