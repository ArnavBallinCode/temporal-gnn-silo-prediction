---
title: "What we tried after the Enron paper, and what we found"
subtitle: "Temporal GNN silo-forecasting project: research report"
author: "Prepared for Arnav Angarkar"
date: "6 December 2026"
geometry: margin=2.2cm
fontsize: 11pt
colorlinks: true
mainfont: "Helvetica Neue"
monofont: "Menlo"
monofontoptions: "Scale=0.8"
---

# 1. The short answer

**Do we have a new paper? No, not yet. The closest candidate is group survival across datasets (sections 3.7 and 3.8), which needs one more confirming round.**

**Do we have something for the paper already with the editor? Yes.** One result is solid enough to extend that paper: its main finding also holds on a second email archive (email-Eu). We also have one honest limit: the method does not work on DBLP publication data.

Everything else we tried either failed a test we set in advance, or already exists in published research. These negative results are still useful. They tell us what the paper must not claim.

| What we tried | Result | Use it? |
|---|---|---|
| Re-run the paper's experiments on a second email archive (email-Eu) | **Main finding holds** | **Yes. Core of an extension.** |
| Re-run the paper's experiments on DBLP | Method does not apply (groups do not last) | Yes, as a scope statement |
| Missing-records test (hide 30% of past events) | Hurts Enron, not DBLP. Small and narrow | Maybe, as a side observation |
| Explain the missing-records result (pre-registered) | All 3 predictions failed | No. Report as a failed hypothesis |
| What predicts whether a small group survives, across six datasets | Member features beat group history in 5 of 6; transfer test missed our bar | Lead, not yet a result |
| Does that survive a size control? | Only in 3 of 6 (forum and coauthor data), not in email or Congress | Exploratory pattern only |
| Predict first-time teams on DBLP using timing | Did not meet our rule | No |
| Collaborator recommender | Works a little, but already exists in the literature | No. Demo only |

# 2. Where we started

The paper under review studies Enron email. It does this:

1. Cut the email into 44 windows of 30 days.
2. In each window, find groups of people who all emailed each other (*cliques*).
3. Give each group a "tension" score.
4. Follow groups from one month to the next.
5. Ask: can a model forecast next month's tension better than a simple rule that says "next month equals this month"? That rule is called **persistence**.

The paper's findings:

- Most groups do not last. About 60% have no match in the next window.
- Graph neural networks do **not** beat persistence.
- What helps is predicting *which groups will survive*. A two-step (hurdle) model does that.

**Your concern:** the paper depends on one dataset (Enron). A reviewer can say it does not generalise. We wanted something broader or stronger.

# 3. What we tried, one by one

For each step we give the question, how we tested it, what happened and what it means.

## 3.1 Missing-records pilot (PR #2)

**Question.** Real archives lose records. If we hide some past events, do forecasts about whether a group will meet again get worse? Does it matter *how* the records are lost?

**How.**

- Forecast: "Will this exact group appear together in the next period?" We used 90 days for Enron and one year for DBLP.
- We hid about 30% of past events in two ways, with exactly the same number of events removed each time:
  - **Random loss:** delete random events.
  - **Person-linked loss:** choose people and delete every event that involves them.
- The future answers stayed fixed. Only what the model could see in the past changed.
- Scores: *Brier score* (error in the predicted probability; lower is better) and *average precision* (how well the model ranks groups; higher is better).

**Result.**

| Data | Test periods | Brier: random loss | Brier: person-linked loss | Avg. precision: random / person-linked |
|---|---:|---:|---:|---|
| Enron | 6 | .0864 | .0930 | .356 / .304 |
| DBLP | 9 | .03888 | .03887 | .074 / .076 |

- In Enron, person-linked loss was worse in **all 6** periods.
- In DBLP, the two kinds of loss gave the same result.

**Meaning.** A real effect, but narrow. It appears in one email archive and not in one publication archive. Six periods and one source per domain are too few to claim more. Published work already covers related ground (predicting groups, robustness to missing links), so this could not stand as a paper on its own.

## 3.2 First-time teams on DBLP (branch `research/first-team-formation`)

**Question.** Take three authors who have each written with the others in pairs, but never all three together. Can we predict that they will write a paper together in the next two years? Does the *timing* of past collaborations help?

**How.**

- Two models. Both knew author activity and how often and how recently each pair worked together. The second also knew the years of those collaborations.
- Each model chose its 100 best teams in each of four periods. We counted how many really published together.
- **Rule fixed before the run:** go on only if timing wins in at least 3 of 4 periods and overall.

**Result.** Timing found 28 real teams, the simple model found 25 (out of 400 picks each). Timing won 2 periods, tied 1 and lost 1. The rule was **not** met, so we stopped.

**Meaning.** Timing gives a small gain in ranking. It is too small and too uneven to build on.

## 3.3 Collaborator recommender

**Question.** Given two authors who have published together, can we suggest five people who might join them?

**How.** Rank people by past co-authorship with both authors. Check against who really joined within two years, using only information available at the time.

**Result.**

- 244,499 recommendation lists. **2.81%** contained someone who later joined the pair.
- In the 10,851 cases where a future collaborator was in the candidate pool, the ranking put one in the top five 63.4% of the time. We only know those cases afterwards.

**Meaning.** It works as a baseline. But co-author recommendation and group (hyperedge) prediction are established fields, and published systems already add research topics to the model. This cannot be our contribution. We keep the code as a demo.

## 3.4 Pre-registered test of an explanation (third dataset, email-Eu)

**Question.** Why does person-linked loss hurt Enron? Our guess: it hurts most when the lost records erase **every** past record of a group that used to meet often.

**How.**

- We wrote the prediction and the pass/fail thresholds in the repository **before** scoring anything (`research/exposure/PREREGISTRATION.md`).
- We added a third dataset: email-Eu, from a European research institution.
- We measured the "erased groups" share without using future data. Then we compared it with the extra error from person-linked loss in each period.

**Result.** All three predictions failed.

| Check | Needed | Got |
|---|---|---|
| Within email-Eu, correlation of erased share with penalty | at least 0.5 | +0.22 |
| Email-Eu penalty (person-linked minus random Brier) | at least +.004 | +.00345 |
| Penalty order across datasets follows exposure order | yes | no (Enron's correlation was negative, -0.83) |

**Meaning.** The explanation is rejected. We report it as such. One side note, not planned in advance: person-linked loss also hurt in the second email archive and not in DBLP. That is two email archives against one publication archive. It has no mechanism behind it.

## 3.5 The paper's own experiments on email-Eu (PR #3)

**Question.** Does the paper's main conclusion hold on a different email archive?

**How.**

- Same code as the paper (`src/training/revision2_experiments.py`). We only added settings that point it at another dataset.
- First 18 contiguous 30-day windows. The archive has an 8-month gap after that, so we dropped the rest.
- 9 test periods and 104 surviving groups. Enron has 24 and 237. This makes the intervals wide.

**Result.** Ratio of each model's error to persistence's error (1.00 means no gain; below 1.00 is better; 95% interval in brackets):

| Model | Enron | email-Eu |
|---|---|---|
| Residual GCN (graph network) | 1.00 [0.97, 1.03] | 1.02 [0.92, 1.12] |
| Residual GraphSAGE | 1.00 [0.96, 1.03] | 1.08 [0.86, 1.20] |
| Residual GCN + GRU (time-aware) | 1.02 [0.98, 1.04] | 1.05 [1.02, 1.08] |
| Residual MLP (plain neural net) | 0.96 [0.93, 1.00] | 0.93 [0.75, 1.01] |
| Ridge regression on history | 0.95 [0.87, 1.07] | 0.75 [0.65, 0.90] |
| Survival model times persistence | 0.83 | 0.92 [0.84, 1.00] |

**Meaning.**

- Graph and time-aware networks do not beat persistence on a second email archive. The paper's central claim **generalises**.
- The survival gain is smaller (8% against 17%). It is borderline on email-Eu.
- Simple ridge and recalibration look better on email-Eu (about 25% lower error). With 9 periods and an adjusted p-value of 0.12, this is only a hint.

## 3.6 The paper's own experiments on DBLP

**Question.** Does the same method work on yearly co-authorship data?

**How.** Same code, papers with at least three authors, 1975 to 1998, one-year windows, 11 test periods.

**Result.**

- Only **3.3%** of groups are still there the next year (Enron: 40%).
- Across all 11 test periods there are only 17 surviving-group cases. The survivors-only comparison cannot support any conclusion.
- The groups the method keeps are large collaborations (about 11 authors on average), not small teams.
- On the all-groups forecast, nothing beats persistence, because almost every target is zero.
- The last comparison (Louvain communities) had no usable test periods. Results up to clique percolation are saved.
- We dropped two-author papers from the input. This slightly changes the graph.

**Meaning.** DBLP neither confirms nor contradicts the email results. It shows the **scope** of the method: it applies where small groups keep coming back, such as email. A fair DBLP test would need a different group definition and shorter windows. That is a separate study.

## 3.7 What predicts group survival, across six datasets

**Question.** For a small group (3 to 8 people), what predicts that a similar group will still appear in the next period? We used Enron email, email-Eu, Congress bill cosponsors, Math Stack Exchange threads, Ask Ubuntu threads and DBLP. Our rules were written down first (`research/survival/PREREGISTRATION.md`).

| Dataset | Share of groups that survive | AUROC: group's own history | AUROC: with member features | Trained on the other five |
|---|---:|---:|---:|---:|
| Enron | 0.68 | .72 | .70 | .75 |
| email-Eu | 0.77 | .78 | .83 | .80 |
| Congress | 0.24 | .69 | .80 | .78 |
| Math SE | 0.09 | .65 | .87 | .81 |
| Ask Ubuntu | 0.04 | .62 | .88 | .87 |
| DBLP | 0.23 | .62 | .71 | .63 |

- **Passed:** member features beat the group's own history by at least .02 on 5 of 6 datasets.
- **Failed (as we worded it):** a model trained on the other five datasets was within .03 of the in-dataset model on only 3 of 6.
- **What matters most** (not pre-registered): group size and how busy its members are. The group's own age and event count add little once those are known.

## 3.8 Control: is the member signal just group size?

We compared models inside groups of the same size. The rule was: the member-activity model must beat the history model by at least .02 on 4 of 6 datasets (`PREREGISTRATION_CONTROL.md`).

| Dataset | History model | Activity model | Activity minus history |
|---|---:|---:|---|
| email-Eu | .782 | .672 | −.110 (history wins) |
| Congress | .669 | .669 | 0.000 |
| Math SE | .573 | .819 | +.246 |
| Ask Ubuntu | .601 | .847 | +.246 |
| DBLP | .615 | .694 | +.079 |
| Enron | not testable: too few groups per size | | |

**Result: the rule failed (3 of 6).** Where groups come from a large open population (forums, all of computer science), member activity predicts survival strongly, even within a size. In small closed organisations (email-Eu, Congress), the group's own history is as good or better.

**Post-hoc idea, not tested:** the split may follow the size of the pool of people (about 1,000 to 1,700 people for email-Eu and Congress against 32,000 to 1.9 million for the other three). We noticed this after seeing the results, so it needs a fresh test.

# 4. Do we have something to make a paper?

## 4.1 A new, separate paper: no

| Idea | Why not |
|---|---|
| Missing records matter more when linked to people | Enron-only effect, partly seen on email-Eu, absent on DBLP. Our explanation failed. Related work exists. |
| First-team prediction with timing | Failed our own rule. |
| Collaborator recommender | Already well covered in the literature. |
| Predict startups or other outcomes | We have no data on this and ran no test. |

## 4.2 An extension of the existing paper: yes, with limits

What we can honestly claim today:

1. **Replication.** The paper's main negative finding (graph and temporal structure add nothing over persistence; predicting survival is what helps) holds on a second email archive. This answers the "too Enron-specific" concern directly.
2. **Scope.** The method needs recurring small groups. DBLP does not have them. Showing this makes the paper more credible.
3. **Optional.** The missing-records pattern as a plain observation (email versus co-authorship), with the failed explanation stated openly.

How strong is it? Two datasets, and the second has only 9 test periods and one institution. That is enough for a robustness section in a revision. It is probably **not** enough for a separate journal paper.

## 4.3 What would make a stronger paper

The paper's real strength is its message: *simple baselines are hard to beat, and evaluation choices can mislead*. A paper built on that message would need more evidence:

1. **Two or three more datasets with recurring groups.** Candidates to check: other organisational email archives, and face-to-face contact data (such as school contact datasets) from the same collection as Enron and email-Eu. I have not checked their licences, size or fit yet.
2. **More test periods on email-Eu.** Re-run with 15-day windows to get about 18 periods instead of 9.
3. **A multi-dataset framing.** For example: "Across N communication datasets, do temporal group models beat persistence?" This is a benchmark-style paper. It is more convincing than one more dataset in a revision.
4. **Independent seeds or time slices of the same dataset do not count** as new datasets.

**My recommendation.**

1. Do not start a new preprint from the work in this report.
2. If the editor asks for a revision, add the email-Eu replication and the DBLP scope note. The numbers are ready (section 3.5 and 3.6).
3. If you want a new paper, the most realistic one is now **group survival across open and closed communities** (3.7 and 3.8). Write down in advance that member activity predicts survival in large open populations and group history in small closed ones, then test it on new datasets. If it holds, it is a real finding. If not, drop it. The older multi-dataset persistence idea (4.3, point 3) is the second choice.

# 5. Caveats

- No outside reviewer has checked this work.
- email-Eu has 9 test periods and one institution. Intervals are wide.
- Our pre-registered thresholds were lenient and we still missed them.
- The missing-records pilot assumes the analyst already knows which groups to forecast. It does not measure how well groups can be found from incomplete records.
- Enron's person-linked loss is simulated. Real mailbox loss could leave a copy with another person.

# 6. Where everything is

| What | Where |
|---|---|
| Short recall log | `research/RESEARCH_LOG.md` |
| This report | `research/RESEARCH_REPORT.md` and `.pdf` |
| Missing-records pilot | `research/group_coverage/` (PR #2, commit `a641bf0`) |
| First-team and recommender code | `research/first_teams/` |
| Pre-registration and exposure test | `research/exposure/PREREGISTRATION.md`, `research/exposure/README.md` |
| email-Eu and DBLP paper reruns | `research/exposure/GENERALISATION.md`, `outputs/revision2_eu/`, `outputs/revision2_dblp/` |
| Pull requests | PR #2 (pilot), PR #3 (everything else, stacked on #2). Nothing is merged. |
| Tests | `python -m pytest -q` (58 passed before PR #3 was pushed) |

Branch: `research/exposure-prediction`. The manuscript under review has not been changed.

# 7. Words used

| Word | Meaning |
|---|---|
| Clique | A group of people who all emailed each other in the same window |
| Persistence | The simple forecast "next month equals this month" |
| Survive | A group that can be matched to a group in the next window |
| Brier score | Average squared error of predicted probabilities. Lower is better. |
| Average precision | How well a ranking puts true cases first. Higher is better. |
| Pre-registration | Writing the prediction and pass/fail rule down before running the test |
| Person-linked loss | Hiding all events that involve chosen people |
