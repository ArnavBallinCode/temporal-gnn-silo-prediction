# Forecasting exact group recurrence with incomplete event histories

**Decision.** The pilot supports a study of when the observation process matters. A general claim that person-specific loss is more damaging across domains would misrepresent the results.

### Design

At each origin, register every distinct participant set of size three or more appearing in the preceding four periods. Predict whether the identical set occurs in the next period. Larger events containing a group as a subset do not count. Candidate membership and recorded future labels are fixed across masks. This simulates an analyst with a known group roster and imperfect event histories. It cannot estimate the performance of discovering groups from incomplete data.

One period is 90 days for Enron and one calendar year for DBLP. We used the available Enron archive (dropping the final incomplete bin), and a bounded historical DBLP slice, 1980–1995 inclusive, for an inexpensive second-domain test. Both analyses use the same code. The logistic baseline uses log(1 + event count) and periods since last occurrence. A missing group gets count zero and age five. Each model trains on completed earlier origins, starting evaluation after three training origins. The primary model trains on unmasked history. Its prediction for a fully hidden group extrapolates beyond training support. As a sensitivity check, separate models train on one independent, mechanism-matched mask per earlier origin.

For each of 20 seeds per origin we shuffle participants, then hide every historical event involving someone in the prefix of that ordering whose loss is closest to 30%. We compare with uniform event deletion at the exact realized count. This simulates a person-linked loss of whole events. Actual custodian mailbox loss could leave a copy with another participant. Seeds vary the observation mechanism within a fixed archive and are not independent samples of organizations. Loss is imposed only on eligible events. The unmasked archive is a reference observation, not a complete record of social activity.

### Evidence

Each CSV row gives an origin, seed and condition. Summaries weight each origin equally. Brier is mean squared probability error (lower is better). Average precision (AP) measures ranking (higher is better). Bias is mean predicted probability minus observed prevalence. Repeated groups are those appearing at least twice in the reference history.

| Domain | Test origins | Brier full / random / person | AP full / random / person |
|---|---:|---|---|
| Enron | 6 | .08535 / .08641 / .09302 | .375 / .356 / .304 |
| DBLP | 9 | .03817 / .03888 / .03887 | .087 / .074 / .076 |

Enron's paired Brier penalty for person-linked versus random loss ranges from +.00086 to +.01537 across origins. DBLP's origin gaps span approximately −.00006 to +.00004. These are descriptive comparisons. Overlapping histories, six or nine origins, a single source per domain and exploratory choice of specifications limit inference. Brier combines calibration and discrimination. Mean bias alone cannot identify subgroup miscalibration.

Training on mechanism-matched masks leaves a Brier gap of +.00794 on Enron and +.00003 on DBLP. This simple adaptation increases absolute errors in both datasets. In an exploratory breakdown, historically repeated groups comprise 32.1% of Enron candidates and 9.3% of DBLP candidates on average. Among repeaters alone the person-minus-random gap is +.02142 on Enron and +.00032 on DBLP. Different repeat rates may dilute the aggregate effect but do not fully explain the difference. Team size, cadence and data collection also differ.

**Next decision.** Before training a graph model or drafting a preprint, specify the subgroup and forecast horizon in advance and test on a third independent event stream. Include a roster established before the masked history, a separately reported group-discovery task, several loss budgets and a coverage-aware baseline. Proceed toward a paper if a measurable property of the history predicts sensitivity in a held-out dataset and improves a deployment decision. A repeated Enron-only penalty would support a case study.

### Relation to prior work

Exact or recurrent group prediction already has direct precedents, including a coauthorship study on DBLP. A paper would need a contribution beyond applying a model to returning groups. [Predicting multi-actor collaborations using hypergraphs](https://arxiv.org/abs/1401.6404) and [On the persistence of higher-order interactions](https://arxiv.org/abs/2201.00972).

Researchers have tested prediction robustness under perturbed links and community detection under sparse observations. The narrower candidate contribution is a matched-budget comparison of missing historical events for temporal group forecasts, with an account of when this changes probabilities and which remedy works. This targeted literature check establishes adjacent work but does not establish priority. [Robustness of link prediction](https://www.nature.com/articles/srep18881) and [dynamic communities with sparse data](https://link.springer.com/article/10.1007/s41109-024-00687-3).

### Reproduction

Run from the repository root using the NumPy and scikit-learn versions in requirements.txt. Download the size-restricted coauth-DBLP archive from the [dataset author](https://www.cs.cornell.edu/~arb/data/coauth-DBLP/) and extract it outside the repository. Archive SHA-256 is 0cf134f8342690e76e5f54b634d851a5b5b498eb8f3b2a608d80e63353f38071. The Enron simplex files are already in Dataset. Both sources derive from [Benson et al.](https://arxiv.org/abs/1802.06916).

```sh
python research/group_coverage/pilot.py enron Dataset/email-Enron enron.csv
python research/group_coverage/pilot.py dblp /path/to/coauth-DBLP dblp.csv
python -m pytest -q
```
