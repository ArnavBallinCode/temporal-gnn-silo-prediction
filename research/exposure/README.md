# Result: the exposure hypothesis failed

The prediction and decision rule are in [PREREGISTRATION.md](PREREGISTRATION.md), committed before any Eu forecast was scored. Run `analyze.py` to reproduce the table.

| Dataset | Origins scored | Mean exposure | Mean penalty (person − random Brier) | Spearman, exposure vs penalty |
|---|---:|---:|---:|---:|
| Enron | 6 | 0.263 | +.00661 | −0.83 (p = .04) |
| DBLP | 9 | 0.208 | −.00001 | +0.02 |
| Eu (new) | 10 | 0.249 | +.00345 | +0.22 (p = .53) |

Prediction 1 (within-Eu Spearman at least 0.5) failed: +0.22. Prediction 2 (Eu penalty at least +.004) narrowly failed: +.00345. Prediction 3 (penalty ordering follows exposure ordering) failed: Enron's penalty is larger than Eu's though Eu's exposure is higher, and within Enron the correlation is negative.

**Verdict under the pre-registered rule:** erasing the whole history of recurring groups does not explain the penalty. The hypothesis is rejected.

**What the third dataset did show (exploratory, not pre-registered).** The person-linked penalty has the same sign in a second email archive (+.00345 on 10 origins) and is absent in coauthorship. So the data are consistent with an email-versus-publication split, but we have two email streams, one institution each, and no mechanism.

Eu bins are 45 days, not 90, because the stream spans 26 months. Exposure counts a group as erased only if every occurrence is lost.
