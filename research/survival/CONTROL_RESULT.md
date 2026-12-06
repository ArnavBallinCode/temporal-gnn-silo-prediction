# Control result: member activity within size strata

Pre-registration: [PREREGISTRATION_CONTROL.md](PREREGISTRATION_CONTROL.md) (`7d19f16`). Run `python control.py <root>` from this folder; raw numbers in `results/control.json`.

| Dataset | Origins | Full model | History | Activity | Activity − History [95% CI] | AUROC drop when activity is permuted within size |
|---|---:|---:|---:|---:|---|---:|
| Enron | n/a | n/a | n/a | n/a | not testable (fewer than 50 groups per size stratum) | n/a |
| email-Eu | 7 | .825 | .782 | .672 | −.110 [−.128, −.095] | +.028 |
| Congress | 19 | .763 | .669 | .669 | +.000 [−.022, +.020] | +.026 |
| Math SE | 20 | .845 | .573 | .819 | +.246 [+.217, +.275] | +.136 |
| Ask Ubuntu | 20 | .859 | .601 | .847 | +.246 [+.208, +.284] | +.274 |
| DBLP | 13 | .705 | .615 | .694 | +.079 [+.068, +.092] | +.072 |

**Criterion (a)**, full-model within-size AUROC at least .60: met on the 5 testable datasets. **Criterion (b)**, Activity beats History by at least .02 with a positive lower bound: met on 3 (Math SE, Ask Ubuntu, DBLP), not on email-Eu or Congress, and untestable on Enron. Needed 4 of 6, so the pre-registered criterion **fails**.

**Reading.** Member activity predicts survival beyond group size in large open populations, and not in small closed organisations. The split is a post-hoc observation (pool sizes: about 1,000 to 1,700 people against 32,000 to 1.9 million) and needs a confirming round with fresh datasets and a rule written in advance. Activity in window k includes the group's own events, so some of the signal may be mechanical; permuting activity within size strata removes it and still costs .03 to .27 AUROC.
