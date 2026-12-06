# Result: group survival across six datasets

Pre-registration: [PREREGISTRATION.md](PREREGISTRATION.md), committed before any model was fitted (`4095772`). Reproduce: `python survival.py <root> results/` then `python ablation.py <root>` from this folder, with the six Cornell archives in `<root>/{enron,eu,congress,mathsx,askubuntu,dblp}`. Raw numbers: `results/results.json`, `results/ablation.txt`.

Mean rolling-origin AUROC (first test window 10; block-bootstrap 95% interval on the Rich−Hazard-2 difference):

| Dataset | Survival rate | Origins | Hazard-2 | Rich | Rich − Hazard-2 | Rich trained on the other five |
|---|---:|---:|---:|---:|---|---:|
| Enron | 0.68 | 27 | .722 | .695 | −.027 [−.061, +.003] | .747 |
| email-Eu | 0.77 | 7 | .783 | .825 | +.042 [+.027, +.059] | .800 |
| Congress bills | 0.24 | 19 | .685 | .796 | +.111 [+.102, +.120] | .777 |
| Math Stack Exchange | 0.09 | 20 | .650 | .873 | +.223 [+.203, +.240] | .811 |
| Ask Ubuntu | 0.04 | 20 | .619 | .880 | +.261 [+.228, +.292] | .866 |
| DBLP | 0.23 | 13 | .622 | .710 | +.088 [+.084, +.094] | .634 |

Origin counts are from the run; Enron has only 1,001 labelled groups in total.

## Verdict under the pre-registered rule

- **H1 holds.** Rich beats Hazard-2 by at least +.02 with a lower bound above zero on 5 of 6 datasets (all but Enron).
- **H2 does not hold on the literal reading.** The transfer model is within .03 of the in-dataset model on only 3 of 6 datasets (email-Eu −.025, Congress −.019, Ask Ubuntu −.014). It is worse by more on Math SE (−.062) and DBLP (−.076), and it is better by .052 on Enron, where the in-dataset model has little data. If "within" is read as "not worse by more than .03", the count is 4 of 6 and H2 would pass. We fixed the literal wording in advance, so I report it as a fail.
- By the decision rule, H2 failing means no claim of a transferable survival predictor yet.

## Exploratory (not pre-registered): what the Rich model uses

Dropping one feature at a time (AUROC change, last 8 origins): group **size** and **how active the members are in the current window** carry most of the signal (e.g. activity −.044 on Ask Ubuntu, −.054 on Enron, −.025 on Math SE; size −.025 on Math SE and Congress). The group's own age and event count, the features the simple hazard model uses, add almost nothing once those are present. Prior pair co-occurrence helps a little (−.030 on email-Eu).

## Reading

Survival of a small group depends more on who its members are (how busy) and how big the group is than on the group's own track record. That pattern appears in five of six datasets and mostly transfers, with a loss of .02 to .08 AUROC. It is a modest, plausible finding, and it is a lead rather than a paper: transfer misses our own bar, Enron is too small to judge, and size and activity may partly be mechanical (small groups match a Jaccard-0.5 test more easily; busy members appear in more groups).

## Limits

Dependent windows, 7 to 27 origins per dataset, one run of the transfer model per target, exact member sets as group identity, and Jaccard 0.5 as the survival definition.
