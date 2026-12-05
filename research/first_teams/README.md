# Forecasting a first joint paper

The timing model found 28 first-time teams in 400 shortlist positions. The baseline found 25. Timing won two periods, tied one, and lost one. The announced rule for proceeding to patents required wins in three periods and more hits overall. The pilot missed that rule. Average precision over the entire candidate pool increased in all four periods, a secondary result.

| Forecast years | Eligible triples | Formed | Baseline hits / 100 | Timing hits / 100 |
|---|---:|---:|---:|---:|
| 1990–91 | 223,685 | 924 | 11 | 9 |
| 1992–93 | 369,946 | 1,721 | 3 | 6 |
| 1994–95 | 641,642 | 2,746 | 4 | 6 |
| 1996–97 | 1,047,811 | 4,011 | 7 | 7 |

## Protocol

Use the size-restricted [Cornell DBLP archive](https://www.cs.cornell.edu/~arb/data/coauth-DBLP/), SHA-256 0cf134f8342690e76e5f54b634d851a5b5b498eb8f3b2a608d80e63353f38071. Each prospective triple must have at least two coauthor pairs in the previous five calendar years. Exclude a triple if all three appeared together on any earlier paper in the archive, including papers with other authors. Count a hit if all three appear on any paper in the next two years. A larger paper can yield several hits. Candidates can return in later periods, so the 400 positions do not necessarily represent 400 distinct teams.

Both gradient-boosted tree models receive the authors' five-year publication counts and each pair's count and years since most recent publication. The extended model adds age of earliest collaboration in the window, number of distinct active years, two-year count, and overlap between pairs' active years. Annual bins cannot order papers within a year. These features test a particular representation of timing. Both models train on the same preceding two-year periods starting in 1984, retaining all positive examples and a seeded 10% sample of negatives. Evaluation ranks the entire eligible pool using identical seeded tie breaks. The models rank groups. The sampled training probabilities are not estimates of absolute formation probability.

The low shortlist yields limit usefulness for individual recommendations. Historical bibliographic coverage, author identifiers, the five-year eligibility window and the size cutoff limit interpretation. A positive records coauthorship and does not establish when the team actually began to work together. This pilot does not measure startup formation or establish statistical significance.

## Reproduce

From the repository root with the project dependencies installed:

```sh
python research/first_teams/experiment.py /path/to/coauth-DBLP results.csv
python -m pytest -q
```

See results.csv for individual average precision values. Related work on predicting higher-order closure: [Benson et al.](https://arxiv.org/abs/1802.06916).

## Suggest five collaborators for a known pair

Run `python research/first_teams/recommend.py /path/to/coauth-DBLP --pair AUTHOR_A AUTHOR_B --year 1996` with integer IDs from the archive's node-labels file. The two authors must have published together during the preceding five years. Each suggestion includes the candidate ID and the number of papers with each author. The list excludes anyone who had already published with both on the same paper. A candidate must have worked with at least one of the two. The primary ranking favors the stronger minimum of the two publication counts, then their sum. The comparator uses only the sum. Both break ties by author ID; sensitivity to this choice is untested.

Omit the pair argument to reproduce the evaluation. A hit means at least one of five suggestions appeared on a joint paper with both authors in the next two years. Only pairs with more than five candidates enter the evaluation. The same paper can count for several pairs, and pairs can recur across periods.

| Start year | Eligible pairs | Pairs with any future match in pool | Hits by total count | Hits favoring ties to both |
|---|---:|---:|---:|---:|
| 1990 | 26,136 | 1,026 | 672 | 677 |
| 1992 | 41,813 | 1,832 | 1,197 | 1,205 |
| 1994 | 68,326 | 3,235 | 2,040 | 2,053 |
| 1996 | 108,224 | 4,758 | 2,916 | 2,943 |

Across these pair-periods the primary ranking hit 6,878 times in 244,499 lists (2.81%). Among the 10,851 lists with any eligible future coauthor, the corresponding share was 63.4%. This conditional group is only identifiable after the forecast date. Historical coauthorship measures observed behavior; whether a user wants to contact a suggested person requires separate user evaluation.
