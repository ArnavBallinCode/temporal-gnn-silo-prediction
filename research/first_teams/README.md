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
