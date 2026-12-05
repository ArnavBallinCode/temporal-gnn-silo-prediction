"""Predict first observed co-publication for connected triples of authors."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations, islice
from pathlib import Path
import csv

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits


def load(directory):
    prefix = directory / "coauth-DBLP"
    def stream(name):
        return Path(f"{prefix}-{name}.txt").open()
    papers = defaultdict(list)
    with stream("times") as times, stream("nverts") as sizes, stream("simplices") as nodes:
        for year, size in zip(times, sizes, strict=True):
            members = tuple(islice(nodes, int(size)))
            if len(members) != int(size):
                raise ValueError("Truncated author vector")
            if int(year) <= 1997:
                papers[int(year)].append(tuple(sorted(set(map(int, members)))))
        if next(nodes, None) is not None:
            raise ValueError("Extra authors")
    return papers


def examples(papers, origin, prior):
    activity = Counter()
    neighbors = defaultdict(set)
    records = defaultdict(list)
    for year in range(origin-5, origin):
        for paper in papers[year]:
            activity.update(paper)
            for a, b in combinations(paper, 2):
                records[a, b].append(origin-year)
                neighbors[a].add(b)
                neighbors[b].add(a)
    future = {triple for year in (origin, origin+1) for paper in papers[year]
              for triple in combinations(paper, 3)}
    rows, labels = [], []
    for center in sorted(neighbors):
        for a, b in combinations(sorted(neighbors[center]), 2):
            team = tuple(sorted((center, a, b)))
            triangle = b in neighbors[a]
            if team in prior or (triangle and center != team[0]):
                continue
            # Canonical pair order: most recent, then strongest, then history.
            pairs = sorted((records.get(edge, ()) for edge in combinations(team, 2)),
                           key=lambda ages: (min(ages, default=6), -len(ages), tuple(ages)))
            base = sorted(activity[p] for p in team)
            base += [v for ages in pairs for v in (len(ages), min(ages, default=6))]
            timing = [v for ages in pairs for v in (max(ages, default=6), len(set(ages)),
                      sum(age <= 2 for age in ages))]
            years = [set(ages) for ages in pairs]
            timing.extend(len(x & y) for x, y in combinations(years, 2))
            rows.append(base + timing)
            labels.append(team in future)
    return np.asarray(rows, dtype=np.float32), np.asarray(labels)


def run(directory, output):
    papers = load(directory)
    prior = set()
    train_x, train_y = [], []
    results = []
    for year in range(min(papers), 1997):
        if year in range(1984, 1997, 2):
            x, y = examples(papers, year, prior)
            if year >= 1990:
                # Shared random tie-breaker, independent of outcome.
                ties = np.random.default_rng(year).random(len(y))
                for name, width in (("baseline", 9), ("timing", x.shape[1])):
                    model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15,
                                                          early_stopping=False, random_state=17)
                    model.fit(np.vstack(train_x)[:, :width], np.concatenate(train_y))
                    prob = model.predict_proba(x[:, :width])[:, 1]
                    top = np.lexsort((ties, -prob))[:100]
                    results.append(dict(year=year, model=name, candidates=len(y),
                                        formed=int(y.sum()), hits=int(y[top].sum()),
                                        average_precision=average_precision_score(y, prob)))
                    print(results[-1], flush=True)
            # A common 10% negative sample keeps training tractable.
            keep = y | (np.random.default_rng(year+4000).random(len(y)) < .1)
            train_x.append(x[keep])
            train_y.append(y[keep])
        prior.update(t for paper in papers[year] for t in combinations(paper, 3))
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.directory, args.output)
