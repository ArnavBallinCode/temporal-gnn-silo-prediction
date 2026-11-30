"""Matched history-loss experiment on exact participant sets."""
import argparse
import csv
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss


def read_bins(directory, domain):
    prefix = "email-Enron" if domain == "enron" else "coauth-DBLP"
    def vector(name):
        return (directory / f"{prefix}-{name}.txt").open()

    events = defaultdict(list)
    with vector("times") as times, vector("nverts") as sizes, vector("simplices") as nodes:
        for time, size in zip(times, sizes, strict=True):
            time, size = int(time), int(size)
            members = tuple(islice(nodes, size))
            if len(members) != size:
                raise ValueError("Truncated event")
            if domain == "dblp" and not 1980 <= time <= 1995:
                continue
            group = tuple(sorted(set(map(int, members))))
            if len(group) >= 3:
                period = time if domain == "dblp" else time // (90 * 86400000)
                events[period].append(group)
        if next(nodes, None) is not None:
            raise ValueError("Extra nodes")
    return events


def features(history, groups):
    count, latest = Counter(), {}
    for age, group in history:
        count[group] += 1
        latest[group] = min(age, latest.get(group, age))
    return np.array([[np.log1p(count[g]), latest.get(g, 5)] for g in groups])


def matched_histories(history, rng):
    # Remove all events incident to a prefix of a randomized person ordering.
    people = sorted({p for _, group in history for p in group})
    rank = dict(zip(rng.permutation(people), range(len(people))))
    first = np.array([min(rank[p] for p in group) for _, group in history])
    cumulative = np.r_[0, np.bincount(first, minlength=len(people)).cumsum()]
    cutoff = np.argmin(abs(cumulative - 0.30 * len(history)))
    keep = first >= cutoff
    random_keep = rng.permutation(keep)
    return ([e for e, k in zip(history, keep) if k],
            [e for e, k in zip(history, random_keep) if k])


def run(directory, domain):
    bins = read_bins(directory, domain)
    training_x, training_y = [], []
    masked_training = {"person": [], "random": []}
    # Enron's last 90-day bin is only partially observed.
    end = max(bins) if domain == "enron" else 1996
    for origin in range(min(bins) + 4, end):
        history = [(age, g) for age in range(1, 5) for g in bins[origin-age]]
        groups = sorted({g for _, g in history})
        if not groups:
            continue
        future = set(bins[origin])
        y = np.array([g in future for g in groups], dtype=int)
        x = features(history, groups)
        if len(training_y) >= 3 and len(np.unique(np.concatenate(training_y))) == 2:
            model = LogisticRegression().fit(np.vstack(training_x), np.concatenate(training_y))
            adapted = {arm: LogisticRegression().fit(np.vstack(rows), np.concatenate(training_y))
                       for arm, rows in masked_training.items()}
            repeated = x[:, 0] > np.log1p(1)
            for seed in range(20):
                rng = np.random.default_rng([origin, seed])
                person, random = matched_histories(history, rng)
                for arm, past in (("full", history), ("random", random), ("person", person)):
                    values = x if arm == "full" else features(past, groups)
                    prob = model.predict_proba(values)[:, 1]
                    yield dict(domain=domain, origin=origin, seed=seed, arm=arm,
                               groups=len(groups), positives=int(y.sum()), events=len(history),
                               removed=len(history)-len(past), brier=brier_score_loss(y, prob),
                               adapted_brier=brier_score_loss(y, adapted[arm].predict_proba(values)[:, 1]) if arm in adapted else brier_score_loss(y, prob),
                               repeated=int(repeated.sum()),
                               repeated_brier=brier_score_loss(y[repeated], prob[repeated]) if repeated.any() else "",
                               unseen=int((values[:, 0] == 0).sum()),
                               bias=float(prob.mean()-y.mean()),
                               ap=average_precision_score(y, prob) if y.any() else "")
        train_masks = matched_histories(history, np.random.default_rng([origin, 12345]))
        for arm, past in zip(("person", "random"), train_masks):
            masked_training[arm].append(features(past, groups))
        training_x.append(x)
        training_y.append(y)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=["enron", "dblp"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = list(run(args.directory, args.domain))
    if not rows:
        raise ValueError("No evaluable origins")
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
