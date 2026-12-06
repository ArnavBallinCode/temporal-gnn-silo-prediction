"""Outcome-free exposure: share of recurring groups whose whole history a mask erases.

Exposure(origin) = P(person-linked mask erases all history of a repeated group)
                 - P(random mask of equal size does the same), averaged over seeds.
It uses no future events, so it can be fixed before any forecast is scored.
"""
import argparse
import csv
from collections import defaultdict
from itertools import islice
from pathlib import Path

import numpy as np

from research.group_coverage.pilot import matched_histories, read_bins

DAY = 86400


def read_eu(directory, bin_days=45):
    prefix = directory / "email-Eu"
    events = defaultdict(list)
    with (open(f"{prefix}-times.txt")) as times, open(f"{prefix}-nverts.txt") as sizes, \
            open(f"{prefix}-simplices.txt") as nodes:
        for time, size in zip(times, sizes, strict=True):
            members = tuple(islice(nodes, int(size)))
            if len(members) != int(size):
                raise ValueError("Truncated event")
            group = tuple(sorted(set(map(int, members))))
            if len(group) >= 3:
                events[int(time) // (bin_days * DAY)].append(group)
        if next(nodes, None) is not None:
            raise ValueError("Extra nodes")
    return events


def load(domain, directory):
    return read_eu(directory) if domain == "eu" else read_bins(directory, domain)


def origins(domain, bins):
    end = max(bins) if domain in ("enron", "eu") else 1996
    return range(min(bins) + 4, end)


def exposure_rows(domain, directory, seeds=20):
    bins = load(domain, directory)
    for origin in origins(domain, bins):
        history = [(age, g) for age in range(1, 5) for g in bins[origin - age]]
        counts = defaultdict(int)
        for _, g in history:
            counts[g] += 1
        repeated = {g for g, n in counts.items() if n >= 2}
        if not repeated:
            continue
        erased = {"person": [], "random": []}
        for seed in range(seeds):
            person, random = matched_histories(history, np.random.default_rng([origin, seed]))
            for arm, past in (("person", person), ("random", random)):
                left = {g for _, g in past}
                erased[arm].append(len(repeated - left) / len(repeated))
        yield dict(domain=domain, origin=origin, repeated=len(repeated), events=len(history),
                   erased_person=np.mean(erased["person"]), erased_random=np.mean(erased["random"]),
                   exposure=np.mean(erased["person"]) - np.mean(erased["random"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=["enron", "dblp", "eu"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = list(exposure_rows(args.domain, args.directory))
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
