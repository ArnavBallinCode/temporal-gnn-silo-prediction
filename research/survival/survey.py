"""Dataset survey: how often does a small group (3-8 people) reappear in the next window?

Reappearance means some group in the next window has Jaccard >= 0.5 with it.
"""
import sys
from collections import defaultdict
from itertools import islice
from pathlib import Path

import numpy as np


def load(directory):
    d = Path(directory)
    p = lambda s: next(d.glob(f"*-{s}.txt"))
    ev = []
    with p("times").open() as t, p("nverts").open() as n, p("simplices").open() as s:
        for time, size in zip(t, n, strict=True):
            m = tuple(sorted(set(map(int, islice(s, int(size))))))
            if 3 <= len(m) <= 8:
                ev.append((int(time), m))
    return ev


def survey(ev, windows):
    ev.sort()
    t0, t1 = ev[0][0], ev[-1][0]
    width = (t1 - t0) / windows + 1e-9
    bins = defaultdict(set)
    for t, g in ev:
        bins[int((t - t0) / width)].add(g)
    rates, sizes = [], []
    index = {}
    for k in sorted(bins):
        if k + 1 not in bins:
            continue
        nxt = bins[k + 1]
        by_node = defaultdict(list)
        for g in nxt:
            for v in g:
                by_node[v].append(g)
        hit = 0
        for g in bins[k]:
            s = set(g)
            cand = {h for v in g for h in by_node[v]}
            hit += any(len(s & set(h)) / len(s | set(h)) >= 0.5 for h in cand)
        rates.append(hit / len(bins[k]))
        sizes.append(len(bins[k]))
    return len(bins), np.mean(sizes), np.mean(rates)


if __name__ == "__main__":
    ev = load(sys.argv[1])
    print(sys.argv[1], "events(3-8):", len(ev), "people:", len({v for _, g in ev for v in g}))
    for w in (20, 40):
        n, g, r = survey(list(ev), w)
        print(f"  {w} windows -> nonempty {n}, mean groups/window {g:.0f}, next-window reappearance {r:.3f}")
