"""Suggest a third coauthor from the recent networks of two collaborators."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from experiment import load


def index(papers, year):
    neighbors = defaultdict(Counter)
    previous = set()
    for date, items in papers.items():
        if date >= year:
            continue
        for paper in items:
            previous.update(combinations(paper, 3))
            if date >= year - 5:
                for a, b in combinations(paper, 2):
                    neighbors[a][b] += 1
                    neighbors[b][a] += 1
    return neighbors, previous


def rank(a, b, neighbors, previous):
    if b not in neighbors.get(a, {}):
        return []
    rows = []
    for c in neighbors[a].keys() | neighbors[b].keys():
        if c in (a, b) or tuple(sorted((a, b, c))) in previous:
            continue
        x, y = neighbors[a][c], neighbors[b][c]
        rows.append((c, x, y))
    # Prefer people linked to both authors, then stronger publication histories.
    return sorted(rows, key=lambda r: (-min(r[1:]), -sum(r[1:]), r[0]))


def evaluate(papers, year):
    neighbors, previous = index(papers, year)
    future = {t for d in (year, year+1) for p in papers[d] for t in combinations(p, 3)}
    eligible = possible = ranked_hits = simple_hits = 0
    for a, links in neighbors.items():
        for b in links:
            if a >= b:
                continue
            rows = rank(a, b, neighbors, previous)
            if len(rows) <= 5:
                continue
            eligible += 1
            positive = {c for c, _, _ in rows if tuple(sorted((a,b,c))) in future}
            if positive:
                possible += 1
                simple = sorted(rows, key=lambda r: (-sum(r[1:]), r[0]))
                simple_hits += any(c in positive for c, _, _ in simple[:5])
                ranked_hits += any(c in positive for c, _, _ in rows[:5])
    print(year, eligible, possible, simple_hits, ranked_hits, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--pair", type=int, nargs=2, metavar=("AUTHOR_A", "AUTHOR_B"))
    parser.add_argument("--year", type=int, choices=range(1990, 1997), default=1996)
    args = parser.parse_args()
    data = load(args.directory)
    if args.pair:
        print("candidate_id papers_with_A papers_with_B")
        for row in rank(*args.pair, *index(data, args.year))[:5]:
            print(*row)
    else:
        print("year eligible_pairs pairs_with_candidate_on_future_paper total_count_hits shared_ties_hits")
        for origin in range(1990, 1997, 2):
            evaluate(data, origin)
