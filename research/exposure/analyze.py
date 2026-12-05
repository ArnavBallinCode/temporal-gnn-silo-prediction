"""Join exposure with the per-origin Brier penalty and test the pre-registered predictions."""
import csv
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

SOURCES = {"enron": "research/group_coverage/enron.csv",
           "dblp": "research/group_coverage/dblp.csv",
           "eu": "research/exposure/eu_outcomes.csv"}


def penalties(path):
    cells = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(path)):
        cells[int(r["origin"])][r["arm"]].append(float(r["brier"]))
    return {o: np.mean(a["person"]) - np.mean(a["random"]) for o, a in cells.items()}


for domain, path in SOURCES.items():
    pen = penalties(path)
    exp = {int(r["origin"]): float(r["exposure"])
           for r in csv.DictReader(open(f"research/exposure/exposure_{domain}.csv"))}
    common = sorted(set(pen) & set(exp))
    e = [exp[o] for o in common]
    p = [pen[o] for o in common]
    rho, pv = spearmanr(e, p)
    print(f"{domain}: origins={len(common)} mean exposure={np.mean(e):.4f} "
          f"mean penalty={np.mean(p):+.5f} spearman={rho:+.2f} (p={pv:.3f})")
