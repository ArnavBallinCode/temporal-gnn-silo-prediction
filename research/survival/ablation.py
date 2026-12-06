"""Exploratory (not pre-registered): drop one feature at a time from the Rich model."""
import sys
from pathlib import Path

import numpy as np

import survival as s

root = Path(sys.argv[1])
print("dataset " + " ".join(f"-{f}" for f in s.FEATURES) + "  full")
for name, (folder, rule) in s.DATASETS.items():
    k, X, y = s.build(name, root / folder, rule)
    origins = [o for o in sorted(set(k[k >= s.ORIGIN0]))][-8:]
    rng = np.random.default_rng(s.SEED)

    def score(cols):
        vals = []
        for o in origins:
            tr, te = k < o, k == o
            if len(np.unique(y[tr])) < 2 or te.sum() < 20:
                continue
            Xt, yt = s.cap(X[tr][:, cols], y[tr], np.random.default_rng(s.SEED))
            vals.append(s.auc(y[te], s.fit_rich(Xt, yt).predict_proba(X[te][:, cols])[:, 1]))
        return np.nanmean(vals)

    full = score(list(range(len(s.FEATURES))))
    drops = [score([c for c in range(len(s.FEATURES)) if c != j]) - full for j in range(len(s.FEATURES))]
    print(name, " ".join(f"{d:+.3f}" for d in drops), f"{full:.3f}", flush=True)
