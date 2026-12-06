"""Size-controlled test of the member-activity signal. See PREREGISTRATION_CONTROL.md."""
import json
import sys
from pathlib import Path

import numpy as np

import survival as s

SIZE, HIST, ACT = [0], [0, 1, 2, 3], [0, 4, 5]
STRATA = [(3, 3), (4, 4), (5, 5), (6, 8)]


def strat_auc(y, p, size):
    vals = []
    for lo, hi in STRATA:
        m = (size >= lo) & (size <= hi)
        if m.sum() >= 50 and len(np.unique(y[m])) == 2:
            vals.append(s.auc(y[m], p[m]))
    return np.mean(vals) if vals else np.nan


root = Path(sys.argv[1])
out = {}
for name, (folder, rule) in s.DATASETS.items():
    k, X, y = s.build(name, root / folder, rule)
    rows = []
    for o in sorted(set(k[k >= s.ORIGIN0])):
        tr, te = k < o, k == o
        if len(np.unique(y[tr])) < 2 or te.sum() < 50:
            continue
        Xt, yt = s.cap(X[tr], y[tr], np.random.default_rng(s.SEED))
        size_te = X[te][:, 0]
        full = s.fit_rich(Xt, yt)
        pf = full.predict_proba(X[te])[:, 1]
        r = dict(origin=int(o), full=strat_auc(y[te], pf, size_te))
        for label, cols in (("history", HIST), ("activity", ACT)):
            m = s.fit_rich(Xt[:, cols], yt)
            r[label] = strat_auc(y[te], m.predict_proba(X[te][:, cols])[:, 1], size_te)
        # secondary: permute activity ranks within size strata in the test window
        rng = np.random.default_rng(o)
        Xp = X[te].copy()
        for lo, hi in STRATA:
            idx = np.where((size_te >= lo) & (size_te <= hi))[0]
            perm = rng.permutation(idx)
            Xp[idx, 4], Xp[idx, 5] = X[te][perm, 4], X[te][perm, 5]
        r["full_perm_activity"] = strat_auc(y[te], full.predict_proba(Xp)[:, 1], size_te)
        rows.append(r)
    d = [r["activity"] - r["history"] for r in rows if not np.isnan(r["activity"] - r["history"])]
    f = [r["full"] for r in rows if not np.isnan(r["full"])]
    pm = [r["full"] - r["full_perm_activity"] for r in rows if not np.isnan(r["full"] - r["full_perm_activity"])]
    out[name] = dict(origins=len(rows), full=float(np.mean(f)), history=float(np.nanmean([r["history"] for r in rows])),
                     activity=float(np.nanmean([r["activity"] for r in rows])),
                     act_minus_hist=float(np.mean(d)), ci=s.block_ci(d), perm_drop=float(np.mean(pm)), per_origin=rows)
    o = out[name]
    print(f"{name}: within-size AUROC full {o['full']:.3f} history {o['history']:.3f} activity {o['activity']:.3f}; "
          f"act-hist {o['act_minus_hist']:+.3f} [{o['ci'][0]:+.3f},{o['ci'][1]:+.3f}]; permute-activity drop {o['perm_drop']:+.3f}", flush=True)
json.dump(out, open("results/control.json", "w"), indent=1)
