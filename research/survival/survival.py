"""Does the same small feature set predict small-group survival in every dataset?

See PREREGISTRATION.md. Usage: python survival.py DATA_ROOT OUTPUT_DIR
DATA_ROOT holds enron/, eu/, congress/, mathsx/, askubuntu/, dblp/ (Cornell archives).
"""
import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations, islice
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

DATASETS = {  # name -> (folder, window rule)
    "enron": ("enron", ("fixed", 30 * 86400000, 44)),
    "eu": ("eu", ("fixed", 30 * 86400, 18)),
    "congress": ("congress", ("bins", 30)),
    "mathsx": ("mathsx", ("bins", 30)),
    "askubuntu": ("askubuntu", ("bins", 30)),
    "dblp": ("dblp", ("years", 1975, 1998)),
}
FEATURES = ["size", "log_age", "log_count", "log_lag", "act_rank", "act_prev_rank", "frac_prev", "pair_hist"]
ORIGIN0, CAP, SEED = 10, 100_000, 7


def read_events(folder):
    f = next(Path(folder).glob("*-nverts.txt")).name.removesuffix("-nverts.txt")
    base = Path(folder) / f
    out = []
    with open(f"{base}-times.txt") as t, open(f"{base}-nverts.txt") as n, open(f"{base}-simplices.txt") as s:
        for time, size in zip(t, n, strict=True):
            m = tuple(sorted(set(map(int, islice(s, int(size))))))
            if 3 <= len(m) <= 8:
                out.append((int(time), m))
    return out


def window_counts(events, rule):
    events.sort()
    t0 = events[0][0]
    if rule[0] == "fixed":
        idx = lambda t: (t - t0) // rule[1]
        keep = lambda w: w < rule[2]
    elif rule[0] == "bins":
        width = (events[-1][0] - t0) / rule[1] + 1e-9
        idx = lambda t: int((t - t0) / width)
        keep = lambda w: True
    else:
        idx = lambda t: t - rule[1]
        keep = lambda w: 0 <= w <= rule[2] - rule[1]
    windows = defaultdict(Counter)
    for t, g in events:
        w = int(idx(t))
        if keep(w):
            windows[w][g] += 1
    return windows


def matches(prev, cur):
    """For each group h in cur, all g in prev with Jaccard >= .5 (via rarest-members candidate search)."""
    by_node = defaultdict(list)
    for g in prev:
        for v in g:
            by_node[v].append(g)
    sets = {}
    found = {}
    for h in cur:
        hs = set(h)
        need = len(h) - (len(h) + 1) // 2 + 1
        probe = sorted(h, key=lambda v: len(by_node.get(v, ())))[:need]
        cand = {g for v in probe for g in by_node.get(v, ())}
        best = []
        for g in cand:
            gs = sets.setdefault(g, set(g))
            if len(gs & hs) / len(gs | hs) >= 0.5:
                best.append((len(gs & hs) / len(gs | hs), g))
        if best:
            found[h] = best
    return found


def build(name, folder, rule):
    windows = window_counts(read_events(folder), rule)
    ks = sorted(windows)
    pair_hist = Counter()
    age_prev, rows = {}, []
    for k in ks:
        cur = windows[k]
        has_prev = (k - 1) in windows
        has_next = (k + 1) in windows
        found = matches(windows[k - 1], cur) if has_prev else {}
        # survival label: g in k has a match in k+1 (symmetric relation)
        survived = set()
        if has_next:
            for h, lst in matches(cur, windows[k + 1]).items():
                survived.update(g for _, g in lst)
        # age and lag count from the best backward match
        age = {}
        back = {}
        if has_prev:
            for h, lst in found.items():
                back[h] = max(lst)[1]
        act = Counter()
        for g, c in cur.items():
            for v in g:
                act[v] += c
        act_prev = Counter()
        if has_prev:
            for g, c in windows[k - 1].items():
                for v in g:
                    act_prev[v] += c
        a_k = np.array([np.mean([act[v] for v in g]) for g in cur])
        a_p = np.array([np.mean([act_prev[v] for v in g]) for g in cur])
        rank = lambda x: (np.argsort(np.argsort(x)) + 0.5) / len(x)
        r_k, r_p = rank(a_k), rank(a_p)
        for i, g in enumerate(cur):
            m = back.get(g)
            age[g] = (age_prev.get(m, 0) + 1) if m is not None else 0
            lag_c = windows[k - 1][m] if m is not None else 0
            frac = np.mean([v in act_prev for v in g]) if has_prev else 0.0
            ph = np.mean([pair_hist[p] for p in combinations(g, 2)]) / max(k, 1)
            rows.append((k, [len(g), np.log1p(age[g]), np.log1p(cur[g]), np.log1p(lag_c), r_k[i], r_p[i], frac, ph],
                         int(g in survived) if has_next else -1))
        for g in cur:
            for p in combinations(g, 2):
                pair_hist[p] += 1
        age_prev = age
    k_arr = np.array([r[0] for r in rows])
    X = np.array([r[1] for r in rows], dtype=float)
    y = np.array([r[2] for r in rows])
    ok = y >= 0
    return k_arr[ok], X[ok], y[ok]


def cap(X, y, rng):
    if len(y) > CAP:
        i = rng.choice(len(y), CAP, replace=False)
        return X[i], y[i]
    return X, y


def fit_rich(X, y):
    return HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, early_stopping=False,
                                          random_state=17).fit(X, y)


def auc(y, p):
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan


def rolling(k, X, y, others=None):
    rng = np.random.default_rng(SEED)
    out = []
    for o in sorted(set(k[k >= ORIGIN0])):
        tr, te = k < o, k == o
        if len(np.unique(y[tr])) < 2 or te.sum() < 20:
            continue
        Xt, yt = cap(X[tr], y[tr], rng)
        base = yt.mean()
        haz = LogisticRegression(max_iter=1000).fit(Xt[:, [1, 2]], yt)
        rich = fit_rich(Xt, yt)
        row = dict(origin=int(o), n=int(te.sum()), pos=float(y[te].mean()),
                   auc_haz=auc(y[te], haz.predict_proba(X[te][:, [1, 2]])[:, 1]),
                   auc_rich=auc(y[te], rich.predict_proba(X[te])[:, 1]),
                   brier_base=brier_score_loss(y[te], np.full(te.sum(), base)),
                   brier_haz=brier_score_loss(y[te], haz.predict_proba(X[te][:, [1, 2]])[:, 1]),
                   brier_rich=brier_score_loss(y[te], rich.predict_proba(X[te])[:, 1]))
        if others is not None:
            row["auc_transfer"] = auc(y[te], others[2].predict_proba(X[te])[:, 1])
        out.append(row)
    return out


def block_ci(d, block=3, B=2000, seed=0):
    d = np.asarray(d)
    rng = np.random.default_rng(seed)
    n = len(d)
    starts = rng.integers(0, n, (B, -(-n // block)))
    idx = (starts[:, :, None] + np.arange(block)) % n
    means = d[idx.reshape(B, -1)[:, :n]].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    data = {}
    for name, (folder, rule) in DATASETS.items():
        data[name] = build(name, a.root / folder, rule)
        k, X, y = data[name]
        print(name, "rows", len(y), "windows", len(set(k)), "survival rate", round(float(y.mean()), 3), flush=True)
    results = {}
    rng = np.random.default_rng(SEED)
    for name, (k, X, y) in data.items():
        pool = [(data[o][1], data[o][2]) for o in data if o != name]
        Xp, yp = cap(np.vstack([p[0] for p in pool]), np.concatenate([p[1] for p in pool]), rng)
        transfer = fit_rich(Xp, yp)
        rows = rolling(k, X, y, (None, None, transfer))
        d1 = [r["auc_rich"] - r["auc_haz"] for r in rows if not np.isnan(r["auc_rich"] - r["auc_haz"])]
        d2 = [r["auc_transfer"] - r["auc_rich"] for r in rows if not np.isnan(r["auc_transfer"] - r["auc_rich"])]
        m = lambda key: float(np.nanmean([r[key] for r in rows]))
        results[name] = dict(
            origins=len(rows), survival_rate=float(y.mean()),
            auc_haz=m("auc_haz"), auc_rich=m("auc_rich"), auc_transfer=m("auc_transfer"),
            brier_base=m("brier_base"), brier_haz=m("brier_haz"), brier_rich=m("brier_rich"),
            rich_minus_haz=float(np.mean(d1)), rich_minus_haz_ci=block_ci(d1),
            transfer_minus_rich=float(np.mean(d2)), per_origin=rows)
        r = results[name]
        print(f"{name}: AUROC haz {r['auc_haz']:.3f} rich {r['auc_rich']:.3f} transfer {r['auc_transfer']:.3f}; "
              f"rich-haz {r['rich_minus_haz']:+.3f} CI {r['rich_minus_haz_ci'][0]:+.3f},{r['rich_minus_haz_ci'][1]:+.3f}; "
              f"Brier base {r['brier_base']:.4f} haz {r['brier_haz']:.4f} rich {r['brier_rich']:.4f}", flush=True)
    json.dump(results, open(a.out / "results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
