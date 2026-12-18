"""Offline comparison of analog-edit insertion rules on b5x2_val_dump.pkl (never reads competition code).

    python3 -I val_rules.py b5x2_val_dump.pkl [out.json]

Molecules are split in two halves per class (seed 0): the setting with the best MRR@25 on the exploration half is
chosen (ties: smaller K, then higher P), then checked on the confirmation half against b5x's rule (K 1, P 0.10,
TAU 0.95), paired, with a bootstrap 95% interval. Every setting tried is counted and listed.
"""
import itertools
import json
import pickle
import sys

import numpy as np

R1, R1LIB = 0.5, 0.7   # b5x's rank-1 rule, unchanged
TAUS, KS, PS = (0.95, 0.90, 0.85), (1, 2, 3, 5, 8), (0.03, 0.05, 0.10, 0.20, 0.30)


def apply(l, prods, lm, P, K):
    sel = []
    for k, p in prods:
        if p < P or len(sel) >= K:
            break
        if k not in l and k not in [s for s, _ in sel]:
            sel.append((k, p))
    if not sel or not l:
        return l
    if sel[0][1] >= R1 and lm < R1LIB:
        return ([sel[0][0], l[0]] + [s for s, _ in sel[1:]] + l[1:])[:25]
    return ([l[0]] + [s for s, _ in sel] + l[1:])[:25]


def rr(l, k):
    return 1.0 / (l.index(k) + 1) if k in l[:25] else 0.0


def scores(d, mols, tau, K, P):
    tab = d["tabs"][tau]
    out = []
    for m in mols:
        k = d["truth"][m][0]
        l = d["F"][m]
        if m in tab and K > 0:
            l = apply(l, tab[m][0], tab[m][1], P, K)
        out.append(rr(l, k))
    return np.array(out)


def boot(x, n=4000, seed=1):
    rs = np.random.RandomState(seed)
    b = [x[rs.randint(len(x), size=len(x))].mean() for _ in range(n)]
    return [round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]


def main():
    d = pickle.load(open(sys.argv[1], "rb"))
    mols = sorted(d["truth"])
    rs = np.random.RandomState(0)
    explore, confirm = [], []
    for cls in sorted({d["truth"][m][1] for m in mols}):
        g = [m for m in mols if d["truth"][m][1] == cls]
        g = [g[i] for i in rs.permutation(len(g))]
        explore += g[: len(g) // 2]
        confirm += g[len(g) // 2:]
    ref = (0.95, 1, 0.10)
    grid = list(itertools.product(TAUS, KS, PS))
    res = []
    for tau, K, P in grid:
        res.append(dict(tau=tau, K=K, P=P, explore=float(scores(d, explore, tau, K, P).mean()),
                        confirm=float(scores(d, confirm, tau, K, P).mean())))
    best = max(res, key=lambda r: (round(r["explore"], 6), -r["K"], r["P"]))
    out = {"settings_tried": len(grid), "grid": dict(tau=TAUS, K=KS, P=PS), "split": [len(explore), len(confirm)],
           "best_on_explore": best}
    noae_e, noae_c = scores(d, explore, 0.95, 0, 1.0), scores(d, confirm, 0.95, 0, 1.0)
    out["F_only"] = dict(explore=float(noae_e.mean()), confirm=float(noae_c.mean()))
    for name, part in (("confirm", confirm), ("explore", explore), ("all", mols)):
        a = scores(d, part, best["tau"], best["K"], best["P"])
        b = scores(d, part, *ref)
        dd = a - b
        o = dict(n=len(part), b5x=round(float(b.mean()), 4), b5x2=round(float(a.mean()), 4), diff=round(float(dd.mean()), 4),
                 ci95=boot(dd), up=int((dd > 0).sum()), down=int((dd < 0).sum()))
        for cls in sorted({d["truth"][m][1] for m in part}):
            idx = np.array([d["truth"][m][1] == cls for m in part])
            o[cls] = dict(n=int(idx.sum()), diff=round(float(dd[idx].mean()), 4), up=int((dd[idx] > 0).sum()),
                          down=int((dd[idx] < 0).sum()))
        out[name] = o
    out["table"] = sorted(res, key=lambda r: -r["explore"])
    gated = {t: len(v) for t, v in d["tabs"].items()}
    out["gated_molecules"] = gated
    s = json.dumps(out, indent=1)
    if len(sys.argv) > 2:
        open(sys.argv[2], "w").write(s)
    print(json.dumps({k: v for k, v in out.items() if k != "table"}, indent=1))
    for r in out["table"][:12]:
        print(r)


if __name__ == "__main__":
    main()
