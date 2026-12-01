import sys, pickle, numpy as np
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "kernels", "e3"))
import ours_lfrag as OL, ours_frag as OF
P = pickle.load(open(sys.argv[1], "rb"))
P = [p for p in P if p["sc"][p["truth"]] is not None]
KEYS = ["of_old", "of_new", "of_dec", "frb"]
for p in P:
    n = len(p["cands"]); X = {}
    for k in KEYS:
        v = np.array([s[k] if s is not None else np.nan for s in p["sc"]]); X[k] = np.where(np.isnan(v), np.nanmin(v) - 1, v)
    F = np.array([s["lfF"] if s is not None else np.zeros(25) for s in p["sc"]]); X["F"] = F
    X["lf"] = F @ OL.W
    p["X"] = X
def rr(sc, t):
    return 1.0 / (1 + (sc > sc[t]).sum() + 0.5 * ((sc == sc[t]).sum() - 1))
def top1(sc, t):
    if (sc > sc[t]).any(): return 0.0
    return 1.0 / (sc == sc[t]).sum()
def z(x):
    s = x.std(); return (x - x.mean()) / s if s > 0 else np.zeros_like(x)
# lfrag refit on e180_tr (disjoint molecules), listwise softmax T=0.1, L2 0.01 to base credits (as eval/lfrag/learn.py)
tr = [p for p in P if p["set"] == "e180_tr"]
w0 = np.zeros(25); w0[:6] = 1; w0[6:12] = 0.6; w = w0.copy()
for _ in range(400):
    g = np.zeros(25)
    for p in tr:
        F = p["X"]["F"]; s = F @ w; s -= s.max(); q = np.exp(s * 10); q /= q.sum(); g += 10 * (F[p["truth"]] - q @ F)
    w += 0.5 * (g / len(tr) - 0.01 * (w - w0))
for p in P:
    p["X"]["lfr"] = p["X"]["F"] @ w
rng = np.random.RandomState(0)
B = 2000
def boot(d):
    d = np.asarray(d); idx = rng.randint(0, len(d), (B, len(d))); m = d[idx].mean(1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)
for setn in ("e180_tr", "e180_ev", "np_ev"):
    S = [p for p in P if p["set"] == setn]
    nc = np.mean([len(p["cands"]) for p in S])
    print(f"\n=== {setn}: {len(S)} molecules, mean list {nc:.1f} (truth + up to 24 pool structures within 10 ppm), random MRR {np.mean([np.mean(1/np.arange(1,len(p['cands'])+1)) for p in S]):.3f}")
    R = {}
    for k in KEYS + ["lf", "lfr"]:
        R[k] = (np.array([rr(p["X"][k], p["truth"]) for p in S]), np.array([top1(p["X"][k], p["truth"]) for p in S]))
        print(f"  alone {k:7s} MRR {R[k][0].mean():.3f}  top1 {R[k][1].mean():.3f}")
    for a, b in (("of_new", "of_old"), ("of_dec", "of_old"), ("lf", "of_new"), ("lfr", "of_new"), ("frb", "of_new")):
        m, lo, hi = boot(R[a][0] - R[b][0]); m1, lo1, hi1 = boot(R[a][1] - R[b][1])
        print(f"  {a}-{b}: dMRR {m:+.3f} [{lo:+.3f},{hi:+.3f}]  dtop1 {m1:+.3f} [{lo1:+.3f},{hi1:+.3f}]")
    for base in ("lf", "lfr"):
        for of in ("of_new", "of_dec", "of_old"):
            for lam in (0.25, 0.5, 1.0):
                c = [(rr(z(p["X"][base]) + lam * z(p["X"][of]), p["truth"]), top1(z(p["X"][base]) + lam * z(p["X"][of]), p["truth"])) for p in S]
                c = np.array(c)
                m, lo, hi = boot(c[:, 0] - R[base][0]); m1, lo1, hi1 = boot(c[:, 1] - R[base][1])
                print(f"  {base}+{lam}*{of}: MRR {c[:,0].mean():.3f} d {m:+.3f} [{lo:+.3f},{hi:+.3f}]  top1 {c[:,1].mean():.3f} d {m1:+.3f} [{lo1:+.3f},{hi1:+.3f}]")
    # production-like: prior (synthetic), stage A = z(prior)+0.5 z(lf) (base frag gap with ours_lfrag), stage B = fgap 0.5 on rank A
    for s_ in (1.5, 3.0):
        rows = {k: [] for k in ("prior", "A", "B_new", "B_dec", "B_old", "Anew")}
        for p in S:
            t = p["truth"]; n = len(p["cands"]); acc = {k: [] for k in rows}
            for r in range(20):
                pr = rng.randn(n); pr[t] += s_
                acc["prior"].append((rr(pr, t), top1(pr, t)))
                A = z(pr) + 0.5 * z(p["X"]["lf"])
                acc["A"].append((rr(A, t), top1(A, t)))
                An = z(pr) + 0.5 * z(p["X"]["of_new"]); acc["Anew"].append((rr(An, t), top1(An, t)))
                oA = np.argsort(-A, kind="stable"); rankA = np.empty(n); rankA[oA] = np.arange(1, n + 1)
                for kk, of in (("B_new", "of_new"), ("B_dec", "of_dec"), ("B_old", "of_old")):
                    Bs = z(-np.log(rankA)) + 0.5 * z(p["X"][of])
                    acc[kk].append((rr(Bs, t), top1(Bs, t)))
            for k in rows:
                rows[k].append(np.mean(acc[k], 0))
        rows = {k: np.array(v) for k, v in rows.items()}
        print(f"  [prior strength {s_}] prior MRR {rows['prior'][:,0].mean():.3f} top1 {rows['prior'][:,1].mean():.3f} | A=prior+0.5lf MRR {rows['A'][:,0].mean():.3f} top1 {rows['A'][:,1].mean():.3f} | prior+0.5of_new MRR {rows['Anew'][:,0].mean():.3f}")
        for kk in ("B_new", "B_dec", "B_old", "Anew"):
            m, lo, hi = boot(rows[kk][:, 0] - rows["A"][:, 0]); m1, lo1, hi1 = boot(rows[kk][:, 1] - rows["A"][:, 1])
            print(f"    {kk} - A: dMRR {m:+.4f} [{lo:+.4f},{hi:+.4f}]  dtop1 {m1:+.4f} [{lo1:+.4f},{hi1:+.4f}]")
print("\nlfr weights", np.round(w, 2))
