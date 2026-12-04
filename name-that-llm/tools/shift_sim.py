# Why the per-prompt assignment lost on LB (ntl0-assign 0.366 vs ntl0-argmax 0.424), and which post-processing survives a
# test whose class mix is unequal and whose prompt groups need not hold one passage per model.
# usage: python3 -I shift_sim.py <train.csv> <oof dir> [reps]
# Test-like draws from our real OOF (kernels/tpu_oof, BA 0.455): bootstrap prompts; per-model keep rate q_k (lognormal,
# sigma s, max 1) -> unequal mix; r prompts merged into one "pseudo prompt" (r>1: a model can appear r times in a group),
# split at random into chunks of <=18 (what a capped clustering returns). Each variant is scored paired against argmax
# on the same draw; mean and 2.5/97.5 percentiles over draws.
import sys, json, numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
tr = pd.read_csv(sys.argv[1]); D = sys.argv[2]; REPS = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 200
meta = json.load(open(f"{D}/oof_meta.json")); ids = pd.read_csv(f"{D}/oof_ids.csv")
assert (ids.id.values == tr.id.values).all()
cls = np.array(meta["classes"]); y = np.searchsorted(cls, tr.model.values)
L = np.load(f"{D}/oof_logp.npy").astype(np.float64); L -= np.logaddexp.reduce(L, 1, keepdims=True)
P0 = np.exp(L); K = 18
pid = pd.factorize(tr.prompt_id)[0]; NP = pid.max() + 1; rows_of = [np.nonzero(pid == p)[0] for p in range(NP)]

def ba(pred, yy):
    return np.mean([np.mean(pred[yy == k] == k) for k in range(K) if (yy == k).any()])

def sinkhorn_pub(P, w=0.30, rho=0.35, prior=None):         # the 0.730 stack's decide_scores (infer.py), train prior uniform
    Q = P.copy(); marg = np.clip(P.mean(0), 1e-6, None); marg /= marg.sum()
    prior = np.full(K, 1 / K) if prior is None else prior
    t = np.clip((1 - rho) * marg + rho * prior, 1e-6, None); t /= t.sum()
    for _ in range(100):
        Q *= (len(Q) * t[None]) / np.clip(Q.sum(0, keepdims=True), 1e-12, None); Q /= np.clip(Q.sum(1, keepdims=True), 1e-12, None)
    return (1 - w) * np.log(P + 1e-12) + w * np.log(Q + 1e-12)

def em_prior(P, it=200):                                   # MLLS / Saerens EM: test prior under a train-uniform posterior
    pi = np.full(K, 1 / K)
    for _ in range(it):
        Q = P * (pi * K)[None]; Q /= Q.sum(1, keepdims=True); pi = Q.mean(0)
    return pi

def soft_dedup(L, G, lam, cap=4):                          # min-cost: k-th copy of a model in a group costs (k-1)*lam
    new = L.argmax(1).copy()
    for g in np.unique(G):
        ii = np.nonzero(G == g)[0]
        if len(ii) < 2: continue
        C = np.concatenate([-L[ii] + j * lam for j in range(cap)], 1)
        r, c = linear_sum_assignment(C); new[ii[r]] = c % K
    return new

def draw(rng, s, r):
    pr = rng.integers(0, NP, NP)                           # bootstrap prompts
    q = np.exp(rng.normal(0, s, K)); q /= q.max() if s > 0 else 1
    idx, grp, g = [], [], 0
    for b in range(0, NP, r):
        rows = np.concatenate([rows_of[p] for p in pr[b:b + r]])
        rows = rows[rng.random(len(rows)) < q[y[rows]]]
        rng.shuffle(rows)
        for c in range(0, len(rows), 18):
            ch = rows[c:c + 18]; idx.append(ch); grp.append(np.full(len(ch), g)); g += 1
    return np.concatenate(idx), np.concatenate(grp), q

VARS = ["hungarian", "dedup_l1", "dedup_l3", "sk_pub", "sk_uniform_full", "sk_em_target", "em_div"]
def run(s, r, reps, seed=0):
    rng = np.random.default_rng(seed); out = {v: [] for v in VARS}; base = []; gini = []
    for _ in range(reps):
        idx, G, q = draw(rng, s, r); yy = y[idx]; Ls = L[idx]; Ps = P0[idx]
        a0 = ba(Ls.argmax(1), yy); base.append(a0)
        cnt = np.bincount(yy, minlength=K); gini.append(cnt.max() / max(cnt.min(), 1))
        p = {}
        p["hungarian"] = soft_dedup(Ls, G, 1e3, 1)
        p["dedup_l1"] = soft_dedup(Ls, G, 1.0); p["dedup_l3"] = soft_dedup(Ls, G, 3.0)
        p["sk_pub"] = sinkhorn_pub(Ps).argmax(1)
        p["sk_uniform_full"] = sinkhorn_pub(Ps, 1.0, 1.0).argmax(1)
        pi = em_prior(Ps)
        Sq = sinkhorn_pub(Ps, 1.0, 1.0, prior=pi)           # Sinkhorn towards the EM prior instead of the uniform one
        p["sk_em_target"] = ((1 - .3) * np.log(Ps + 1e-12) + .3 * (Sq - np.log(pi)[None])).argmax(1)
        p["em_div"] = (np.log(Ps + 1e-12) + 0.3 * (np.log(1 / K) - np.log(pi))[None]).argmax(1)   # BA rule: undo the estimated shift
        for v in VARS: out[v].append(ba(p[v], yy) - a0)
    res = {v: (np.mean(x), *np.percentile(x, [2.5, 97.5])) for v, x in out.items()}
    return np.mean(base), np.median(gini), res

if __name__ == "__main__":
    rows = []
    for s in (0.0, 0.5, 1.0):
        for r in (1, 2, 3):
            b, gi, res = run(s, r, REPS)
            for v, (m, lo, hi) in res.items():
                rows.append(dict(sigma=s, merge=r, argmaxBA=round(b, 3), maxmin=round(gi, 1), variant=v, d=round(m, 4), lo=round(lo, 4), hi=round(hi, 4)))
            print(s, r, "done", flush=True)
    R = pd.DataFrame(rows); pd.set_option("display.width", 200); print(R.to_string(index=False))
