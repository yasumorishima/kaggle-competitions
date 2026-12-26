# within-family conditional-logit re-weighting of the stack's own components (few parameters, fit on train folds, OOF)
import os, runpy, numpy as np
from scipy.optimize import minimize
B = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "base13.py"))
C = runpy.run_path(os.path.join(os.environ["R"], "tools/gap1219/cur.py"))
cls,y,N,K,fold,z = B["cls"],B["y"],B["N"],B["K"],B["fold"],B["z"]; cl=list(cls)
comps = {"L0": C["L0"], "H": C["H"], "P18": C["P18"], "A18": z(B["A18"]), "Rb": B["Rb"], "Z4": C["Z4"], "Z17": C["Z17"]}
F = os.environ["S"] + "/tasks/ntl14/feat"
for fn, v in B["FAM"].items():
    ii = [cl.index(q) for q in v]; m = np.isin(y, ii); yy = np.array([ii.index(t) if t in ii else -1 for t in y])
    X = np.stack([c[:, ii] - c[:, ii].mean(1, keepdims=True) for c in comps.values()], -1)   # N x |fam| x J
    extra = [f"{F}/{fn}_all.npy"] if os.path.exists(f"{F}/{fn}_all.npy") else []
    for e in extra:
        a = np.load(e).astype(float); X = np.concatenate([X, (a - a.mean(1, keepdims=True))[..., None]], -1)
    J = X.shape[-1]; O = np.zeros((N, len(ii)))
    def nll(b, Xs, ys, lam=1.0):
        s = Xs @ b[:J] + np.r_[0, b[J:]]; s = s - s.max(1, keepdims=True); lp = s - np.log(np.exp(s).sum(1, keepdims=True))
        return -lp[np.arange(len(ys)), ys].mean() + lam * 1e-3 * (b ** 2).sum()
    for k in range(5):
        a = m & (fold != k); b0 = np.zeros(J + len(ii) - 1)
        r = minimize(nll, b0, args=(X[a], yy[a]), method="L-BFGS-B"); O[fold == k] = X[fold == k] @ r.x[:J] + np.r_[0, r.x[J:]]
        if k == 0: print(fn, "betas", dict(zip(list(comps) + ["tfidf"] * len(extra), np.round(r.x[:J], 3))), "bias", np.round(r.x[J:], 2))
    pr = O.argmax(1); print(fn, "inside alone", round(np.mean([np.mean(pr[yy == i] == i) for i in range(len(ii))]), 4))
    np.save(f"{F}/{fn}_cl.npy", O.astype(np.float32))
