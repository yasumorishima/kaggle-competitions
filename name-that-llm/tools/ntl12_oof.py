# ntl12 step (3) (kaggle-notes #26): our OWN exact-model likelihood reader (kernels/ntl12/ours_glmflash.py reader_X /
# reader_fit_predict, the same code as the submission) on the train rows scored by yasunorim/ntl12-flash-train and
# yasunorim/ntl12-glm53-train, added to the current best (ntl10-qlr4, LB 0.555) on the prompt-grouped OOF (5 folds).
# Weight chosen on half of the prompts and confirmed on the other half; prompt bootstrap CI; random-feature no-op control
# with the same number of columns; per-class recall of the triangle.
#   python3 -I ntl12_oof.py FLASH_LIK_DIR GLM53_LIK_DIR|- OUT_JSON      (env S, R as tools/gap1219/cur.py)
import sys, json, os, runpy, importlib.util
import numpy as np
FD, GD, OUT = sys.argv[1:4]
C = runpy.run_path(os.path.join(os.environ["R"], "tools/gap1219/cur.py"))
tr, cls, y, g, N, K = C["tr"], C["cls"], C["y"], C["g"], C["N"], C["K"]
base, Z4, fam, ba, boot, halves = C["base"], C["Z4"], C["fam"], C["ba"], C["boot"], C["halves"]
sp = importlib.util.spec_from_file_location("og", os.path.join(os.environ["R"], "kernels/ntl12/ours_glmflash.py"))
OG = importlib.util.module_from_spec(sp); sp.loader.exec_module(OG)
def load(d, tag):
    r = json.load(open(f"{d}/report.json")); assert r["ids"] == tr.id.tolist() and r["tag"] == tag
    o = list(r["orders"])[0]; return np.load(f"{d}/{tag}_o{o}.npz")["F"], r
Ff, rf = load(FD, "flash"); Fg, rg = (None, None) if GD == "-" else load(GD, "glm53")
up = np.unique(g); fo = {p: i % 5 for i, p in enumerate(np.random.RandomState(11).permutation(up))}; fold = np.array([fo[p] for p in g])
def reader(X):
    D = np.zeros((N, K))
    for f in range(5):
        a = fold != f; D[~a] = OG.reader_fit_predict(X[a], y[a], X[~a], K, C=0.1)
    return D
V = {"flash": OG.reader_X(Ff)}
if Fg is not None: V["both"] = OG.reader_X(Ff, Fg); V["glm53"] = OG.reader_X(Fg)
V["random"] = np.random.RandomState(0).randn(N, max(v.shape[1] for v in V.values()))
R = {k: reader(X) for k, X in V.items()}
cur = base + 8.0 * Z4; pb = fam(cur).argmax(1)
res = {"cur_best": round(ba(pb), 4), "alone": {k: round(ba(M.argmax(1)), 4) for k, M in R.items()},
       "nan_rows": {"flash": int(np.isnan(Ff[:, 1]).sum()), "glm53": None if Fg is None else int(np.isnan(Fg[:, 1]).sum())}}
W = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
cache = {(k, w): fam(cur + w * M).argmax(1) for k, M in R.items() for w in W}
for k in R:
    full = {w: ba(cache[(k, w)]) - ba(pb) for w in W}; bw = max(full, key=full.get); pn = cache[(k, bw)]; hv = {}
    for h in (0, 1):
        sel = np.where(np.isin(g, halves[h]))[0]; oth = np.where(~np.isin(g, halves[h]))[0]
        sc = {w: ba(cache[(k, w)], sel) - ba(pb, sel) for w in W}; ww = max(sc, key=sc.get)
        hv[f"half{h}"] = dict(w=ww, chosen=round(sc[ww], 4), confirm=round(ba(cache[(k, ww)], oth) - ba(pb, oth), 4))
    rec = {c: [round(float(np.mean(pb[y == j] == j)), 3), round(float(np.mean(pn[y == j] == j)), 3)] for j, c in enumerate(cls)}
    res[k] = dict(grid={w: round(v, 4) for w, v in full.items()}, best_w=bw, gain=round(full[bw], 4), ci=boot(pn, pb), **hv,
                  triangle={c: rec[c] for c in ("glm-5.3", "glm-5.3-flash", "claude-fable-5")},
                  up=[c for c, (a, b) in rec.items() if b - a >= 0.03], down=[c for c, (a, b) in rec.items() if a - b >= 0.03])
print(json.dumps(res, indent=1)); json.dump(res, open(OUT, "w"), indent=1)
