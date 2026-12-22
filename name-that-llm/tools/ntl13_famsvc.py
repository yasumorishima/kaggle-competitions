# ntl13 gate (CPU): inside-family TF-IDF readers fit on ALL pool rows, with and without rows near train prompts (leak check),
# added to ntl12 (weight 3.0) only among the members of the family. Half/half weight choice, prompt bootstrap, no-op control.
#   python3 -I ntl13_famsvc.py FLASH_DIR GLM53_DIR POOL OUT_JSON      (env S, R)
import sys, json, os, runpy, importlib.util, time
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from scipy.sparse import hstack
FD, GD, PP, OUT = sys.argv[1:5]; t0 = time.time()
C = runpy.run_path(os.path.join(os.environ["R"], "tools/gap1219/cur.py"))
tr, cls, y, g, N, K, base, Z4, fam, ba, boot, halves = (C[k] for k in "tr cls y g N K base Z4 fam ba boot halves".split())
sp = importlib.util.spec_from_file_location("og", os.path.join(os.environ["R"], "kernels/ntl12/ours_glmflash.py"))
OG = importlib.util.module_from_spec(sp); sp.loader.exec_module(OG)
def load(d, tag):
    r = json.load(open(f"{d}/report.json")); assert r["ids"] == tr.id.tolist(); return np.load(f"{d}/{tag}_o{list(r['orders'])[0]}.npz")["F"]
X = OG.reader_X(load(FD, "flash"), load(GD, "glm53"))
up = np.unique(g); fo = {p: i % 5 for i, p in enumerate(np.random.RandomState(11).permutation(up))}; fold = np.array([fo[p] for p in g])
M = np.zeros((N, K))
for f in range(5): M[fold == f] = OG.reader_fit_predict(X[fold != f], y[fold != f], X[fold == f], K, C=0.1)
new = base + 8.0 * Z4 + 3.0 * M; pn = fam(new).argmax(1); cls = list(cls)
P = pd.read_parquet(PP); near = (P.flag_near_train_prompt.fillna(False).astype(bool) | P.flag_train_prompt_regen.fillna(False).astype(bool)).values
print("near-train rows", int(near.sum()), "of", len(P), P[near].model.value_counts().to_dict(), "\nmax_sim_train_prompt q", P.max_sim_train_prompt.quantile([.5, .9, .99]).tolist(), flush=True)
FAM = {"gpt56": [c for c in cls if c.startswith("gpt-5")], "gemini_flash": [c for c in cls if c.startswith("gemini") and "flash" in c]}
def fitdec(rows, m):
    a = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=400000, sublinear_tf=True); b = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=5, max_features=300000, sublinear_tf=True)
    s = rows.text.astype(str).str[:1500]; u = tr.text.astype(str).str[:1500]
    A = hstack([a.fit_transform(s), b.fit_transform(s)]).tocsr(); B = hstack([a.transform(u), b.transform(u)]).tocsr()
    v = LinearSVC(C=0.1, class_weight="balanced").fit(A, rows.model); D = v.decision_function(B); return D[:, [list(v.classes_).index(c) for c in m]]
def inf(A, m):
    s = [cls.index(c) for c in m]; return round(float(np.mean([np.mean(np.array(s)[A[y == j].argmax(1)] == j) for j in s])), 4)
res = {"ntl12": round(ba(pn), 4)}; W = [0.5, 1, 2, 3, 4, 6, 8]
for k, m in FAM.items():
    s = [cls.index(c) for c in m]; Q = P.model.isin(m).values
    sets = {"all": Q, "no_near": Q & ~near, "no_sim>0.5": Q & ~near & ~(P.max_sim_train_prompt.fillna(0).values > 0.5)}
    D = {}
    for nm, q in sets.items():
        D[nm] = fitdec(P[q], m); print(k, nm, int(q.sum()), "inside bacc", inf(D[nm], m), f"{time.time() - t0:.0f}s", flush=True)
    D["random"] = np.random.RandomState(0).randn(N, len(m))
    for nm, d in D.items():
        zd = d - d.mean(1, keepdims=True); zd /= zd.std(); E = np.zeros((N, K)); E[:, s] = zd
        ch = {w: fam(new + w * E).argmax(1) for w in W}; full = {w: ba(ch[w]) - ba(pn) for w in W}; bw = max(full, key=full.get); hv = []
        for h in (0, 1):
            a = np.where(np.isin(g, halves[h]))[0]; o = np.where(~np.isin(g, halves[h]))[0]
            ww = max(W, key=lambda w: ba(ch[w], a) - ba(pn, a)); hv.append([ww, round(ba(ch[ww], o) - ba(pn, o), 4)])
        res[f"{k}/{nm}"] = dict(inside=inf(d, m), best_w=bw, gain=round(full[bw], 4), ci=boot(ch[bw], pn), half_confirm=hv, grid={w: round(v, 4) for w, v in full.items()}); print(k, nm, res[f"{k}/{nm}"], flush=True)
json.dump(res, open(OUT, "w"), indent=1)
