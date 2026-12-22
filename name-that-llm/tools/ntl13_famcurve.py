# ntl13 gate (CPU): would a reader that only separates models INSIDE a family, fit on every pool row, beat the all-class setup?
# Proxy = word+char TF-IDF + linear SVC, tested on train rows of that family (never fitted). Rows per model: 1.5k / 6k / all.
#   python3 -I ntl13_famcurve.py POOL TRAIN
import sys, numpy as np, pandas as pd, time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from scipy.sparse import hstack
P = pd.read_parquet(sys.argv[1]); T = pd.read_csv(sys.argv[2]); t0 = time.time()
print(P.columns.tolist(), T.columns.tolist()); mc = "model" if "model" in P else "label"
tc = next(c for c in ("text", "response", "answer", "output") if c in P); tt = next(c for c in ("text", "response", "answer", "output") if c in T)
vc = P[mc].value_counts(); print(vc.reindex(sorted(T.model.unique())).to_string())
F = {"gemini_flash": [c for c in sorted(T.model.unique()) if c.startswith("gemini") and "flash" in c], "gpt56": [c for c in sorted(T.model.unique()) if c.startswith("gpt-5")]}
def fit(rows, te):
    a = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=400000, sublinear_tf=True); b = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=5, max_features=300000, sublinear_tf=True)
    s = rows[tc].astype(str).str[:1500]; u = te[tt].astype(str).str[:1500]
    X = hstack([a.fit_transform(s), b.fit_transform(s)]).tocsr(); m = LinearSVC(C=0.1, class_weight="balanced").fit(X, rows[mc]); return m.predict(hstack([a.transform(u), b.transform(u)]).tocsr())
for k, m in F.items():
    te = T[T.model.isin(m)]; Q = P[P[mc].isin(m)]
    for n in (1500, 6000, 10**9):
        r = Q.groupby(mc, group_keys=False)[Q.columns.tolist()].apply(lambda d: d.sample(min(len(d), n), random_state=0)); p = fit(r, te)
        print(k, n, len(r), "bacc", round(np.mean([np.mean(p[te.model.values == c] == c) for c in m]), 4), "chance", round(1 / len(m), 3), f"{time.time() - t0:.0f}s", flush=True)
