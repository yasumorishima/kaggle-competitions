import sys, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[2])
from ours_assign import ours_assign
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score as BA
from scipy.sparse import hstack
tr = pd.read_csv(sys.argv[1]); cls = np.array(sorted(tr.model.unique())); y = tr.model.values; yi = np.searchsorted(cls, y)
P = np.zeros((len(tr), 18))
for a, b in GroupKFold(5).split(tr, y, tr.prompt_id):
    v1 = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2); v2 = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    Xa = hstack([v1.fit_transform(tr.text.iloc[a]), v2.fit_transform(tr.text.iloc[a])]).tocsr(); Xb = hstack([v1.transform(tr.text.iloc[b]), v2.transform(tr.text.iloc[b])]).tocsr()
    P[b] = LogisticRegression(C=20, max_iter=3000, class_weight="balanced").fit(Xa, y[a]).predict_proba(Xb)
def capped_agglo(S, cap=18, thr=0.02):
    n = len(S); A = S.astype(np.float32).copy(); np.fill_diagonal(A, -np.inf)
    size = np.ones(n, np.int32); alive = np.ones(n, bool); lab = np.arange(n)
    while True:
        ok = (size[:, None] + size[None, :] <= cap) & alive[:, None] & alive[None, :]
        M = np.where(ok, A, -np.inf); k = int(np.argmax(M)); i, j = divmod(k, n)
        if not np.isfinite(M[i, j]) or M[i, j] < thr: break
        new = (size[i] * A[i] + size[j] * A[j]) / (size[i] + size[j])
        A[i] = new; A[:, i] = new; A[i, i] = -np.inf; A[j] = -np.inf; A[:, j] = -np.inf
        size[i] += size[j]; alive[j] = False; lab[lab == j] = i
    return lab
Xc = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2, max_df=0.05).fit_transform(tr.text.values)
Gc = capped_agglo((Xc @ Xc.T).toarray(), 18, 0.02)
from sklearn.metrics import adjusted_rand_score
print("capped tf-idf groups: ARI", round(adjusted_rand_score(tr.prompt_id, Gc), 3), "groups", len(np.unique(Gc)), flush=True)
L = np.log(P + 1e-9); rng = np.random.default_rng(0); cur0 = L.argmax(1)
gt = pd.factorize(tr.prompt_id)[0]
for name, G in (("true prompts", gt), ("capped tf-idf", Gc)):
    for keep in (1.0, 0.7):
        m = rng.random(len(tr)) < keep; idx = np.nonzero(m)[0]
        row = [f"{name} keep {keep}: argmax {BA(y[m], cls[cur0[m]]):.3f}"]
        for beta in (0.0, 0.5, 1.0, 2.0):
            new, used, ch = ours_assign(L[idx], cur0[idx], G[idx], beta=beta)
            row.append(f"b{beta} {BA(y[m], cls[new]):.3f}")
        print(" | ".join(row), flush=True)
