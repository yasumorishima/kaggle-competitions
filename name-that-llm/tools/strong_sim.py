# crude: raise the OOF strength by adding a*onehot(truth) to the log-probs with random noise; measure assignment gain vs base strength
import sys, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score as BA
from scipy.sparse import hstack
from scipy.optimize import linear_sum_assignment
tr = pd.read_csv(sys.argv[1]); cls = np.array(sorted(tr.model.unique())); y = tr.model.values; yi = np.searchsorted(cls, y)
P = np.zeros((len(tr), len(cls)))
for a, b in GroupKFold(5).split(tr, y, tr.prompt_id):
    v1 = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2); v2 = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    Xa = hstack([v1.fit_transform(tr.text.iloc[a]), v2.fit_transform(tr.text.iloc[a])]).tocsr(); Xb = hstack([v1.transform(tr.text.iloc[b]), v2.transform(tr.text.iloc[b])]).tocsr()
    P[b] = LogisticRegression(C=20, max_iter=3000, class_weight="balanced").fit(Xa, y[a]).predict_proba(Xb)
L0 = np.log(P + 1e-9); rng = np.random.default_rng(0); groups = tr.groupby("prompt_id").indices
for alpha in (0, 1, 2, 3, 4, 5):
    res = []
    for rep in range(5):
        L = L0 + alpha * np.eye(len(cls))[yi] + rng.gumbel(size=L0.shape) * (alpha > 0)
        base = BA(y, cls[L.argmax(1)])
        for keep in (1.0, 0.7):
            m = rng.random(len(tr)) < keep; pred = np.empty(len(tr), dtype=object)
            for pid, idx in groups.items():
                ii = idx[m[idx]]
                if len(ii) == 0: continue
                Lp = L[ii] - np.logaddexp.reduce(L[ii], axis=1, keepdims=True)
                r, c = linear_sum_assignment(-Lp); pred[ii[r]] = cls[c]
            res.append((keep, BA(y[m], cls[L[m].argmax(1)]), BA(y[m], pred[m].astype(str))))
    df = pd.DataFrame(res, columns=["keep", "argmax", "assign"]).groupby("keep").mean()
    print("alpha", alpha, " | ".join("keep %s: %.3f -> %.3f (+%.3f)" % (k, r["argmax"], r["assign"], r["assign"] - r["argmax"]) for k, r in df.iterrows()), flush=True)
