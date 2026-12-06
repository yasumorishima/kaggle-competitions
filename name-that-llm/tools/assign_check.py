# does "at most one passage per model per prompt" hold in train, and how much does a per-prompt assignment add to OOF?
import sys, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score
from scipy.sparse import hstack
from scipy.optimize import linear_sum_assignment
tr = pd.read_csv(sys.argv[1])
g = tr.groupby("prompt_id").model.agg(["size", "nunique"]); print("per prompt size/nunique:", g["size"].value_counts().to_dict(), (g["size"] == g["nunique"]).mean())
cls = np.array(sorted(tr.model.unique())); y = tr.model.values; P = np.zeros((len(tr), len(cls)))
for a, b in GroupKFold(5).split(tr, y, tr.prompt_id):
    v1 = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2); v2 = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    Xa = hstack([v1.fit_transform(tr.text.iloc[a]), v2.fit_transform(tr.text.iloc[a])]).tocsr(); Xb = hstack([v1.transform(tr.text.iloc[b]), v2.transform(tr.text.iloc[b])]).tocsr()
    P[b] = LogisticRegression(C=20, max_iter=3000, class_weight="balanced").fit(Xa, y[a]).predict_proba(Xb)
print("argmax", round(balanced_accuracy_score(y, cls[P.argmax(1)]), 4))
rng = np.random.default_rng(0)
for keep in (1.0, 0.7, 0.4):   # simulate test prompts missing some models
    accs = []
    for rep in range(3):
        m = rng.random(len(tr)) < keep; pred = np.empty(len(tr), dtype=object); pred[~m] = None
        for pid, idx in tr[m].groupby("prompt_id").indices.items():
            ii = np.nonzero(m)[0][idx]; r, c = linear_sum_assignment(-np.log(P[ii] + 1e-9)); pred[ii[r]] = cls[c]
        accs.append((balanced_accuracy_score(y[m], cls[P[m].argmax(1)]), balanced_accuracy_score(y[m], pred[m].astype(str))))
    a = np.mean(accs, 0); print(f"keep {keep}: argmax {a[0]:.4f} -> per-prompt assignment {a[1]:.4f}")
# recovered prompt clusters (no prompt_id): word TF-IDF cosine, agglomerative average linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
X = TfidfVectorizer(sublinear_tf=True, min_df=2, stop_words="english").fit_transform(tr.text)
for k in (150, 200, 300):
    lab = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(X.toarray())
    pred = np.empty(len(tr), dtype=object)
    for c_ in np.unique(lab):
        ii = np.nonzero(lab == c_)[0]; rep = int(np.ceil(len(ii) / len(cls)))
        cost = np.tile(-np.log(P[ii] + 1e-9), (1, rep)); r, c = linear_sum_assignment(cost); pred[ii[r]] = cls[c % len(cls)]
    print(f"k {k}: ARI {adjusted_rand_score(tr.prompt_id, lab):.3f}  assignment {balanced_accuracy_score(y, pred.astype(str)):.4f}")
