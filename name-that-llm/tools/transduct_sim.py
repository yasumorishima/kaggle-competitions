# Transductive parts on our real OOF (kernels/tpu_oof, BA 0.455), treating all 2,699 out-of-fold rows as an unlabelled
# "test": the only inputs are the OOF log-probabilities (the base) and the texts. No train label is used.
#   self-train: LR on TF-IDF fitted on the test texts, labels = base argmax (weight = base confidence), cross-fitted over
#               5 random splits of the test rows, then blended: logp_base + w * logp_self
#   knn-smooth: base log-probs averaged with those of the k nearest test passages in a style space (char TF-IDF)
# usage: python3 -I transduct_sim.py <train.csv> <oof dir>
import sys, json, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from scipy.sparse import hstack
tr = pd.read_csv(sys.argv[1]); D = sys.argv[2]
meta = json.load(open(f"{D}/oof_meta.json")); assert (pd.read_csv(f"{D}/oof_ids.csv").id.values == tr.id.values).all()
cls = np.array(meta["classes"]); y = np.searchsorted(cls, tr.model.values); K = 18
L = np.load(f"{D}/oof_logp.npy").astype(np.float64); L -= np.logaddexp.reduce(L, 1, keepdims=True)
pid = pd.factorize(tr.prompt_id)[0]; NP = pid.max() + 1
def ba(pred, yy, w=None):
    w = np.ones(len(yy)) if w is None else w
    num = np.bincount(yy, weights=w * (pred == yy), minlength=K); den = np.bincount(yy, weights=w, minlength=K)
    return np.mean(num[den > 0] / den[den > 0])
rng = np.random.default_rng(0); B = 2000
W = np.stack([np.bincount(rng.integers(0, NP, NP), minlength=NP)[pid] for _ in range(B)]).astype(float)
q = np.exp(rng.normal(0, 0.5, (B, K))); q /= q.max(1, keepdims=True)              # unequal mixes (sigma 0.5)
Wu = W * q[:, y]
b0 = L.argmax(1)
def report(name, pred):
    d = np.array([ba(pred, y, w) - ba(b0, y, w) for w in W]); du = np.array([ba(pred, y, w) - ba(b0, y, w) for w in Wu[:500]])
    print(f"{name:34s} BA {ba(pred, y):.4f}  d {ba(pred, y) - ba(b0, y):+.4f} [{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}]"
          f"  unequal-mix d {du.mean():+.4f} [{np.percentile(du, 2.5):+.4f}, {np.percentile(du, 97.5):+.4f}]", flush=True)
report("base argmax", b0)
T = tr.text.values
Xc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2, max_features=300000).fit_transform(T)
Xw = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=200000).fit_transform(T)
X = hstack([Xc, Xw]).tocsr()
P = np.exp(L); conf = P.max(1)
for top in (1.0, 0.5):
    for C in (1.0, 4.0):
        S = np.zeros_like(L)
        for a, b in KFold(5, shuffle=True, random_state=0).split(T):
            m = conf[a] >= np.quantile(conf, 1 - top)
            lr = LogisticRegression(C=C, max_iter=2000).fit(X[a][m], b0[a][m], sample_weight=conf[a][m])
            pr = np.full((len(b), K), 1e-6); pr[:, lr.classes_] = lr.predict_proba(X[b]); S[b] = np.log(pr / pr.sum(1, keepdims=True))
        for w in (0.25, 0.5, 1.0):
            report(f"self-train top{top} C{C} w{w}", (L + w * S).argmax(1))
# style kNN smoothing (char space only; neighbours from the same recovered topic would be other models)
from sklearn.neighbors import NearestNeighbors
Xn = Xc
nn = NearestNeighbors(n_neighbors=21, metric="cosine").fit(Xn); dist, ind = nn.kneighbors(Xn)
Xt = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2, max_df=0.05).fit_transform(T)
for k in (5, 10, 20):
    for a in (0.25, 0.5):
        nb = ind[:, 1:k + 1]
        topic = np.asarray(Xt[np.repeat(np.arange(len(T)), k)].multiply(Xt[nb.ravel()]).sum(1)).reshape(-1, k)
        msk = (topic < 0.1).astype(float)
        sm = (np.exp(L)[nb] * msk[..., None]).sum(1) / np.clip(msk.sum(1, keepdims=True), 1, None)
        report(f"knn-smooth k{k} a{a}", (L + a * np.log(sm + 1e-6)).argmax(1))
