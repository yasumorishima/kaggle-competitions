# ==== ours (yasunorim, kaggle-notes: pair pull): repeated passages of one model on one prompt share their evidence ====
# Our LB pair on 12-04 (ntl0-argmax 0.424 vs ntl0-assign 0.366) says a recovered prompt group of the hidden test repeats
# models (shift_sim.py reproduces the -0.058 only when a group holds a model 2-3 times). If a model wrote two passages
# for one prompt, they are far more alike than two different models on one prompt. In train (one passage per model per
# prompt) the char n-gram cosine of two different models on the same prompt is below 0.635 for 99.9 % of pairs. So: two
# test passages that are each other's nearest neighbour over the whole test set, with a cosine above that train quantile
# (measured in the same vector space, here), pool their scores: s_i + A * s_j. On train-like data the part fires on
# almost nothing (OOF cost -0.0006 [-0.002, +0.001], tools/pair_sim.py). Any failure leaves the labels as they are.
import numpy as _np


def ours_pairs(train_texts, train_prompts, test_texts, q=0.999, ngram=(3, 5)):
    """-> (partner index or -1 per test row, threshold, n pairs). Vectorizer fit on train + test texts."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=ngram, sublinear_tf=True, min_df=3, max_features=300000)
    v.fit(list(train_texts) + list(test_texts))
    Xr = v.transform(train_texts); Xt = v.transform(test_texts)
    pr = _np.asarray(train_prompts); sims = []
    for p in _np.unique(pr):
        ii = _np.nonzero(pr == p)[0]
        if len(ii) < 2: continue
        S = (Xr[ii] @ Xr[ii].T).toarray(); sims.append(S[_np.triu_indices(len(ii), 1)])
    t = float(_np.quantile(_np.concatenate(sims), q))
    n = Xt.shape[0]; nb = _np.full(n, -1); best = _np.zeros(n)
    for s in range(0, n, 1000):
        S = (Xt[s:s + 1000] @ Xt.T).toarray()
        S[_np.arange(S.shape[0]), _np.arange(s, s + S.shape[0])] = -1
        nb[s:s + 1000] = S.argmax(1); best[s:s + 1000] = S.max(1)
    part = _np.full(n, -1)
    for i in range(n):
        j = nb[i]
        if j >= 0 and nb[j] == i and best[i] >= t: part[i] = j
    return part, t, int((part >= 0).sum() // 2)


def ours_pull(L, cur, part, a=0.6, beta=0.0):
    """L: (n, 18) log-scores, cur: (n,) current labels, part: partner index or -1 -> new labels, rows changed."""
    L = _np.asarray(L, dtype=_np.float64)
    L = L - _np.logaddexp.reduce(L, axis=1, keepdims=True)
    S = L.copy(); S[_np.arange(len(S)), cur] += beta
    new = cur.copy(); m = part >= 0
    new[m] = (S[m] + a * S[part[m]]).argmax(1)
    return new, int((new != cur).sum())
