# ==== ours (yasunorim): pool style readers (kaggle-notes #26, 12-12) ====
# Two readers fit on the Open Pool v19 (data only: text, model label, prompt_group) on style features, not on n-grams:
#   sty  : 18-class LR on standardized style features (64 dense features of tools/rel_feats.py + relative frequencies of
#          the 400 commonest tokens/punctuation marks of the pool sample, square-rooted)
#   prel : the same features centred inside the pool's prompt_group (groups with >= 6 different models), i.e. the
#          prompt-relative style head of ntl0-rel, but learned from tens of thousands of pool rows instead of 2,699 train rows.
#          At scoring time rows are centred inside their (recovered) prompt group.
# Needs dense() and centre() of tools/rel_feats.py in scope (inlined by the build) and the v19 pin of ours_famev.py.
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

_PCOLS = ["text", "model", "prompt_group", "flag_train_prompt_regen", "flag_near_train_prompt", "max_cos_train",
          "max_sim_train_prompt", "n_words"]


def load_pool_groups(path, n_v19=238750):
    p = pd.read_parquet(path, columns=_PCOLS).iloc[:n_v19]
    p = p[(~p.flag_train_prompt_regen.astype(bool)) & (~p.flag_near_train_prompt.astype(bool)) & (p.max_cos_train < 0.5)
          & (p.max_sim_train_prompt < 0.5) & p.n_words.between(35, 300)]
    return p[["text", "model", "prompt_group"]].reset_index(drop=True)


def style_feats(texts, vocab):
    cv = CountVectorizer(vocabulary=vocab, lowercase=True, token_pattern=r"(?u)\b\w+\b|[^\w\s]")
    C = cv.transform(texts).toarray().astype(np.float32)
    n = np.array([max(1, len(t.split())) for t in texts], np.float32)[:, None]
    return np.hstack([dense(texts), np.sqrt(C / n)])


def _zs(D):
    return (D - D.mean(1, keepdims=True)) / (D.std(1, keepdims=True) + 1e-9)


def _centred_scores(m, sc, Ft, score_groups, raw):
    """Decision of the LR on group-centred features. The scaler + LR is affine (d(x) = A x + c), so
    d(x - mean_g x) = d(x) - mean_g d(x) + c; raw=True returns (d(x), c) so a caller can centre on any grouping."""
    d = m.decision_function(sc.transform(Ft)); c = m.decision_function(sc.transform(np.zeros((1, Ft.shape[1]))))[0]
    if raw:
        return d, c
    return _zs(centre(d, score_groups) + c)


def style_readers(pool, score_text, score_groups, cls, per=4000, min_models=6, log=print, raw=False):
    """Returns (STY, PREL): (n, 18) z-scored decision scores of the two pool style readers on score_text."""
    cls = list(cls); pool = pool[pool.model.isin(cls)]
    s = pd.concat([d.sample(min(per, len(d)), random_state=2) for _, d in pool.groupby("model")]).reset_index(drop=True)
    cv = CountVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b|[^\w\s]", max_features=400).fit(s.text.values)
    vocab = cv.get_feature_names_out().tolist()
    Fs = style_feats(s.text.values, vocab); Ft = style_feats(list(score_text), vocab)
    ys = np.searchsorted(np.array(cls), s.model.values)
    sc = StandardScaler().fit(Fs)
    m = LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced").fit(sc.transform(Fs), ys)
    STY = _zs(m.decision_function(sc.transform(Ft))); log("sty reader rows", len(s))
    nm = pool.groupby("prompt_group").model.transform("nunique")
    q = pool[nm >= min_models]
    q = pd.concat([d.sample(min(per, len(d)), random_state=3) for _, d in q.groupby("model")]).reset_index(drop=True)
    Fq = centre(style_feats(q.text.values, vocab), q.prompt_group.values)
    yq = np.searchsorted(np.array(cls), q.model.values)
    sc2 = StandardScaler().fit(Fq)
    m2 = LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced").fit(sc2.transform(Fq), yq)
    PREL = _centred_scores(m2, sc2, Ft, score_groups, raw); log("prel reader rows", len(q), "groups", q.prompt_group.nunique())
    return STY, PREL


def prel_ngram_reader(pool, score_text, score_groups, cls, per=4000, min_models=6, ncomp=256, log=print, raw=False):
    """prel on n-grams: word(1,2)+char_wb(3,5) TF-IDF -> SVD(ncomp) fit on pool group rows -> centred inside the prompt
    group -> 18-class LR. Topic is shared inside a group, so centring removes it and leaves the model's own habits."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    from scipy.sparse import hstack
    cls = list(cls); pool = pool[pool.model.isin(cls)]
    nm = pool.groupby("prompt_group").model.transform("nunique")
    q = pool[nm >= min_models]
    q = pd.concat([d.sample(min(per, len(d)), random_state=3) for _, d in q.groupby("model")]).reset_index(drop=True)
    w = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=3, max_features=100000, dtype=np.float32)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=5, max_features=150000,
                        lowercase=False, dtype=np.float32)
    ft = np.concatenate([q.text.values, np.asarray(score_text, dtype=object)]); w.fit(ft); c.fit(ft)   # vocabulary only
    X = lambda t: hstack([w.transform(t), c.transform(t)]).tocsr()
    svd = TruncatedSVD(ncomp, algorithm="randomized", n_iter=4, random_state=0)
    Zq = centre(svd.fit_transform(X(q.text.values)), q.prompt_group.values)
    Zt = svd.transform(X(list(score_text)))
    sc = StandardScaler().fit(Zq); yq = np.searchsorted(np.array(cls), q.model.values)
    m = LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced").fit(sc.transform(Zq), yq)
    log("prel-ngram reader rows", len(q), "svd", ncomp)
    return _centred_scores(m, sc, Zt, score_groups, raw)
