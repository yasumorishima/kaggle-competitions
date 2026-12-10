# ==== ours (yasunorim): own-famev, within-family evidence learned from the Open Pool v19 (kaggle-notes #26, 12-10) ====
# The pool (crtproduction/name-that-llm-open-pool) is used as data only: text + model label. Readers, gate and weights are
# ours; tools/own_famev_oof.py scores them on train.csv (prompt-grouped OOF of our stack).
# Pin: the dataset is attached without a version; every later version keeps the first 238,750 rows (v19) in the same order
# (checked for v20 and v22), so v19 is the prefix of the mounted file, fingerprinted (same check as kernels/ntl4).
import hashlib, json
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from scipy.sparse import hstack

N_V19 = 238750
PREFIX_SHA = '65d649066e098194d88ceb950b983f53e4efa408a68386efa1e0d7f2f3aafafa'   # text/model/flag/prompt_group, row order
FAMILIES = {
    "claude": ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"],
    "gpt": ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"],
    "gemini": ["gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
    "glm": ["glm-5.3", "glm-5.3-flash"],
}
_COLS = ["text", "model", "flag_train_prompt_regen", "prompt_group", "max_cos_train", "max_sim_train_prompt",
         "flag_near_train_prompt", "n_words"]


def _ordered_sha(df):
    d = hashlib.sha256()
    for r in zip(df.text.tolist(), df.model.tolist(), df.flag_train_prompt_regen.tolist(), df.prompt_group.tolist()):
        d.update(json.dumps(list(r), ensure_ascii=False, separators=(',', ':')).encode('utf-8')); d.update(b'\n')
    return d.hexdigest()


def load_pool_v19(path, verify=True):
    """v19 prefix of the mounted pool, minus rows on / near train prompts and passages, 35-300 words."""
    p = pd.read_parquet(path, columns=_COLS)
    assert len(p) >= N_V19, f"pool has {len(p)} rows < {N_V19}"
    p = p.iloc[:N_V19]
    if verify:
        sha = _ordered_sha(p); assert sha == PREFIX_SHA, f"mounted pool prefix differs from v19 ({sha[:12]})"
    p = p[(~p.flag_train_prompt_regen.astype(bool)) & (~p.flag_near_train_prompt.astype(bool)) & (p.max_cos_train < 0.5)
          & (p.max_sim_train_prompt < 0.5) & p.n_words.between(35, 300)]
    return p[["text", "model"]].reset_index(drop=True)


def _zs(D):
    return (D - D.mean(1, keepdims=True)) / (D.std(1, keepdims=True) + 1e-9)


def _reader(fit_text, fit_y, labs, score_text):
    w = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=3, max_features=100000, dtype=np.float32)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=5, max_features=150000,
                        lowercase=False, dtype=np.float32)
    ft = np.concatenate([fit_text, score_text]); w.fit(ft); c.fit(ft)     # vocabulary only (no labels from score_text)
    X = lambda t: hstack([w.transform(t), c.transform(t)]).tocsr()
    m = LinearSVC(C=0.5, class_weight="balanced").fit(X(fit_text), fit_y); assert list(m.classes_) == list(labs)
    d = m.decision_function(X(score_text))
    return _zs(d if len(labs) > 2 else np.c_[-d, d])


def pool_readers(pool, score_text, cls, per_fam=3000, per18=1500, log=print):
    """Ffam[k]: (n, |family|) z-scored within-family evidence; P18: (n, 18) z-scored 18-class pool reader."""
    Ffam = {}
    for k, labs in FAMILIES.items():
        P = pool[pool.model.isin(labs)]
        s = pd.concat([d.sample(min(per_fam, len(d)), random_state=0) for _, d in P.groupby("model")])
        Ffam[k] = _reader(s.text.values, s.model.values, sorted(labs), score_text); log("famev reader", k, len(s))
    s = pd.concat([d.sample(min(per18, len(d)), random_state=1) for _, d in pool[pool.model.isin(cls)].groupby("model")])
    P18 = _reader(s.text.values, s.model.values, list(cls), score_text); log("pool 18-class reader", len(s))
    return Ffam, P18


def apply_famev(S, Ffam, cls, lam, gap):
    """Rows whose top answer is in a family and whose within-family softmax top-two gap < gap get lam * F on that family."""
    S = np.array(S, dtype=float, copy=True); top = S.argmax(1); changed = 0; cls = list(cls)
    for k, labs in FAMILIES.items():
        cols = np.array([cls.index(l) for l in sorted(labs)]); rows = np.isin(top, cols)
        if not rows.any():
            continue
        sub = S[np.ix_(rows, cols)]; p = np.exp(sub - sub.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        t2 = np.sort(p, 1)[:, -2:]; ri = np.where(rows)[0][(t2[:, 1] - t2[:, 0]) < gap]
        S[np.ix_(ri, cols)] += lam * Ffam[k][ri]; changed += len(ri)
    return S, changed
