# ntl14 gate (CPU): within-family TF-IDF readers trained on Open Pool v19 with different row selections
# (source-confound hypothesis: gemini-3.7 has no kb-proxy rows and comes from few vertex sources).
# Output: within-family log-softmax on train rows (pool-only training => out-of-sample on train).
import os, sys, numpy as np, pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.svm import LinearSVC
from scipy import sparse
S=os.environ["S"]; D=f"{S}/data/ntl"; OUT=f"{S}/tasks/ntl14/feat"; os.makedirs(OUT, exist_ok=True)
famname=sys.argv[1]
FAM = {"gpt": ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"], "gemini": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"]}[famname]
p = pd.read_parquet(f"{D}/pool_v19/ntl_open_pool.parquet", columns=["text","model","source_dataset","flag_kb_proxy","gen_reasoning","max_sim_train_prompt"])
p = p[p.model.isin(FAM)].reset_index(drop=True)
tr = pd.read_csv(f"{D}/dbt/in/name-that-llm/train.csv")
hv_w = HashingVectorizer(ngram_range=(1,2), n_features=2**20, alternate_sign=False, norm=None, lowercase=True)
hv_c = HashingVectorizer(analyzer="char_wb", ngram_range=(3,5), n_features=2**20, alternate_sign=False, norm=None, lowercase=False)
def X(t): return sparse.hstack([hv_w.transform(t), hv_c.transform(t)]).tocsr()
Xp = X(p.text.values); Xt = X(tr.text.values)
tf = TfidfTransformer(sublinear_tf=True).fit(Xp); Xp = tf.transform(Xp); Xt = tf.transform(Xt)
yp = np.array([FAM.index(m) for m in p.model])
src = p.source_dataset.values
def bal_w(mask):
    # equal total weight per (source, model) inside selected sources; sources weighted by their smallest cell
    w = np.zeros(len(p)); q = p[mask]
    ct = pd.crosstab(q.source_dataset, q.model)
    for s, row in ct.iterrows():
        for m, n in row.items():
            if n: w[(mask) & (src == s) & (p.model.values == m)] = 1.0 / n
    return w * mask.sum() / w.sum()
allm = np.ones(len(p), bool)
ct = pd.crosstab(p.source_dataset, p.model).reindex(columns=FAM, fill_value=0)
full_src = ct.index[(ct > 0).all(1)]; multi_src = ct.index[((ct > 0).sum(1) >= 2)]
V = {"all": (allm, None),
     "nokb": (~p.flag_kb_proxy.values, None),
     "kbonly": (p.flag_kb_proxy.values, None),
     "multi_bal": (np.isin(src, multi_src), "bal"),
     "full_bal": (np.isin(src, full_src), "bal")}
if famname == "gemini":
    s37 = p.source_dataset[p.model == FAM[1]].unique()
    V["src37_bal"] = (np.isin(src, s37), "bal")
for k, (m, wmode) in V.items():
    w = bal_w(m) if wmode else None
    cnt = {f: int(((yp == i) & m).sum()) for i, f in enumerate(FAM)}
    if min(cnt.values()) == 0: print(k, "skip", cnt); continue
    clf = LinearSVC(C=0.3, class_weight=None if wmode else "balanced")
    clf.fit(Xp[m], yp[m], sample_weight=None if w is None else w[m])
    np.save(f"{OUT}/{famname}_{k}.npy", clf.decision_function(Xt).astype(np.float32))
    print(k, cnt, flush=True)
