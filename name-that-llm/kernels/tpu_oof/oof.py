# ntl-tpu-oof (yasunorim, kaggle-notes #25): a stronger out-of-fold reader for checking the per-prompt assignment.
# Not a submission. Runs on the TPU VM's CPUs (224 cores); the TPU itself is not needed for this classical stack.
# Folds: GroupKFold(5) by prompt_id on train (same as name-that-llm/tools/assign_check.py).
# Extra training rows (fit side only, never scored): dhruvtibarewal/nlm-matched-clean (public dataset, 24k passages
# labelled with the 18 competition models). Leak guard per fold: an extra row whose content-word TF-IDF cosine to any
# validation-fold train passage exceeds 0.15 is dropped for that fold (regenerations of train prompts sit at ~0.33).
# Level 1: LinearSVC and multinomial LR on char(1,5)+word(1,3) TF-IDF, ComplementNB on word counts.
# Level 2: multinomial LR on the level-1 OOF scores, cross-predicted with the same prompt folds -> oof_logp.
import os, sys, glob, json, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score as BA

T0 = time.time()
IN = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/input"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/kaggle/working"
NEXTRA = int(sys.argv[3]) if len(sys.argv) > 3 else 0      # >0: subsample extras (smoke test)
FAST = NEXTRA > 0
def log(*a): print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)
def find(name):
    f = sorted(glob.glob(f"{IN}/**/{name}", recursive=True)); assert f, f"not found: {name}"; return f[0]

tr = pd.read_csv(find("train.csv")); te = pd.read_csv(find("test.csv"))
ex = pd.read_parquet(find("nlm_matched_clean.parquet"))[["text", "model"]]
cls = np.array(sorted(tr.model.unique())); assert len(cls) == 18
ex = ex[ex.model.isin(cls)].drop_duplicates("text")
ex = ex[~ex.text.str.strip().isin(set(tr.text.str.strip())) & ~ex.text.str.strip().isin(set(te.text.str.strip()))]
if NEXTRA: ex = ex.sample(min(NEXTRA, len(ex)), random_state=0)
ex = ex.reset_index(drop=True)
y = np.searchsorted(cls, tr.model.values); ye = np.searchsorted(cls, ex.model.values)
log("train", len(tr), "test", len(te), "extra", len(ex), "cpus", os.cpu_count())
fold = np.zeros(len(tr), int)
for k, (a, b) in enumerate(GroupKFold(5).split(tr, y, tr.prompt_id)): fold[b] = k

vg = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2, max_df=0.05).fit(pd.concat([tr.text, ex.text]))
Sim = (vg.transform(ex.text) @ vg.transform(tr.text).T).toarray()       # (extra, train)
keep = {k: Sim[:, fold == k].max(1) <= 0.15 for k in range(5)}
log("extra kept per fold", [int(keep[k].sum()) for k in range(5)])

def feats(fit_txt, other):
    v1 = TfidfVectorizer(analyzer="char", ngram_range=(1, 5), sublinear_tf=True, min_df=3, max_features=300000 if FAST else 1500000, dtype=np.float32)
    v2 = TfidfVectorizer(ngram_range=(1, 3), sublinear_tf=True, min_df=2, lowercase=False, token_pattern=r"(?u)\b\w+\b|[^\w\s]", max_features=100000 if FAST else 800000, dtype=np.float32)
    v3 = CountVectorizer(ngram_range=(1, 2), min_df=2, lowercase=False, token_pattern=r"(?u)\b\w+\b|[^\w\s]")
    Xa = hstack([v1.fit_transform(fit_txt), v2.fit_transform(fit_txt)]).tocsr(); Ca = v3.fit_transform(fit_txt)
    return Xa, Ca, [(hstack([v1.transform(o), v2.transform(o)]).tocsr(), v3.transform(o)) for o in other]

def run_fold(k):
    """level-1 fit on (train minus fold k) + kept extras; score fold k of train (k=-1: all train + all extras, score test)."""
    if k >= 0: a = fold != k; ke = keep[k]; others = [tr.text[fold == k]]
    else: a = np.ones(len(tr), bool); ke = np.ones(len(ex), bool); others = [te.text]
    txt = pd.concat([tr.text[a], ex.text[ke]]); yy = np.concatenate([y[a], ye[ke]])
    Xa, Ca, ((Xb, Cb),) = feats(txt, others)
    out = {}
    svc = LinearSVC(C=0.5, class_weight="balanced").fit(Xa, yy); out["svc"] = svc.decision_function(Xb)
    lr = LogisticRegression(C=20, max_iter=300 if FAST else 2000, class_weight="balanced").fit(Xa, yy); out["lr"] = lr.predict_log_proba(Xb)
    nb = ComplementNB(alpha=0.3).fit(Ca, yy); jl = nb.predict_joint_log_proba(Cb) if hasattr(nb, "predict_joint_log_proba") else nb.predict_log_proba(Cb)
    out["nb"] = jl - jl.max(1, keepdims=True)
    return k, out

res = dict(Parallel(n_jobs=int(os.environ.get("NTL_JOBS", "6")), backend="loky")(delayed(run_fold)(k) for k in [0, 1, 2, 3, 4, -1]))
log("level 1 done")
names = ["svc", "lr", "nb"]
L1 = {n: np.zeros((len(tr), 18)) for n in names}
for k in range(5):
    for n in names: L1[n][fold == k] = res[k][n]
for n in names: log(f"L1 {n} OOF balanced acc {BA(y, L1[n].argmax(1)):.4f}")
Z = np.hstack([L1[n] for n in names]); Zt = np.hstack([res[-1][n] for n in names])
sc = StandardScaler().fit(Z); Z = sc.transform(Z); Zt = sc.transform(Zt)
oof = np.zeros((len(tr), 18))
for k in range(5):
    m = LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced").fit(Z[fold != k], y[fold != k]); oof[fold == k] = m.predict_log_proba(Z[fold == k])
tst = LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced").fit(Z, y).predict_log_proba(Zt)
acc = BA(y, oof.argmax(1)); log(f"L2 stack OOF balanced acc {acc:.4f}  top-1 {np.mean(oof.argmax(1) == y):.4f}")
os.makedirs(OUT, exist_ok=True)
np.save(f"{OUT}/oof_logp.npy", oof.astype(np.float32)); np.save(f"{OUT}/test_logp.npy", tst.astype(np.float32))
for n in names: np.save(f"{OUT}/oof_l1_{n}.npy", L1[n].astype(np.float32))
pd.DataFrame({"id": tr.id, "prompt_id": tr.prompt_id, "model": tr.model, "fold": fold}).to_csv(f"{OUT}/oof_ids.csv", index=False)
pd.DataFrame({"id": te.id}).to_csv(f"{OUT}/test_ids.csv", index=False)
json.dump({"classes": cls.tolist(), "oof_balanced_acc": acc, "l1": {n: BA(y, L1[n].argmax(1)) for n in names},
           "extra_rows": len(ex), "extra_kept_per_fold": [int(keep[k].sum()) for k in range(5)], "seconds": time.time() - T0},
          open(f"{OUT}/oof_meta.json", "w"), indent=1)
log("saved", sorted(os.listdir(OUT)))
