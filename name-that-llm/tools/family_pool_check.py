# Within-family evidence trained on the Open Pool, scored on train.csv (competition-pipeline text that the pool-side
# models never saw; pool rows on train prompts / near train passages are dropped).  kaggle-notes #26, 12-08.
# Evidence sources per family (claude 5, gpt 5, gemini 4, glm 2):
#   A  train only, prompt-grouped 5-fold OOF (what the public sibling residual can know: it is fit on train)
#   B  Open Pool v19 rows only (what a pool reader of the 0.730 era could know)
#   F  Open Pool v19 + the rows added after 11-25 (v22 rows 238,750+, seen by no public reader)
# Report: within-family balanced accuracy of A, B, F, A+B, A+F on the train rows of the family, and the paired
# differences (A+F)-(A) and (A+F)-(A+B) with prompt-bootstrap 95 % intervals.
#   python3 -I family_pool_check.py TRAIN_CSV POOL_V22_PARQUET OUT_DIR [PER_MODEL]
import sys, json, time, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from scipy.sparse import hstack

TRAIN, POOL, OUT = sys.argv[1:4]
PER = int(sys.argv[4]) if len(sys.argv) > 4 else 3000
T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
FAM = {
    "claude": ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"],
    "gpt": ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"],
    "gemini": ["gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
    "glm": ["glm-5.3", "glm-5.3-flash"],
}
tr = pd.read_csv(TRAIN)
pool = pd.read_parquet(POOL, columns=["text", "model", "max_cos_train", "max_sim_train_prompt", "flag_train_prompt_regen",
                                      "flag_near_train_prompt", "n_words"])
pool["fresh"] = np.arange(len(pool)) >= 238750
pool = pool[(~pool.flag_train_prompt_regen) & (~pool.flag_near_train_prompt) & (pool.max_cos_train < 0.5)
            & (pool.max_sim_train_prompt < 0.5) & pool.n_words.between(35, 300)]

def bacc(y, p, labs):
    return float(np.mean([np.mean(p[y == l] == l) for l in labs if (y == l).any()]))

def boot(y, a, b, g, labs, B=1000):
    ug = np.unique(g); idx = {k: np.where(g == k)[0] for k in ug}; r = np.random.RandomState(0); out = []
    for _ in range(B):
        s = np.concatenate([idx[k] for k in r.choice(ug, len(ug))]); out.append(bacc(y[s], a[s], labs) - bacc(y[s], b[s], labs))
    return [round(float(np.mean(out)), 4)] + np.percentile(out, [2.5, 97.5]).round(4).tolist()

def zs(D):  # per-row standardised decision values -> pseudo log-odds
    return (D - D.mean(1, keepdims=True)) / (D.std(1, keepdims=True) + 1e-9)

res = {}
for fam, labs in FAM.items():
    L = np.array(labs)
    T = tr[tr.model.isin(labs)].reset_index(drop=True); yT = T.model.values; gT = T.prompt_id.values
    P = pool[pool.model.isin(labs)]
    sampB = pd.concat([g.sample(min(PER, len(g)), random_state=0) for _, g in P[~P.fresh].groupby("model")])
    sampF = pd.concat([g.sample(min(PER, len(g)), random_state=0) for _, g in P.groupby("model")])
    w = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=3, max_features=100000)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=5, max_features=150000, lowercase=False)
    fit_txt = np.concatenate([sampF.text.values, T.text.values]); w.fit(fit_txt); c.fit(fit_txt)
    X = lambda t: hstack([w.transform(t), c.transform(t)]).tocsr()
    XT = X(T.text.values); log(fam, "features", XT.shape, "pool B", sampB.model.value_counts().to_dict(), "pool F", sampF.model.value_counts().to_dict())
    DA = np.zeros((len(T), len(L))); perm = np.random.RandomState(0).permutation(np.unique(gT))
    for f in np.array_split(perm, 5):
        m = np.isin(gT, f); clf = LinearSVC(C=0.5, class_weight="balanced").fit(XT[~m], yT[~m])
        assert list(clf.classes_) == labs; DA[m] = clf.decision_function(XT[m]) if len(L) > 2 else np.c_[-clf.decision_function(XT[m]), clf.decision_function(XT[m])]
    out = {}
    D = {"A": zs(DA)}
    for name, S in (("B", sampB), ("F", sampF)):
        clf = LinearSVC(C=0.5, class_weight="balanced").fit(X(S.text.values), S.model.values); assert list(clf.classes_) == labs
        d = clf.decision_function(XT); D[name] = zs(d if len(L) > 2 else np.c_[-d, d])
    D["A+B"] = D["A"] + D["B"]; D["A+F"] = D["A"] + D["F"]
    pred = {k: L[v.argmax(1)] for k, v in D.items()}
    out = {k: round(bacc(yT, v, labs), 4) for k, v in pred.items()}
    out["n_eval"] = len(T)
    out["F-A"] = boot(yT, pred["F"], pred["A"], gT, labs); out["F-B"] = boot(yT, pred["F"], pred["B"], gT, labs)
    out["A+F-A"] = boot(yT, pred["A+F"], pred["A"], gT, labs); out["A+F-A+B"] = boot(yT, pred["A+F"], pred["A+B"], gT, labs)
    out["per_class_A_vs_A+F"] = {l: [round(float(np.mean(pred["A"][yT == l] == l)), 3), round(float(np.mean(pred["A+F"][yT == l] == l)), 3)] for l in labs}
    res[fam] = out; log(fam, json.dumps(out))
    np.savez(f"{OUT}/fam_{fam}.npz", y=yT, g=gT, **{k.replace("+", "p"): v for k, v in D.items()})
json.dump(res, open(f"{OUT}/family_pool_check.json", "w"), indent=1)
log("done")
