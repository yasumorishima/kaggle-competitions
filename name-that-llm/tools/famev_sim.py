# Pool sibling evidence on a stand-in stack, scored on train.csv (kaggle-notes #26, 12-08).
# Stand-in stack S (18 classes) = z(LinearSVC on Open Pool v19, 1,500 per model, off train topics) + z(LinearSVC on train,
# prompt-grouped 5-fold OOF): it knows the pool and train like the public readers do, and never saw the scored rows.
# Component (ours_famev): for a row whose top answer is in claude / gpt / gemini and whose within-family top-two gap
# (softmax inside the family) is below g, add lam * F_fam (z-scored pool within-family LinearSVC, family_pool_check.py)
# to that family's columns.  lam, g are chosen on half of the prompts and reported on the other half (and swapped).
#   python3 -I famev_sim.py TRAIN_CSV POOL_V22_PARQUET FAM_DIR OUT_DIR
import sys, json, itertools, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from scipy.sparse import hstack

TRAIN, POOL, FAMDIR, OUT = sys.argv[1:5]
tr = pd.read_csv(TRAIN); cls = sorted(tr.model.unique()); y = np.asarray(tr.model.values, dtype=object); g = np.asarray(tr.prompt_id.values, dtype=object)
pool = pd.read_parquet(POOL, columns=["text", "model", "max_cos_train", "max_sim_train_prompt", "flag_train_prompt_regen",
                                      "flag_near_train_prompt", "n_words"]).iloc[:238750]
pool = pool[(~pool.flag_train_prompt_regen) & (~pool.flag_near_train_prompt) & (pool.max_cos_train < 0.5)
            & (pool.max_sim_train_prompt < 0.5) & pool.n_words.between(35, 300)]
samp = pd.concat([d.sample(min(1500, len(d)), random_state=1) for _, d in pool.groupby("model")])
w = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=3, max_features=150000)
c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=5, max_features=200000, lowercase=False)
ft = np.concatenate([samp.text.values, tr.text.values]); w.fit(ft); c.fit(ft)
X = lambda t: hstack([w.transform(t), c.transform(t)]).tocsr()
zs = lambda D: (D - D.mean(1, keepdims=True)) / (D.std(1, keepdims=True) + 1e-9)
XT = X(tr.text.values)
P = LinearSVC(C=0.5, class_weight="balanced").fit(X(samp.text.values), samp.model.values); assert list(P.classes_) == cls
DP = zs(P.decision_function(XT))
DT = np.zeros_like(DP); perm = np.random.RandomState(0).permutation(np.unique(g))
for f in np.array_split(perm, 5):
    m = np.isin(g, f); clf = LinearSVC(C=0.5, class_weight="balanced").fit(XT[~m], y[~m]); DT[m] = zs(clf.decision_function(XT[m]))
S0 = DP + DT
FAM = {k: np.load(f"{FAMDIR}/fam_{k}.npz", allow_pickle=True) for k in ("claude", "gpt", "gemini")}
fcols = {k: [cls.index(l) for l in sorted(set(FAM[k]["y"]))] for k in FAM}
# family evidence for every train row: the npz rows are the family's train rows in train order; other rows need F too ->
# refit is not needed: a row only gets the family evidence when its top answer is in that family, and rows of other
# families get F from the same pool model.  So recompute F for all rows here.
famF = {}
for k in FAM:
    labs = [cls[i] for i in fcols[k]]
    pf = pool[pool.model.isin(labs)]
    full = pd.read_parquet(POOL, columns=["text", "model", "max_cos_train", "max_sim_train_prompt", "flag_train_prompt_regen",
                                          "flag_near_train_prompt", "n_words"])
    full = full[full.model.isin(labs) & (~full.flag_train_prompt_regen) & (~full.flag_near_train_prompt) & (full.max_cos_train < 0.5)
                & (full.max_sim_train_prompt < 0.5) & full.n_words.between(35, 300)]
    sF = pd.concat([d.sample(min(3000, len(d)), random_state=0) for _, d in full.groupby("model")])
    wf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=3, max_features=100000)
    cf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=5, max_features=150000, lowercase=False)
    ftf = np.concatenate([sF.text.values, tr.text.values]); wf.fit(ftf); cf.fit(ftf)
    Xf = lambda t: hstack([wf.transform(t), cf.transform(t)]).tocsr()
    m = LinearSVC(C=0.5, class_weight="balanced").fit(Xf(sF.text.values), sF.model.values); assert list(m.classes_) == labs
    famF[k] = zs(m.decision_function(Xf(tr.text.values)))
    print(k, "family evidence ready", flush=True)

def bacc(p, idx=None):
    yy, pp = (y, p) if idx is None else (y[idx], p[idx])
    return float(np.mean([np.mean(pp[yy == l] == l) for l in cls if (yy == l).any()]))

def apply(S, lam, gap):
    S = S.copy(); top = S.argmax(1); changed = 0
    for k, cols in fcols.items():
        cols = np.array(cols); rows = np.isin(top, cols)
        if not rows.any():
            continue
        sub = S[np.ix_(rows, cols)]; p = np.exp(sub - sub.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        t2 = np.sort(p, 1)[:, -2:]; close = (t2[:, 1] - t2[:, 0]) < gap
        ri = np.where(rows)[0][close]
        S[np.ix_(ri, cols)] += lam * famF[k][ri]
    return S

TEMP = [1.0, 2.0]  # stand-in stacks of different sharpness: S0 * T
grid = list(itertools.product([0.25, 0.5, 1.0, 2.0], [0.2, 0.4, 0.65, 1.01]))
ug = np.unique(g); halves = np.array_split(np.random.RandomState(7).permutation(ug), 2)
res = {}
for T in TEMP:
    S = S0 * T; base = S.argmax(1)
    r = {"stand_in_bacc": round(bacc(np.array(cls)[base]), 4)}
    for h in (0, 1):
        sel = np.isin(g, halves[h]); oth = ~sel
        sc = {(lam, gap): bacc(np.array(cls)[apply(S, lam, gap).argmax(1)], np.where(sel)[0]) - bacc(np.array(cls)[base], np.where(sel)[0]) for lam, gap in grid}
        best = max(sc, key=sc.get)
        pn = np.array(cls)[apply(S, *best).argmax(1)]; pb = np.array(cls)[base]
        oi = np.where(oth)[0]; og = g[oi]; uo = np.unique(og); idx = {k2: oi[og == k2] for k2 in uo}; rr = np.random.RandomState(0); bs = []
        for _ in range(1000):
            s = np.concatenate([idx[k2] for k2 in rr.choice(uo, len(uo))]); bs.append(bacc(pn, s) - bacc(pb, s))
        r[f"half{h}"] = dict(chosen=best, chosen_gain=round(sc[best], 4), confirm_gain=round(bacc(pn, oi) - bacc(pb, oi), 4),
                             ci=np.percentile(bs, [2.5, 97.5]).round(4).tolist(), rows_changed=int((pn != pb).sum()))
    fx = (0.5, 0.65); pn = np.array(cls)[apply(S, *fx).argmax(1)]; pb = np.array(cls)[base]
    r["fixed_0.5_0.65_full"] = dict(gain=round(bacc(pn) - bacc(pb), 4), rows_changed=int((pn != pb).sum()),
                                     fixed=int(((pn == y) & (pb != y)).sum()), broken=int(((pn != y) & (pb == y)).sum()))
    res[f"T{T}"] = r; print(T, json.dumps(r), flush=True)
json.dump(res, open(f"{OUT}/famev_sim.json", "w"), indent=1)

# Stronger stand-ins: S0 + kappa * onehot(true) + Gumbel noise (errors independent of the pool evidence -> optimistic
# side; the real stack also learned from the pool, so its errors overlap more with F's). kappa set to reach ~0.55 / 0.65 / 0.73.
np.savez(f"{OUT}/famev_S0.npz", S0=S0, y=y, g=g, **{f"F_{k}": v for k, v in famF.items()})
Y1 = (y[:, None] == np.array(cls)[None, :]).astype(float); strong = {}
for target in (0.55, 0.65, 0.73):
    best_k = None
    for kappa in np.arange(0.0, 8.01, 0.1):
        rs = np.random.RandomState(11); Sk = S0 + kappa * Y1 + rs.gumbel(size=S0.shape) * 1.0
        if bacc(np.array(cls)[Sk.argmax(1)]) >= target:
            best_k = kappa; break
    rs = np.random.RandomState(11); Sk = S0 + best_k * Y1 + rs.gumbel(size=S0.shape) * 1.0; pb = np.array(cls)[Sk.argmax(1)]
    row = {"kappa": round(float(best_k), 2), "base": round(bacc(pb), 4)}
    for lam, gap in ((0.25, 0.4), (0.5, 0.65), (1.0, 0.65), (2.0, 1.01)):
        pn = np.array(cls)[apply(Sk, lam, gap).argmax(1)]; ug2 = np.unique(g); idx = {k2: np.where(g == k2)[0] for k2 in ug2}
        rr = np.random.RandomState(0); bs = []
        for _ in range(500):
            s = np.concatenate([idx[k2] for k2 in rr.choice(ug2, len(ug2))]); bs.append(bacc(pn, s) - bacc(pb, s))
        row[f"lam{lam}_gap{gap}"] = dict(gain=round(bacc(pn) - bacc(pb), 4), ci=np.percentile(bs, [2.5, 97.5]).round(4).tolist(),
                                         changed=int((pn != pb).sum()), fixed=int(((pn == y) & (pb != y)).sum()), broken=int(((pn != y) & (pb == y)).sum()))
    strong[str(target)] = row; print("strong", target, json.dumps(row), flush=True)
json.dump({"weak": res, "strong": strong}, open(f"{OUT}/famev_sim.json", "w"), indent=1)
