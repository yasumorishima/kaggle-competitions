# ntl12 step (3) (kaggle-notes #26, 12-19): exact-model likelihood reader (GLM-5.3 + GLM-5.3-Flash per-passage features)
# added to the current best (ntl10-qlr4 = p18famev + 8 x Qwen3-4B LoRA reader, LB 0.555) on the prompt-grouped OOF.
# Own code. The reader: class-balanced multinomial LR on the likelihood summaries (raw + centred within the prompt group),
# fit on the other 4 prompt folds (train-only: the pool has no such scores yet). Variants: flash only / glm53 only / both.
# Weight chosen on half of the prompts, confirmed on the other half; bootstrap CI over prompts; random-feature no-op control.
#   python3 -I glmlik_oof.py TRAIN_CSV FEAT_CSV OUT_JSON      (env S = scratchpad, R = name-that-llm dir, as tools/gap1219/cur.py)
import sys, json, os, runpy
import numpy as np, pandas as pd
TRAIN, FEAT, OUT = sys.argv[1:4]
CENTRE = os.environ.get("CENTRE", "1") == "1"   # 0: raw summaries only (the test has no prompt ids)
C = runpy.run_path(os.path.join(os.environ["R"], "tools/gap1219/cur.py"))
tr, cls, y, g, N, K = C["tr"], C["cls"], C["y"], C["g"], C["N"], C["K"]
base, Z4, fam, ba, boot, halves = C["base"], C["Z4"], C["fam"], C["ba"], C["boot"], C["halves"]
F = pd.read_csv(FEAT).set_index("id").loc[tr.id]
up = np.unique(g); fo = {p: i % 5 for i, p in enumerate(np.random.RandomState(11).permutation(up))}; fold = np.array([fo[p] for p in g])
def centre(X): return X - pd.DataFrame(X).groupby(g).transform("mean").values
def feats(tags):
    cols = [c for c in F.columns if c.split(":")[0] in tags and not c.endswith(("n_tok", "tok_per_char"))]
    X = F[cols].values.astype(float)
    if len(tags) == 2:   # model-vs-model differences of the same summary
        fl = [c for c in cols if c.startswith("flash:")]
        X = np.column_stack([X, F[fl].values - F[[c.replace("flash:", "glm53:") for c in fl]].values])
    X = np.where(np.isfinite(X), X, np.nanmedian(X, 0)); return np.column_stack(([X, centre(X)] if CENTRE else [X]) + [np.log1p(F["flash:n_tok"].values if "flash" in tags else F["glm53:n_tok"].values)])
from sklearn.linear_model import LogisticRegression
def reader(X, Cr=0.1):
    D = np.zeros((N, K))
    for f in range(5):
        a = fold != f; mu, sd = X[a].mean(0), X[a].std(0) + 1e-9
        m = LogisticRegression(C=Cr, max_iter=3000, class_weight="balanced").fit(np.clip((X[a] - mu) / sd, -8, 8), y[a])
        D[~a] = m.decision_function(np.clip((X[~a] - mu) / sd, -8, 8))
    return (D - D.mean(1, keepdims=True)) / (D.std(1, keepdims=True) + 1e-9)
R = {"both": reader(feats(("flash", "glm53"))), "flash": reader(feats(("flash",))), "glm53": reader(feats(("glm53",))),
     "random": reader(np.random.RandomState(0).randn(N, 48))}
cur = base + 8.0 * Z4; pb = fam(cur).argmax(1); allr = np.arange(N)
res = {"cur_best": round(ba(pb), 4), "alone": {k: round(ba(M.argmax(1)), 4) for k, M in R.items()}}
W = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
cache = {(k, w): fam(cur + w * M).argmax(1) for k, M in R.items() for w in W}
for k in R:
    full = {w: ba(cache[(k, w)]) - ba(pb) for w in W}; bw = max(full, key=full.get); pn = cache[(k, bw)]
    hv = {}
    for h in (0, 1):
        sel = np.where(np.isin(g, halves[h]))[0]; oth = np.where(~np.isin(g, halves[h]))[0]
        sc = {w: ba(cache[(k, w)], sel) - ba(pb, sel) for w in W}; ww = max(sc, key=sc.get)
        hv[f"half{h}"] = dict(w=ww, chosen=round(sc[ww], 4), confirm=round(ba(cache[(k, ww)], oth) - ba(pb, oth), 4))
    rec = {c: [round(float(np.mean(pb[y == j] == j)), 3), round(float(np.mean(pn[y == j] == j)), 3)] for j, c in enumerate(cls)}
    res[k] = dict(grid={w: round(v, 4) for w, v in full.items()}, best_w=bw, gain=round(full[bw], 4), ci=boot(pn, pb), **hv,
                  triangle={c: rec[c] for c in ("glm-5.3", "glm-5.3-flash", "claude-fable-5")},
                  up=[c for c, (a, b) in rec.items() if b - a >= 0.03], down=[c for c, (a, b) in rec.items() if a - b >= 0.03])
print(json.dumps(res, indent=1)); json.dump(res, open(OUT, "w"), indent=1)
