# ntl16 judgement (kaggle-notes #26, 12-26): likelihood features of small open models of other families (yasunorim/ntl16-lik-probe:
# Gemma-3-4B-pt, Gemma-4-E4B, Llama-3.2-3B, Qwen3-4B-base; 13 numbers per text and model) on the ntl13 stack, paired on the same rows.
# Reader: standardised features (+ differences between models) -> logistic regression fit on train folds (prompt-grouped, the
# same folds as the stack OOF); (a) 18-way log-proba added, (b) inside gpt / gemini-flash only (fit on those rows), added inside.
#   S=SCRATCHPAD R=name-that-llm python3 -I tools/ntl16_oof.py LIK_DIR OUT_JSON
import sys, os, json, runpy, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
R = os.environ["R"]; LD = sys.argv[1]
B = runpy.run_path(os.path.join(R, "tools/ntl14_gate/base13.py"))
cls, y, g, N, K, ba, boot, halves, fam, S13, P13, fold, FAMS, tr = [B[k] for k in ("cls","y","g","N","K","ba","boot","halves","fam","S13","P13","fold","FAM","tr")]
cl = list(cls); rep = json.load(open(f"{LD}/report.json")); assert rep["ids"] == tr.id.tolist(), "train order"
M = {k: np.load(f"{LD}/{k}.npy").astype(float) for k, v in rep["models"].items() if os.path.exists(f"{LD}/{k}.npy")}
res = {"ntl13": round(ba(P13), 4), "models": rep["models"], "used": sorted(M)}
FE = rep["feats"]; i_lp, i_en = FE.index("lp_mean"), FE.index("ent_mean")
def dprime(x, a, b):
    xa, xb = x[y == cl.index(a)], x[y == cl.index(b)]; return round(float((xa.mean() - xb.mean()) / np.sqrt(0.5 * (xa.var() + xb.var()) + 1e-12)), 3)
PAIRS = [("gemini-3.7-flash", "gemini-3.8-flash"), ("gemini-3.6-flash", "gemini-3.8-flash"), ("gpt-5.6-luna", "gpt-5.6-sol"),
         ("gpt-5.6-sol", "gpt-5.6-terra"), ("gpt-5.5", "gpt-5.6-terra"), ("glm-5.3", "claude-fable-5")]
cols, names = [], []
for k, F in M.items():
    cols.append(F); names += [f"{k}:{f}" for f in FE]
ks = sorted(M)
for a in ks:
    for b in ks:
        if a < b: cols.append(M[a][:, [i_lp, i_en]] - M[b][:, [i_lp, i_en]]); names += [f"{a}-{b}:lp", f"{a}-{b}:ent"]
X = np.concatenate(cols, 1); res["n_features"] = X.shape[1]
res["dprime_top"] = {f"{a}|{b}": sorted(((n, dprime(X[:, j], a, b)) for j, n in enumerate(names)), key=lambda t: -abs(t[1]))[:4] for a, b in PAIRS}
def oof_lr(rows_mask, labels, C):
    O = np.zeros((N, len(labels)))
    for k in range(5):
        a = rows_mask & (fold != k); sc = StandardScaler().fit(X[a])
        m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(sc.transform(X[a]), y[a])
        P = m.predict_log_proba(sc.transform(X[fold == k])); O[fold == k] = P[:, [list(m.classes_).index(cl.index(q)) for q in labels]]
    return O
W = [0.5, 1, 2, 3, 4, 6]
def judge(name, mk):
    cache = {w: fam(mk(w)).argmax(1) for w in W}; full = {w: ba(cache[w]) - ba(P13) for w in W}; bw = max(full, key=full.get); hv = {}
    for h in (0, 1):
        sel = np.where(np.isin(g, halves[h]))[0]; oth = np.where(~np.isin(g, halves[h]))[0]
        sc = {w: ba(cache[w], sel) - ba(P13, sel) for w in W}; ww = max(sc, key=sc.get); hv[f"half{h}"] = dict(w=ww, confirm=round(ba(cache[ww], oth) - ba(P13, oth), 4))
    pn = cache[bw]; rec = {c: [round(float(np.mean(P13[y == j] == j)), 3), round(float(np.mean(pn[y == j] == j)), 3)] for j, c in enumerate(cls)}
    res[name] = dict(grid={w: round(v, 4) for w, v in full.items()}, best_w=bw, gain=round(full[bw], 4), ci=boot(pn, P13), **hv,
                     up=[c for c, (a, b) in rec.items() if b - a >= 0.03], down=[c for c, (a, b) in rec.items() if a - b >= 0.03])
    print(name, json.dumps(res[name]), flush=True)
for C in (0.05, 0.5):
    L18 = oof_lr(np.ones(N, bool), cl, C); L18 -= L18.mean(1, keepdims=True)
    res[f"alone18_C{C}"] = round(ba(L18.argmax(1)), 4); judge(f"add18_C{C}", lambda w: S13 + w * L18)
    I = np.zeros((N, K)); ins = {}
    for f, v in FAMS.items():
        ii = [cl.index(q) for q in v]; Lf = oof_lr(np.isin(y, ii), v, C); I[:, ii] = Lf - Lf.mean(1, keepdims=True)
        pr = np.array(ii)[Lf.argmax(1)]; ins[f] = round(float(np.mean([np.mean(pr[y == k] == k) for k in ii])), 4)
    res[f"inside_alone_C{C}"] = ins; judge(f"inside_C{C}", lambda w: S13 + w * I)
rs = np.random.RandomState(0); Xr = X.copy(); X = X[rs.permutation(N)]           # control: features shuffled across rows
Lr = oof_lr(np.ones(N, bool), cl, 0.5); Lr -= Lr.mean(1, keepdims=True); judge("shuffled_control", lambda w: S13 + w * Lr); X = Xr
print(json.dumps({k: res[k] for k in res if k.startswith(("alone", "inside_alone", "dprime", "models"))}, indent=1))
json.dump(res, open(sys.argv[2], "w"), indent=1)
