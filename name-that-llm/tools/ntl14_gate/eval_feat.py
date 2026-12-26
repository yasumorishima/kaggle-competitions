# paired OOF vs ntl13 stack: S13 + w*inside(feature) for given feature files (family-restricted decision scores)
import os, sys, json, runpy, numpy as np
B = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "base13.py"))
cls, y, g, N, K, ba, boot, halves, fam, S13, P13, FAMS = [B[k] for k in ("cls","y","g","N","K","ba","boot","halves","fam","S13","P13","FAM")]
cl = list(cls)
def inside_from(F, v):
    ii = [cl.index(q) for q in v]; O = np.zeros((N, K))
    s = F - F.max(1, keepdims=True); ls = s - np.log(np.exp(s).sum(1, keepdims=True)); O[:, ii] = ls - ls.mean(1, keepdims=True); return O
def inside_acc(P_, v):
    ii = [cl.index(q) for q in v]; pr = np.array(ii)[P_[:, ii].argmax(1)]; return round(float(np.mean([np.mean(pr[y == k] == k) for k in ii])), 4)
W = [0.25, 0.5, 1, 2, 3, 4, 6]
res = {"ntl13": round(ba(P13), 4)}
for spec in sys.argv[1:]:
    # spec = name=famname:file[,famname:file]  (several families combined)
    name, parts = spec.split("=")
    M = np.zeros((N, K)); alone = {}
    for part in parts.split(","):
        f, path = part.split(":"); F = np.load(path).astype(float); v = FAMS[f]
        M += inside_from(F, v); ii=[cl.index(q) for q in v]
        Pf = np.full((N, K), -1e9); Pf[:, ii] = F; alone[f] = inside_acc(Pf, v)
    cache = {w: fam(S13 + w * M).argmax(1) for w in W}
    full = {w: ba(cache[w]) - ba(P13) for w in W}; bw = max(full, key=full.get); hv = {}
    for h in (0, 1):
        sel = np.where(np.isin(g, halves[h]))[0]; oth = np.where(~np.isin(g, halves[h]))[0]
        sc = {w: ba(cache[w], sel) - ba(P13, sel) for w in W}; ww = max(sc, key=sc.get)
        hv[f"half{h}"] = dict(w=ww, confirm=round(ba(cache[ww], oth) - ba(P13, oth), 4))
    pn = cache[bw]
    rec = {c: [round(float(np.mean(P13[y == j] == j)), 3), round(float(np.mean(pn[y == j] == j)), 3)] for j, c in enumerate(cls) if any(c in v for v in FAMS.values())}
    res[name] = dict(alone_inside=alone, inside_ntl13={f: inside_acc(fam(S13), v) for f, v in FAMS.items()},
                     grid={w: round(x, 4) for w, x in full.items()}, best_w=bw, gain=round(full[bw], 4), ci=boot(pn, P13), **hv, recall=rec)
    print(name, json.dumps(res[name]), flush=True)
if os.environ.get("OUTJ"): json.dump(res, open(os.environ["OUTJ"], "w"), indent=1)
