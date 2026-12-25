# ntl13 judgement (kaggle-notes #26, 12-25): the 4B readers of yasunorim/ntl13-tpu (qlr_fam / qlr_all18 train_logits.npy, JAX)
# on the ntl12 stack, prompt-grouped OOF. train.csv is never used to fit those adapters (pool v19 rows only, filtered against
# train prompts as in ntl10), so their train logits are out-of-sample.
#   S=SCRATCHPAD R=name-that-llm python3 -I tools/ntl13_oof.py OUT_JSON   (after tools/restore; data/ntl/ntl13-tpu/qlr_*/ fetched)
import sys, json, os, runpy, importlib.util
import numpy as np
R=os.environ["R"]; S=os.environ["S"]; D=f"{S}/data/ntl"
C = runpy.run_path(os.path.join(R, "tools/gap1219/cur.py"))
tr, cls, y, g, N, K = C["tr"], C["cls"], C["y"], C["g"], C["N"], C["K"]
base, Z4, fam, ba, boot, halves, z = C["base"], C["Z4"], C["fam"], C["ba"], C["boot"], C["halves"], C["z"]
sp = importlib.util.spec_from_file_location("og", os.path.join(R, "kernels/ntl12/ours_glmflash.py"))
OG = importlib.util.module_from_spec(sp); sp.loader.exec_module(OG)
def load(d, tag):
    r = json.load(open(f"{d}/report.json")); assert r["ids"] == tr.id.tolist() and r["tag"] == tag
    o = list(r["orders"])[0]; return np.load(f"{d}/{tag}_o{o}.npz")["F"]
Xb = OG.reader_X(load(f"{D}/ntl12-flash-train/lik", "flash"), load(f"{D}/ntl12-glm53-train/lik", "glm53"))
up = np.unique(g); fo = {p: i % 5 for i, p in enumerate(np.random.RandomState(11).permutation(up))}; fold = np.array([fo[p] for p in g])
Rb = np.zeros((N, K))
for f in range(5):
    a = fold != f; Rb[~a] = OG.reader_fit_predict(Xb[a], y[a], Xb[~a], K, C=0.1)
cur0 = base + 8.0 * Z4; S12 = cur0 + 3.0 * Rb; p12 = fam(S12).argmax(1)
res = {"cur_best_ntl10": round(ba(fam(cur0).argmax(1)), 4), "ntl12": round(ba(p12), 4)}
assert abs(res["cur_best_ntl10"] - 0.6016) < 1e-3 and abs(res["ntl12"] - 0.6568) < 1e-3, res
FAM = {"gpt": ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"], "gemini": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"]}
def inside(L):                      # within-family log-softmax, centred; 0 elsewhere
    O = np.zeros_like(L)
    for v in FAM.values():
        ii = [list(cls).index(q) for q in v]; s = L[:, ii]; s = s - s.max(1, keepdims=True); ls = s - np.log(np.exp(s).sum(1, keepdims=True))
        O[:, ii] = ls - ls.mean(1, keepdims=True)
    return O
L = {k: np.load(f"{D}/ntl13-tpu/qlr_{k}/train_logits.npy").astype(float) for k in ("fam", "all18")}
L4 = np.load(f"{D}/qlr4_1219/train_logits.npy").astype(float)
res["alone"] = {k: round(ba(v.argmax(1)), 4) for k, v in L.items()} | {"ntl10_4b": round(ba(L4.argmax(1)), 4)}
def inside_acc(P_, v):
    ii = [list(cls).index(q) for q in v]; pr = np.array(ii)[P_[:, ii].argmax(1)]; return round(float(np.mean([np.mean(pr[y == k] == k) for k in ii])), 4)
res["inside_alone"] = {k: {f: inside_acc(M, v) for f, v in FAM.items()} for k, M in (("fam", L["fam"]), ("all18", L["all18"]), ("ntl10_4b", L4))}
res["inside_ntl12"] = {f: inside_acc(fam(S12), v) for f, v in FAM.items()}
V = {"fam_add_z": ("add", z(L["fam"])), "fam_add_inside": ("add", inside(L["fam"])),
     "all18_add_z": ("add", z(L["all18"])), "all18_replaceZ4": ("rep", z(L["all18"])),
     "random_add": ("add", z(np.random.RandomState(0).randn(N, K)))}
W = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]
for k, (mode, M) in V.items():
    mk = (lambda w: S12 + w * M) if mode == "add" else (lambda w: base + w * M + 3.0 * Rb)
    cache = {w: fam(mk(w)).argmax(1) for w in W}
    full = {w: ba(cache[w]) - ba(p12) for w in W}; bw = max(full, key=full.get); hv = {}
    for h in (0, 1):
        sel = np.where(np.isin(g, halves[h]))[0]; oth = np.where(~np.isin(g, halves[h]))[0]
        sc = {w: ba(cache[w], sel) - ba(p12, sel) for w in W}; ww = max(sc, key=sc.get)
        hv[f"half{h}"] = dict(w=ww, chosen=round(sc[ww], 4), confirm=round(ba(cache[ww], oth) - ba(p12, oth), 4))
    pn = cache[bw]; rec = {c: [round(float(np.mean(p12[y == j] == j)), 3), round(float(np.mean(pn[y == j] == j)), 3)] for j, c in enumerate(cls)}
    res[k] = dict(grid={w: round(v, 4) for w, v in full.items()}, best_w=bw, gain=round(full[bw], 4), ci=boot(pn, p12), **hv,
                  inside={f: inside_acc(fam(mk(bw)), v) for f, v in FAM.items()},
                  up=[c for c, (a, b) in rec.items() if b - a >= 0.03], down=[c for c, (a, b) in rec.items() if a - b >= 0.03], recall=rec)
print(json.dumps({k: (v if not isinstance(v, dict) or "grid" not in v else {kk: vv for kk, vv in v.items() if kk != "recall"}) for k, v in res.items()}, indent=1))
json.dump(res, open(sys.argv[1], "w"), indent=1)
