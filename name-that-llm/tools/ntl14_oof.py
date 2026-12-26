# ntl14 judgement (kaggle-notes #26, 12-26): the in-domain adapted 4B reader of yasunorim/ntl14-dom (dom/oof_logits.npy: the all18
# adapter continued on train.csv, prompt-grouped 5 folds = the same folds as below) on the ntl13 stack, paired on the same rows.
#   S=SCRATCHPAD R=name-that-llm python3 -I tools/ntl14_oof.py DOM_DIR OUT_JSON   (after tools/restore; ntl13-tpu fetched)
import sys, json, os, runpy, importlib.util
import numpy as np
R=os.environ["R"]; S=os.environ["S"]; D=f"{S}/data/ntl"; DOM=sys.argv[1]
C = runpy.run_path(os.path.join(R, "tools/gap1219/cur.py"))
tr, cls, y, g, N, K = C["tr"], C["cls"], C["y"], C["g"], C["N"], C["K"]
base, fam, ba, boot, halves, z = C["base"], C["fam"], C["ba"], C["boot"], C["halves"], C["z"]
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
A18 = z(np.load(f"{D}/ntl13-tpu/qlr_all18/train_logits.npy").astype(float))
S13 = base + 8.0 * A18 + 3.0 * Rb; p13 = fam(S13).argmax(1)
res = {"ntl13": round(ba(p13), 4)}; assert abs(res["ntl13"] - 0.6787) < 1e-3, res
rep = json.load(open(f"{DOM}/report.json")); assert rep["classes"] == list(cls)
assert open(f"{DOM}/train_ids.csv").read().split()[1:] == tr.id.tolist(), "train order"
Ld = np.load(f"{DOM}/oof_logits.npy").astype(float); L0 = np.load(f"{DOM}/before_logits.npy").astype(float)
assert np.isfinite(Ld).all() and Ld.shape == (N, K)
res["report"] = {k: rep[k] for k in ("epochs", "lr", "oof_bacc", "before", "full_insample", "minutes")}
res["before_vs_jax_all18"] = round(float(np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(L0, A18)])), 5)   # torch T4 vs JAX: should be ~1
FAM = {"gpt": ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"], "gemini": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"]}
def inside_acc(P_, v):
    ii = [list(cls).index(q) for q in v]; pr = np.array(ii)[P_[:, ii].argmax(1)]; return round(float(np.mean([np.mean(pr[y == k] == k) for k in ii])), 4)
res["alone"] = {"dom_oof": round(ba(Ld.argmax(1)), 4), "all18": round(ba(A18.argmax(1)), 4)}
res["inside_alone"] = {k: {f: inside_acc(M, v) for f, v in FAM.items()} for k, M in (("dom", Ld), ("all18", A18))}
Zd = z(Ld)
V = {"dom_add": lambda w: S13 + w * Zd,                              # all18 kept at 8, dom added
     "dom_replace": lambda w: base + w * Zd + 3.0 * Rb,              # dom instead of all18
     "random_add": lambda w: S13 + w * z(np.random.RandomState(0).randn(N, K))}
W = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]
for k, mk in V.items():
    cache = {w: fam(mk(w)).argmax(1) for w in W}
    full = {w: ba(cache[w]) - ba(p13) for w in W}; bw = max(full, key=full.get); hv = {}
    for h in (0, 1):
        sel = np.where(np.isin(g, halves[h]))[0]; oth = np.where(~np.isin(g, halves[h]))[0]
        sc = {w: ba(cache[w], sel) - ba(p13, sel) for w in W}; ww = max(sc, key=sc.get)
        hv[f"half{h}"] = dict(w=ww, chosen=round(sc[ww], 4), confirm=round(ba(cache[ww], oth) - ba(p13, oth), 4))
    pn = cache[bw]; rec = {c: [round(float(np.mean(p13[y == j] == j)), 3), round(float(np.mean(pn[y == j] == j)), 3)] for j, c in enumerate(cls)}
    res[k] = dict(grid={w: round(v, 4) for w, v in full.items()}, best_w=bw, gain=round(full[bw], 4), ci=boot(pn, p13), **hv,
                  ci_by_w={w: boot(cache[w], p13, B=300) for w in W if w != bw and full[w] > 0.005},
                  inside={f: inside_acc(fam(mk(bw)), v) for f, v in FAM.items()}, recall=rec,
                  up=[c for c, (a, b) in rec.items() if b - a >= 0.03], down=[c for c, (a, b) in rec.items() if a - b >= 0.03])
print(json.dumps({k: (v if not isinstance(v, dict) or "grid" not in v else {kk: vv for kk, vv in v.items() if kk != "recall"}) for k, v in res.items()}, indent=1))
json.dump(res, open(sys.argv[2], "w"), indent=1)
