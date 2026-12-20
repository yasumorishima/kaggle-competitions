# ntl11 (kaggle-notes #26, 12-19): own lab-proxy likelihood features (kernels/ntl11/ours_lik.py, GPU probe yasunorim/ntl11-lik-probe)
# added to the current best (ntl10-qlr4 = p18famev + 8 x Qwen3-4B LoRA reader, LB 0.555) on the prompt-grouped OOF.
# Classifier fits: A train-only (prompt-grouped 5 folds), B pool sample only (2,160 rows, never sees train), C pool + other train folds.
# Configuration (fit x model set x weight) chosen on half of the prompts and confirmed on the other half; full-data best with a
# prompt bootstrap 95% interval; per-class recall; 1,600-row LB-like draws.
#   python3 -I lik_oof.py TRAIN_CSV STACK_OOF_DIR EVIDENCE_NPZ H_NPY QLR4_DIR LIK_DIR OUT_JSON
import sys, json, os, importlib.util
import numpy as np, pandas as pd
TRAIN, OD, EV, HN, Q4, LD, OUT = sys.argv[1:8]
here = os.path.dirname(os.path.abspath(__file__))
def mod(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
FE = mod("fe", f"{here}/../kernels/ntl6/ours_famev.py"); LK = mod("lk", f"{here}/../kernels/ntl11/ours_lik.py")
tr = pd.read_csv(TRAIN); ids = pd.read_csv(f"{OD}/oof_ids.csv"); assert (ids.id.values == tr.id.values).all()
cls = np.array(json.load(open(f"{OD}/oof_meta.json"))["classes"]); K = len(cls)
y = np.searchsorted(cls, tr.model.values); g = tr.prompt_id.values; N = len(y)
L0 = np.load(f"{OD}/oof_logp.npy").astype(float); H = np.load(HN).astype(float)
E = np.load(EV); P18 = E["P18"]; Ffam = {k: E[f"F_{k}"] for k in FE.FAMILIES}
di = pd.read_csv(f"{Q4}/train_ids.csv"); assert (di.id.values == tr.id.values).all()
LD4 = np.load(f"{Q4}/train_logits.npy").astype(float); Z4 = (LD4 - LD4.mean(1, keepdims=True)) / (LD4.std(1, keepdims=True) + 1e-9)
rep = json.load(open(f"{LD}/report.json")); assert rep["train_ids"] == tr.id.tolist()
nt, npool = rep["n_train"], rep["n_pool"]; ypool = np.searchsorted(cls, np.array(rep["pool_model"]))
Fd = {m: np.load(f"{LD}/{m}.npz")["F"] for m, v in rep["models"].items() if isinstance(v, dict)}
print("models", {m: rep["models"][m] if isinstance(rep["models"][m], str) else rep["models"][m]["nan_rows"] for m in rep["models"]})
fam_of = {c: f for f, cs in FE.FAMILIES.items() for c in cs}; fam_of = {c: fam_of.get(c, c) for c in cls}
def ba(p, idx): return float(np.mean([np.mean(p[idx][y[idx] == k] == k) for k in range(K) if (y[idx] == k).any()]))
def boot(pn, pb, idx, B=1000):
    gi = g[idx]; uo = np.unique(gi); rows = {k: idx[gi == k] for k in uo}; r = np.random.RandomState(0); bs = []
    for _ in range(B):
        s = np.concatenate([rows[k] for k in r.choice(uo, len(uo))]); bs.append(ba(pn, s) - ba(pb, s))
    return np.percentile(bs, [2.5, 97.5]).round(4).tolist()
up = np.unique(g); fo = {p: i % 5 for i, p in enumerate(np.random.RandomState(11).permutation(up))}; fold = np.array([fo[p] for p in g])
SETS = {"all": None, "glm_ref": ["glm4_9b", "llama31_8b"], "noqwen4": ["glm4_9b", "llama31_8b", "qwen3_8b_inst"], "glm_only": ["glm4_9b"], "qwen8_only": ["qwen3_8b_inst"]}
LIK = {}; alone = {}
for sn, ms in SETS.items():
    sub = {m: Fd[m] for m in Fd if ms is None or m in ms}
    if not sub or (ms and len(sub) < len(ms)): continue
    X = LK.make_X(sub); Xt, Xp = X[:nt], X[nt:]
    A = np.zeros((N, K)); C = np.zeros((N, K))
    for f in range(5):
        a = fold != f
        A[~a] = LK.fit_predict(Xt[a], y[a], Xt[~a], K, C=0.1)
        C[~a] = LK.fit_predict(np.vstack([Xp, Xt[a]]), np.concatenate([ypool, y[a]]), Xt[~a], K, C=0.1)
    B_ = LK.fit_predict(Xp, ypool, Xt, K, C=0.1)
    for fn, M in (("A", A), ("B", B_), ("C", C)):
        LIK[f"{sn}/{fn}"] = M; alone[f"{sn}/{fn}"] = round(ba(M.argmax(1), np.arange(N)), 4)
print("lik alone bacc", alone)
base = L0 + 0.25 * H + 0.35 * P18 + 8.0 * Z4
fam = lambda S_: FE.apply_famev(S_, Ffam, list(cls), 0.5, 0.4)[0].argmax(1)
allr = np.arange(N); pb = fam(base); W = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
cache = {(k, w): fam(base + w * M) for k, M in LIK.items() for w in W}
res = {"cur_best": round(ba(pb, allr), 4), "lik_alone": alone, "n_configs": len(cache)}
halves = np.array_split(np.random.RandomState(7).permutation(np.unique(g)), 2)
for h in (0, 1):
    sel = np.where(np.isin(g, halves[h]))[0]; oth = np.where(~np.isin(g, halves[h]))[0]
    sc = {c: ba(p, sel) - ba(pb, sel) for c, p in cache.items()}; bc = max(sc, key=sc.get)
    res[f"half{h}"] = dict(chosen=list(bc), chosen_gain=round(sc[bc], 4), confirm_gain=round(ba(cache[bc], oth) - ba(pb, oth), 4),
                           ci=boot(cache[bc], pb, oth))
full = {c: ba(p, allr) - ba(pb, allr) for c, p in cache.items()}; bc = max(full, key=full.get); pn = cache[bc]
res["grid"] = {f"{c[0]}@{c[1]}": round(v, 4) for c, v in sorted(full.items(), key=lambda t: -t[1])[:25]}
res["by_fit"] = {k: round(max(full[(k, w)] for w in W), 4) for k in LIK}
res["full_best"] = dict(cfg=list(bc), gain=round(full[bc], 4), ci=boot(pn, pb, allr), changed=int((pn != pb).sum()),
                        fixed=int(((pn == y) & (pb != y)).sum()), broken=int(((pn != y) & (pb == y)).sum()))
cross = lambda p: int(sum(1 for a, b in zip(y, p) if a != b and fam_of[cls[a]] != fam_of[cls[b]]))
res["errors"] = {"cur": dict(within=int((pb != y).sum()) - cross(pb), cross=cross(pb)), "lik": dict(within=int((pn != y).sum()) - cross(pn), cross=cross(pn))}
res["recall"] = {c: [round(float(np.mean(pb[y == k] == k)), 3), round(float(np.mean(pn[y == k] == k)), 3)] for k, c in enumerate(cls)}
res["classes_up_0.03"] = [c for c, (a, b) in res["recall"].items() if b - a >= 0.03]
res["classes_down_0.03"] = [c for c, (a, b) in res["recall"].items() if a - b >= 0.03]
rs = np.random.RandomState(5); gs = []
for _ in range(300):
    w_ = rs.dirichlet(np.full(K, 5.0)); pr = w_[y] / np.bincount(y)[y]; idx = rs.choice(N, 1600, p=pr / pr.sum()); gs.append(ba(pn, idx) - ba(pb, idx))
res["lbdraw_1600_alpha5"] = dict(mean=round(float(np.mean(gs)), 4), sd=round(float(np.std(gs)), 4), p05_p95=np.percentile(gs, [5, 95]).round(4).tolist())
print(json.dumps(res, indent=1)); json.dump(res, open(OUT, "w"), indent=1)
