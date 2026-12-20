# Why ntl7-prel (OOF +0.016) scored LB -0.002 vs ntl6-p18famev (kaggle-notes #26, 12-12).
# Rebuilds p18famev and ntl7 (ngram 0.75, prel 0.5) on the prompt-grouped OOF from saved pieces, then:
#   lbdraw    1,600-row public-LB-like draws (rows sampled with unequal per-class rates, Dirichlet(alpha) shares; the two
#             pool readers re-centred inside the groups of the drawn rows) -> spread of the paired gain one LB pair can show
#   small     groups that keep only 20 % / 10 % of each prompt's rows (avg 3.6 / 1.8 rows per group, many singletons)
#   gem       the gemini-3.7 <-> 3.8 swap: its share of the OOF gain, and the pool's gemini-3.7 rows (routing-risk flag)
#   transfer  OOF gain vs LB gain of our earlier parts
#   python3 -I prel_transfer.py TRAIN_CSV OOF_DIR EVIDENCE_NPZ H_NPY RAW_NPZ POOL_PARQUET OUT_JSON
import sys, json, os, importlib.util
import numpy as np, pandas as pd
TRAIN, OD, EV, HN, RAW, POOL, OUT = sys.argv[1:8]
here = os.path.dirname(os.path.abspath(__file__))
def mod(n, p, extra=None):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    if extra: m.__dict__.update(extra)
    s.loader.exec_module(m); return m
RF = mod("rf", f"{here}/rel_feats.py"); FE = mod("fe", f"{here}/../kernels/ntl6/ours_famev.py")
PR = mod("pr", f"{here}/../kernels/ntl7/ours_prel.py", {"dense": RF.dense, "centre": RF.centre})
tr = pd.read_csv(TRAIN); ids = pd.read_csv(f"{OD}/oof_ids.csv"); assert (ids.id.values == tr.id.values).all()
cls = np.array(json.load(open(f"{OD}/oof_meta.json"))["classes"]); K = len(cls)
y = np.searchsorted(cls, tr.model.values); g = tr.prompt_id.values; N = len(y)
L0 = np.load(f"{OD}/oof_logp.npy").astype(float); H = np.load(HN).astype(float)
E = np.load(EV); P18 = E["P18"]; Ffam = {k: E[f"F_{k}"] for k in FE.FAMILIES}; R = np.load(RAW)
def ba(p, idx):
    yy = y[idx]; pp = p[idx]; return float(np.mean([np.mean(pp[yy == k] == k) for k in range(K) if (yy == k).any()]))
def pred(idx, G, a=0.75, b=0.5):
    base = L0[idx] + 0.25 * H[idx] + 0.35 * P18[idx]; Fk = {k: v[idx] for k, v in Ffam.items()}
    pb = FE.apply_famev(base, Fk, list(cls), 0.5, 0.4)[0].argmax(1)
    NG = PR._zs(RF.centre(R["dN"][idx], G) + R["cN"]); PL = PR._zs(RF.centre(R["dS"][idx], G) + R["cS"])
    pn = FE.apply_famev(base + a * NG + b * PL, Fk, list(cls), 0.5, 0.4)[0].argmax(1)
    return pb, pn
allr = np.arange(N); pb, pn = pred(allr, g)
gain = lambda pb_, pn_, idx: float(np.mean([np.mean(pn_[y[idx] == k] == k) - np.mean(pb_[y[idx] == k] == k) for k in range(K) if (y[idx] == k).any()]))
res = {"oof": {"p18famev": round(ba(np.r_[pb], allr), 4), "ntl7": round(ba(pn, allr), 4),
               "changed": int((pb != pn).sum()), "fixed": int(((pn == y) & (pb != y)).sum()), "broken": int(((pn != y) & (pb == y)).sum())}}
print(res)
# lbdraw
rs = np.random.RandomState(5); out = {}
for alpha in (1e6, 5.0, 2.0):
    gs = []
    for _ in range(300):
        w = rs.dirichlet(np.full(K, alpha)) if alpha < 1e5 else np.full(K, 1 / K)
        pr_ = w[y] / np.bincount(y)[y]; pr_ = pr_ / pr_.sum()
        idx = np.sort(rs.choice(N, 1600, replace=True, p=pr_))
        a, b = pred(idx, g[idx]); gs.append(ba(b, np.arange(len(idx))) if False else
                                            float(np.mean([np.mean(b[y[idx] == k] == k) - np.mean(a[y[idx] == k] == k) for k in range(K) if (y[idx] == k).any()])))
    gs = np.array(gs)
    out[f"alpha{'inf' if alpha > 1e5 else alpha}"] = dict(mean=round(gs.mean(), 4), sd=round(gs.std(), 4),
        p05_p95=np.percentile(gs, [5, 95]).round(4).tolist(), share_le_minus0002=round(float((gs <= -0.002).mean()), 3))
res["lbdraw_1600"] = out; print("lbdraw", out)
# small groups
sm = {}
for fr in (0.2, 0.1):
    keep = np.where(np.random.RandomState(13).rand(N) < fr)[0]; a, b = pred(keep, g[keep])
    sz = pd.Series(g[keep]).value_counts()
    sm[f"keep{int(fr * 100)}"] = dict(rows=int(len(keep)), mean_group=round(float(sz.mean()), 2), singletons=int((sz == 1).sum()),
                                     gain=round(gain(a, b, np.arange(len(keep))) if False else
                                                float(np.mean([np.mean(b[y[keep] == k] == k) - np.mean(a[y[keep] == k] == k) for k in range(K) if (y[keep] == k).any()])), 4))
res["small_groups"] = sm; print("small", sm)
# gemini swap share of the gain
rec = lambda p, k: float(np.mean(p[y == k] == k))
c37, c38 = [int(np.where(cls == c)[0][0]) for c in ("gemini-3.7-flash", "gemini-3.8-flash")]
d = {c: round(rec(pn, k) - rec(pb, k), 3) for k, c in enumerate(cls)}
res["gem"] = {"recall_delta": d, "gemini_pair_share_of_gain": round((d["gemini-3.7-flash"] + d["gemini-3.8-flash"]) / K, 4),
              "gain_without_gemini_pair": round(sum(v for c, v in d.items() if not c.startswith("gemini-3.7") and not c.startswith("gemini-3.8")) / K, 4)}
p = pd.read_parquet(POOL, columns=["model", "prompt_group", "flag_gemini37_routing_risk", "flag_train_prompt_regen",
                                   "flag_near_train_prompt", "max_cos_train", "max_sim_train_prompt", "n_words"]).iloc[:238750]
f = p[(~p.flag_train_prompt_regen.astype(bool)) & (~p.flag_near_train_prompt.astype(bool)) & (p.max_cos_train < 0.5)
      & (p.max_sim_train_prompt < 0.5) & p.n_words.between(35, 300)]
nm = f.groupby("prompt_group").model.transform("nunique"); q = f[nm >= 6]
gm = {}
for c in ("gemini-3.7-flash", "gemini-3.8-flash", "gemini-3.6-flash"):
    gm[c] = dict(pool=int((p.model == c).sum()), filtered=int((f.model == c).sum()), in_prel_groups=int((q.model == c).sum()),
                 routing_risk_share=round(float(p.loc[p.model == c, "flag_gemini37_routing_risk"].astype(float).mean()), 3))
res["gem"]["pool"] = gm; print("gem", res["gem"])
# transfer of earlier parts (numbers from name-that-llm/CLAUDE.md)
res["transfer"] = {"rel (ntl0 -> ntl0-rel)": [0.041, 0.027], "famev (rel -> famev)": [0.013, 0.007],
                   "p18 (rel -> p18famev)": [0.017, 0.022], "prel (p18famev -> ntl7)": [0.016, -0.002],
                   "note": "[OOF gain, LB gain]; OOF->LB level: 0.455->0.424, 0.496->0.451, 0.509->0.458, 0.513->0.473, 0.529->0.471"}
json.dump(res, open(OUT, "w"), indent=1); print("done")
