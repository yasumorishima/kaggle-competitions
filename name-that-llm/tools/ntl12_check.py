# ntl12 step (1) check (kaggle-notes #26): our own GLM-5.3-Flash scores (kernel ntl12-flash-probe / -train output) vs. the
# public per-token scores used for sizing (teddybrown414 features_384.csv, CC BY 4.0): row correlation, and flash-only d'
# on the triangle with both sources on the same rows. Also writes our features as a "flash:<feat>" CSV for glmlik_oof.py.
#   python3 -I ntl12_check.py TRAIN_CSV LIK_DIR TEDDY_CSV LIK1219_DIR OUT_JSON OUT_CSV
import sys, json
import numpy as np, pandas as pd
TRAIN, LD, TD, L19, OUT, OCSV = sys.argv[1:7]
tr = pd.read_csv(TRAIN).set_index("id"); rep = json.load(open(f"{LD}/report.json"))
ids = rep["ids"]; y = np.array(rep["models"]); g = tr.loc[ids, "prompt_id"].values
res = {"orders": rep["orders"], "n": len(ids)}
best = max(rep["orders"], key=lambda o: rep["orders"][o]["lp_mean"]); res["order"] = int(best)
F = np.load(f"{LD}/flash_o{best}.npz")["F"]; ours = pd.DataFrame(F, columns=[f"flash:{c}" for c in rep["feats"]]); ours.insert(0, "id", ids)
ours.to_csv(OCSV, index=False)
T = pd.read_csv(TD).set_index("id").loc[ids]
for c in ("lp_mean", "ent_mean", "top1", "n_tok"):
    a, b = ours[f"flash:{c}"].values, T[f"flash:{c}"].values; ok = np.isfinite(a) & np.isfinite(b)
    res[f"corr_{c}"] = round(float(np.corrcoef(a[ok], b[ok])[0, 1]), 4); res[f"meandiff_{c}"] = round(float((a[ok] - b[ok]).mean()), 4)
r19 = json.load(open(f"{L19}/report.json")); pos = {k: i for i, k in enumerate(r19["train_ids"])}
q8 = np.load(f"{L19}/qwen3_8b_inst.npz")["F"][[pos[i] for i in ids], 0]
def dp(v, a, b):
    xa, xb = v[y == a], v[y == b]; xa, xb = xa[np.isfinite(xa)], xb[np.isfinite(xb)]
    return round(float((xa.mean() - xb.mean()) / np.sqrt((xa.var() + xb.var()) / 2 + 1e-12)), 3)
tri = np.isin(y, ["glm-5.3", "glm-5.3-flash", "claude-fable-5"])
def cen(v):   # centre within the prompt over the triangle rows (3 per prompt)
    s = pd.Series(np.where(tri, v, np.nan)); return (s - s.groupby(g).transform("mean")).values
src = {"ours": ours.set_index("id"), "public": T}
for nm, D in src.items():
    v = {"lp": D["flash:lp_mean"].values, "top1": D["flash:top1"].values, "lp_minus_qwen8": D["flash:lp_mean"].values - q8}
    res[f"dprime_{nm}"] = {f"{a} vs {b}": {k: dict(raw=dp(x, a, b), tri_centred=dp(cen(x), a, b)) for k, x in v.items()}
                           for a, b in [("glm-5.3", "claude-fable-5"), ("glm-5.3", "glm-5.3-flash"), ("glm-5.3-flash", "claude-fable-5")]}
print(json.dumps(res, indent=1)); json.dump(res, open(OUT, "w"), indent=1)
