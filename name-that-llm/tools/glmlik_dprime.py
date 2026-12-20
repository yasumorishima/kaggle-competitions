# ntl12 step (1) (kaggle-notes #26, 12-19): does the EXACT model's likelihood (GLM-5.3 / GLM-5.3-Flash) separate the triangle
# glm-5.3 / glm-5.3-flash / claude-fable-5?  Own analysis code. Input = a per-passage feature table (id + "<tag>:<feat>" columns)
# of GLM-5.3 and Flash token log-probabilities on train.csv, plus our own Qwen3-8B probe features (yasunorim/ntl11-lik-probe)
# as a neutral reference. d' = (mean_a - mean_b) / sqrt((var_a + var_b) / 2), raw and centred within the prompt.
#   python3 -I glmlik_dprime.py TRAIN_CSV FEAT_CSV LIK_DIR OUT_JSON
import sys, json
import numpy as np, pandas as pd
TRAIN, FEAT, LD, OUT = sys.argv[1:5]
tr = pd.read_csv(TRAIN); F = pd.read_csv(FEAT).set_index("id").loc[tr.id]
rep = json.load(open(f"{LD}/report.json")); assert rep["train_ids"] == tr.id.tolist()
q8 = np.load(f"{LD}/qwen3_8b_inst.npz")["F"][:len(tr)]   # FEAT_NAMES of kernels/ntl11/ours_lik.py; 0 = lp_mean, 2 = ent_mean
g4 = np.load(f"{LD}/glm4_9b.npz")["F"][:len(tr)]
y = tr.model.values; g = tr.prompt_id.values
feats = {
    "flash_lp": F["flash:lp_mean"].values, "glm53_lp": F["glm53:lp_mean"].values,
    "flash_minus_glm53_lp": F["flash:lp_mean"].values - F["glm53:lp_mean"].values,
    "flash_minus_qwen8_lp": F["flash:lp_mean"].values - q8[:, 0], "glm53_minus_qwen8_lp": F["glm53:lp_mean"].values - q8[:, 0],
    "flash_minus_glm4_lp": F["flash:lp_mean"].values - g4[:, 0],
    "flash_top1": F["flash:top1"].values, "glm53_top1": F["glm53:top1"].values,
    "flash_lp_plus_ent": F["flash:lp_mean"].values + F["flash:ent_mean"].values,
    "glm53_lp_plus_ent": F["glm53:lp_mean"].values + F["glm53:ent_mean"].values,
    "flash_z": F["flash:z_mean"].values, "glm53_z": F["glm53:z_mean"].values,
    "qwen8_lp": q8[:, 0], "glm4_minus_qwen8_lp": g4[:, 0] - q8[:, 0],
}
def centre(v):
    s = pd.Series(v); return (s - s.groupby(g).transform("mean")).values
def dp(v, a, b):
    xa, xb = v[y == a], v[y == b]; xa, xb = xa[np.isfinite(xa)], xb[np.isfinite(xb)]
    return round(float((xa.mean() - xb.mean()) / np.sqrt((xa.var() + xb.var()) / 2 + 1e-12)), 3)
pairs = [("glm-5.3", "claude-fable-5"), ("glm-5.3", "glm-5.3-flash"), ("glm-5.3-flash", "claude-fable-5")]
res = {"n": len(tr), "pairs": {}}
for a, b in pairs:
    res["pairs"][f"{a} vs {b}"] = {k: dict(raw=dp(v, a, b), centred=dp(centre(v), a, b)) for k, v in feats.items()}
# rank of each class by the centred flash / glm53 mean log-probability (does the model "recognise its own writing"?)
for k in ("flash_minus_qwen8_lp", "glm53_minus_qwen8_lp", "flash_lp", "glm53_lp"):
    c = pd.Series(centre(feats[k])).groupby(y).mean().sort_values(ascending=False)
    res[f"class_rank_{k}"] = [f"{i}:{n}:{v:+.3f}" for i, (n, v) in enumerate(c.items())]
# triangle-only 3-class LR on the GLM features (prompt-grouped 5 folds) vs. the same LR on a random feature (no-op control)
from sklearn.linear_model import LogisticRegression
tri = np.isin(y, ["glm-5.3", "glm-5.3-flash", "claude-fable-5"])
cols = [c for c in F.columns if c.startswith(("flash:", "glm53:")) and not c.endswith(("n_tok", "tok_per_char"))]
X = F[cols].values.astype(float); Xc = np.column_stack([centre(X[:, j]) for j in range(X.shape[1])])
X = np.column_stack([X, Xc, centre(q8[:, 0]), q8[:, 0]])
X = np.where(np.isfinite(X), X, np.nanmedian(X, 0))
up = np.unique(g); fo = {p: i % 5 for i, p in enumerate(np.random.RandomState(11).permutation(up))}; fold = np.array([fo[p] for p in g])
def tri_acc(Xm):
    Xt, yt, ft = Xm[tri], y[tri], fold[tri]; pr = np.empty(len(yt), dtype=object)
    for f in range(5):
        a = ft != f; mu, sd = Xt[a].mean(0), Xt[a].std(0) + 1e-9
        m = LogisticRegression(C=0.3, max_iter=3000).fit((Xt[a] - mu) / sd, yt[a]); pr[~a] = m.predict((Xt[~a] - mu) / sd)
    return {c: round(float(np.mean(pr[yt == c] == c)), 3) for c in np.unique(yt)} | {"bacc": round(float(np.mean([np.mean(pr[yt == c] == c) for c in np.unique(yt)])), 3)}
res["triangle_lr_glm_feats"] = tri_acc(X)
res["triangle_lr_random_control"] = tri_acc(np.random.RandomState(0).randn(len(y), 4))
print(json.dumps(res, indent=1)); json.dump(res, open(OUT, "w"), indent=1)
