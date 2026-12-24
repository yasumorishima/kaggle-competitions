# %% [md]
# # The Overlooked Fund: finding the pets that are about to wait
# **PetFinder.my - AI Fur Good.** Small donations follow the pets people already look at. This notebook builds the model behind
# a fundraising tool that sends them the other way: it estimates, from the profile alone, the chance that a pet is **still not
# adopted after 100 days**, and splits each donation towards those pets.
#
# What it answers, in order:
# 1. Can the profile alone tell who will wait, on rescuers the model has never seen?
# 2. Is it better than the obvious rule ("older pets wait longer")?
# 3. If money follows the prediction, how much more of it reaches pets that really wait?
# 4. Where is it wrong, and for whom?
# 5. Export: a small model that runs in the visitor's browser, with a check that it gives the same numbers there.
#
# Data: *PetFinder.my Adoption Prediction* (the starter data named by the host). No live PetFinder.my page is read.
# %%
import glob, json, os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, lightgbm as lgb, matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
SEED = 7; OUT = "/kaggle/working"
F = [p for p in glob.glob("/kaggle/input/**/train.csv", recursive=True) if "pawpularity" not in p.lower()]
df = pd.read_csv(F[0]); print(F[0], df.shape)
assert {"AdoptionSpeed", "RescuerID", "PhotoAmt", "Age"} <= set(df.columns)
# AdoptionSpeed: 0 same day, 1 within a week, 2 within a month, 3 within 90 days, 4 = not adopted after 100 days
y = (df.AdoptionSpeed == 4).astype(int).values; g = df.RescuerID.values
print("profiles", len(df), "rescuers", df.RescuerID.nunique(), "still waiting after 100 days: %.1f%%" % (100 * y.mean()))
# %% [md]
# ## Features: only what a rescuer can type into a form
# State and exact breed are left out on purpose. The tool must not send money by postcode, and a breed list of 300 entries is a
# poor form. The last model below keeps them, to show what that choice costs.
# %%
MIXED = {264, 265, 266, 307}          # domestic short / medium / long hair, mixed breed
def features(d):
    f = pd.DataFrame(index=d.index)
    f["is_cat"] = (d.Type == 2).astype(int)
    f["age_months"] = d.Age.clip(0, 180)
    f["mixed"] = (d.Breed1.isin(MIXED) | (d.Breed2 > 0)).astype(int)
    f["has_name"] = (d.Name.fillna("").str.strip().str.len() > 1).astype(int)
    f["gender"] = d.Gender                      # 1 male, 2 female, 3 group
    f["size"] = d.MaturitySize                  # 1 small .. 4 extra large
    f["fur"] = d.FurLength                      # 1 short .. 3 long
    for c, n in (("Vaccinated", "vaccinated"), ("Dewormed", "dewormed"), ("Sterilized", "sterilized")): f[n] = d[c]   # 1 yes, 2 no, 3 not sure
    f["health"] = d.Health                      # 1 healthy, 2 minor injury, 3 serious injury
    f["quantity"] = d.Quantity.clip(1, 10)
    f["fee"] = d.Fee.clip(0, 500)
    f["photos"] = d.PhotoAmt.clip(0, 15)
    f["videos"] = d.VideoAmt.clip(0, 3)
    f["words"] = d.Description.fillna("").str.split().str.len().clip(0, 300)
    return f.astype(float)
X = features(df); FEATS = list(X.columns); print(FEATS)
# %% [md]
# ## Validation: a rescuer is never in both training and test
# The same rescuer lists many similar pets. A random split would let the model recognise the rescuer. Every number below comes
# from 5-fold predictions grouped by rescuer; every interval resamples **rescuers**, not pets.
# %%
PRM = dict(objective="binary", learning_rate=0.04, num_leaves=12, min_data_in_leaf=60, feature_fraction=0.7, bagging_fraction=0.8,
           bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=SEED, num_threads=4)
ROUNDS = 220
folds = list(GroupKFold(5).split(X, y, g))
def oof(fit):
    p = np.zeros(len(y))
    for tr, te in folds: p[te] = fit(tr, te)
    return p
def gb(D):
    return lambda tr, te: lgb.train(PRM, lgb.Dataset(D.iloc[tr], y[tr]), ROUNDS).predict(D.iloc[te])
def age_only(tr, te):
    e = np.quantile(X.age_months, np.linspace(0, 1, 11)[1:-1]); b = np.digitize(X.age_months, np.unique(e))
    m = pd.Series(y[tr]).groupby(b[tr]).mean(); return pd.Series(b[te]).map(m).fillna(y[tr].mean()).values
def logit(tr, te):
    m, s = X.iloc[tr].mean(), X.iloc[tr].std() + 1e-9
    return LogisticRegression(max_iter=500).fit((X.iloc[tr] - m) / s, y[tr]).predict_proba((X.iloc[te] - m) / s)[:, 1]
R = X.assign(state=df.State.values, breed1=df.Breed1.values, breed2=df.Breed2.values, color1=df.Color1.values, color2=df.Color2.values)
P = {"same rate for everyone": oof(lambda tr, te: np.full(len(te), y[tr].mean())), "age bands only": oof(age_only),
     "logistic, form fields": oof(logit), "small GBDT, form fields (ours)": oof(gb(X)), "GBDT + state and breed (not used)": oof(gb(R))}
OURS = "small GBDT, form fields (ours)"
rng = np.random.default_rng(SEED); ug = np.unique(g); rows_of = {k: np.flatnonzero(g == k) for k in ug}
BOOT = [np.concatenate([rows_of[k] for k in rng.choice(ug, len(ug))]) for _ in range(300)]
def ci(f): v = [f(b) for b in BOOT]; return [round(float(q), 4) for q in np.percentile(v, [2.5, 97.5])]
res = {}
for k, p in P.items():
    res[k] = dict(auc=round(roc_auc_score(y, p), 4) if np.ptp(p) > .05 else 0.5, brier=round(brier_score_loss(y, p), 4), logloss=round(log_loss(y, p), 4))
    if k != "same rate for everyone": res[k]["auc_ci"] = ci(lambda b: roc_auc_score(y[b], p[b]))
d_auc = ci(lambda b: roc_auc_score(y[b], P[OURS][b]) - roc_auc_score(y[b], P["age bands only"][b]))
shuf = np.random.default_rng(1).permutation(y); ctrl = np.zeros(len(y))
for tr, te in folds: ctrl[te] = lgb.train(PRM, lgb.Dataset(X.iloc[tr], shuf[tr]), ROUNDS).predict(X.iloc[te])
res["control: shuffled labels"] = dict(auc=round(roc_auc_score(shuf, ctrl), 4))
print(pd.DataFrame(res).T.to_string()); print("ours minus age bands, AUC 95% interval", d_auc)
# %% [md]
# ## If money follows the prediction, who gets it?
# The tool gives extra weight to the pets with the highest predicted chance of waiting. Compare five ways to choose the same number
# of pets: at random, oldest first, longest profile last (thin profiles first), and by the model. The score is the share of chosen
# pets that really were still waiting after 100 days.
# %%
def share(score, b, q): s = score[b]; n = int(len(b) * q); return y[b][np.argsort(-s, kind="stable")[:n]].mean()
# The website does not split money by the raw prediction. Photos, text and the name are things a rescuer could leave out on purpose,
# so every profile is scored as if they were filled in the same way (5 photos, 60 words, a name). Vaccination, deworming and
# neutering are also set equal: neutered pets waited longer in this data, but care already given must not decide who gets money.
# That costs accuracy; the row "website score" shows how much. The site then also weighs what is missing from each pet's goal;
# that part cannot be tested here, because the data has no fundraising goals.
def filled(D): return D.assign(photos=5.0, words=60.0, has_name=1.0, videos=0.0, vaccinated=2.0, dewormed=1.0, sterilized=2.0)
fair = np.zeros(len(y))
for tr, te in folds: fair[te] = lgb.train(PRM, lgb.Dataset(X.iloc[tr], y[tr]), ROUNDS).predict(filled(X.iloc[te]))
tie = np.random.default_rng(3).random(len(y)) * 1e-6
RULES = {"at random": tie, "oldest first": X.age_months.values + tie, "thinnest profile first": -(X.photos.values * 20 + X.words.values) + tie, "model (ours)": P[OURS] + tie, "website score": fair + tie}
al = np.arange(len(y)); pol = {}
for q in (0.1, 0.2, 0.3):
    for k, s in RULES.items(): pol[f"{k} | top {int(q * 100)}%"] = dict(share_waiting=round(float(share(s, al, q)), 4), ci=ci(lambda b: share(s, b, q)))
gain = {f"top {int(q * 100)}%": ci(lambda b: share(RULES["model (ours)"], b, q) - share(RULES["oldest first"], b, q)) for q in (0.1, 0.2, 0.3)}
print(pd.DataFrame(pol).T.to_string()); fgain = {f"top {int(q * 100)}%": ci(lambda b: share(RULES["website score"], b, q) - share(RULES["oldest first"], b, q)) for q in (0.1, 0.2, 0.3)}
print("model minus oldest-first, 95% interval", gain); print("website score minus oldest-first, 95% interval", fgain, "AUC of the website score", round(roc_auc_score(y, fair), 4))
# %% [md]
# ## Can the percentages be shown to people as they are?
# %%
cal = LogisticRegression(C=1e6).fit(np.log(P[OURS] / (1 - P[OURS])).reshape(-1, 1), y); A, B = float(cal.coef_[0, 0]), float(cal.intercept_[0])
pc = 1 / (1 + np.exp(-(A * np.log(P[OURS] / (1 - P[OURS])) + B))); bins = pd.qcut(pc, 10, duplicates="drop")
tab = pd.DataFrame(dict(p=pc, y=y)).groupby(bins, observed=True).mean(); ece = float(np.average(np.abs(tab.p - tab.y), weights=pd.Series(pc).groupby(bins, observed=True).size()))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2)); ax[0].plot([0, .75], [0, .75], color="#999", lw=1); ax[0].plot(tab.p, tab.y, "o-", color="#0b6e6e")
ax[0].set(xlabel="predicted chance of waiting 100+ days", ylabel="share that really waited", title=f"Calibration on unseen rescuers (mean gap {100 * ece:.1f} points)")
qs = np.linspace(.05, .6, 12); cols = {"at random": "#999", "oldest first": "#c77d12", "thinnest profile first": "#7a5ea8", "model (ours)": "#0b6e6e", "website score": "#5aa7a7"}
for k, s in RULES.items(): ax[1].plot(100 * qs, [100 * share(s, al, q) for q in qs], label=k, color=cols[k], lw=2)
ax[1].set(xlabel="share of pets chosen (%)", ylabel="chosen pets that really waited (%)", title="Where the money lands"); ax[1].legend(frameon=False); plt.tight_layout(); plt.savefig(f"{OUT}/fig_validation.png", dpi=150); plt.show()
print("calibration slope, intercept", round(A, 3), round(B, 3), "mean gap", round(ece, 4))
# %% [md]
# ## Where it is wrong
# Groups with a different error matter here, because the output moves money.
# %%
grp = {"dogs": X.is_cat == 0, "cats": X.is_cat == 1, "under 6 months": X.age_months < 6, "6 to 24 months": X.age_months.between(6, 24), "over 2 years": X.age_months > 24,
       "no photo": X.photos == 0, "injured or ill": X.health > 1, "litter or group": X.quantity > 1, "adoption fee asked": X.fee > 0}
err = {}
for k, m in grp.items():
    m = m.values; err[k] = dict(n=int(m.sum()), really_waited=round(float(y[m].mean()), 3), predicted=round(float(pc[m].mean()), 3), auc=round(roc_auc_score(y[m], pc[m]), 3))
print(pd.DataFrame(err).T.to_string())
# %% [md]
# ## The model that ships
# Fitted on all rows, written as plain numbers (about the size of one photo). `check.json` holds 200 random profiles (no data in them) with the
# Python answers; the website's test recomputes them in JavaScript.
# %%
final = lgb.train(PRM, lgb.Dataset(X, y), ROUNDS)
def pack(n):          # node: [feature, threshold, left, right, missing-goes-left]; leaf: value
    if "leaf_value" in n: return round(n["leaf_value"], 6)
    assert n["decision_type"] == "<="; return [n["split_feature"], n["threshold"], pack(n["left_child"]), pack(n["right_child"])]
trees = [pack(t["tree_structure"]) for t in final.dump_model()["tree_info"]]
imp = dict(sorted(zip(FEATS, (final.feature_importance("gain") / final.feature_importance("gain").sum()).round(4).tolist()), key=lambda x: -x[1])); print(imp)
json.dump(dict(features=FEATS, trees=trees, cal=[A, B], base=float(y.mean()), quantiles=np.quantile(pc, np.linspace(0, 1, 101)).round(5).tolist()), open(f"{OUT}/model.json", "w"), separators=(",", ":"))
r = np.random.default_rng(11); HI = dict(is_cat=1, age_months=180, mixed=1, has_name=1, gender=3, size=4, fur=3, vaccinated=3, dewormed=3, sterilized=3, health=3, quantity=10, fee=500, photos=15, videos=3, words=300)
LO = dict.fromkeys(("gender", "size", "fur", "vaccinated", "dewormed", "sterilized", "health", "quantity"), 1)
T = pd.DataFrame({c: r.integers(LO.get(c, 0), HI[c] + 1, 200) for c in FEATS}).astype(float)       # random numbers inside each field's range: nothing is taken from the data
raw = np.clip(final.predict(T), 1e-9, 1 - 1e-9); chk = 1 / (1 + np.exp(-(A * np.log(raw / (1 - raw)) + B)))
json.dump(dict(x=T.values.tolist(), p=chk.round(8).tolist()), open(f"{OUT}/check.json", "w"))
json.dump(dict(n=len(y), rescuers=int(len(ug)), base=float(y.mean()), models=res, ours_minus_age_auc_ci=d_auc, policy=pol, model_minus_oldest_ci=gain, website_minus_oldest_ci=fgain, website_auc=round(roc_auc_score(y, fair), 4), ece=ece, groups=err, importance=imp), open(f"{OUT}/metrics.json", "w"), indent=1)
print("model.json", os.path.getsize(f"{OUT}/model.json") // 1024, "KB,", len(trees), "trees")
# %% [md]
# ## Limits
# * The data is from one site, years ago. Before real use the model has to be refitted on current outcomes.
# * "Not adopted after 100 days" also covers profiles that were taken down or adopted elsewhere.
# * A profile field that predicts waiting does not cause it. The tool shows *why the model ranked a pet high*, and does not promise
#   that adding photos will shorten the wait.
# * The model sees the form, not the pet. A shelter can always override it.
