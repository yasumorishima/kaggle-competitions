# Two gaps found by the judge-role review (12-04). Questions and pass rules fixed here before the first run.
#
# A. Forward check of the headline (Result 1). Result 4's forward check covered the seven trait pairs, not the hoop.
#    Question: fitted on the 2023-24 draft classes only, does hoop time rank the 2025 class's get-off?
#    Target: per-player shrunken get-off, with position effects and variance components estimated on 2023-24 plays only.
#    Primary (pass rule): Spearman(prediction from hoop alone, 2025 target) >= 0.20 and its 90% bootstrap interval > 0.
#    Secondary (reported either way): R^2 and rho of base9 vs base9 + hoop on 2025, gain with a 90% bootstrap interval.
#
# B. "Win the snap": does get-off itself turn into pressure? Result 1's unit (seconds of get-off) has no football value
#    in the write-up yet.
#    Data: every DL (DE/DT/NT/OLB) pass-rush snap (blitzing true) with a recorded get-off.
#    Primary (pass rule): logistic GEE clustered by player, pressure ~ position + situation + within-player get-off (z)
#    + player-mean get-off (z); the within-player coefficient's 95% interval is below 0 (a quicker get-off than the
#    same player's own average comes with more pressure on that snap).
#    Secondary: the chain. Player-mean coefficient (between players) times the hoop effect on get-off
#    (+0.021 s per SD of hoop, Result 1) gives the implied pressure change per SD of hoop; and the direct
#    hoop -> pressure GEE for DL rookies with a hoop rep (position + base9 + z_hoop), reported as it comes.
#
# Run:  python3 -I analysis/judge_gaps.py <DATA_DIR>   (output: analysis/judge_gaps_out.txt)
import os
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
DATA = sys.argv[1]
HZ = 10
DL_POS = ["DE", "DT", "NT", "OLB"]
RNG = np.random.default_rng(1204)

pl = pd.read_csv(os.path.join(DATA, "players.csv")).set_index("nfl_id")
cr = pd.read_csv(os.path.join(DATA, "combine_results.csv")).drop_duplicates("nfl_id").set_index("nfl_id")
STOPWATCH8 = ["forty", "ten_yd_split", "three_cone", "short_shuttle", "vertical", "broad_jump", "combine_height",
              "combine_weight"]
BASE9 = STOPWATCH8 + ["draft_overall_pick"]
base = cr[STOPWATCH8].join(pl.draft_overall_pick)

ct = pd.read_csv(os.path.join(DATA, "combine_tracking.csv"),
                 usecols=["event_id", "nfl_id", "entity_type", "time", "drill_name", "attempt", "x", "y"])
ct = ct[(ct.entity_type == "PLAYER") & (ct.drill_name == "RUN_THE_HOOP_DRILL")]
rows = []
for (pid, eid, att), g in ct.groupby(["nfl_id", "event_id", "attempt"]):
    g = g.sort_values("time")
    sp = np.hypot(np.gradient(g.x.values), np.gradient(g.y.values)) * HZ
    mv = np.nonzero(sp > 0.5)[0]
    if len(mv) >= 5:
        rows.append(dict(nfl_id=pid, dur=(mv[-1] - mv[0]) / HZ))
hoop = pd.DataFrame(rows).groupby("nfl_id").dur.min().rename("hoop_dur")

pp_all = pd.read_csv(os.path.join(DATA, "player_play.csv"),
                     usecols=["game_id", "play_id", "nfl_id", "down", "yards_to_go", "offense_formation",
                              "pass_result", "lined_up_position", "player_get_off", "blitzing", "time_to_pressure",
                              "time_to_qb_hurry", "sack"])
pp_all["pos"] = pl.nfl_position.reindex(pp_all.nfl_id).values
pp_all = pp_all[pp_all.pos.isin(DL_POS)].copy()
pp_all["shotgun"] = (pp_all.offense_formation == "SHOTGUN").astype(float)
pp_all["ytg"] = pp_all.yards_to_go.clip(upper=20).astype(float)
pp_all["edge"] = (pp_all.lined_up_position == "EDGE").astype(float)
pp_all["down"] = pp_all.down.fillna(1).astype(int)
pp_all["pass_play"] = pp_all.pass_result.notna().astype(float)
pp_all["year"] = pl.draft_year.reindex(pp_all.nfl_id).values
out = []


def say(s=""):
    print(s)
    out.append(s)


def boot90(fn, n, B=4000):
    return np.nanpercentile([fn(RNG.integers(0, n, n)) for _ in range(B)], [5, 95])


# ---------------------------------------------------------------- A. forward check of the hoop
say("A. Forward check of Result 1 (fit 2023-24, score 2025)")
go = pp_all.dropna(subset=["player_get_off"])
tr_plays = go[go.year < 2025]
m = smf.mixedlm("player_get_off ~ C(pos)", tr_plays, groups=tr_plays["nfl_id"]).fit(reml=True, method=["bfgs", "powell"])
tau2, s2 = float(m.cov_re.iloc[0, 0]), float(m.scale)
fe = m.fe_params
pos_eff = {p: fe["Intercept"] + fe.get(f"C(pos)[T.{p}]", 0.0) for p in DL_POS}
say(f"  train plays {len(tr_plays)}, ICC {tau2 / (tau2 + s2):.3f}; position effects " +
    ", ".join(f"{p} {v:.3f}" for p, v in pos_eff.items()))
agg = go.assign(res=go.player_get_off - go.pos.map(pos_eff)).groupby("nfl_id").res.agg(["mean", "size"])
agg = agg[agg["size"] >= 5]
agg["y"] = tau2 / (tau2 + s2 / agg["size"]) * agg["mean"]
ids = agg.index.intersection(hoop.index).intersection(base.index)
yr = pl.draft_year.reindex(ids)
tr, te = ids[(yr < 2025).values], ids[(yr == 2025).values]
y_tr, y_te = agg.y[tr], agg.y[te].values
say(f"  players: train {len(tr)} (2023-24), test {len(te)} (2025)")


def ridge(Xtr, ytr, Xte):
    mm = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-1, 3, 20)))
    return mm.fit(Xtr, ytr).predict(Xte)


Xb = base.reindex(ids)[BASE9]
Xh = hoop.reindex(ids).to_frame()
p_h = ridge(Xh.loc[tr], y_tr, Xh.loc[te])
p_b = ridge(Xb.loc[tr], y_tr, Xb.loc[te])
p_bh = ridge(Xb.loc[tr].join(Xh.loc[tr]), y_tr, Xb.loc[te].join(Xh.loc[te]))


def rho(a, b):
    return spearmanr(a, b)[0]


def r2(p, y):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


n = len(te)
r_h, ci_h = rho(p_h, y_te), boot90(lambda i: rho(p_h[i], y_te[i]), n)
say(f"  PRIMARY  rho(hoop-only prediction, 2025 get-off) = {r_h:+.3f}  90% [{ci_h[0]:+.3f}, {ci_h[1]:+.3f}]  n={n}")
passA = r_h >= 0.20 and ci_h[0] > 0
say(f"  pass rule (rho >= 0.20 and interval > 0): {'PASS' if passA else 'FAIL'}")
# null: shuffle the training target
nul = [rho(ridge(Xh.loc[tr], RNG.permutation(y_tr.values), Xh.loc[te]), y_te) for _ in range(200)]
say(f"  shuffled-target fits: mean {np.mean(nul):+.3f}")
say(f"  secondary  R2 on 2025: base9 {r2(p_b, y_te):+.3f}, hoop alone {r2(p_h, y_te):+.3f}, base9+hoop {r2(p_bh, y_te):+.3f}")
e0, e1 = (y_te - p_b) ** 2, (y_te - p_bh) ** 2
sst = ((y_te - y_te.mean()) ** 2).sum()
ciG = boot90(lambda i: (e0[i] - e1[i]).sum() / ((y_te[i] - y_te[i].mean()) ** 2).sum(), n)
say(f"  secondary  R2 gain of hoop over base9 on 2025 = {(e0.sum() - e1.sum()) / sst:+.3f}  90% [{ciG[0]:+.3f}, {ciG[1]:+.3f}]")
ciR = boot90(lambda i: rho(p_bh[i], y_te[i]) - rho(p_b[i], y_te[i]), n)
say(f"  secondary  rho base9 {rho(p_b, y_te):+.3f}, base9+hoop {rho(p_bh, y_te):+.3f}, gain "
    f"{rho(p_bh, y_te) - rho(p_b, y_te):+.3f}  90% [{ciR[0]:+.3f}, {ciR[1]:+.3f}]")
# in-class view for context: within 2025, rank of hoop vs target
say(f"  context: raw rho(hoop, 2025 target) = {rho(hoop[te], y_te):+.3f}")
A = dict(n=n, r=r_h, lo=ci_h[0], hi=ci_h[1], pas=passA, null=np.mean(nul), r2b=r2(p_b, y_te), r2bh=r2(p_bh, y_te),
         gain=(e0.sum() - e1.sum()) / sst, glo=ciG[0], ghi=ciG[1])

# ---------------------------------------------------------------- B. get-off -> pressure
say()
say("B. Does get-off win the snap? (DL pass-rush snaps with a recorded get-off)")
pr = pp_all[pp_all.blitzing.astype(str).str.upper().isin(["TRUE", "1", "1.0"])].dropna(subset=["player_get_off"]).copy()
pr["pr"] = (pr.time_to_pressure.notna() | pr.time_to_qb_hurry.notna() | (pr.sack.fillna(0) > 0)).astype(float)
pr = pr[pr.player_get_off.between(pr.player_get_off.quantile(0.001), pr.player_get_off.quantile(0.999))]
cnt = pr.groupby("nfl_id").size()
pr = pr[pr.nfl_id.isin(cnt.index[cnt >= 20])].copy()
pm = pr.groupby("nfl_id").player_get_off.transform("mean")
SD_W = (pr.player_get_off - pm).std()
SD_B = pr.groupby("nfl_id").player_get_off.mean().std()
pr["z_w"] = (pr.player_get_off - pm) / SD_W
pr["z_b"] = (pm - pm.mean()) / SD_B
say(f"  snaps {len(pr):,}, players {pr.nfl_id.nunique()}, pressure rate {pr.pr.mean():.3f}; "
    f"get-off SD within player {SD_W:.3f} s, between players {SD_B:.3f} s")


def gee(f, d):
    return smf.gee(f, "nfl_id", d, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()


CTXB = "C(pos) + shotgun + C(down) + ytg + edge"
mB = gee(f"pr ~ {CTXB} + z_w + z_b", pr)
bw, cw = mB.params["z_w"], mB.conf_int().loc["z_w"]
bb, cb = mB.params["z_b"], mB.conf_int().loc["z_b"]
say(f"  PRIMARY  within-player get-off (per SD {SD_W:.3f} s): beta {bw:+.3f} 95% [{cw[0]:+.3f}, {cw[1]:+.3f}], "
    f"OR {np.exp(bw):.2f}, p={mB.pvalues['z_w']:.2g}")
passB = cw[1] < 0
say(f"  pass rule (interval below 0): {'PASS' if passB else 'FAIL'}")
say(f"  between players (per SD {SD_B:.3f} s of mean get-off): beta {bb:+.3f} 95% [{cb[0]:+.3f}, {cb[1]:+.3f}], "
    f"OR {np.exp(bb):.2f}, p={mB.pvalues['z_b']:.2g}")
# per 0.1 s, in plain terms: predicted pressure rate at the mean, and with 0.1 s quicker get-off (within and between)
base_rate = pr.pr.mean()
lo = np.log(base_rate / (1 - base_rate))
def rate(dlogit):
    return 1 / (1 + np.exp(-(lo + dlogit)))
say(f"  plain terms, 0.1 s quicker on a snap: pressure {base_rate:.3f} -> {rate(-bw * 0.1 / SD_W):.3f} (within); "
    f"0.1 s quicker on average: {base_rate:.3f} -> {rate(-bb * 0.1 / SD_B):.3f} (between)")
# get-off buckets on the raw snaps, by within-player deviation (the plain view)
pr["dev"] = pr.player_get_off - pm
bins = [-9, -0.15, -0.05, 0.05, 0.15, 9]
lab = ["≥0.15 s quicker", "0.05-0.15 quicker", "within ±0.05", "0.05-0.15 slower", "≥0.15 s slower"]
pr["bk"] = pd.cut(pr.dev, bins, labels=lab)
for k, g in pr.groupby("bk", observed=True):
    say(f"    {k:>18s}: snaps {len(g):5d}, pressure {g.pr.mean():.3f}")
# the chain
HOOP_B = 0.021  # s of get-off per SD of hoop, Result 1 (play-level, base-adjusted)
dl = -bb * HOOP_B / SD_B
say(f"  chain: 1 SD faster hoop -> {HOOP_B:.3f} s quicker mean get-off -> pressure {base_rate:.3f} -> {rate(dl):.3f} "
    f"({100 * (rate(dl) / base_rate - 1):+.1f}%) per rush")
# direct hoop -> pressure, DL with a hoop rep (reported as it comes)
ids_h = pr.nfl_id.unique()
ids_h = pd.Index(ids_h).intersection(hoop.index).intersection(base.index)
Z = base.reindex(ids_h)[BASE9]
Z = Z.fillna(Z.median())
Z = (Z - Z.mean()) / Z.std()
Z.columns = ["b_" + c for c in BASE9]
Z["z_hoop"] = -(hoop[ids_h] - hoop[ids_h].mean()) / hoop[ids_h].std()   # + = faster hoop
dh = pr[pr.nfl_id.isin(ids_h)].join(Z, on="nfl_id")
BT = " + ".join(Z.columns[:-1])
for lbl, f in (("position + base9", f"pr ~ C(pos) + {BT} + z_hoop"),
               ("position + base9 + situation", f"pr ~ {CTXB} + {BT} + z_hoop")):
    mh = gee(f, dh)
    c = mh.conf_int().loc["z_hoop"]
    say(f"  direct hoop -> pressure ({lbl}), per SD faster hoop: beta {mh.params['z_hoop']:+.3f} "
        f"95% [{c[0]:+.3f}, {c[1]:+.3f}], OR {np.exp(mh.params['z_hoop']):.2f}, p={mh.pvalues['z_hoop']:.2g}, "
        f"players {dh.nfl_id.nunique()}, snaps {len(dh):,}")
# does get-off carry the hoop's pressure effect? add the player's mean get-off
mh2 = gee(f"pr ~ C(pos) + {BT} + z_hoop + z_b + z_w", dh)
c = mh2.conf_int().loc["z_hoop"]
say(f"  same with mean get-off added: hoop beta {mh2.params['z_hoop']:+.3f} 95% [{c[0]:+.3f}, {c[1]:+.3f}]; "
    f"mean get-off beta {mh2.params['z_b']:+.3f}")

# robustness of the direct effect: player cluster bootstrap and draft-class split (as for Result 3)
F_D = f"pr ~ C(pos) + {BT} + z_hoop"
GR = {i: g for i, g in dh.groupby("nfl_id")}
arr = np.array(list(GR))
bs = []
for _ in range(300):
    pick = RNG.choice(arr, len(arr))
    bd = pd.concat([GR[i].assign(nfl_id=k) for k, i in enumerate(pick)], ignore_index=True)
    try:
        bs.append(gee(F_D, bd).params["z_hoop"])
    except Exception:  # noqa: BLE001
        pass
bs = np.array(bs)
say(f"  direct effect, player bootstrap ({len(bs)}): share > 0 {100 * np.mean(bs > 0):.0f}%, "
    f"95% [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
for y_ in (2023, 2024, 2025):
    dy = dh[dh.year == y_]
    my = gee(f"pr ~ C(pos) + z_hoop", dy)
    c = my.conf_int().loc["z_hoop"]
    say(f"    class {y_}: players {dy.nfl_id.nunique()}, beta {my.params['z_hoop']:+.3f} 95% [{c[0]:+.3f}, {c[1]:+.3f}] (position only)")

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "judge_gaps_out.txt"), "w") as fh:
    fh.write("\n".join(out) + "\n")
