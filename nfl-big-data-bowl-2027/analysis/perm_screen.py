# max-statistic permutation test over the 30 drill features (dl_drills.py screen) vs position-adjusted get-off
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, "/home/user/kaggle-competitions/nfl-big-data-bowl-2027/analysis")
from dl_drills import feats, DRILLS, SHORT
data = sys.argv[1]; B = int(sys.argv[2])
c = pd.read_csv(os.path.join(data, "combine_tracking.csv"))
c = c[(c.entity_type == "PLAYER") & c.drill_name.isin(DRILLS)]
rows = []
for (pid, dn, eid, att), g in c.groupby(["nfl_id", "drill_name", "event_id", "attempt"]):
    g = g.sort_values("time"); f = feats(g.x.values, g.y.values)
    if f: f.update(nfl_id=pid, drill=SHORT[dn]); rows.append(f)
d = pd.DataFrame(rows).sort_values("dur").groupby(["nfl_id", "drill"]).first().unstack()
d.columns = [f"{b}_{a}" for a, b in d.columns]
pl = pd.read_csv(os.path.join(data, "players.csv")).set_index("nfl_id")
cr = pd.read_csv(os.path.join(data, "combine_results.csv")).drop_duplicates("nfl_id").set_index("nfl_id")
pp = pd.read_csv(os.path.join(data, "player_play.csv"), usecols=["nfl_id", "player_get_off"]).dropna()
t = pp.groupby("nfl_id").player_get_off.agg(["mean", "size"]); t = t[t["size"] >= 30]
pos = pl.nfl_position.reindex(t.index); t = t[pos.isin(["DE", "DT", "NT", "OLB"])]
t["adj"] = t["mean"] - t.groupby(pos.reindex(t.index))["mean"].transform("mean")
ids = t.index.intersection(d.index).intersection(cr.index)
y = t.loc[ids, "adj"].values; D = d.loc[ids]
cols = [k for k in sorted(D.columns) if D[k].notna().sum() >= 25]
print("n players", len(ids), "features", len(cols))
def rhos(yv):
    out = []
    for k in cols:
        m = D[k].notna().values
        a = pd.Series(D[k].values[m]).rank().values; b = pd.Series(yv[m]).rank().values
        out.append(np.corrcoef(a, b)[0, 1])
    return np.array(out)
obs = rhos(y); j = np.argmax(np.abs(obs))
print("observed max |rho|", cols[j], round(obs[j], 3))
for k, r in sorted(zip(cols, obs), key=lambda z: -abs(z[1]))[:5]: print(f"  {k:12s} {r:+.3f}")
rng = np.random.default_rng(20261203); mx = np.empty(B)
for i in range(B): mx[i] = np.abs(rhos(rng.permutation(y))).max()
p = (1 + (mx >= abs(obs[j])).sum()) / (B + 1)
print(f"max-stat permutation p (two-sided, {len(cols)} features, B={B}) = {p:.4f}; null 95th pct of max|rho| = {np.quantile(mx,0.95):.3f}")
