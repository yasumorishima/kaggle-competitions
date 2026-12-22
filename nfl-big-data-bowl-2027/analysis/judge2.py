"""12-21, second judging: four checks of points a team analyst would raise. Questions fixed before the run.
A. Are quick throws behind the within-player get-off -> pressure link? Same GEE (a) with dropback time as a covariate,
   (b) on dropbacks of 2.5 s or longer. Pass: the within odds ratio's 95% interval stays above 1 in both.
B. Is the hoop's link a matter of a wider path? Path length of the best rep; mean speed = length / duration.
   Reported: rho(get-off, duration), rho(get-off, mean speed), partial rho(get-off, duration | path length), 95% player bootstrap.
C. Interior (DT/NT) and edge (DE/OLB) separately: rho(get-off, duration) on residuals from position.
D. Figure 5 right: is sum(expected) = sum(observed) over all thirds? If not, the thirds are rescaled so that 1.00 is the average.
Runs the public notebook's own code (sections up to Result 3) so every definition is the notebook's."""
import os, sys
src = open(os.path.join(os.path.dirname(__file__), "..", "notebook", "bdb27_public.py")).read()
exec(compile(src[:src.index("GROUPS_HP = {")], "nb", "exec"))
print("\n==== judge2 ====")
orr = lambda m, k, s=1: "OR %.2f [%.2f, %.2f]" % tuple(np.exp(sorted([s * m.params[k]]) + sorted(s * m.conf_int().loc[k].values)))
_k = ["game_id", "play_id", "nfl_id"]
_all = pd.read_csv(os.path.join(os.environ["BDB_DATA"], "player_play.csv"), usecols=_k + ["dropback_duration"])
_play = _all.dropna().groupby(_k[:2]).dropback_duration.median()          # a play-level time: also from other tracked players' rows
print("A dropback time: own rows filled", _all.merge(rr[_k], on=_k).dropback_duration.notna().sum())
for _d in ("rr", "dhp"): globals()[_d] = globals()[_d].join(_play, on=_k[:2])
q = rr.dropna(subset=["dropback_duration"]).copy(); print("A rows with dropback time", len(q), "of", len(rr), "median", q.dropback_duration.median())
if len(q):
    q["db"] = q.dropback_duration.clip(upper=8)
    print("A same rows, no control      ", orr(gee_b(f"pr ~ {CTX_P} + z_w + z_b", q), "z_w", -1))
    print("A + dropback time            ", orr(gee_b(f"pr ~ {CTX_P} + db + I(db**2) + z_w + z_b", q), "z_w", -1))
    for lo, hi in ((0, 2.5), (2.5, 99)):
        d = q[(q.dropback_duration >= lo) & (q.dropback_duration < hi)]; print(f"A dropback {lo}-{hi} n {len(d)} rate {d.pr.mean():.3f}", orr(gee_b(f"pr ~ {CTX_P} + z_w + z_b", d), "z_w", -1))
    qh = dhp.dropna(subset=["dropback_duration"]).copy(); qh["db"] = qh.dropback_duration.clip(upper=8)
    print("A hoop -> pressure + dropback", orr(gee_b(f"{F_HP} + db + I(db**2)", qh), "z_fast"))
L = {}
for pid, (dur, x, y) in hoop_tracks.items():
    sp = np.hypot(np.gradient(x), np.gradient(y)) * HZ; mv = np.nonzero(sp > 0.5)[0]; a, b = mv[0], mv[-1]
    L[pid] = np.hypot(np.diff(x[a:b + 1]), np.diff(y[a:b + 1])).sum()
P = pd.DataFrame({"t": blup, "dur": hoop.reindex(blup.index), "len": pd.Series(L).reindex(blup.index), "pos": pl.nfl_position.reindex(blup.index)}).dropna(); P["spd"] = P.len / P.dur
R = lambda a: a.rank()
def partial(d):
    res = lambda u, w: R(u) - np.polyval(np.polyfit(R(w), R(u), 1), R(w)); return np.corrcoef(res(d.t, d.len), res(d.dur, d.len))[0, 1]
fs = {"rho duration": lambda d: spearmanr(d.t, d.dur)[0], "rho mean speed": lambda d: spearmanr(d.t, d.spd)[0], "rho path length": lambda d: spearmanr(d.t, d.len)[0], "partial duration | length": partial}
def bs(d, f, B=2000):
    r = np.random.default_rng(1); v = [f(d.iloc[r.integers(0, len(d), len(d))]) for _ in range(B)]; return "%+.2f [%+.2f, %+.2f]" % (f(d), *np.nanpercentile(v, [2.5, 97.5]))
print("B n", len(P), "length median by position", P.groupby("pos").len.median().round(1).to_dict())
for k, f in fs.items(): print("B", k, bs(P, f))
for nm, ps in (("interior", ["DT", "NT"]), ("edge", ["DE", "OLB"])):
    d = P[P.pos.isin(ps)].copy()
    for c in ("dur", "spd"): d[c + "_r"] = d[c] - d.groupby("pos")[c].transform("mean")
    print("C", nm, len(d), "duration", bs(d, lambda e: spearmanr(e.t, e.dur_r)[0]), "| mean speed", bs(d, lambda e: spearmanr(e.t, e.spd_r)[0]))
m_pos = gee_b(f"pr ~ {CTX_P}", dhp); dd = dhp.assign(exp=m_pos.fittedvalues.values)
print("D overall observed / expected", dd.pr.sum() / dd.exp.sum())
z = Zh.z_fast.groupby(pl.nfl_position.reindex(ids_hp)).transform(lambda v: (v - v.mean()) / v.std()); t3 = pd.qcut(z, 3, labels=[0, 1, 2])
for k in (0, 1, 2):
    g = dd[dd.nfl_id.isin(t3.index[t3 == k])]; print("D third", k, "raw %.3f" % (g.pr.sum() / g.exp.sum()), "rescaled %.3f" % (g.pr.sum() / g.exp.sum() / (dd.pr.sum() / dd.exp.sum())))
