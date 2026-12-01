"""Statistical review of every scored submission (2026-11-03 user rule: analyse past results regularly).

What it does
  enveda  : each submission = a public base (E006 / a451 / v15 / v22 / f465 / p477 / m479 / m480) + our parts.
            The part table is enveda-casmi26/eval/lb_parts.csv (one row per submission, hand-kept).
            1) OLS  score ~ base fixed effect + CPU flag + one coefficient per part.
               The public score of each base notebook is added as an "anchor" row (base with no parts).
               Residual SD = how far the parts are from adding up (interaction + rounding).
            2) exact pairs: two submissions on the same base and device whose part sets differ by one part.
            Effects are also shown in molecules (public LB is about 130 molecules; 1 molecule top-1 = 0.0077).
  gemma   : completed vs over-time runs against the config (minutes / calls / thinking / temperature / guard),
            and the score of the completed runs. Public LB is about 58 tasks (1 task = 0.017).
  gga     : (2026-12-01) one board read per submission; the public board is 16 games, 4 of them the sample games that
            the public stack plays with scripted solvers and that the private board does not have.
            1) submission table from GGA_CFG (base / device / parts), 2) the SD of one board read from four sources
            (outside reruns of one code, the spread of single-submission teams on the board, the best-of-N lift of
            teams with many submissions, our own ozertuu-v10 family if its parts were null), 3) the part effects as
            exact pairs with their SE under each SD, 4) the same on the hidden-game scale (x 16/12).
  arc / kaggriculture are finished; they are only listed.

Usage: python tools/stats/sub_stats.py [--cache DIR] [--only enveda,gemma,gga]
       (fetches www.kaggle.com/api/v1 submissions/list and the GGA leaderboard when no cache)
"""
import argparse
import csv
import io
import json
import os
import urllib.request
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COMPS = {"enveda": "enveda-CASMI26-molecule-id-mass-spectra", "gemma": "gemma-4-developer-agent",
         "gga": "generalist-gaming-agent"}
ANCHOR = {"E006": 0.440, "a451": 0.451, "f465": 0.465, "p477": 0.477, "m479": 0.479, "m480": 0.480, "g482": 0.482, "k505": 0.505, "g505": 0.505}   # k505/g505: kozykappa v23 / goodpjw2008 v7 public LB (11-23); g482: the title score of popwenman v22 (romanrozen v17 = 0.482)
# kinds of part: new candidates into the list / re-scoring of the existing list / a prior on the whole list
CATS = {
    "inject": {"mmp", "dn", "pcl", "bt", "ownpc", "n1neg", "pcfix", "ownpcnp", "pi", "ownco", "fi"},
    "rescore": {"fg", "fgwide", "nl", "ion", "ionb", "decoy", "lfrag", "bf", "fp2", "nn", "fpnpc", "fpneng", "gg",
                "pcvote", "c1r", "ae", "aev", "arb", "rk", "dnlib", "dnslot", "pclcap", "pcguard", "latecut"},
    "prior": {"npprior", "tx", "txb", "np"},
}
MOL = 1 / 130          # one public molecule moved from wrong to rank 1
TASK = 1 / 58          # one public Gemma task


def fetch(slug, cache):
    path = os.path.join(cache, slug + ".json") if cache else None
    if path and os.path.exists(path):
        return json.load(open(path))
    d = json.load(urllib.request.urlopen(
        f"https://www.kaggle.com/api/v1/competitions/submissions/list/{slug}?pageSize=500", timeout=60))
    if path:
        json.dump(d, open(path, "w"))
    return d


def name_of(s):
    return (s.get("description") or "").split(":")[0].strip()


def enveda(subs):
    score = {name_of(s): float(s["publicScore"]) for s in subs if s.get("publicScore")}
    rows = []
    for r in csv.DictReader(open(os.path.join(ROOT, "enveda-casmi26/eval/lb_parts.csv"))):
        y = ANCHOR.get(r["base"]) if r["name"].startswith("anchor:") else score.get(r["name"])
        if y is None:
            continue
        rows.append(dict(name=r["name"], base=r["base"], cpu=int(r["cpu"]),
                         parts=frozenset(p for p in r["parts"].split(";") if p), y=y))
    bases = sorted({r["base"] for r in rows})
    parts = sorted({p for r in rows for p in r["parts"]})
    cols = [f"base:{b}" for b in bases] + ["cpu"] + parts
    X = np.array([[r["base"] == b for b in bases] + [r["cpu"]] + [p in r["parts"] for p in parts] for r in rows], float)
    y = np.array([r["y"] for r in rows])
    # tiny ridge only on the part columns so parts seen once stay estimable; bases and cpu are free
    lam = np.diag([0.0] * (len(bases) + 1) + [1e-6] * len(parts))
    beta = np.linalg.solve(X.T @ X + lam, X.T @ y)
    res = y - X @ beta
    dof = max(len(y) - np.linalg.matrix_rank(X), 1)
    sig = np.sqrt(res @ res / dof)
    cov = sig ** 2 * np.linalg.pinv(X.T @ X + lam)
    se = np.sqrt(np.diag(cov))
    print(f"ENVEDA  rows {len(rows)} (scored submissions on a public base + anchors)  columns {len(cols)}  dof {dof}")
    print(f"  residual SD {sig:.4f} = {sig / MOL:.2f} molecules  (non-additivity + rounding; below this an effect is noise)")
    print(f"  {'column':12s} {'coef':>8s} {'se':>7s} {'t':>6s} {'mol':>6s}  n")
    order = sorted(range(len(cols)), key=lambda i: -beta[i] if i > len(bases) else -1e9 + i)
    for i in order:
        n = int(X[:, i].sum())
        if i < len(bases):
            print(f"  {cols[i]:12s} {beta[i]:8.4f}")
            continue
        print(f"  {cols[i]:12s} {beta[i]:+8.4f} {se[i]:7.4f} {beta[i] / se[i]:+6.2f} {beta[i] / MOL:+6.2f}  {n}")
    # empirical-Bayes shrinkage of the part effects toward their category mean (method of moments)
    pi = [i for i in range(len(bases) + 1, len(cols)) if se[i] < 0.05]
    for cat, members in CATS.items():
        idx = [i for i in pi if cols[i] in members]
        if not idx:
            continue
        b, s2 = beta[idx], se[idx] ** 2
        mu = np.average(b, weights=1 / s2)
        tau2 = max(np.var(b) - s2.mean(), 0.0)
        shr = mu + tau2 / (tau2 + s2) * (b - mu)
        print(f"\n  category {cat:8s} parts {len(idx):2d}  precision-weighted mean {mu:+.4f} ({mu / MOL:+.2f} mol)  "
              f"spread of true effects sd {np.sqrt(tau2):.4f}")
        print("    shrunken: " + "  ".join(f"{cols[i]} {v:+.4f}" for i, v in sorted(zip(idx, shr), key=lambda t: -t[1])))
    print("\n  exact pairs (same base and device, part sets differ by one part):  delta = with - without")
    pairs = {}
    for a in rows:
        for b in rows:
            if a["base"] == b["base"] and a["cpu"] == b["cpu"] and len(a["parts"] - b["parts"]) == 1 and b["parts"] < a["parts"]:
                p = next(iter(a["parts"] - b["parts"]))
                pairs.setdefault(p, []).append((round(a["y"] - b["y"], 3), a["name"], b["name"]))
    for p in sorted(pairs, key=lambda k: -np.mean([d for d, *_ in pairs[k]])):
        ds = [d for d, *_ in pairs[p]]
        print(f"  {p:9s} mean {np.mean(ds):+.4f} ({np.mean(ds) / MOL:+.1f} mol)  n {len(ds)}  "
              + "  ".join(f"{d:+.3f} [{a} vs {b}]" for d, a, b in pairs[p][:4]))
    return beta, cols


GEMMA_CFG = {  # version: (minutes per task, calls, thinking, temperature, own time guard)
    "g4v2": (4, 50, 0, 0.2, 0), "g4v3": (4, 50, 0, 0.2, 0), "g4v4": (8, 100, 4096, 0.2, 0), "g4v5": (5, 80, 0, 0.2, 0),
    "g4v6": (5, 80, 0, 0.2, 0), "g4v7": (5, 80, 0, 0.2, 0), "g4v12": (5, 80, 0, 0.2, 0), "g4v13": (5, 60, 2048, 0.2, 0),
    "g4v14": (5, 60, 2048, 0.2, 0), "g4v15": (8, 28, 4096, 0.2, 0), "g4v16": (7, 28, 4096, 0.2, 1),
    "g4v17": (5, 28, 4096, 0.2, 1), "g4v18": (8, 28, 4096, 0.2, 1), "g4v19": (8, 28, 4096, 0.2, 1),
    "g4v20": (8, 28, 4096, 0.2, 1), "g4v21": (8, 28, 4096, 0.2, 1), "g4v22": (8, 28, 4096, 0.2, 1),
    "g4v23": (8, 28, 4096, 0.2, 1), "g4v24p": (8, 28, 4096, 0.2, 1), "g4v25": (8, 28, 1024, 0.2, 1),
    "g4v26": (7, 20, 6144, 0.2, 1), "g4v27": (8, 28, 4096, 1.0, 0), "g4v28": (7, 28, 4096, 1.0, 1),
    "g4v29": (6, 28, 4096, 1.0, 1),
    "g4v30": (6, 28, 4096, 1.0, 1),   # v29 + thinking pace + heredoc fallback (prompt only)
    "g4v31": (8, 28, 4096, 0.2, 0),   # Budget-Fit v5 (verracodeguacas) + our partner-file table
    "g4v32p": (6, 28, 4096, 0.2, 0),  # v31 + zero rank-8 LoRA (adapter probe 2), 6 min
    "g4v33": (8, 40, 4096, 0.2, 0),   # bliverrigpdoge LB 0.22 (40 calls, fast exit, pinned task) + our partner-file table
    "g4v34": (8, 28, 4096, 0.2, 0),   # v31 + 6 tools only + pinned task + one-word finish
    "g4v35": (8, 28, 4096, 0.2, 0),   # v34 + repo-map skills (SkillToolset)
    "g4v36": (8, 28, 4096, 0.2, 0),   # v31 + repo-map skills only (v34 bundle left out)
}


def gemma(subs):
    print("\nGEMMA  (public about 58 tasks; 1 task = 0.017)")
    done, over = [], []
    for s in reversed(subs):
        n = name_of(s)
        v = n.split("-")[0]
        cfg = GEMMA_CFG.get(v)
        err = (s.get("errorDescription") or "")
        st = "pending" if s.get("status") == "pending" else (
            "OVERTIME" if "runtime" in err else "ERROR" if err else s.get("publicScore"))
        print(f"  {n:10s} cfg(min,calls,think,temp,guard) {cfg}  -> {st}")
        if cfg and st == "OVERTIME":
            over.append(cfg)
        elif cfg and s.get("publicScore"):
            done.append((cfg, float(s["publicScore"])))
    for k, lab in ((0, "minutes/task"), (3, "temperature"), (4, "own time guard")):
        vals = sorted({c[k] for c, _ in done} | {c[k] for c in over})
        print(f"  {lab:15s} " + "  ".join(
            f"{v}: done {sum(c[k] == v for c, _ in done)} / over {sum(c[k] == v for c in over)}" for v in vals))
    sc = np.array([y for _, y in done])
    p = sc.mean()
    print(f"  completed runs {len(sc)}: mean {p:.3f}  SD {sc.std(ddof=1):.3f}  "
          f"binomial SD of one run at p={p:.2f}, 58 tasks: {np.sqrt(p * (1 - p) / 58):.3f}")
    for m in sorted({c[0] for c, _ in done} | {c[0] for c in over}):
        ok = [y for c, y in done if c[0] == m]
        n_over = sum(c[0] == m for c in over)
        if ok:
            pc = len(ok) / (len(ok) + n_over)
            print(f"  {m} min/task: finish rate {pc:.2f} ({len(ok)}/{len(ok) + n_over})  mean score when finished "
                  f"{np.mean(ok):.3f}  expected score (finish rate x score) {pc * np.mean(ok):.3f}")
    late = sc[-8:]
    print(f"  last 8 completed (same 28-call family): mean {late.mean():.3f}  SD {late.std(ddof=1):.3f} "
          f"= {late.std(ddof=1) / TASK:.1f} tasks")


# ---------------------------------------------------------------- GGA (generalist-gaming-agent)
# version: (base, device, parts).  base: own = our rule agent (no model); oz10 = ozertuu "GGA Agent 0.360+" v10
# (kozykappa v2 stack, Qwen3.8-Flash-Next); oz1128 = ozertuu's 11-28 19:04 version (coach ACT + coach thinking built in).
# parts: menu = menu-button detection; retry = forget tried buttons after 10 s of motion (replay after defeat);
# salient = 75 % of clicks on rare colours; coachact = the coach's ACT line plays when the actor is stuck;
# px640 / px1280 = the actor's picture long side (the base is 1024); reload = reset the actor's screen state on a
# browser reload inside a game. Sources: gga/CLAUDE.md progress and gga/requests/results/*.txt memos.
GGA_CFG = {
    "v2cpu": ("own", "cpu", {"menu"}),
    "v4cpu": ("own", "cpu", {"menu", "retry", "salient"}),
    "v5gpu": ("oz10", "gpu", {"coachact"}),
    "v6gpu": ("oz10", "gpu", {"coachact", "px640"}),
    "v7gpu": ("oz1128", "gpu", {"px1280"}),
    "v8gpu": ("oz10", "gpu", {"coachact", "reload"}),
}
# board reads of the public bases themselves (notebook titles): the anchor of a base with no parts of ours
GGA_ANCHOR = {"oz10": 0.360, "oz1128": 0.351}
# outside reruns of one unchanged code (alexchilton / kozykappa notebook tables, read 11-28; not run here)
GGA_RERUNS = {
    "0.326 stack (start step + QwenFN + coach + solvers)": [0.326, 0.328, 0.322],
    "Gemma 4 31B + start step": [0.138, 0.142],
}
GGA_PUBLIC_GAMES, GGA_SAMPLE_GAMES = 16, 4


def fetch_lb(slug, cache):
    path = os.path.join(cache, slug + "_lb.csv") if cache else None
    if path and os.path.exists(path):
        return list(csv.DictReader(open(path, encoding="utf-8-sig")))
    raw = urllib.request.urlopen(
        f"https://www.kaggle.com/api/v1/competitions/{slug}/leaderboard/download", timeout=120).read()
    z = zipfile.ZipFile(io.BytesIO(raw))
    text = z.read(z.namelist()[0]).decode("utf-8-sig")
    if path:
        open(path, "w", encoding="utf-8").write(text)
    return list(csv.DictReader(io.StringIO(text)))


def _emax(n, sims=200000, seed=0):
    """Expected maximum of n standard normals (Monte Carlo)."""
    return np.random.default_rng(seed).standard_normal((sims, n)).max(1).mean()


def gga(subs, lb):
    print(f"\nGGA  (public board {GGA_PUBLIC_GAMES} games, {GGA_SAMPLE_GAMES} of them sample games played by scripted "
          f"solvers and absent from the private board; one game = {1 / GGA_PUBLIC_GAMES:.4f} of the board)")
    rows = []
    for s in reversed(subs):
        n = name_of(s).split(" ")[0]
        n = "v8gpu" if n.startswith("v8gpu") else n
        cfg = GGA_CFG.get(n)
        y = float(s["publicScore"]) if s.get("publicScore") else None
        print(f"  {n:7s} {str(cfg[:2]) if cfg else '?':18s} {','.join(sorted(cfg[2])) if cfg else '':24s} -> {y}")
        if cfg and y is not None:
            rows.append(dict(name=n, base=cfg[0], dev=cfg[1], parts=frozenset(cfg[2]), y=y))

    # ---- 1. SD of one board read
    print("\n  1) SD of one board read (same code, resubmitted)")
    ss = dof = 0.0
    for lab, v in GGA_RERUNS.items():
        v = np.array(v)
        ss += ((v - v.mean()) ** 2).sum()
        dof += len(v) - 1
        print(f"     outside reruns  {lab:52s} {v}  SD {v.std(ddof=1):.4f}")
    sd_rerun = np.sqrt(ss / dof)
    print(f"     pooled outside-rerun SD {sd_rerun:.4f} (dof {dof:.0f})")
    sc = np.array([float(r["Score"]) for r in lb])
    ns = np.array([int(r["SubmissionCount"]) for r in lb])
    clu = (sc > 0.30) & (sc < 0.40)
    one = clu & (ns == 1)
    sd_lb1 = sc[one].std(ddof=1)
    print(f"     board {len(sc)} teams; the public-stack cluster 0.30-0.40 holds {clu.sum()} teams")
    print(f"     teams with ONE submission in the cluster: n {one.sum()}  mean {sc[one].mean():.4f}  SD {sd_lb1:.4f}"
          f"  (upper bound: also mixes stack versions 0.326 / 0.339 / 0.350 / 0.360)")
    lift = []
    for lo, hi in ((2, 2), (3, 4), (5, 9), (10, 10 ** 6)):
        m = clu & (ns >= lo) & (ns <= hi)
        if m.sum() < 5:
            continue
        k = int(np.median(ns[m]))
        d = sc[m].mean() - sc[one].mean()
        e = _emax(k)
        lift.append(d / e)
        print(f"     teams with {lo}-{hi if hi < 10 ** 6 else 'inf'} subs: n {m.sum():3d}  mean {sc[m].mean():.4f}  "
              f"lift over one-sub {d:+.4f}; best of {k} normals = {e:.2f} SD -> implied SD <= {d / e:.4f}")
    oz = [r for r in rows if r["base"] == "oz10"]
    v = np.array([r["y"] for r in oz])
    sd_own = v.std(ddof=1)
    print(f"     own oz10 family {[r['name'] for r in oz]} {v}: SD {sd_own:.4f} if px640 and reload were null")
    ss_all = ss + ((v - v.mean()) ** 2).sum()
    sd_pool = np.sqrt(ss_all / (dof + len(v) - 1))
    print(f"     pooled (outside reruns + own oz10 family as null): SD {sd_pool:.4f} (dof {dof + len(v) - 1:.0f})")
    rest = np.array([r["y"] for r in oz if r["name"] != "v5gpu"])
    for lab, sd in (("outside reruns", sd_rerun), ("one-sub board spread", sd_lb1), ("pooled", sd_pool)):
        z = (0.370 - rest.mean()) / (sd * np.sqrt(1 + 1 / len(rest)))
        print(f"     v5gpu 0.370 against v6/v8 mean {rest.mean():.4f} with SD {sd:.4f}: z {z:+.1f}")
    sds = {"low (outside reruns)": sd_rerun, "mid (one-sub board spread)": sd_lb1, "pooled with own": sd_pool}

    # ---- 2. part effects
    print("\n  2) part effects: exact pairs (same base and device, one part apart; delta = with - without)")
    print("     SE of one pair = sqrt(2) x SD; '2SE' is the smallest gap one pair can call a gain (about 95 %)")
    print("     " + "  ".join(f"{k}: SD {v:.4f} -> 2SE {2 * np.sqrt(2) * v:.4f}" for k, v in sds.items()))
    pairs = []
    anchors = [dict(name="anchor:" + b, base=b, dev="gpu", parts=frozenset(), y=y) for b, y in GGA_ANCHOR.items()]
    pool = rows + anchors
    for a in pool:
        for b in pool:
            if a["base"] == b["base"] and a["dev"] == b["dev"] and b["parts"] < a["parts"] and len(a["parts"] - b["parts"]) == 1:
                pairs.append((next(iter(a["parts"] - b["parts"])), a, b))
    for p, a, b in pairs:
        d = a["y"] - b["y"]
        print(f"     {p:9s} {d:+.4f}  [{a['name']} {a['y']:.3f} vs {b['name']} {b['y']:.3f}]  "
              + "  ".join(f"t({k.split()[0]}) {d / (np.sqrt(2) * v):+.1f}" for k, v in sds.items())
              + f"   hidden-game scale {d * GGA_PUBLIC_GAMES / (GGA_PUBLIC_GAMES - GGA_SAMPLE_GAMES):+.4f}")
    own2 = {r["name"]: r for r in rows}
    if "v4cpu" in own2 and "v2cpu" in own2:
        d = own2["v4cpu"]["y"] - own2["v2cpu"]["y"]
        print(f"     retry+salient (bundle) {d:+.4f}  [v4cpu vs v2cpu, rule agent, two parts at once: not separable]")
    if "v7gpu" in own2:
        d = own2["v7gpu"]["y"] - own2["v5gpu"]["y"]
        print(f"     v7gpu - v5gpu {d:+.4f}: base change (oz1128) + px1280 + coachact moved into the base -> not separable;"
              f" against its own anchor 0.351: {own2['v7gpu']['y'] - GGA_ANCHOR['oz1128']:+.4f}")

    # ---- 3. what the sample games are worth
    print("\n  3) the sample games on the public board (private board has none of them)")
    w = GGA_SAMPLE_GAMES / GGA_PUBLIC_GAMES
    print(f"     weight of the 4 sample games: {w:.3f}. Outside measurement: Gemma + start step 0.138/0.142 -> + scripted "
          f"solvers 0.317 (+{0.317 - 0.140:.3f}) -> the solvers average >= {(0.317 - 0.140) / w:.2f} per sample game")
    for s_mean in (0.80, 0.90, 1.00):
        sv = s_mean * w
        hid = {r["name"]: (r["y"] - sv) / (1 - w) for r in rows if r["dev"] == "gpu"}
        print(f"     if the solvers average {s_mean:.2f}: sample part of the board {sv:.3f}; hidden-game mean of each version "
              + "  ".join(f"{k} {v:.3f}" for k, v in hid.items()))
    print(f"     SD on the hidden-game scale (samples fixed): x {1 / (1 - w):.2f} -> "
          + "  ".join(f"{k.split()[0]} {v / (1 - w):.4f}" for k, v in sds.items()))
    print(f"     one hidden game moved by 0.5 of its range = {0.5 / GGA_PUBLIC_GAMES:.4f} on the board")

    # ---- 4. reading
    sd = sds["pooled with own"]
    print("\n  4) reading and decisions")
    print("     - the anchors (0.360 / 0.351) are notebook titles, i.e. the authors' best read: biased upward, so the"
          " coachact +0.010 and px1280 -0.035 pairs lean the wrong way by up to one best-of lift (~0.01).")
    print(f"     - single-sub teams in the cluster average {sc[one].mean():.3f}, far under the 0.360 title of the most-forked"
          " stack: the 0.36 reads look like high draws, and the outside reruns (older stack, n 5) understate the SD.")
    print(f"     - working SD of one board read = {sd:.4f} (pooled). One pair calls a gain only above {2 * np.sqrt(2) * sd:.3f};"
          " k reads per side: " + "  ".join(f"k={k}: {2 * sd * np.sqrt(2 / k):.3f}" for k in (1, 2, 3, 5)))
    print("     - px640, reload: -0.044 / -0.045, t -1.9 under the pooled SD: not shown negative, not shown null."
          " px640 stays out (one read against it, mid-SD t -3.6; no reason to retest it); reload is only active on a reload, so -0.045"
          " (0.7 of a hidden game) is more likely the v5 draw than the part.")
    print("     - true level of the oz10 family: mean of v5/v6/v8 = %.3f (SE %.3f) vs bronze 0.338 today" % (v.mean(), sd / np.sqrt(len(v))))
    return sds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="")
    ap.add_argument("--only", default="enveda,gemma,gga")
    a = ap.parse_args()
    only = set(a.only.split(","))
    if "enveda" in only:
        enveda(fetch(COMPS["enveda"], a.cache))
    if "gemma" in only:
        gemma(fetch(COMPS["gemma"], a.cache))
    if "gga" in only:
        gga(fetch(COMPS["gga"], a.cache), fetch_lb(COMPS["gga"], a.cache))


if __name__ == "__main__":
    main()
