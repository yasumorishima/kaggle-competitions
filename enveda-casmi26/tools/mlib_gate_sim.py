# ours (12-07): measurement of a strict gate for the MergedLib-style library rescue on the weak group.
# Independent re-implementation of the single-spectrum score (0.5 fragment cosine + 0.5 neutral-loss cosine, 0.02 Da,
# >= 4 matched fragments, structures within +-10 ppm neutral mass, <= 12 library spectra per structure-adduct), plus an
# entropy-similarity emulation of the frozen engine's library_max (the weak-group variable). No public code is executed.
#
# Query sets (positive test adducts only):
#   E   : the 400 e180-not-in-train molecules of the e3v validation run (same seed / same <= 3 spectra), structure absent.
#   E2  : other e180-not-in-train molecules, <= 3 spectra, structure absent.
#   NP  : enveda-np-examples molecules (timsTOF, hidden-test-like), every one also in other libraries.
#   O   : enveda-180 train structures that also have non-timsTOF spectra, <= 3 random e180 spectra.
# Conditions per query: 'abs' = every train row of the true structure removed; 'pre' = only the true structure's timsTOF
# rows removed (the query's own acquisition and any same-instrument near-duplicate), other-instrument spectra kept.
# Output: one pickle of per-(query, condition) structure-level evidence for the analysis step.
# usage: python3 -I mlib_gate_sim.py TRAIN.parquet TRAIN_META.parquet E180NIT.parquet VAL_TRUTH.csv OUT.pkl [nE2] [nO]
import sys, math, re, pickle, random
from collections import defaultdict
from multiprocessing import Pool
import numpy as np, pandas as pd, pyarrow.parquet as pq

TRAIN, META, NIT, VT, OUT = sys.argv[1:6]
NE2 = int(sys.argv[6]) if len(sys.argv) > 6 else 300
NO = int(sys.argv[7]) if len(sys.argv) > 7 else 400
PPM, TOL, MINREL, TOP, MINM, MAXS = 10.0, 0.02, 0.01, 60, 4, 12
EL = {'C': 12.0, 'H': 1.00782503207, 'N': 14.0030740048, 'O': 15.99491461956, 'S': 31.97207100, 'P': 30.97376163,
      'Cl': 34.96885268, 'Br': 78.9183371, 'I': 126.904473, 'F': 18.99840322, 'Si': 27.9769265325, 'Na': 22.9897692809,
      'K': 38.96370668, 'B': 11.0093054, 'Se': 79.9165213, 'As': 74.9215965}
SH = {'[M+H]+': 1.007276, '[M+NH4]+': 18.033823, '[M-H2O+H]+': -17.003289, '[M-2H2O+H]+': -35.013854, '[M+Na]+': 22.989218,
      '[M+K]+': 38.963158}
TADD = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+', '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-']


def fmass(f):
    if not isinstance(f, str) or not f: return math.nan
    t = 0.0
    for e, c in re.findall(r'([A-Z][a-z]?)(\d*)', f):
        if e not in EL: return math.nan
        t += EL[e] * (int(c) if c else 1)
    return t


def clean(mz, it, prec):
    mz = np.asarray(mz if mz is not None else [], float); it = np.asarray(it if it is not None else [], float)
    if mz.size == 0 or mz.size != it.size: return None
    k = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz <= prec + 2.0); mz, it = mz[k], it[k]
    if mz.size == 0: return None
    it = it / it.max(); k = it >= MINREL; mz, it = mz[k], it[k]
    if mz.size > TOP:
        t = np.argsort(it)[-TOP:]; mz, it = mz[t], it[t]
    o = np.argsort(mz); return mz[o], it[o]


def unit(mz, it):
    w = np.sqrt(it); n = float(np.linalg.norm(w)); return (mz, w / n) if n > 0 else None


def ent_prep(p, prec, keep_prec):
    """Entropy view: intensities summing to 1 with the usual low-entropy reweighting; precursor peak optionally dropped."""
    if p is None: return None
    mz, it = p
    if not keep_prec:
        k = mz < prec - 1.6; mz, it = mz[k], it[k]
    if mz.size == 0: return None
    it = it / it.sum(); h = -float(np.sum(it * np.log(it)))
    if h < 3.0:
        it = it ** (0.25 + 0.25 * h); it = it / it.sum()
    return mz, it


def spec(p, prec):
    if p is None: return None
    mz, it = p; loss = prec - mz; k = loss > 1.5; nl = None
    if k.any():
        o = np.argsort(loss[k]); nl = unit(loss[k][o], it[k][o])
    fr = unit(mz, it)
    if fr is None: return None
    return dict(frag=fr, nl=nl, e0=ent_prep(p, prec, False), e1=ent_prep(p, prec, True))


def cos(a, b):
    if a is None or b is None: return 0.0, 0
    c = np.abs(a[0][:, None] - b[0][None, :]) <= TOL
    if not c.any(): return 0.0, 0
    p = np.where(c, a[1][:, None] * b[1][None, :], 0.0)
    return float(min(p.max(1).sum(), p.max(0).sum(), 1.0)), int(c.any(1).sum())


def xlx(x):
    return x * np.log(x)


def entropy_sim(a, b):
    """Spectral entropy similarity with greedy one-to-one peak matching within TOL."""
    if a is None or b is None: return 0.0
    d = np.abs(a[0][:, None] - b[0][None, :]) <= TOL
    if not d.any(): return 0.0
    ii, jj = np.nonzero(d)
    o = np.argsort(-(a[1][ii] * b[1][jj])); ua, ub, s = set(), set(), 0.0
    for t in o:
        i, j = ii[t], jj[t]
        if i in ua or j in ub: continue
        ua.add(i); ub.add(j); p, q = a[1][i], b[1][j]
        s += xlx(p + q) - xlx(p) - xlx(q)
    return float(s / math.log(4))


def pair(q, l):
    """(score, frag cos, nl cos, matched, entropy w/o precursor, entropy with precursor)."""
    if q is None or l is None: return None
    f, m = cos(q['frag'], l['frag'])
    n = cos(q['nl'], l['nl'])[0]
    s = 0.5 * f + 0.5 * n if m >= MINM else 0.0
    return s, f, n, m, entropy_sim(q['e0'], l['e0']), entropy_sim(q['e1'], l['e1'])


# ---------------- metadata ----------------
meta = pd.read_parquet(META, columns=['inchikey14', 'molecular_formula', 'adduct', 'ingest_lib', 'instrument_type', 'precursor_mz'])
fm = {f: fmass(f) for f in meta.molecular_formula.unique()}
meta['mass'] = meta.molecular_formula.map(fm)
meta['tims'] = meta.instrument_type == 'timsTOF'
train_iks = set(meta.inchikey14)
pf = pq.ParquetFile(TRAIN)
ENDS = np.cumsum([pf.metadata.row_group(g).num_rows for g in range(pf.num_row_groups)])


def read_rows(rows, cols):
    rows = np.asarray(sorted(set(rows)), dtype=np.int64); out = {}
    grp = np.searchsorted(ENDS, rows, side='right')
    for g in np.unique(grp):
        local = rows[grp == g] - (ENDS[g - 1] if g else 0)
        t = pf.read_row_group(int(g), columns=cols).take(local).to_pydict()
        for i, r in enumerate(rows[grp == g]):
            out[int(r)] = tuple(t[c][i] for c in cols)
    return out


queries = []   # dict(qid, set, true, spectra=[(mz, it, prec, adduct)], conds)
# E: reproduce the e3v fake test (seed 0, n 400, <= 3 spectra)
ho = pd.read_parquet(NIT)
e180_add = set(meta.adduct[meta.ingest_lib == 'enveda-180']) & set(TADD)
ho = ho[ho.adduct.isin(e180_add)].reset_index(drop=True)
r = np.random.RandomState(0)
mols = sorted(r.choice(sorted(ho.ik14.unique()), 400, replace=False))
hv = ho[ho.ik14.isin(set(mols))].sample(frac=1.0, random_state=0).groupby('ik14', sort=True).head(3)
vt = pd.read_csv(VT)
assert set(vt.ik14) == set(mols), 'e3v molecule set not reproduced'
vid = dict(zip(vt.ik14, vt.molecule_id))
for ik, g in hv.groupby('ik14'):
    if not g.adduct.isin(SH).all(): continue           # weak group: positive spectra only
    queries.append(dict(qid=vid[ik], set='E', true=ik, conds=('abs',),
                        spectra=[(mz, it, p, a) for mz, it, p, a in zip(g.mzs, g.intensities, g.precursor_mz, g.adduct)]))
# E2: other structures, all-positive <= 3 spectra
rest = ho[~ho.ik14.isin(set(mols)) & ~ho.ik14.isin(train_iks)]
pos_only = rest.groupby('ik14').adduct.apply(lambda s: s.isin(SH).all())
cand = sorted(pos_only[pos_only].index); random.Random(11).shuffle(cand)
h2 = rest[rest.ik14.isin(set(cand[:NE2]))].sample(frac=1.0, random_state=1).groupby('ik14', sort=True).head(3)
for ik, g in h2.groupby('ik14'):
    queries.append(dict(qid='E2_' + ik, set='E2', true=ik, conds=('abs',),
                        spectra=[(mz, it, p, a) for mz, it, p, a in zip(g.mzs, g.intensities, g.precursor_mz, g.adduct)]))
# NP: np-examples, positive spectra
npm = meta[(meta.ingest_lib == 'enveda-np-examples') & meta.adduct.isin(SH)]
# O: e180 structures with non-timsTOF spectra
e180pos = meta[(meta.ingest_lib == 'enveda-180') & meta.adduct.isin(SH)]
other = set(meta.inchikey14[~meta.tims])
ocand = sorted(set(e180pos.inchikey14) & other - set(npm.inchikey14)); random.Random(12).shuffle(ocand)
osel = e180pos[e180pos.inchikey14.isin(set(ocand[:NO]))].sample(frac=1.0, random_state=2).groupby('inchikey14', sort=True).head(3)
qrows = read_rows(list(npm.index) + list(osel.index), ['ms2_mzs', 'ms2_normalized_intensities'])
for tag, df in (('NP', npm), ('O', osel)):
    for ik, g in df.groupby('inchikey14'):
        queries.append(dict(qid=f'{tag}_{ik}', set=tag, true=ik, conds=('pre', 'abs'),
                            spectra=[(qrows[i][0], qrows[i][1], p, a) for i, p, a in zip(g.index, g.precursor_mz, g.adduct)]))
print('queries', pd.Series([q['set'] for q in queries]).value_counts().to_dict(), flush=True)

# ---------------- library rows per query ----------------
lm = meta[meta.adduct.isin(SH) & meta.mass.notna()]
ms = lm.sort_values('mass'); mv = ms.mass.values
need = set()
for q in queries:
    q['mass'] = float(np.median([p - SH[a] for _, _, p, a in q['spectra']]))
    lo, hi = np.searchsorted(mv, [q['mass'] * (1 - PPM * 1e-6), q['mass'] * (1 + PPM * 1e-6)])
    part = ms.iloc[lo:hi]; part = part[part.adduct.isin({a for *_, a in q['spectra']})].sort_index()
    lib = {}
    for (k, a), g in part.groupby(['inchikey14', 'adduct']):
        if k == q['true']:
            rows = list(g.index[~g.tims.values][:MAXS])        # 'pre': other-instrument spectra only
        else:
            rows = list(g.index[:MAXS])
        lib[(k, a)] = [(int(x), bool(meta.at[x, 'tims']), meta.at[x, 'instrument_type']) for x in rows]
        need.update(rows)
    q['lib'] = lib
print('library rows', len(need), flush=True)
LR = read_rows(need, ['ms2_mzs', 'ms2_normalized_intensities'])
LS = {}
for x, (mz, it) in LR.items():
    prec = meta.at[x, 'mass'] + SH[meta.at[x, 'adduct']]
    LS[x] = spec(clean(mz, it, prec), prec)
del LR


def work(q):
    qs = [(spec(clean(mz, it, p), p), a) for mz, it, p, a in q['spectra']]
    out = []   # (qspec index, ik, row, instrument, score, f, n, m, e0, e1)
    for j, (s, a) in enumerate(qs):
        if s is None: continue
        for (k, ad), rows in q['lib'].items():
            if ad != a: continue
            for x, tims, inst in rows:
                v = pair(s, LS.get(x))
                if v is not None:
                    out.append((j, k, x, inst) + v)
    return dict(qid=q['qid'], set=q['set'], true=q['true'], conds=q['conds'], nspec=len(qs),
                adducts=[a for _, a in qs], pairs=out)


with Pool(4) as pool:
    res = pool.map(work, queries, chunksize=4)
pickle.dump(res, open(OUT, 'wb'))
print('done', len(res), flush=True)
