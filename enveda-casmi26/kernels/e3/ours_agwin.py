"""ours_agwin (ours, 12-02, kaggle-notes #21): the analog window of one query molecule and its row features.

Same rows and features as enveda-casmi26/tools/analog_feas.py + analog_feas_eval.py (the held-out simulation the agree
model was fitted on), for a molecule whose structure is unknown: the window is built around a neutral mass M (the VT
tier's target mass in the kernel, the true mass in the simulation) and nothing is hidden unless `hidden` is given.

window(M, specs, fr_rows, hidden=()) -> DataFrame, one row per product key (best-supported route), columns
  key smiles parent kind add n_sib an ps ang n_routes fr heavy  (+ the per-molecule features of add_features).
Library parent P with mass(P) + delta(t) within PPM of M (t over ours_ae.TARGETS); products = ours_ae.edits(P, t) that are
not library structures. an = best modified cosine of P's spectra to the query spectrum of the same group, over all 10
test adducts (>= 3 matched peaks); ps = same on [M+H]+ / [M-H]- with >= 4 matched peaks; ang = groups with an >= 0.5.
fr = ours_frag explanation for the first 250 rows with an >= FR_MIN.
"""
import time
import zlib

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

import ours_ae
import ours_frag

RDLogger.DisableLog("rdApp.*")
PS_ADD = ("[M+H]+", "[M-H]-")
PPM = 5.0
FR_MIN = 0.3
MAX_PARENTS = 300
KIND_ID = {k: i for i, k in enumerate(sorted(ours_ae.MODS) + ["H2"])}
FEATS = ["an", "ps", "ang", "kind", "add", "n_sib", "n_routes", "fr", "fr_rel", "fr_rank", "heavy", "an_rel", "an_rank",
         "n_sup"]
G = {}

try:
    import numba
    _jit = numba.njit(cache=False)
except Exception:   # noqa: BLE001
    def _jit(f):
        return f


@_jit
def modcos_n(qm, qi, lm, li, shift, tol):
    """Greedy modified cosine and the number of matched peak pairs (analog_feas.modcos_n)."""
    nq, nl = len(qm), len(lm)
    if nq == 0 or nl == 0:
        return 0.0, 0
    cs = np.empty(nq * nl * 2)
    ci = np.empty(nq * nl * 2, np.int64)
    cj = np.empty(nq * nl * 2, np.int64)
    c = 0
    for i in range(nq):
        for j in range(nl):
            d = qm[i] - lm[j]
            if abs(d) <= tol or abs(d - shift) <= tol:
                cs[c] = qi[i] * li[j]
                ci[c] = i
                cj[c] = j
                c += 1
    if c == 0:
        return 0.0, 0
    order = np.argsort(-cs[:c])
    ui = np.zeros(nq, np.bool_)
    uj = np.zeros(nl, np.bool_)
    num = 0.0
    n = 0
    for k in range(c):
        o = order[k]
        if ui[ci[o]] or uj[cj[o]]:
            continue
        ui[ci[o]] = True
        uj[cj[o]] = True
        num += cs[o]
        n += 1
    a = (qi * qi).sum()
    b = (li * li).sum()
    return (num / np.sqrt(a * b) if a > 0 and b > 0 else 0.0), n


def struct_masses(smiles):
    return np.array([Descriptors.ExactMolWt(m) if (m := Chem.MolFromSmiles(s)) is not None else -1.0 for s in smiles])


def init(lib, keys, mass):
    """lib = ours_ae.Library, keys = inchikey14 per library structure, mass = exact mass per structure."""
    order = np.argsort(lib.sidx, kind="stable")
    G.update(lib=lib, mass=mass, mo=np.argsort(mass), keyset=set(keys), order=order, s_sorted=lib.sidx[order])


def _lib_rows(si):
    lo, hi = np.searchsorted(G["s_sorted"], si, "left"), np.searchsorted(G["s_sorted"], si, "right")
    return G["order"][lo:hi]


def parent_evidence(si, specs):
    lib = G["lib"]
    ps = an = 0.0
    ang = 0
    for g, prec, qm, qi in specs:
        gi = lib.gid.get(g)
        best = 0.0
        for r in _lib_rows(si):
            if lib.grp[r] != gi:
                continue
            nl = int(lib.n[r])
            s, n = modcos_n(qm, qi, lib.mz[r, :nl].astype(np.float64), lib.it[r, :nl].astype(np.float64),
                            float(prec - lib.prec[r]), 0.01)
            if n >= 3 and s > best:
                best = s
            if n >= 4 and g.split("|")[1] in PS_ADD and s > ps:
                ps = s
        an = max(an, best)
        ang += int(best >= 0.5)
    return ps, an, ang


def window(M, specs, fr_rows, hidden=(), seed=0, fr_secs=8.0, only_keys=None):
    """Window rows of one molecule (see the module doc). only_keys: if given, products whose key is not in it and whose
    parent has an < FR_MIN are dropped after the per-molecule features that need them are counted (n_routes)."""
    tol = M * PPM * 1e-6
    mass, mo = G["mass"], G["mo"]
    ms = mass[mo]
    hidden = set(hidden)
    pairs = []
    for kind, d, direction in ours_ae.TARGETS:
        lo, hi = np.searchsorted(ms, M - d - tol), np.searchsorted(ms, M - d + tol)
        for t in range(lo, hi):
            si = int(mo[t])
            if si not in hidden:
                pairs.append((si, kind, direction))
    ev = {si: parent_evidence(si, specs) for si in {p[0] for p in pairs}}
    sup = [p for p in pairs if ev[p[0]][1] >= 0.2]
    rest = [p for p in pairs if ev[p[0]][1] < 0.2]
    if len(rest) > MAX_PARENTS:   # unsupported parents only fill the window (decoys), as in the simulation
        rng = np.random.default_rng(seed)
        rest = [rest[i] for i in sorted(rng.choice(len(rest), MAX_PARENTS, replace=False))]
    out = []
    keyset = G["keyset"]
    for si, kind, direction in sup + rest:
        prods = ours_ae.edits(G["lib"].smiles[si], kind, direction)
        prods = {k: s for k, s in prods.items() if k not in keyset}   # library structures are pool structures: not VT rows
        n_sib = len(prods)
        for k, s in prods.items():
            out.append((k, s, si, KIND_ID[kind], int(direction == "add"), n_sib, *ev[si]))
    if not out:
        return None
    df = pd.DataFrame(out, columns=["key", "smiles", "parent", "kind", "add", "n_sib", "ps", "an", "ang"])
    df = df.sort_values(["an", "ps"], ascending=False).drop_duplicates("key").reset_index(drop=True)
    df["n_routes"] = df.key.map(pd.Series([o[0] for o in out]).value_counts())
    df["fr"] = np.nan
    sel = np.flatnonzero(df.an.values >= FR_MIN)[:250]
    if len(sel) and fr_rows:
        try:
            sc = ours_frag.score_list(df.smiles.values[sel].tolist(), fr_rows, max_secs=fr_secs)
        except Exception:   # noqa: BLE001 - deadline inside fragment_masses: fr stays NaN
            sc = None
        if sc is not None:
            df.loc[sel, "fr"] = sc
    df["heavy"] = [Chem.MolFromSmiles(s).GetNumHeavyAtoms() if Chem.MolFromSmiles(s) is not None else 0 for s in df.smiles]
    return add_features(df)


def add_features(r, by="mol"):
    """Per-molecule relative features (analog_feas_eval.features); `by` absent = one molecule."""
    if by not in r.columns:
        r = r.assign(**{by: 0})
    g = r.groupby(by)
    r["fr_rel"] = r.fr - g.fr.transform("max")
    r["fr_rank"] = g.fr.rank(ascending=False, method="min")
    r["an_rel"] = r.an - g.an.transform("max")
    r["an_rank"] = g.an.rank(ascending=False, method="dense")
    r["n_sup"] = g.an.transform(lambda x: (x >= 0.5).sum())
    return r


def query_rows(rows):
    """rows: iterable of (ionization_mode, adduct, precursor_mz, mzs, intensities) -> (specs, fr_rows) as analog_feas."""
    rows = list(rows)
    specs = ours_ae.query_specs(rows)
    fr_rows = []
    for md, ad, p, a, b in rows[:4]:
        a, b = np.asarray(a, float), np.asarray(b, float)
        if not len(b):
            continue
        o = np.argsort(-b)[:50]
        o = o[b[o] >= 0.01 * b[o[0]]]
        fr_rows.append((np.c_[a[o], b[o]], float(p), ours_frag.polarity_of(ad, md)))
    return specs, fr_rows


def bonus(pred, an, w, tau_a, pmin=-1.0):
    """W * (1 + clip(pred, -3, 3) / 3) for rows with an >= tau_a and pred >= pmin (analog_feas_eval.evaluate)."""
    pred = np.asarray(pred, float)
    an = np.asarray(an, float)
    return np.where((an >= tau_a) & (pred >= pmin), w * (1 + np.clip(pred, -3, 3) / 3), 0.0)


def timed_window(M, specs, fr_rows, **kw):
    t0 = time.time()
    df = window(M, specs, fr_rows, **kw)
    return df, time.time() - t0


def task_window(task):
    """Pool worker: task = (molecule_id, neutral mass, rows of (mode, adduct, precursor, mzs, intensities)), rows sorted
    by peak count. -> (molecule_id, window DataFrame or None, error text or None)."""
    m, M, rows = task
    try:
        specs, fr_rows = query_rows(rows)
        if not specs:
            return m, None, None
        return m, window(M, specs, fr_rows, seed=zlib.crc32(str(m).encode())), None
    except Exception as e:   # noqa: BLE001
        return m, None, repr(e)
