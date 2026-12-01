"""Analog-channel feasibility (ours, 12-01, kaggle-notes #21): rows for the "VT x analog agreement" part.

Question: for a class-3-like molecule X (its structure is in no pool and its spectra are in no library), how often is X
  (a) a one-step derivative of a library structure P whose mass fits (the virtual tier, VT, holds X), and
  (b) produced by a spectral neighbour: P's library spectrum matches X's query spectrum under the modified cosine
      (the analog channel would "agree" with the VT on X), and how well the agreement score ranks X among the window.
Simulation: N held-out structures (all their spectra hidden from the library, the structure hidden from the pool);
their own spectra (enveda-180 = timsTOF, or enveda-np-examples) are the queries. The window = every product of every
library structure P with mass(P) + delta(t) within PPM of mass(X), t over the ours_ae table (21 edits x add/remove),
pool structures removed (the VT removes them). Each window row gets
  ps   parent evidence like ishankarnick's PS term (i512): best modified cosine of P's [M+H]+ / [M-H]- spectra to the
       query of the same adduct, >= 4 matched peaks, else 0;
  an   same over all 10 test adducts, >= 3 matched peaks (our analog channel: every adduct);
  ang  number of query adduct groups where P matches >= 0.5;
  fr   fragment explanation of the query by the product (ours_frag, 1-2 cuts), only for rows with an >= FR_MIN;
  and cheap product / edit descriptors. label = product == X (inchikey14).
No learned model has seen X: the library only hides it. Writes one parquet of window rows + one of molecule summaries.
Usage: python -I analog_feas.py TRAIN_PARQUET LIB_DIR N SEED SET(e180|np) OUT_PREFIX [PROCS]
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "kernels", "e3"))
import ours_ae   # noqa: E402
import ours_frag   # noqa: E402
# ours_frag.fragment_masses uses Atom.GetMass() = AVERAGE atomic mass (C 12.011), so fragment masses are off by
# 0.1-0.3 Da and explain peaks only by chance. Here the same code runs with monoisotopic masses.
_src = open(ours_frag.__file__).read().replace(
    "mass = np.array([a.GetMass() for a in m.GetAtoms()])",
    "mass = np.array([Chem.GetPeriodicTable().GetMostCommonIsotopeMass(a.GetAtomicNum()) for a in m.GetAtoms()])")
assert "GetMostCommonIsotopeMass" in _src
exec(compile(_src, ours_frag.__file__ + " (monoisotopic)", "exec"), ours_frag.__dict__)
from rdkit import Chem, RDLogger   # noqa: E402
from rdkit.Chem import Descriptors   # noqa: E402

RDLogger.DisableLog("rdApp.*")
ADD = ["[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+", "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-"]
PS_ADD = ("[M+H]+", "[M-H]-")
PPM = 5.0
FR_MIN = 0.3
MAX_PARENTS = 300
KIND_ID = {k: i for i, k in enumerate(sorted(ours_ae.MODS) + ["H2"])}
G = {}

try:
    import numba
    _jit = numba.njit(cache=False)
except Exception:   # noqa: BLE001
    def _jit(f):
        return f


@_jit
def modcos_n(qm, qi, lm, li, shift, tol):
    """Greedy modified cosine and the number of matched peak pairs."""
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


def _init(libdir, hidden_idx, tab):
    st = pd.read_parquet(os.path.join(libdir, "ae_struct.parquet"))
    gr = pd.read_parquet(os.path.join(libdir, "ae_groups.parquet")).group.tolist()
    lib = ours_ae.Library(os.path.join(libdir, "ae_lib.npz"), st.smiles.tolist(), gr)
    mass = np.load(os.path.join(libdir, "struct_mass.npy"))
    rows_of = {}
    order = np.argsort(lib.sidx, kind="stable")
    s_sorted = lib.sidx[order]
    G.update(lib=lib, tab=tab, mass=mass, mo=np.argsort(mass), keys=st.inchikey14.tolist(),
             keyset=set(st.inchikey14), hidden=set(int(i) for i in hidden_idx), order=order, s_sorted=s_sorted,
             gname=gr)


def _lib_rows(si):
    lo, hi = np.searchsorted(G["s_sorted"], si, "left"), np.searchsorted(G["s_sorted"], si, "right")
    return G["order"][lo:hi]


def _parent_evidence(si, specs):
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


def _one(task):
    ik, smi_x = task
    t0 = time.time()
    rows = G["tab"][ik]
    specs = ours_ae.query_specs(zip(rows.ionization_mode, rows.adduct, rows.precursor_mz, rows.ms2_mzs,
                                    rows.ms2_normalized_intensities))
    fr_rows = []
    for md, ad, p, a, b in zip(rows.ionization_mode, rows.adduct, rows.precursor_mz, rows.ms2_mzs,
                               rows.ms2_normalized_intensities):
        a, b = np.asarray(a, float), np.asarray(b, float)
        o = np.argsort(-b)[:50]
        o = o[b[o] >= 0.01 * b[o[0]]] if len(o) else o
        fr_rows.append((np.c_[a[o], b[o]], float(p), ours_frag.polarity_of(ad, md)))
    mx = Chem.MolFromSmiles(smi_x)
    mol = dict(mol=ik, n_specs=len(specs), adducts="/".join(sorted({s[0].split("|")[1] for s in specs})))
    if mx is None or not specs:
        return mol, None
    M = Descriptors.ExactMolWt(mx)
    tol = M * PPM * 1e-6
    mass, mo, hidden = G["mass"], G["mo"], G["hidden"]
    ms = mass[mo]
    pairs = []
    for kind, d, direction in ours_ae.TARGETS:
        lo, hi = np.searchsorted(ms, M - d - tol), np.searchsorted(ms, M - d + tol)
        for t in range(lo, hi):
            si = int(mo[t])
            if si not in hidden:
                pairs.append((si, kind, direction))
    mol["n_pairs"] = len(pairs)
    ev = {si: _parent_evidence(si, specs) for si in {p[0] for p in pairs}}
    sup = [p for p in pairs if ev[p[0]][1] >= 0.2]          # spectrally supported parents: all of them
    rest = [p for p in pairs if ev[p[0]][1] < 0.2]
    mol["n_sup_pairs"] = len(sup)
    if len(rest) > MAX_PARENTS:   # unsupported parents only fill the window (decoys): sample them, record the factor
        rng = np.random.default_rng(abs(hash(ik)) % (2 ** 32))
        rest = [rest[i] for i in sorted(rng.choice(len(rest), MAX_PARENTS, replace=False))]
        mol["rest_factor"] = (len(pairs) - len(sup)) / MAX_PARENTS
    pairs = sup + rest
    out = []
    keyset = G["keyset"]
    for si, kind, direction in pairs:
        prods = ours_ae.edits(G["lib"].smiles[si], kind, direction)
        prods = {k: s for k, s in prods.items() if (k not in keyset or k == ik)}   # VT drops pool structures (X is not pool)
        n_sib = len(prods)
        for k, s in prods.items():
            out.append((k, s, si, KIND_ID[kind], int(direction == "add"), n_sib, *ev[si]))
    mol["sec_window"] = round(time.time() - t0, 2)
    if not out:
        return mol, None
    df = pd.DataFrame(out, columns=["key", "smiles", "parent", "kind", "add", "n_sib", "ps", "an", "ang"])
    # one row per product key: keep the best-supported route
    df = df.sort_values(["an", "ps"], ascending=False).drop_duplicates("key").reset_index(drop=True)
    df["n_routes"] = df.key.map(pd.Series([o[0] for o in out]).value_counts())
    df["label"] = (df.key == ik).astype(int)
    df["fr"] = np.nan
    sel = np.flatnonzero(df.an.values >= FR_MIN)[:250]
    if len(sel):
        try:
            sc = ours_frag.score_list(df.smiles.values[sel].tolist(), fr_rows, max_secs=8.0)
        except Exception:   # noqa: BLE001 - deadline inside fragment_masses: leave fr NaN
            sc = None
        if sc is not None:
            df.loc[sel, "fr"] = sc
    df["heavy"] = [Chem.MolFromSmiles(s).GetNumHeavyAtoms() if Chem.MolFromSmiles(s) is not None else 0 for s in df.smiles]
    df.insert(0, "mol", ik)
    mol.update(n_window=len(df), in_window=int(df.label.any()), sec=round(time.time() - t0, 2))
    return mol, df.drop(columns=["smiles"])


def main(src, libdir, n, seed, which, outp, procs=4):
    st = pd.read_parquet(os.path.join(libdir, "ae_struct.parquet"))
    mp = os.path.join(libdir, "struct_mass.npy")
    if not os.path.exists(mp):
        ms = np.array([Descriptors.ExactMolWt(m) if (m := Chem.MolFromSmiles(s)) is not None else -1.0 for s in st.smiles])
        np.save(mp, ms)
    lib_name = "enveda-180" if which == "e180" else "enveda-np-examples"
    k = pq.read_table(src, columns=["inchikey14", "adduct"], filters=[("ingest_lib", "=", lib_name)]).to_pandas()
    u = np.sort(k[k.adduct.isin(ADD)].inchikey14.unique())
    del k
    rng = np.random.default_rng(seed)
    iks = rng.choice(u, min(n, len(u)), replace=False)
    sub = pq.read_table(src, columns=["inchikey14", "normalized_smiles", "ingest_lib", "ionization_mode", "adduct",
                                      "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"],
                        filters=[("ingest_lib", "=", lib_name), ("inchikey14", "in", list(iks))]).to_pandas()
    sub = sub[sub.adduct.isin(ADD)]
    tab = {k: g.head(4) for k, g in sub.groupby("inchikey14")}
    smi = sub.drop_duplicates("inchikey14").set_index("inchikey14").normalized_smiles.to_dict()
    sidx = {k: i for i, k in enumerate(st.inchikey14)}
    hidden = [sidx[k] for k in iks if k in sidx]
    _init(libdir, hidden, tab)   # load once before the fork: workers share it copy-on-write
    t0 = time.time()
    mols, recs = [], []
    with Pool(procs) as pool:
        for j, (m, df) in enumerate(pool.imap_unordered(_one, [(k, smi[k]) for k in iks], chunksize=4)):
            mols.append(m)
            if df is not None:
                recs.append(df)
            if (j + 1) % 100 == 0:
                w = sum(x.get("in_window", 0) for x in mols)
                print(f"{j + 1} molecules  in_window {w}  {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(mols).to_parquet(outp + "_mols.parquet", index=False)
    pd.concat(recs, ignore_index=True).to_parquet(outp + "_rows.parquet", index=False)
    print("done", len(mols), "molecules", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], int(a[3]), int(a[4]), a[5], a[6], int(a[7]) if len(a) > 7 else 4)
