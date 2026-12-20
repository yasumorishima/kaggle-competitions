"""Own candidate features for the b5r re-ranker (kernels/b5r). Written from scratch for this line.

One row per candidate of one molecule, from what b5's loop already holds (analog matrix, fp2 log-likelihood,
direct library similarity) plus cheap RDKit descriptors of the candidate. No feature says "this structure is in
train": a held-out structure (spectra stripped) must look like a pool structure without public spectra, which is
what a hidden class-2 answer is.
"""
import numpy as np

FEATS = ["ana", "ana_rel", "ana_rank", "ana_gap1", "ll", "ll_rel", "ll_rank", "ll_z", "fuse", "fuse_rank",
         "lib", "has_spec", "tp", "ppm", "ncand", "w1", "nana", "tan_top", "tan_max",
         "hac", "rings", "arom", "fsp3", "nN", "nO", "hal", "sp", "cpos", "nspec", "same_f", "nfam"]

# the model does not see the library columns: in the class-2 simulations the truth never has spectra, so a
# learned library weight would punish every partial match (the LB showed the opposite for matches 0.5-0.8).
# b5's LB-checked library handling is applied on top instead (gate, x0.7 below 0.5) by final_score().
MODEL_FEATS = [f for f in FEATS if f not in ("lib", "has_spec", "tp")]
TP_F, TP_L = 0.7, 0.5

_DESC = {}


def final_score(pred, has_spec, lib, gate=0.8):
    """ranker output of one molecule -> exp-normalised score, x TP_F for train structures with spectra whose best
    match is below TP_L (b5's tp0.7_0.5). The caller puts lib >= gate on top."""
    p = np.asarray(pred, float)
    s = np.exp(p - p.max()) if len(p) else p
    dem = np.asarray(has_spec, bool) & (np.asarray(lib, float) < gate) & (np.asarray(lib, float) < TP_L)
    return np.where(dem, TP_F * s, s)


def _desc(smi):
    if smi in _DESC:
        return _DESC[smi]
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors as D
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        v = (0, 0, 0, 0.0, 0, 0, 0, 0, "")
    else:
        el = [a.GetSymbol() for a in m.GetAtoms()]
        v = (m.GetNumHeavyAtoms(), D.CalcNumRings(m), D.CalcNumAromaticRings(m), float(D.CalcFractionCSP3(m)),
             el.count("N"), el.count("O"), sum(e in ("F", "Cl", "Br", "I") for e in el),
             sum(e in ("S", "P") for e in el), D.CalcMolFormula(m))
    _DESC[smi] = v
    return v


def _rank(x):
    return np.argsort(np.argsort(-x, kind="stable"), kind="stable").astype(float)


def b5r_feats(cands, ana, ll, lib, M, items, has_spec, fmass, Mmol, smiles, nspec, positive, gate=0.8, pow_=2.0):
    """cands: list of keys; ana: array; ll: array (-1e9 = no bits); lib: array; M: analog x cand matrix
    (weight**pow * Tanimoto); items: [(weight, key)] best first; has_spec: bool array; fmass: array; Mmol: neutral mass."""
    n = len(cands)
    ana = np.asarray(ana, float)
    ll = np.asarray(ll, float).copy()
    ok = ll > -1e8
    if ok.any():
        ll[~ok] = ll[ok].min() - 50.0
    else:
        ll[:] = 0.0
    amax = max(float(ana.max()), 1e-9) if n else 1e-9
    a_sorted = np.sort(ana)[::-1]
    lmax = float(ll.max()) if n else 0.0
    sd = float(ll.std()) + 1e-6
    fuse = ana + 0.2 * np.exp((ll - lmax) / 50.0)
    w1 = float(items[0][0]) if items else 0.0
    if items and len(M):
        top = M[0, :n] / max(w1 ** pow_, 1e-9)
        tmax = np.zeros(n)
        for k, (w, _) in enumerate(items[:50]):
            tmax = np.maximum(tmax, M[k, :n] / max(w ** pow_, 1e-9))
    else:
        top = np.zeros(n)
        tmax = np.zeros(n)
    lib = np.asarray(lib, float)
    hs = np.asarray(has_spec, bool)
    d = [_desc(s) for s in smiles]
    forms = [x[8] for x in d]
    fc = {}
    for f in forms:
        fc[f] = fc.get(f, 0) + 1
    X = np.zeros((n, len(FEATS)), np.float32)
    X[:, 0] = ana
    X[:, 1] = ana / amax
    X[:, 2] = _rank(ana)
    X[:, 3] = ana - (a_sorted[1] if n > 1 else 0.0)
    X[:, 4] = ll
    X[:, 5] = ll - lmax
    X[:, 6] = _rank(ll)
    X[:, 7] = (ll - ll.mean()) / sd
    X[:, 8] = fuse
    X[:, 9] = _rank(fuse)
    X[:, 10] = lib
    X[:, 11] = hs
    X[:, 12] = hs & (lib < gate)
    X[:, 13] = np.abs(np.asarray(fmass, float) - Mmol) / max(Mmol, 1.0) * 1e6
    X[:, 14] = np.log1p(n)
    X[:, 15] = w1
    X[:, 16] = np.log1p(len(items))
    X[:, 17] = top
    X[:, 18] = tmax
    for j in range(8):
        X[:, 19 + j] = [x[j] for x in d]
    X[:, 27] = 1.0 if positive else 0.0
    X[:, 28] = nspec
    X[:, 29] = [fc[f] for f in forms]
    X[:, 30] = len(fc)
    return X
