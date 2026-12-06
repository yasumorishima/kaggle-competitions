"""Per-candidate fragment scores for the fix measurement (kaggle-notes #24). Own code.
of_old / of_new / of_dec : ours_frag (sqrt intensity, prec-1.5 cut, +-H+, dh -2..2, 10 ppm / 5 mDa) on average / monoisotopic masses
frb : frag_rescore-like default credits (precursor & 1 cut 1.0, 2 cuts 0.6; linear; 5 mDa; dh -2..3; adduct carriers)
lfF : 25 bucket shares (cut level 0/1 vs 2 x cheapest dh, linear & sqrt, bias) = ours_lfrag's features; lf = lfF @ ours_lfrag.W
"""
import sys, pickle, numpy as np, pandas as pd
from multiprocessing import Pool
import numba
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
RDLogger.DisableLog("rdApp.*")
import os
KE3 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "kernels", "e3")
sys.path.insert(0, KE3)
import ours_frag as OF, ours_lfrag as OL
PT = Chem.GetPeriodicTable()
H = 1.00782503207; E = 0.00054857990; PROTON = H - E
AM = {"Na": 22.9897692809, "K": 38.96370668, "Cl": 34.96885268, "N": 14.0030740048, "C": 12.0, "O": 15.9949146196}
NH4 = AM["N"] + 4 * H; FORMATE = AM["C"] + 2 * H + 2 * AM["O"]
CARR = {'[M+H]+': (PROTON,), '[M-H2O+H]+': (PROTON,), '[M-2H2O+H]+': (PROTON,), '[M+NH4]+': (PROTON, NH4 - E),
        '[M+Na]+': (PROTON, AM['Na'] - E), '[M+K]+': (PROTON, AM['K'] - E), '[M-H]-': (-PROTON,), '[M-H2O-H]-': (-PROTON,),
        '[M+CH2O2-H]-': (-PROTON, FORMATE - PROTON), '[M+Cl]-': (-PROTON, AM['Cl'] + E)}
HS6 = np.arange(-2, 4)


@numba.njit(cache=False)
def _enum(n, wn, wo, ea, eb, lim_ours, lim_lv2):
    nb = ea.shape[0]
    cap = 4 + 2 * nb + nb * nb * 3
    mn = np.empty(cap); mo = np.empty(cap); kk = np.empty(cap, np.int8); ours = np.empty(cap, np.bool_)
    cnt = 0
    par = np.empty(n, np.int64); an = np.empty(n); ao = np.empty(n)
    for a in range(-1, nb):
        for b in range(a, nb):
            if a == -1 and b != -1:
                break
            if b == -1:
                k = 0
            elif a == b:
                k = 1
            else:
                k = 2
            if k == 2 and a < 0:
                continue
            for i in range(n):
                par[i] = i; an[i] = 0.0; ao[i] = 0.0
            ncomp = n
            for e in range(nb):
                if e == a or e == b:
                    continue
                x = ea[e]
                while par[x] != x:
                    par[x] = par[par[x]]; x = par[x]
                y = eb[e]
                while par[y] != y:
                    par[y] = par[par[y]]; y = par[y]
                if x != y:
                    par[x] = y; ncomp -= 1
            for i in range(n):
                x = i
                while par[x] != x:
                    x = par[x]
                an[x] += wn[i]; ao[x] += wo[i]
            in_ours = (k == 0) or (k == 1 and a < lim_ours) or (k == 2 and b < lim_ours and ncomp > 1)
            in_lv = (k == 0) or (k == 1 and ncomp > 1) or (k == 2 and ncomp > 1 and nb <= lim_lv2)
            if not (in_ours or in_lv):
                continue
            if k == 0:   # whole molecule (sum of pieces) only
                if cnt < cap:
                    s1 = 0.0; s2 = 0.0
                    for i in range(n):
                        s1 += wn[i]; s2 += wo[i]
                    mn[cnt] = s1; mo[cnt] = s2; kk[cnt] = 0; ours[cnt] = True; cnt += 1
                continue
            for i in range(n):
                if par[i] == i and cnt < cap:
                    mn[cnt] = an[i]; mo[cnt] = ao[i]; kk[cnt] = k if in_lv else 9; ours[cnt] = in_ours; cnt += 1
    return mn[:cnt], mo[:cnt], kk[:cnt], ours[:cnt]


def frags(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return None
    m = Chem.AddHs(m)
    heavy = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() > 1]
    hmap = {i: k for k, i in enumerate(heavy)}
    wn = np.zeros(len(heavy)); wo = np.zeros(len(heavy))
    for a in m.GetAtoms():
        i = a.GetIdx(); tgt = hmap[i] if i in hmap else hmap[a.GetNeighbors()[0].GetIdx()]
        wn[tgt] += OF._mono_mass(a); wo[tgt] += a.GetMass()
    ea, eb = [], []
    for bd in m.GetBonds():
        i, j = bd.GetBeginAtomIdx(), bd.GetEndAtomIdx()
        if i in hmap and j in hmap:
            ea.append(hmap[i]); eb.append(hmap[j])
    mn, mo, kk, ours = _enum(len(heavy), wn, wo, np.array(ea, np.int64), np.array(eb, np.int64), OF.MAX_BONDS, 100)
    fm_new = np.array(sorted(set(np.round(mn[ours], 4))))
    fm_old = np.array(sorted(set(np.round(mo[ours], 4))))
    lvm, lvk = mn[kk <= 2], kk[kk <= 2]
    key = np.round(lvm, 5); o = np.lexsort((lvk, key)); key, lvm, lvk = key[o], lvm[o], lvk[o]
    first = np.ones(len(key), bool); first[1:] = key[1:] != key[:-1]
    lvm, lvk = lvm[first], lvk[first]
    levels = [np.sort(lvm[lvk == k]) for k in range(3)]
    return fm_new, fm_old, levels


def frb_lf(levels, spectra):
    """spectra [(pk, prec, adduct, pol)] -> (frb score, 25 features)."""
    TOL = 0.005; NH = 6
    sc, F = [], []
    for pk, prec, add, pol in spectra:
        mz, it = pk[:, 0], pk[:, 1]
        ok = np.isfinite(mz) & np.isfinite(it) & (it > 0); mz, it = mz[ok], it[ok]
        if not len(mz):
            continue
        car = CARR.get(add, (PROTON,) if pol == "positive" else (-PROTON,))
        shifts = np.array([c + dh * H for c in car for dh in HS6])
        q = mz[None, :] - shifts[:, None]
        best_l = np.full(len(mz), 9); best_d = np.zeros(len(mz), int); best_a = np.full(len(mz), 99)
        cred = np.zeros(len(mz))
        for L, arr in enumerate(levels):
            if not len(arr):
                continue
            hit = np.searchsorted(arr, q + TOL, 'right') > np.searchsorted(arr, q - TOL, 'left')
            wt = 1.0 if L <= 1 else 0.6
            cred = np.where(hit.any(0) & (wt > cred), wt, cred)
            lvl = 0 if L <= 1 else 1
            for si in range(len(shifts)):
                di = si % NH; ad = abs(HS6[di])
                mm = hit[si] & ((lvl < best_l) | ((lvl == best_l) & (ad < best_a)))
                best_l = np.where(mm, lvl, best_l); best_d = np.where(mm, di, best_d); best_a = np.where(mm, ad, best_a)
        sc.append(float((it / it.sum()) @ cred))
        f = np.zeros(4 * NH + 1)
        for wi, w in enumerate((it / it.sum(), np.sqrt(it) / np.sqrt(it).sum())):
            for k in np.where(best_l < 9)[0]:
                f[wi * 2 * NH + best_l[k] * NH + best_d[k]] += w[k]
        f[-1] = 1.0
        F.append(f)
    return (float(np.mean(sc)) if sc else 0.0), (np.mean(F, 0) if F else np.r_[np.zeros(4 * NH), 1.0])


DEC = (-9.0, -5.0, -3.0, 3.0, 5.0, 9.0)


def score_mol(job):
    cands, spectra = job
    ofs = [(pk, prec, pol) for pk, prec, add, pol in spectra]
    out = []
    for s in cands:
        r = frags(s)
        if r is None:
            out.append(None); continue
        fn, fo, lv = r
        new = OF.explain_mixed(fn, ofs); old = OF.explain_mixed(fo, ofs)
        dec = new - np.mean([OF.explain_mixed(fn, [(np.c_[pk[:, 0] + o, pk[:, 1]], prec + o, pol) for pk, prec, pol in ofs]) for o in DEC])
        frb, F = frb_lf(lv, spectra)
        out.append(dict(of_old=old, of_new=new, of_dec=dec, frb=frb, lfF=F))
    return out


if __name__ == "__main__":
    mols = pickle.load(open(sys.argv[1], "rb"))
    S = pd.read_parquet(sys.argv[2]); M = np.load(sys.argv[3])
    o = np.argsort(M); M = M[o]; S = S.iloc[o].reset_index(drop=True)
    rng = np.random.RandomState(5)
    jobs, keep = [], []
    for mol in mols:
        mt = Descriptors.ExactMolWt(Chem.MolFromSmiles(mol["smiles"]))
        lo, hi = np.searchsorted(M, mt * (1 - 1e-5)), np.searchsorted(M, mt * (1 + 1e-5))
        c = S.iloc[lo:hi]; c = c[c.inchikey14 != mol["ik"]]
        if len(c) == 0:
            continue
        c = c.sample(min(24, len(c)), random_state=rng)
        cands = list(c.smiles) + [mol["smiles"]]
        perm = rng.permutation(len(cands)); cands = [cands[i] for i in perm]; t = int(np.where(perm == len(cands) - 1)[0][0])
        keep.append(dict(set=mol["set"], ik=mol["ik"], cands=cands, truth=t, nwin=len(c)))
        jobs.append((cands, mol["spectra"]))
    print("panels", len(jobs), flush=True)
    with Pool(int(sys.argv[5]) if len(sys.argv) > 5 else 4) as p:
        res = p.map(score_mol, jobs, chunksize=4)
    for k, r in zip(keep, res):
        k["sc"] = r
    pickle.dump(keep, open(sys.argv[4], "wb"))
