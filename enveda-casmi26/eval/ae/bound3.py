"""Upper bound for a wider analog-edit generator (ours, 12-12): on the 400 e180-not-in-train validation molecules (the
same selection as kernels/b5/build_val.py, seed 0), how many have the truth among the single edits of a library analog?

    python3 -I bound3.py E3_DIR AELIB_DIR E180_PARQUET TRAIN_PARQUET OUT_JSON [tau ...]

Parents: library spectra (ae index, same ionization mode and adduct) whose precursor differs from the query by an edit
delta (or by 0 for the isomer moves) with modified cosine >= tau. Vocabularies (each counted alone and cumulated):
  v0   ours_ae as in b5x (19 NP modifications + H2 + NH, add and remove)
  np   + more NP edits: sugars / methyl / acetyl / prenyl at more sites, geranyl, malonyl, methylenedioxy, dihydroxylation,
       hydration / dehydration, C-glycosides of pentose / deoxyhexose, glucuronide on aromatic CH
  syn  + medicinal-chemistry series edits (enveda-180 is mostly Enamine screening compounds): halogen add / swap
       (F, Cl, Br), ethyl, OMe <-> OEt, CF3, NH <-> O / S in ring-free positions
  move substituent moves at delta 0 (a 1-4 heavy-atom group on a ring atom moved to another ring CH): positional isomers
Reports, per vocabulary and tau: molecules gated, molecules with the truth among the products, median products.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

E3, AELIB, E180, TRAIN, OUT = sys.argv[1:6]
TAUS = [float(x) for x in sys.argv[6:]] or [0.95, 0.90, 0.85, 0.80]
sys.path.insert(0, E3)
import ours_ae as A  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import AllChem, Descriptors  # noqa: E402

RDLogger.DisableLog("rdApp.*")
VAL_TADD = ["[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+",
            "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-"]

# ---- extra vocabularies: kind -> (delta, [(site SMARTS with :1, group SMILES)]); removal by the generic bond cut ----
NP_EXTRA = {
    "np_CH2_acid": (14.015650, [("[CX3](=O)[OX2H:1]", "C")]),
    "np_C5H8O4_ar": (132.042259, [("[c;H1:1]", "C1OCC(O)C(O)C1O")]),
    "np_C6H10O4_ar": (146.057909, [("[c;H1:1]", "C1OC(C)C(O)C(O)C1O")]),
    "np_C6H8O6_ar": (176.032088, [("[c;H1:1]", "C1OC(C(=O)O)C(O)C(O)C1O")]),
    "np_C10H16": (136.125201, [("[OX2H:1]", "CC=C(C)CCC=C(C)C"), ("[c;H1:1]", "CC=C(C)CCC=C(C)C")]),
    "np_C5H8_N": (68.062600, [("[NX3;H1,H2;!$(NC=O):1]", "CC=C(C)C")]),
    "np_C2H2O_ar": (42.010565, [("[c;H1:1]", "C(C)=O")]),
    "np_O_N": (15.994915, [("[nX2:1]", "[O-]")]),
    "np_O2": (31.989829, [("[c;H1:1]", "OO")]),
    "np_C3H2O3_N": (86.000394, [("[NX3;H1,H2:1]", "C(=O)CC(=O)O")]),
    "np_C7H4O3": (136.016044, [("[OX2H:1]", "C(=O)c1ccc(O)cc1")]),
    "np_C8H6O3": (150.031694, [("[OX2H:1]", "C(=O)C=Cc1ccc(O)c1")]),
}
SYN_EXTRA = {
    "syn_F": (17.990578, [("[c;H1:1]", "F")]),
    "syn_Cl": (33.961028, [("[c;H1:1]", "Cl")]),
    "syn_Br": (77.910511, [("[c;H1:1]", "Br")]),
    "syn_C2H4": (28.031300, [("[OX2H:1]", "CC"), ("[NX3;H1,H2;!$(NC=O):1]", "CC"), ("[c;H1:1]", "CC")]),
    "syn_CF2": (49.996806, [("[c;H1:1]", "C(F)(F)F")]),
    "syn_CH2_ring_N": (14.015650, [("[nX3;H1:1]", "C")]),
    "syn_C3H6": (42.046950, [("[OX2H:1]", "C(C)C"), ("[NX3;H1,H2;!$(NC=O):1]", "C(C)C")]),
}
SWAPS = [  # mass-changing atom swaps on one atom: (kind, delta, reaction SMARTS)
    ("swap_F_Cl", 15.970450, "[c:1][F]>>[c:1][Cl]"),
    ("swap_Cl_Br", 43.949483, "[c:1][Cl]>>[c:1][Br]"),
    ("swap_H_F", 17.990578, "[c;H1:1]>>[c:1]F"),
    ("swap_O_S", 15.977156, "[C:2][OX2;!R][C:1]>>[C:2][S][C:1]"),
    ("swap_NH_O", 0.984016, "[C:2][NX3;H1;!R][C:1]>>[C:2][O][C:1]"),
    ("swap_OMe_OEt", 14.015650, "[c:1][O][CH3]>>[c:1]OCC"),
]
GEN_RXN = {}
for k, (d, sites) in {**NP_EXTRA, **SYN_EXTRA}.items():
    GEN_RXN[k] = (d, [AllChem.ReactionFromSmarts(f"{s}>>[*:1]{g}") for s, g in sites])
SWAP_RXN = [(k, d, AllChem.ReactionFromSmarts(r)) for k, d, r in SWAPS]


def key(m):
    try:
        return Chem.MolToInchiKey(m)[:14]
    except Exception:   # noqa: BLE001
        return None


def run_rxns(m, rxns, cap=400):
    out = set()
    for r in rxns:
        try:
            prods = r.RunReactants((m,))
        except Exception:   # noqa: BLE001
            continue
        for (p,) in prods[:cap]:
            try:
                Chem.SanitizeMol(p)
                k = key(p)
                if k:
                    out.add(k)
            except Exception:   # noqa: BLE001
                pass
    return out


def remove_by_cut(m, mass):
    out = set()
    mw = Descriptors.ExactMolWt(m)
    for b in m.GetBonds():
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        try:
            frag = Chem.FragmentOnBonds(m, [b.GetIdx()], addDummies=True, dummyLabels=[(0, 0)])
            for piece in Chem.GetMolFrags(frag, asMols=True, sanitizeFrags=False):
                rw = Chem.RWMol(piece)
                for at in rw.GetAtoms():
                    if at.GetAtomicNum() == 0:
                        at.SetAtomicNum(1)
                        at.SetIsotope(0)
                p = rw.GetMol()
                Chem.SanitizeMol(p)
                p = Chem.RemoveHs(p)
                if abs((mw - Descriptors.ExactMolWt(p)) - mass) <= 0.002:
                    k = key(p)
                    if k:
                        out.add(k)
        except Exception:   # noqa: BLE001
            pass
    return out


def moves(m, maxg=4, cap=300):
    """Substituent moves: a group of <= maxg heavy atoms on a ring atom re-attached to another ring CH of the molecule."""
    out = set()
    ri = m.GetRingInfo()
    ring_atoms = [a.GetIdx() for a in m.GetAtoms() if a.IsInRing()]
    n = 0
    for b in m.GetBonds():
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
        for r, s in ((a1, a2), (a2, a1)):
            if not r.IsInRing() or s.IsInRing():
                continue
            frag = Chem.FragmentOnBonds(m, [b.GetIdx()], addDummies=False)
            comp = [c for c in Chem.GetMolFrags(frag) if s.GetIdx() in c][0]
            if len(comp) > maxg:
                continue
            for t in ring_atoms:
                at = m.GetAtomWithIdx(t)
                if t == r.GetIdx() or at.GetTotalNumHs() < 1 or at.GetAtomicNum() != 6:
                    continue
                try:
                    rw = Chem.RWMol(m)
                    rw.RemoveBond(r.GetIdx(), s.GetIdx())
                    rw.AddBond(t, s.GetIdx(), Chem.BondType.SINGLE)
                    for i in (r.GetIdx(), t):
                        x = rw.GetAtomWithIdx(i)
                        x.SetNumExplicitHs(0)
                        x.SetNoImplicit(False)
                    p = rw.GetMol()
                    Chem.SanitizeMol(p)
                    k = key(p)
                    if k:
                        out.add(k)
                except Exception:   # noqa: BLE001
                    pass
                n += 1
                if n > cap:
                    return out
    return out


def deltas(vocab):
    d = []
    if "v0" in vocab:
        d += [(k, dd, dr) for k, dd, dr in A.TARGETS]
    if "np" in vocab:
        d += [(k, v[0], "add") for k, v in NP_EXTRA.items()] + [(k, -v[0], "remove") for k, v in NP_EXTRA.items()]
    if "syn" in vocab:
        d += [(k, v[0], "add") for k, v in SYN_EXTRA.items()] + [(k, -v[0], "remove") for k, v in SYN_EXTRA.items()]
        d += [(k, dd, "swap") for k, dd, _ in SWAPS] + [(k, -dd, "unswap") for k, dd, _ in SWAPS]
    if "move" in vocab:
        d += [("move", 0.0, "move")]
    return d


def products(smi, kind, direction, cache):
    ck = (smi, kind, direction)
    if ck in cache:
        return cache[ck]
    m = Chem.MolFromSmiles(smi)
    out = set()
    if m is not None:
        if kind in A.MODS or kind == "H2":
            out = set(A.edits(smi, kind, direction))
        elif kind in GEN_RXN:
            out = run_rxns(m, GEN_RXN[kind][1]) if direction == "add" else remove_by_cut(m, GEN_RXN[kind][0])
        elif kind == "move":
            out = moves(m)
        else:
            for k, dd, r in SWAP_RXN:
                if k == kind:
                    if direction == "swap":
                        out = run_rxns(m, [r])
                    else:   # reverse swap: run the reversed reaction
                        rs = AllChem.ReactionFromSmarts(">>".join(reversed(AllChem.ReactionToSmarts(r).split(">>"))))
                        out = run_rxns(m, [rs])
    cache[ck] = out
    return out


def main():
    t0 = time.time()
    tp = TRAIN
    am = pd.read_parquet(tp, columns=["adduct", "ionization_mode"])
    amode = am.groupby("adduct").ionization_mode.agg(lambda x: x.value_counts().index[0]).to_dict()
    del am
    ho = pd.read_parquet(E180)
    ho = ho[ho.adduct.isin(VAL_TADD) & ho.adduct.isin(set(amode))]
    rs = np.random.RandomState(0)
    mols = sorted(rs.choice(sorted(ho.ik14.unique()), 400, replace=False))
    ho = ho[ho.ik14.isin(set(mols))].sample(frac=1.0, random_state=0).groupby("ik14", sort=True).head(3)
    st = pd.read_parquet(os.path.join(AELIB, "ae_struct.parquet"))
    lib = A.Library(os.path.join(AELIB, "ae_lib.npz"), st.smiles.tolist(),
                    pd.read_parquet(os.path.join(AELIB, "ae_groups.parquet")).group.tolist())
    vocabs = {"v0": ["v0"], "np": ["np"], "syn": ["syn"], "move": ["move"], "v0+np": ["v0", "np"],
              "v0+np+syn": ["v0", "np", "syn"], "all": ["v0", "np", "syn", "move"]}
    D = deltas(["v0", "np", "syn", "move"])
    cache = {}
    per = []   # (ik14, tau-free list of (score, kind, direction, parent smiles))
    for ik, g in ho.groupby("ik14", sort=True):
        q = A.query_specs(zip(g.adduct.map(amode), g.adduct, g.precursor_mz, g["mzs"], g["intensities"]))
        hits = {}
        for grp, prec, qm, qi in q:
            gi = lib.gid.get(grp)
            if gi is None:
                continue
            rows, precs = lib.by_g[gi]
            for kind, d, direction in D:
                lo, hi = np.searchsorted(precs, prec - d - 0.005), np.searchsorted(precs, prec - d + 0.005)
                for t in range(lo, hi):
                    r = rows[t]
                    nl = int(lib.n[r])
                    s = A.modcos(qm, qi, lib.mz[r, :nl].astype(np.float64), lib.it[r, :nl].astype(np.float64),
                                 float(prec - lib.prec[r]), 0.01)
                    if s < min(TAUS):
                        continue
                    kk = (int(lib.sidx[r]), kind, direction)
                    if s > hits.get(kk, 0.0):
                        hits[kk] = s
        per.append((ik, hits))
    print("analog search", round(time.time() - t0), "s", flush=True)
    vocab_of = {}
    for kind, d, direction in D:
        v = "v0" if (kind in A.MODS or kind == "H2") else "np" if kind.startswith("np_") else "move" if kind == "move" else "syn"
        vocab_of[(kind, direction)] = v
    res = {}
    for tau in TAUS:
        for vn, vs in vocabs.items():
            gated = found = 0
            nprod = []
            which = []
            for ik, hits in per:
                hs = [(s, si, k, dr) for (si, k, dr), s in hits.items() if s >= tau and vocab_of[(k, dr)] in vs]
                if not hs:
                    continue
                gated += 1
                hs = sorted(hs, key=lambda x: -x[0])[:20]   # up to 20 analogs (generous: b5x uses the 5 best)
                prods = set()
                for s, si, k, dr in hs:
                    prods |= products(lib.smiles[si], k, dr, cache)
                nprod.append(len(prods))
                if ik in prods:
                    found += 1
                    which.append(ik)
            res[f"{vn}@{tau}"] = dict(gated=gated, truth_in_products=found, median_products=int(np.median(nprod)) if nprod else 0,
                                      molecules=which)
            print(vn, tau, res[f"{vn}@{tau}"]["gated"], found, flush=True)
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
