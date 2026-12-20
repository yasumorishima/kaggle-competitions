"""ours_extlib: direct match of a molecule's spectra against spectral libraries OUTSIDE train.parquet (own code, b5l).

b5 gates on train.parquet's spectra only. Public spectra that the organisers left out of train (GNPS2 deposits such as
the MULTIPLEX synthesis library, newer MassBank records) can hold the answer's own spectrum for hidden molecules whose
structure has no train spectrum. For each molecule we take every external structure whose neutral monoisotopic mass is
within +-PPM of the molecule's neutral mass, score it by the best entropy similarity between any of the molecule's
spectra and any of the structure's external spectra of the same polarity, and
  * s >= GATE and s >= the molecule's best train-library match  -> the structure goes to rank 1,
  * s >= GATE otherwise (train already gated higher)              -> rank 2,
other ranks shift down; a structure already in the list is moved, not duplicated.
Shared by the offline evaluation (eval_extlib.py) and the b5l kernel (inlined by build.py).
"""
import glob
import os

import numpy as np
import pandas as pd

EXT_PPM = 10.0
EXT_TOL = 0.02


def _neutral_masses(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
    RDLogger.DisableLog("rdApp.*")
    out = np.full(len(smiles), np.nan)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is not None and Chem.GetFormalCharge(m) == 0 and len(Chem.GetMolFrags(m)) == 1:
            out[i] = CalcExactMolWt(m)
    return out


def load_ext(root, exclude_k14=None, log=print):
    """Read the external libraries found under root. Returns (entries, structures):
    entries: list of (k14, polarity '+'/'-', peaks Nx2 float32); structures: DataFrame k14, smiles, M sorted by M."""
    from ms_entropy import clean_spectrum
    ents, structs = [], {}
    # 1) GNPS2 / MassBank "extlib" layout: ext_meta.parquet + ext_mz.npy + ext_in.npy (sqrt(intensity/max), padded)
    seen = set()
    for meta_p in glob.glob(os.path.join(root, "**", "ext_meta.parquet"), recursive=True):
        if os.path.realpath(meta_p) in seen:
            continue
        seen.add(os.path.realpath(meta_p))
        d = os.path.dirname(meta_p)
        if not (os.path.exists(os.path.join(d, "ext_mz.npy")) and os.path.exists(os.path.join(d, "ext_in.npy"))):
            continue
        meta = pd.read_parquet(meta_p)
        if not {"inchikey14", "normalized_smiles", "ionization_mode"} <= set(meta.columns):
            continue
        mz = np.load(os.path.join(d, "ext_mz.npy"), mmap_mode="r")
        it = np.load(os.path.join(d, "ext_in.npy"), mmap_mode="r")
        if len(mz) != len(meta):
            continue
        n0 = len(ents)
        # host rule: no NIST-derived spectra (rows whose source library names NIST are dropped)
        nist = (meta["source_library"].astype(str).str.upper().str.contains("NIST").values
                if "source_library" in meta.columns else np.zeros(len(meta), bool))
        for i, (k, s, pol) in enumerate(zip(meta.inchikey14.values, meta.normalized_smiles.values,
                                            meta.ionization_mode.values)):
            if nist[i] or not isinstance(k, str) or (exclude_k14 is not None and k in exclude_k14):
                continue
            x = np.asarray(mz[i], np.float32)
            y = np.asarray(it[i], np.float32) ** 2
            ok = (x > 0) & (y > 0)
            if ok.sum() < 3:
                continue
            p = clean_spectrum(np.column_stack([x[ok], y[ok]]), min_ms2_difference_in_da=2 * EXT_TOL)
            if len(p) < 3:
                continue
            ents.append((k, "+" if str(pol).lower().startswith("p") else "-", p))
            structs.setdefault(k, s)
        log("EXT", meta_p, "spectra", len(ents) - n0)
    # 2) MassBank harmonized layout: spectra.parquet with smiles / inchikey / ion_mode / mzs / intensities
    for sp_p in glob.glob(os.path.join(root, "**", "spectra.parquet"), recursive=True):
        if os.path.realpath(sp_p) in seen:
            continue
        seen.add(os.path.realpath(sp_p))
        try:
            cols = ["smiles", "inchikey", "ion_mode", "ms_type", "instrument_type", "mzs", "intensities", "source_institution"]
            t = pd.read_parquet(sp_p, columns=cols)
        except Exception:  # noqa: BLE001
            continue
        t = t[(t.ms_type == "MS2") & t.instrument_type.astype(str).str.contains("ESI")]
        if "source_institution" in t.columns:
            t = t[~t.source_institution.astype(str).str.upper().str.contains("NIST")]
        n0 = len(ents)
        for s, ik, pol, x, y in zip(t.smiles.values, t.inchikey.values, t.ion_mode.values, t.mzs.values,
                                    t.intensities.values):
            if not isinstance(ik, str) or len(ik) < 14:
                continue
            k = ik[:14]
            if exclude_k14 is not None and k in exclude_k14:
                continue
            x, y = np.asarray(x, np.float32), np.asarray(y, np.float32)
            ok = (x > 0) & (y > 0)
            if ok.sum() < 3:
                continue
            y = y / y[ok].max()
            p = clean_spectrum(np.column_stack([x[ok], y[ok]]), min_ms2_difference_in_da=2 * EXT_TOL)
            if len(p) < 3:
                continue
            ents.append((k, "+" if str(pol).upper().startswith("P") else "-", p))
            structs.setdefault(k, s)
        log("EXT", sp_p, "spectra", len(ents) - n0)
    S = pd.DataFrame({"k14": list(structs), "smiles": list(structs.values())})
    S["M"] = _neutral_masses(S.smiles.values)
    S = S.dropna(subset=["M"]).sort_values("M").reset_index(drop=True)
    keep = set(S.k14)
    ents = [e for e in ents if e[0] in keep]
    log("EXT structures", len(S), "spectra", len(ents))
    return ents, S


def index_ext(ents):
    by = {}
    for k, pol, p in ents:
        by.setdefault((k, pol), []).append(p)
    return by


def match_molecule(M, spectra, S, by_k, ppm=EXT_PPM):
    """M: neutral mass; spectra: [(peaks Nx2 cleaned, polarity)]. Returns {k14: best entropy similarity} (> 0 only)."""
    from ms_entropy import calculate_entropy_similarity
    if not np.isfinite(M) or not len(S):
        return {}
    mv = S.M.values
    lo, hi = np.searchsorted(mv, [M * (1 - ppm * 1e-6), M * (1 + ppm * 1e-6)])
    out = {}
    for k in S.k14.values[lo:hi]:
        best = 0.0
        for q, pol in spectra:
            if not len(q):
                continue
            for p in by_k.get((k, pol), []):
                v = calculate_entropy_similarity(q, p, ms2_tolerance_in_da=EXT_TOL, clean_spectra=False)
                if v > best:
                    best = v
        if best > 0:
            out[k] = best
    return out


def apply_ext(lst, keyfn, hits, smiles_of, libmax, gate):
    """lst: ranked SMILES; keyfn(smiles)->k14; hits {k14: s}; libmax: the molecule's best train-library match.
    Returns (new list, action) with action in {'', 'r1', 'r2'}."""
    if not hits:
        return lst, ""
    k, s = max(hits.items(), key=lambda kv: kv[1])
    if s < gate:
        return lst, ""
    keys = [keyfn(x) for x in lst]
    smi = lst[keys.index(k)] if k in keys else smiles_of.get(k)
    if not isinstance(smi, str):
        return lst, ""
    rest = [x for x, kk in zip(lst, keys) if kk != k and x != smi]
    pos = 0 if s >= libmax else 1
    return (rest[:pos] + [smi] + rest[pos:])[:25], ("r1" if pos == 0 else "r2")
