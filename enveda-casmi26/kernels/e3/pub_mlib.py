# ==== Public cell, credited (yasunorim build.py mlib=1): MergedLib, cell 49 (code cell 41) of Rishabh Bafna's
# "CASMI26 | Skip Weak Sims, Guard the Leader" (https://www.kaggle.com/code/rishabhbafnaiiitd/casmi26-skip-weak-sims-guard-the-leader),
# version 11, Apache-2.0. The public code below is unchanged (sha256 089fb8d5... checked by build.py) except its last call
# block, which build.py replaces with our fail-closed, audited call (see the end of this cell).
# ── MergedLib (v11): collision-energy-matched library rescue for weak molecules ─────────────────────────────────
# Self-validating: held-out enveda-np-examples (same instrument as the hidden test) decide whether, and how strongly, it acts.
import json
import math
import os
import re
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

MERGEDLIB_ON = True
ML_PPM = 10.0                # neutral-mass window between query and library structure
ML_TOL = 0.02                # Da, fragment / neutral-loss match tolerance
ML_MIN_REL = 0.01            # drop peaks below 1% of the base peak
ML_TOP_PEAKS = 60
ML_CE_PAD = 10.0             # eV padding around the query's collision-energy range
ML_MIN_MATCHED = 4           # matched fragment peaks needed for a non-zero score
ML_MAX_SINGLE = 12           # library spectra per structure for the single-spectrum baseline
ML_VAL_MAX_MOLS = 250        # held-out validation molecules
ML_PROMOTE_PREC = 0.80       # precision needed for a rank-1 promotion threshold
ML_INSERT_PREC = 0.35        # precision needed for a rank-2 insert threshold
ML_MIN_N = 15                # validation molecules needed above a threshold
ML_LEADER_MARGIN = 0.10      # promoted structure must beat the current leader's own score by this much
ML_BUDGET_S = 900.0
ML_SESSION_S = 8.1 * 3600    # skip if the session has already run this long
ML_VAL_LIB = 'enveda-np-examples'

_ML_ELEMENT = {'C': 12.0, 'H': 1.00782503207, 'N': 14.0030740048, 'O': 15.99491461956, 'S': 31.97207100,
               'P': 30.97376163, 'Cl': 34.96885268, 'Br': 78.9183371, 'I': 126.904473, 'F': 18.99840322,
               'Si': 27.9769265325, 'Na': 22.9897692809, 'K': 38.96370668, 'B': 11.0093054, 'Se': 79.9165213,
               'As': 74.9215965}
# precursor m/z = neutral monoisotopic mass + shift, for the ten test adducts
_ML_SHIFT = {'[M+H]+': 1.007276, '[M+NH4]+': 18.033823, '[M-H2O+H]+': -17.003289, '[M-2H2O+H]+': -35.013854,
             '[M+Na]+': 22.989218, '[M+K]+': 38.963158, '[M-H]-': -1.007276, '[M-H2O-H]-': -19.017841,
             '[M+CH2O2-H]-': 44.998203, '[M+Cl]-': 34.969402}


def _ml_formula_mass(formula):
    if not isinstance(formula, str) or not formula:
        return math.nan
    total = 0.0
    for element, count in re.findall(r'([A-Z][a-z]?)(\d*)', formula):
        if element not in _ML_ELEMENT:
            return math.nan
        total += _ML_ELEMENT[element] * (int(count) if count else 1)
    return total


def _ml_ce(value):
    """Collision energies (eV) as a list of floats; [] when unknown."""
    if value is None:
        return []
    items = list(value) if hasattr(value, '__len__') and not isinstance(value, str) else [value]
    out = []
    for x in items:
        try:
            x = float(x)
        except (TypeError, ValueError):
            continue
        if math.isfinite(x):
            out.append(x)
    return out


def _ml_clean(mz, it, prec):
    """Peaks below prec + 2 Da, >= ML_MIN_REL of base, top ML_TOP_PEAKS, sorted by m/z, base = 1; or None."""
    mz = np.asarray(mz if mz is not None else [], dtype=float)
    it = np.asarray(it if it is not None else [], dtype=float)
    if mz.size == 0 or mz.size != it.size:
        return None
    keep = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz <= prec + 2.0)
    mz, it = mz[keep], it[keep]
    if mz.size == 0:
        return None
    it = it / it.max()
    keep = it >= ML_MIN_REL
    mz, it = mz[keep], it[keep]
    if mz.size > ML_TOP_PEAKS:
        top = np.argsort(it)[-ML_TOP_PEAKS:]
        mz, it = mz[top], it[top]
    order = np.argsort(mz)
    return mz[order], it[order]


def _ml_unit(mz, it):
    w = np.sqrt(it)
    norm = float(np.linalg.norm(w))
    return (mz, w / norm) if norm > 0 else None


def _ml_spectrum(peaks, prec):
    """Scoring view of cleaned peaks: fragment vector and neutral-loss vector (sqrt intensities, unit norm)."""
    if peaks is None:
        return None
    mz, it = peaks
    loss = prec - mz
    keep = loss > 1.5
    nl = None
    if keep.any():
        order = np.argsort(loss[keep])
        nl = _ml_unit(loss[keep][order], it[keep][order])
    frag = _ml_unit(mz, it)
    return None if frag is None else dict(frag=frag, nl=nl)


def _ml_cos(a, b):
    """Tolerance cosine of two unit vectors, approximately one-to-one; returns (score, matched peaks)."""
    if a is None or b is None:
        return 0.0, 0
    close = np.abs(a[0][:, None] - b[0][None, :]) <= ML_TOL
    if not close.any():
        return 0.0, 0
    prod = np.where(close, a[1][:, None] * b[1][None, :], 0.0)
    return float(min(prod.max(1).sum(), prod.max(0).sum(), 1.0)), int(close.any(1).sum())


def _ml_score(q, lib):
    if q is None or lib is None:
        return 0.0
    frag, matched = _ml_cos(q['frag'], lib['frag'])
    if matched < ML_MIN_MATCHED:
        return 0.0
    return 0.5 * frag + 0.5 * _ml_cos(q['nl'], lib['nl'])[0]


def _ml_merge(peak_lists):
    """Sum several cleaned spectra into one: peaks within ML_TOL/2 are pooled at their intensity-weighted m/z."""
    peak_lists = [p for p in peak_lists if p is not None]
    if not peak_lists:
        return None
    mz = np.concatenate([p[0] for p in peak_lists])
    it = np.concatenate([p[1] for p in peak_lists])
    order = np.argsort(mz)
    mz, it = mz[order], it[order]
    group = np.cumsum(np.r_[True, np.diff(mz) > ML_TOL / 2]) - 1
    total = np.bincount(group, it)
    return np.bincount(group, it * mz) / total, total


class _MLLibrary:
    """train.parquet rows near the needed neutral masses, with lazily built single and merged spectra."""

    def __init__(self, path, meta, rows):
        self.meta = meta.loc[rows]
        self.by_key = defaultdict(list)                       # (ik14, adduct) -> row ids
        for r, ik, ad in zip(self.meta.index, self.meta.inchikey14, self.meta.adduct):
            self.by_key[(ik, ad)].append(r)
        self.peaks, self.ce, self.smiles = {}, {}, {}
        self._read(path, np.asarray(sorted(rows), dtype=np.int64))
        self._single, self._merged = {}, {}
        self._mass_sorted = self.meta.sort_values('mass')

    def _read(self, path, rows):
        pf = pq.ParquetFile(path)
        ends = np.cumsum([pf.metadata.row_group(g).num_rows for g in range(pf.num_row_groups)])
        groups = np.searchsorted(ends, rows, side='right')
        cols = ['ms2_mzs', 'ms2_normalized_intensities', 'collision_energy_ev', 'normalized_smiles']
        for g in np.unique(groups):
            local = rows[groups == g] - (ends[g - 1] if g else 0)
            t = pf.read_row_group(int(g), columns=cols).take(local).to_pydict()
            for r, mz, it, ce, smi in zip(rows[groups == g], *(t[c] for c in cols)):
                prec = self.meta.at[r, 'mass'] + _ML_SHIFT[self.meta.at[r, 'adduct']]
                self.peaks[r] = _ml_clean(mz, it, prec)
                self.ce[r] = _ml_ce(ce)
                self.smiles[self.meta.at[r, 'inchikey14']] = smi

    def candidates(self, mass, exclude_lib=None):
        """Structures within ML_PPM of the neutral mass (optionally without one source library's rows)."""
        tol = mass * ML_PPM * 1e-6
        m = self._mass_sorted
        lo, hi = np.searchsorted(m.mass.values, [mass - tol, mass + tol])
        part = m.iloc[lo:hi]
        if exclude_lib is not None:
            part = part[part.ingest_lib != exclude_lib]
        return set(part.inchikey14)

    def _prec(self, r):
        return self.meta.at[r, 'mass'] + _ML_SHIFT[self.meta.at[r, 'adduct']]

    def single(self, ik, adduct, exclude_lib=None):
        key = (ik, adduct, exclude_lib)
        if key not in self._single:
            rows = [r for r in self.by_key.get((ik, adduct), []) if exclude_lib is None or self.meta.at[r, 'ingest_lib'] != exclude_lib]
            self._single[key] = [_ml_spectrum(self.peaks[r], self._prec(r)) for r in rows[:ML_MAX_SINGLE]]
        return self._single[key]

    def merged(self, ik, adduct, qce, exclude_lib=None):
        rows = [r for r in self.by_key.get((ik, adduct), []) if exclude_lib is None or self.meta.at[r, 'ingest_lib'] != exclude_lib]
        if not rows:
            return None
        if qce:
            lo, hi = min(qce) - ML_CE_PAD, max(qce) + ML_CE_PAD
            chosen = [r for r in rows if any(lo <= c <= hi for c in self.ce[r])] or rows
        else:
            chosen = rows
        key = (ik, adduct, tuple(sorted(chosen)))
        if key not in self._merged:
            pooled = _ml_merge([self.peaks[r] for r in chosen])
            prec = self._prec(chosen[0])
            self._merged[key] = None if pooled is None else _ml_spectrum(_ml_clean(pooled[0], pooled[1], prec), prec)
        return self._merged[key]


def _ml_rank_structures(lib, spectra, mass, method, exclude_lib=None, deadline=math.inf):
    """{ik14: score} for the structures near `mass`; a structure's score is its best over the query's spectra."""
    scores = defaultdict(float)
    for ik in lib.candidates(mass, exclude_lib):
        if time.time() > deadline:
            break
        for spec, adduct, qce in spectra:
            if method == 'merged':
                s = _ml_score(spec, lib.merged(ik, adduct, qce, exclude_lib))
            else:
                s = max([_ml_score(spec, l) for l in lib.single(ik, adduct, exclude_lib)] or [0.0])
            scores[ik] = max(scores[ik], s)
    return dict(scores)


def _ml_threshold(pairs, precision):
    """Smallest score threshold whose top hits are right >= `precision` of the time on >= ML_MIN_N molecules."""
    for tau in np.arange(0.30, 0.96, 0.025):
        hits = [ok for s, ok in pairs if s >= tau]
        if len(hits) >= ML_MIN_N and np.mean(hits) >= precision:
            return round(float(tau), 3)
    return None


_ml_ik_cache = {}


def _ml_ik14(smiles):
    if smiles not in _ml_ik_cache:
        mol = Chem.MolFromSmiles(smiles)
        _ml_ik_cache[smiles] = Chem.MolToInchiKey(mol)[:14] if mol is not None else ''
    return _ml_ik_cache[smiles]


def run_mergedlib(work='/kaggle/working'):
    t0 = time.time()
    deadline = t0 + ML_BUDGET_S
    audit = dict(status='started')
    nb_t0 = globals().get('NB_T0')
    if isinstance(nb_t0, (int, float)) and time.time() - nb_t0 > ML_SESSION_S:
        print('[mergedlib] skipped: session guard', flush=True)
        return
    live = bool(globals().get('IS_RERUN'))
    train_path = os.path.join(str(COMP), 'train.parquet')

    # 1. queries: weak test molecules, one neutral mass each (median over spectra with a known adduct)
    test = pd.read_parquet(os.path.join(str(COMP), 'test.parquet'))
    test = test[test.adduct.isin(_ML_SHIFT)]
    weak = load_weak_group()
    test = test[test.molecule_id.astype(str).isin(weak)]
    test = test.assign(mass=test.precursor_mz.astype(float) - test.adduct.map(_ML_SHIFT))
    test_mass = test.groupby('molecule_id').mass.median()

    # 2. library metadata and the rows near any needed mass
    meta = pq.read_table(train_path, columns=['inchikey14', 'molecular_formula', 'adduct', 'precursor_mz', 'ingest_lib']).to_pandas()
    formula_mass = {f: _ml_formula_mass(f) for f in meta.molecular_formula.unique()}
    meta['mass'] = meta.molecular_formula.map(formula_mass)
    meta = meta[meta.adduct.isin(_ML_SHIFT) & meta.mass.notna()]
    val_rows = meta[meta.ingest_lib == ML_VAL_LIB]
    val_iks = sorted(val_rows.inchikey14.unique())[:ML_VAL_MAX_MOLS]
    val_rows = val_rows[val_rows.inchikey14.isin(val_iks)]
    val_mass = (val_rows.precursor_mz.astype(float) - val_rows.adduct.map(_ML_SHIFT)).groupby(val_rows.inchikey14).median()

    masses = np.sort(np.r_[test_mass.values, val_mass.values])
    order = np.argsort(meta.mass.values)
    sorted_mass = meta.mass.values[order]
    tol = masses * ML_PPM * 1e-6
    lo = np.searchsorted(sorted_mass, masses - tol)
    hi = np.searchsorted(sorted_mass, masses + tol)
    near = np.unique(np.concatenate([order[a:b] for a, b in zip(lo, hi)] or [np.array([], dtype=np.int64)]))
    rows = set(meta.index[near]) | set(val_rows.index)
    lib = _MLLibrary(train_path, meta, sorted(rows))
    audit.update(library_rows=len(rows), weak_queries=int(len(test_mass)), load_s=round(time.time() - t0, 1))

    # 3. validation on held-out enveda-np-examples: single-spectrum vs merged matching
    val = {}
    for ik, g in val_rows.groupby('inchikey14'):
        spectra = [(_ml_spectrum(lib.peaks[r], float(p)), ad, lib.ce[r]) for r, p, ad in zip(g.index, g.precursor_mz, g.adduct)]
        val[ik] = [s for s in spectra if s[0] is not None]
    results = {'single': [], 'merged': []}
    covered = 0
    val_deadline = t0 + 0.6 * ML_BUDGET_S
    for ik, spectra in val.items():
        if time.time() > val_deadline:
            break
        if not spectra or ik not in lib.candidates(val_mass[ik], ML_VAL_LIB):
            continue
        covered += 1
        for method in results:
            sc = _ml_rank_structures(lib, spectra, val_mass[ik], method, ML_VAL_LIB, val_deadline)
            true = sc.get(ik, 0.0)
            rank = 1 + sum(v > true for k, v in sc.items() if k != ik) + sum(v == true for k, v in sc.items() if k != ik)
            top_ik, top = max(sc.items(), key=lambda kv: kv[1]) if sc else ('', 0.0)
            results[method].append((1.0 / rank if true > 0 else 0.0, top, top_ik == ik))
    summary = {m: dict(n=len(r), mrr=round(float(np.mean([x[0] for x in r])), 4) if r else None,
                       top1=round(float(np.mean([x[2] for x in r])), 4) if r else None) for m, r in results.items()}
    method = 'merged' if (summary['merged']['mrr'] or 0) >= (summary['single']['mrr'] or 0) else 'single'
    pairs = [(top, ok) for _, top, ok in results[method]]
    tau_promote, tau_insert = _ml_threshold(pairs, ML_PROMOTE_PREC), _ml_threshold(pairs, ML_INSERT_PREC)
    audit.update(validation=dict(covered=covered, **summary), method=method, tau_promote=tau_promote, tau_insert=tau_insert,
                 validation_s=round(time.time() - t0, 1))
    print('[mergedlib] validation:', json.dumps(audit['validation']), f'method={method} promote>={tau_promote} insert>={tau_insert}', flush=True)

    # 4. act on weak molecules
    sub_path = os.path.join(work, 'submission.csv')
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    new, counts = list(sub.smiles), defaultdict(int)
    if tau_promote is None and tau_insert is None:
        audit['status'] = 'no reliable threshold: submission unchanged'
    else:
        spectra_by_mol = {
            mid: [(_ml_spectrum(_ml_clean(mz, it, float(p)), float(p)), ad, _ml_ce(ce))
                  for mz, it, p, ad, ce in zip(g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz, g.adduct, g.collision_energy_ev)]
            for mid, g in test.groupby('molecule_id')}
        for i, (mid, lst) in enumerate(zip(sub.molecule_id.astype(str), sub.smiles)):
            if mid not in spectra_by_mol or time.time() > deadline:
                continue
            spectra = [s for s in spectra_by_mol[mid] if s[0] is not None]
            sc = _ml_rank_structures(lib, spectra, test_mass[mid], method, None, deadline)
            if not sc:
                continue
            best, s_best = max(sc.items(), key=lambda kv: kv[1])
            cands = [t for t in lst.split(';') if t][:25]
            keys = [_ml_ik14(t) for t in cands]
            if not cands or best == keys[0] or best not in lib.smiles:
                counts['leader_agrees' if cands and best == keys[0] else 'skipped'] += 1
                continue
            s_lead = sc.get(keys[0], 0.0)
            if tau_promote is not None and s_best >= tau_promote and s_best - s_lead >= ML_LEADER_MARGIN:
                slot = 0
            elif tau_insert is not None and s_best >= tau_insert and best not in keys[:2]:
                slot = 1
            else:
                counts['below_threshold'] += 1
                continue
            kept = [t for t, k in zip(cands, keys) if k != best]
            out = (kept[:slot] + [lib.smiles[best]] + kept[slot:])[:25]
            new[i] = ';'.join(out)
            counts['promoted' if slot == 0 else 'inserted'] += 1
        audit['status'] = 'written' if live else 'commit dry run'
    audit.update(actions=dict(counts), seconds=round(time.time() - t0, 1))

    res = sub.assign(smiles=new)
    assert (res.molecule_id == sub.molecule_id).all()
    assert all(1 <= len(v.split(';')) <= 25 for v in res.smiles)
    with open(os.path.join(work, 'mergedlib_audit.json'), 'w') as fh:
        json.dump(audit, fh, indent=2, default=str)
    if live and (counts['promoted'] or counts['inserted']):
        sub.to_csv(os.path.join(work, 'submission_pre_mergedlib.csv'), index=False)
        res.to_csv(sub_path + '.ml_tmp', index=False)
        os.replace(sub_path + '.ml_tmp', sub_path)
    print('[mergedlib]', json.dumps({k: audit[k] for k in ('status', 'actions', 'library_rows', 'weak_queries', 'seconds')}), flush=True)


if MERGEDLIB_ON:
    try:
        run_mergedlib()
    except Exception:
        import traceback
        traceback.print_exc()
        if not globals().get('IS_RERUN'):
            raise
        print('[mergedlib] failed in the scoring rerun: submission.csv kept', flush=True)
