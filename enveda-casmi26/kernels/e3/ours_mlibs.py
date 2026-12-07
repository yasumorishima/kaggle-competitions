# ==== ours (yasunorim, build.py mlibs=1): strict library-match gate on the weak group ====
# Idea credited to Rishabh Bafna, "CASMI26 | Skip Weak Sims, Guard the Leader" version 11 (MergedLib, Apache-2.0):
# match weak-group molecules against the competition's train.parquet spectra (fragment + neutral-loss cosine) and promote
# a library structure to rank 1. This cell is our own re-implementation (no public code), with the gate chosen on our
# measurement (enveda-casmi26/tools/mlib_gate_sim.py + mlib_gate_analyze.py, 12-07): on held-out structure-absent weak
# molecules the public gate (score >= 0.30, margin 0.10 over the leader) promotes a wrong structure 66% of the time; this
# gate 5.0% (confirm half), while it promotes the true structure for 41% of weak molecules whose structure is in the library
# and a wrong one for 0%. Promotion to rank 1 only (no rank-2 insert). Weak-group molecules only (z527's _weak_group, the same
# set STRAT uses); any error or any change outside the weak group puts submission.csv back byte for byte (the commit run raises).
MLIBS_ON = True
MLIBS_PPM, MLIBS_TOL, MLIBS_MINREL, MLIBS_TOP, MLIBS_MINM, MLIBS_MAXS = 10.0, 0.02, 0.01, 60, 4, 12
MLIBS_GATE = dict(score=0.70, matched=6, runner_up=0.20, agree=2, agree_tau=0.30, leader=0.10)
MLIBS_BUDGET_S = 1200.0          # whole cell, library read included; molecules left when it runs out stay as they are
MLIBS_SESSION_S = 8.2 * 3600     # skip the cell if the session has already run this long (NB_T0)
_MLIBS_EL = {'C': 12.0, 'H': 1.00782503207, 'N': 14.0030740048, 'O': 15.99491461956, 'S': 31.97207100, 'P': 30.97376163,
             'Cl': 34.96885268, 'Br': 78.9183371, 'I': 126.904473, 'F': 18.99840322, 'Si': 27.9769265325, 'Na': 22.9897692809,
             'K': 38.96370668, 'B': 11.0093054, 'Se': 79.9165213, 'As': 74.9215965}
_MLIBS_SH = {'[M+H]+': 1.007276, '[M+NH4]+': 18.033823, '[M-H2O+H]+': -17.003289, '[M-2H2O+H]+': -35.013854,
             '[M+Na]+': 22.989218, '[M+K]+': 38.963158}   # the weak group is positive-mode only


def _mlibs_fmass(f):
    import math, re
    if not isinstance(f, str) or not f:
        return math.nan
    t = 0.0
    for e, c in re.findall(r'([A-Z][a-z]?)(\d*)', f):
        if e not in _MLIBS_EL:
            return math.nan
        t += _MLIBS_EL[e] * (int(c) if c else 1)
    return t


def _mlibs_clean(mz, it, prec):
    import numpy as np
    mz = np.asarray(mz if mz is not None else [], float)
    it = np.asarray(it if it is not None else [], float)
    if mz.size == 0 or mz.size != it.size:
        return None
    k = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz <= prec + 2.0)
    mz, it = mz[k], it[k]
    if mz.size == 0:
        return None
    it = it / it.max()
    k = it >= MLIBS_MINREL
    mz, it = mz[k], it[k]
    if mz.size > MLIBS_TOP:
        t = np.argsort(it)[-MLIBS_TOP:]
        mz, it = mz[t], it[t]
    o = np.argsort(mz)
    return mz[o], it[o]


def _mlibs_unit(mz, it):
    import numpy as np
    w = np.sqrt(it)
    n = float(np.linalg.norm(w))
    return (mz, w / n) if n > 0 else None


def _mlibs_spec(peaks, prec):
    """Scoring view: fragment vector and neutral-loss vector (sqrt intensity, unit norm); None if empty."""
    import numpy as np
    if peaks is None:
        return None
    mz, it = peaks
    loss = prec - mz
    k = loss > 1.5
    nl = None
    if k.any():
        o = np.argsort(loss[k])
        nl = _mlibs_unit(loss[k][o], it[k][o])
    fr = _mlibs_unit(mz, it)
    return None if fr is None else dict(frag=fr, nl=nl)


def _mlibs_cos(a, b):
    import numpy as np
    if a is None or b is None:
        return 0.0, 0
    c = np.abs(a[0][:, None] - b[0][None, :]) <= MLIBS_TOL
    if not c.any():
        return 0.0, 0
    p = np.where(c, a[1][:, None] * b[1][None, :], 0.0)
    return float(min(p.max(1).sum(), p.max(0).sum(), 1.0)), int(c.any(1).sum())


def _mlibs_pair(q, l):
    """(score, matched fragments); score 0 below MLIBS_MINM matched fragments."""
    if q is None or l is None:
        return 0.0, 0
    f, m = _mlibs_cos(q['frag'], l['frag'])
    if m < MLIBS_MINM:
        return 0.0, m
    return 0.5 * f + 0.5 * _mlibs_cos(q['nl'], l['nl'])[0], m


def mlibs_decide(qspecs, lib, lead_ik, gate=None):
    """qspecs: [(scoring view, adduct)]; lib: {(ik14, adduct): [(row id, scoring view)]} (<= MLIBS_MAXS per key, row order);
    lead_ik: ik14 of the current rank 1 (or None). Returns a dict with the gate variables and 'promote' (ik14 or None)."""
    g = dict(MLIBS_GATE, **(gate or {}))
    best, rowbest = {}, {}
    for s, a in qspecs:
        if s is None:
            continue
        for (ik, ad), rows in lib.items():
            if ad != a:
                continue
            for r, l in rows:
                sc, m = _mlibs_pair(s, l)
                if ik not in best or sc > best[ik][0]:
                    best[ik] = (sc, m)
                if sc > rowbest.get((ik, r), -1.0):
                    rowbest[(ik, r)] = sc
    if not best:
        return dict(promote=None, ik1=None, s1=0.0, s2=0.0, m=0, k=0, s_lead=0.0, reason='no_candidates')
    order = sorted(best.items(), key=lambda kv: -kv[1][0])
    ik1, (s1, m1) = order[0]
    s2 = order[1][1][0] if len(order) > 1 else 0.0
    k = sum(1 for (ik, r), sc in rowbest.items() if ik == ik1 and sc >= g['agree_tau'])
    s_lead = best[lead_ik][0] if lead_ik in best else 0.0
    out = dict(promote=None, ik1=ik1, s1=s1, s2=s2, m=m1, k=k, s_lead=s_lead, reason='')
    if s1 <= 0:
        out['reason'] = 'no_match'
    elif ik1 == lead_ik:
        out['reason'] = 'leader_agrees'
    elif not (s1 >= g['score'] and m1 >= g['matched'] and s1 - s2 >= g['runner_up'] and k >= g['agree'] and s1 - s_lead >= g['leader']):
        out['reason'] = 'gated_out'
    else:
        out['promote'], out['reason'] = ik1, 'gated_in'
    return out


def _mlibs_run(work, weak, deadline):
    """Decisions for the weak molecules; returns ({molecule_id: (ik14, SMILES)}, counts)."""
    import os, time
    from collections import defaultdict
    import numpy as np, pandas as pd, pyarrow.parquet as pq
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    cnt = defaultdict(int)
    train = os.path.join(str(COMP), 'train.parquet')
    test = pd.read_parquet(os.path.join(str(COMP), 'test.parquet'),
                           columns=['molecule_id', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'])
    test = test[test.molecule_id.astype(str).isin(weak) & test.adduct.isin(_MLIBS_SH)]
    cnt['eligible'] = int(test.molecule_id.nunique())
    if test.empty:
        return {}, cnt
    qmass = (test.precursor_mz.astype(float) - test.adduct.map(_MLIBS_SH)).groupby(test.molecule_id.astype(str)).median()
    meta = pq.read_table(train, columns=['inchikey14', 'molecular_formula', 'adduct']).to_pandas()
    fm = {f: _mlibs_fmass(f) for f in meta.molecular_formula.unique()}
    meta['mass'] = meta.molecular_formula.map(fm)
    meta = meta[meta.adduct.isin(_MLIBS_SH) & meta.mass.notna()].drop(columns='molecular_formula')
    ms = meta.sort_values('mass', kind='stable')
    mv = ms.mass.values
    qadd = test.groupby(test.molecule_id.astype(str)).adduct.agg(lambda s: set(s)).to_dict()
    libkeys, need = {}, set()
    for mid, m in qmass.items():
        lo, hi = np.searchsorted(mv, [m * (1 - MLIBS_PPM * 1e-6), m * (1 + MLIBS_PPM * 1e-6)])
        part = ms.iloc[lo:hi]
        part = part[part.adduct.isin(qadd[mid])].sort_index()
        keys = {}
        for (ik, ad), g in part.groupby(['inchikey14', 'adduct']):
            keys[(ik, ad)] = [int(x) for x in g.index[:MLIBS_MAXS]]
            need.update(keys[(ik, ad)])
        libkeys[mid] = keys
    cnt['library_rows'] = len(need)
    pf = pq.ParquetFile(train)
    ends = np.cumsum([pf.metadata.row_group(g).num_rows for g in range(pf.num_row_groups)])
    rows = np.asarray(sorted(need), dtype=np.int64)
    grp = np.searchsorted(ends, rows, side='right')
    view, smi = {}, {}
    for gi in np.unique(grp):
        if time.time() > deadline:
            cnt['timed_out_reading'] = 1
            return {}, cnt
        loc = rows[grp == gi] - (ends[gi - 1] if gi else 0)
        t = pf.read_row_group(int(gi), columns=['ms2_mzs', 'ms2_normalized_intensities', 'normalized_smiles']).take(loc).to_pydict()
        for r, mz, it, s in zip(rows[grp == gi], t['ms2_mzs'], t['ms2_normalized_intensities'], t['normalized_smiles']):
            r = int(r)
            prec = float(meta.at[r, 'mass']) + _MLIBS_SH[meta.at[r, 'adduct']]
            view[r] = _mlibs_spec(_mlibs_clean(mz, it, prec), prec)
            smi.setdefault(meta.at[r, 'inchikey14'], s)
    sub = pd.read_csv(os.path.join(work, 'submission.csv'), dtype=str, keep_default_na=False)
    lead = {}
    for mid, lst in zip(sub.molecule_id.astype(str), sub.smiles):
        s0 = lst.split(';')[0] if lst else ''
        mol = Chem.MolFromSmiles(s0) if s0 else None
        lead[mid] = Chem.MolToInchiKey(mol)[:14] if mol is not None else None
    out = {}
    for mid, g in test.groupby(test.molecule_id.astype(str)):
        if time.time() > deadline:
            cnt['timed_out_molecules'] += 1
            continue
        q = [(_mlibs_spec(_mlibs_clean(mz, it, float(p)), float(p)), a)
             for mz, it, p, a in zip(g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz, g.adduct)]
        lib = {k: [(r, view.get(r)) for r in v] for k, v in libkeys[mid].items()}
        d = mlibs_decide(q, lib, lead.get(mid))
        cnt[d['reason']] += 1
        if d['promote'] is not None and d['promote'] in smi:
            out[mid] = (d['promote'], smi[d['promote']], round(d['s1'], 3), round(d['s1'] - d['s2'], 3), d['m'], d['k'])
    return out, cnt


def _mlibs_audited(work='/kaggle/working'):
    import json, os, time
    import pandas as pd
    t0 = time.time()
    live = bool(globals().get('IS_RERUN'))
    sub_path = os.path.join(work, 'submission.csv')
    with open(sub_path, 'rb') as fh:
        pre_bytes = fh.read()

    def restore(why):
        with open(sub_path + '.mlibs_restore', 'wb') as fh:
            fh.write(pre_bytes)
        os.replace(sub_path + '.mlibs_restore', sub_path)
        print(f'[mlibs] {why}: submission.csv restored unchanged', flush=True)

    nb_t0 = globals().get('NB_T0')
    if isinstance(nb_t0, (int, float)) and time.time() - nb_t0 > MLIBS_SESSION_S:
        print('[mlibs-audit]', json.dumps(dict(status='skipped: session guard', live=live)), flush=True)
        return
    try:
        from rdkit import Chem
        pre = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
        weak = set(str(m) for m in _weak_group(work))
        dec, cnt = _mlibs_run(work, weak, t0 + MLIBS_BUDGET_S)
        new = list(pre.smiles)
        promoted = []
        for i, (mid, lst) in enumerate(zip(pre.molecule_id.astype(str), pre.smiles)):
            if mid not in dec or mid not in weak:
                continue
            ik, s_new = dec[mid][0], dec[mid][1]
            cands = [t for t in lst.split(';') if t]
            keep = []
            for t in cands:
                mol = Chem.MolFromSmiles(t)
                if mol is None or Chem.MolToInchiKey(mol)[:14] != ik:
                    keep.append(t)
            new[i] = ';'.join(([s_new] + keep)[:25])
            promoted.append(dict(mid=mid, ik=ik, s1=dec[mid][2], d2=dec[mid][3], m=dec[mid][4], k=dec[mid][5]))
        post = pre.assign(smiles=new)
        assert (post.molecule_id.values == pre.molecule_id.values).all() and all(1 <= len(v.split(';')) <= 25 for v in post.smiles)
        changed = [m for m, a, b in zip(pre.molecule_id.astype(str), pre.smiles, post.smiles) if a != b]
        r1 = [m for m, a, b in zip(pre.molecule_id.astype(str), pre.smiles, post.smiles) if a.split(';')[0] != b.split(';')[0]]
        outside = [m for m in changed if m not in weak]
        if changed and not outside:
            pre.to_csv(os.path.join(work, 'submission_pre_mlibs.csv'), index=False)
            post.to_csv(sub_path + '.mlibs_tmp', index=False)
            os.replace(sub_path + '.mlibs_tmp', sub_path)
        print('[mlibs-audit]', json.dumps(dict(
            status='written' if (changed and not outside) else ('restored' if outside else 'unchanged'), live=live,
            gate=MLIBS_GATE, molecules=len(pre), weak=len(weak), eligible=cnt.get('eligible', 0),
            matched=int(sum(cnt.get(k, 0) for k in ('gated_in', 'gated_out', 'leader_agrees'))),
            gated_in=cnt.get('gated_in', 0), gated_out=cnt.get('gated_out', 0), leader_agrees=cnt.get('leader_agrees', 0),
            no_match=cnt.get('no_match', 0) + cnt.get('no_candidates', 0), promoted=len(promoted), rank1_changed=len(r1),
            lists_changed=len(changed), changed_outside_weak=len(outside), library_rows=cnt.get('library_rows', 0),
            timed_out=int(cnt.get('timed_out_molecules', 0) + cnt.get('timed_out_reading', 0)), seconds=round(time.time() - t0, 1),
            promotions=promoted[:20])), flush=True)
        if outside:
            restore(f'{len(outside)} lists changed outside the weak group')
    except Exception:
        import traceback
        traceback.print_exc()
        if not globals().get('IS_RERUN'):
            raise
        restore('MLIBS FAILED')


# ==== call ====
if MLIBS_ON:
    _mlibs_audited()
