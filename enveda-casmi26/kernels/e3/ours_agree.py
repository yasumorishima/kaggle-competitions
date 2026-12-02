# ==== ours (yasunorim; inserted by enveda-casmi26/kernels/e3/build.py agree=1 -- every outer cell is unchanged) ====
# VT x analog agreement (kaggle-notes #21, ours): right after the virtual natural-product tier (VT) cell. For a molecule
# whose own library match is weak (library_max < AG_LIB), a VT candidate that is also a one-step edit (ours_ae table) of a
# library structure P whose spectra match the query (modified cosine >= AG_TAU over the 10 test adducts) gets
#   bonus = AG_W * (1 + clip(pred, -3, 3) / 3)   (only when pred >= -1),
# pred = logit of our LightGBM (fitted on 1,050 held-out molecules: enveda-180 800 + np-examples 250, structure hidden from
# the pool and spectra hidden from the library; tools/analog_feas.py + tools/agree_fit.py; features ours_agwin.py).
# The bonus only re-orders the VT candidates among themselves (their order key = the tier's own order score + bonus); the
# comparison with the pipeline's answers inside the merge keeps the ORIGINAL tier score s (VT_CFG PS gate False), and the
# merge is the VT cell's own vt_core.merge(pipeline list, record, VT_RULE). Held-out simulation: the tier's first
# candidate is the answer +0.03..+0.08 more often (confirm half B). Molecules outside the VT stratum, without a VT record,
# or whose current list is not the VT merge of the pipeline list stay as they are. Commit (smoke) run: the library filter
# is off (the 12 visible molecules are library hits) and any failure raises; scoring rerun: any failure keeps
# submission.csv as it is.
# @@EMBED@@
import os as _ag_os, sys as _ag_sys, json as _ag_js, time as _ag_t, glob as _ag_gl, traceback as _ag_tb
_ag_rerun = bool(_ag_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))


def _ag_run(is_rerun):
    import numpy as np, pandas as pd, zlib, base64, multiprocessing as mp
    t0 = _ag_t.time(); work = '/kaggle/working'
    _t0 = globals().get('NB_T0')
    if _t0 and _ag_t.time() - float(_t0) > AG_MAX_H * 3600:
        raise TimeoutError(f'agree skipped: session past {AG_MAX_H} h')
    st = dict(stage='start')
    sp, pre, vl = _ag_os.path.join(work, 'submission.csv'), _ag_os.path.join(work, 'submission_before_vt.csv'), _ag_os.path.join(work, 'vt_lists.json')
    for f in (sp, pre, vl):
        assert _ag_os.path.isfile(f), f'missing {f}'
    R = _ag_js.load(open(vl))
    sub = pd.read_csv(sp, dtype=str, keep_default_na=False)
    L0 = dict(pd.read_csv(pre, dtype=str, keep_default_na=False).values)
    md = '/kaggle/working/ours_mods'; _ag_os.makedirs(md, exist_ok=True)
    for n, src in (('ours_ae.py', _AG_AE_SRC), ('ours_frag.py', _AG_FRAG_SRC), ('ours_aelib.py', _AG_AELIB_SRC), ('ours_agwin.py', _AG_WIN_SRC)):
        open(_ag_os.path.join(md, n), 'w').write(src)
    if md not in _ag_sys.path:
        _ag_sys.path.insert(0, md)
    vdir = _ag_os.path.join(work, 'vt_channel')
    if vdir not in _ag_sys.path:
        _ag_sys.path.insert(0, vdir)
    import vt_core
    import ours_ae as _ae, ours_aelib as _al, ours_agwin as _aw
    import lightgbm as _lgb
    from rdkit import Chem
    comp = str(globals()['COMP']) if 'COMP' in globals() else _ag_os.path.dirname(sorted(_ag_gl.glob('/kaggle/input/**/sample_submission.csv', recursive=True), key=len)[0])
    test = _ag_os.path.join(comp, 'test.parquet')
    rule = dict(VT_RULE); psw = float((VT_CFG.get('PS') or {}).get('w', 0.0))
    # --- the VT cell's stratum (same code path: notrestpos / restpos on library_max, ExtLib change, polarity)
    ev = _ag_os.path.join(work, 'frozen_candidate_evidence.parquet'); pe = _ag_os.path.join(work, 'submission_pre_apex_extlib.csv')
    lm = pd.read_parquet(ev, columns=['molecule_id', 'library_max']).groupby('molecule_id').library_max.max().to_dict() if _ag_os.path.exists(ev) else {}
    strat = None
    if rule.get('strat'):
        if _ag_os.path.exists(ev) and (_ag_os.path.exists(pe) or rule.get('noext')):
            pr = dict(pd.read_csv(pe, dtype=str, keep_default_na=False).values) if _ag_os.path.exists(pe) else {}
            te0 = pd.read_parquet(test, columns=['molecule_id', 'ionization_mode'])
            po = te0.assign(p=te0.ionization_mode.astype(str).str.lower().str.startswith('pos')).groupby('molecule_id').p.all().to_dict()
            same = (lambda a, b: a.split(';')[0] == b.split(';')[0]) if rule.get('cmp1') else (lambda a, b: a == b)
            pu = _ag_os.path.join(work, 'submission_pre_uniq.csv')
            cur = dict(pd.read_csv(pu, dtype=str, keep_default_na=False).values) if (rule.get('cmp1') and _ag_os.path.exists(pu)) else {}
            base = {m: x for m, x in L0.items()}
            strat = {str(m) for m, x in base.items() if not lm.get(m, 0.0) >= 0.825 and same(pr.get(m, x), cur.get(m, x)) and bool(po.get(m, False))}
            if rule['strat'] == 'notrestpos':
                strat = {str(m) for m in base} - strat
        else:
            assert not is_rerun, 'stratum inputs missing'
    # --- target molecules: VT record, in the stratum, weak own library match (rerun), current list == VT merge of L0
    tg, skip = [], dict(no_record=0, outside=0, libhit=0, mismatch=0)
    cur_sub = dict(zip(sub.molecule_id.astype(str), sub.smiles))
    for m, x in cur_sub.items():
        d = R.get(m)
        if d is None or not d.get('smiles'):
            skip['no_record'] += 1; continue
        if strat is not None and m not in strat:
            skip['outside'] += 1; continue
        if is_rerun and not lm.get(m, 0.0) < AG_LIB:
            skip['libhit'] += 1; continue
        L = [t for t in L0.get(m, x).split(';') if t][:25]
        if ';'.join(vt_core.merge(L, d, rule)) != x:
            skip['mismatch'] += 1; continue
        tg.append(m)
    st.update(targets=len(tg), **skip, lib_filter=bool(is_rerun), stage='targets')
    print('AGREE targets', len(tg), skip, flush=True)
    if not tg:
        return st
    # --- our analog index (eval/ae/build_lib.py) + structure masses
    ld = _ag_os.path.join(md, 'aglib')
    if not _ag_os.path.isfile(_ag_os.path.join(ld, 'ae_lib.npz')):
        _al.main(_ag_os.path.join(comp, 'train.parquet'), ld)
    sdf = pd.read_parquet(_ag_os.path.join(ld, 'ae_struct.parquet'))
    lib = _ae.Library(_ag_os.path.join(ld, 'ae_lib.npz'), sdf.smiles.tolist(), pd.read_parquet(_ag_os.path.join(ld, 'ae_groups.parquet')).group.tolist())
    ctx = mp.get_context('fork'); nproc = max(1, min(4, _ag_os.cpu_count() or 1))
    mass = _aw.struct_masses(sdf.smiles.tolist())   # one process (about 30-60 s): no fork before the window pool
    _aw.init(lib, sdf.inchikey14.tolist(), mass)
    _aw.modcos_n(np.array([100.0, 200.0]), np.array([1.0, 0.5]), np.array([100.0, 150.0]), np.array([1.0, 0.5]), 0.0, 0.01)   # numba compile before the fork
    st.update(lib_structures=len(sdf), lib_seconds=round(_ag_t.time() - t0, 1), stage='library')
    print('AGREE library', len(sdf), 'structures', f'{_ag_t.time() - t0:.0f}s', flush=True)
    te = pd.read_parquet(test)
    bym = {str(m): g for m, g in te.groupby(te['molecule_id'].astype(str))}
    tasks = []
    for m in tg:
        g = bym.get(m)
        if g is None:
            continue
        g = g.assign(_n=g.ms2_mzs.map(len)).sort_values('_n', ascending=False)
        tasks.append((m, float(R[m]['target']), list(zip(g.ionization_mode, g.adduct, g.precursor_mz, g.ms2_mzs, g.ms2_normalized_intensities))))
    booster = _lgb.Booster(model_str=zlib.decompress(base64.b64decode(_AG_MODEL_Z)).decode('utf-8'))
    deadline = t0 + AG_BUDGET_S
    res = {}
    with ctx.Pool(nproc) as pool:
        it = pool.imap_unordered(_aw.task_window, tasks, chunksize=1)
        while True:
            left = deadline - _ag_t.time()
            if left <= 0:
                st['budget_hit'] = True; pool.terminate(); break
            try:
                m, df, err = it.next(timeout=left)
            except StopIteration:
                break
            except mp.TimeoutError:
                st['budget_hit'] = True; pool.terminate(); break
            if err:
                st['window_errors'] = st.get('window_errors', 0) + 1
                if not is_rerun:
                    raise RuntimeError(f'window {m}: {err}')
            res[m] = df
    st.update(windows=len(res), window_seconds=round(_ag_t.time() - t0, 1), stage='windows')

    def k14(s):
        try:
            mm = Chem.MolFromSmiles(s)
            return Chem.MolToInchiKey(mm)[:14] if mm is not None else None
        except Exception:
            return None
    out, n_bonus_mol, n_bonus_rows, changed, r1 = dict(cur_sub), 0, 0, 0, 0
    sup_rows = 0
    for m, df in res.items():
        if df is None or not len(df):
            continue
        s_ = df[df.an >= AG_TAU]
        sup_rows += len(s_)
        if not len(s_):
            continue
        pred = booster.predict(s_[_aw.FEATS].values.astype(float), raw_score=True)
        b = _aw.bonus(pred, s_.an.values, AG_W, AG_TAU)
        bk = {k: float(v) for k, v in zip(s_.key.values, b) if v > 0}
        if not bk:
            continue
        d = R[m]; n = len(d['smiles'])
        vb = [bk.get(k14(x), 0.0) for x in d['smiles']]
        if not any(v > 0 for v in vb):
            continue
        n_bonus_mol += 1; n_bonus_rows += sum(v > 0 for v in vb)
        sn = d.get('sn') or []; ps = d.get('ps') or []
        base = [float(sn[i]) if i < len(sn) else float(d['s'][i]) + psw * (float(ps[i]) if i < len(ps) else 0.0) for i in range(n)]
        if sn and n > len(sn):
            cap = min(float(v) for v in sn) - 1e-9
            base[len(sn):] = [min(v, cap) for v in base[len(sn):]]
        o = sorted(range(n), key=lambda i: -(base[i] + vb[i]))   # stable: ties keep the tier order
        d2 = dict(d)
        for k in ('smiles', 'keys', 'fz', 'prior', 'pc', 's', 'nb', 'ps', 'sn'):
            if len(d.get(k) or []) == n:
                d2[k] = [d[k][i] for i in o]
        L = [t for t in L0.get(m, cur_sub[m]).split(';') if t][:25]
        M = vt_core.merge(L, d2, rule)
        assert 1 <= len(M) <= 25 and all(isinstance(t, str) and t and ';' not in t for t in M) and len(set(M)) == len(M), (m, M[:3])
        x = ';'.join(M)
        if x != cur_sub[m]:
            changed += 1; r1 += M[0] != cur_sub[m].split(';')[0]
            out[m] = x
    st.update(supported_rows=sup_rows, bonus_molecules=n_bonus_mol, bonus_rows=n_bonus_rows, changed=changed, rank1_changed=r1,
              seconds=round(_ag_t.time() - t0, 1), stage='done')
    new = sub.assign(smiles=[out[str(m)] for m in sub.molecule_id])
    assert len(new) == len(sub) and new.smiles.str.split(';').map(len).between(1, 25).all()
    if changed:
        sub.to_csv(_ag_os.path.join(work, 'submission_before_agree.csv'), index=False)
        new.to_csv(sp + '.ag_tmp', index=False); _ag_os.replace(sp + '.ag_tmp', sp)
    return st


try:
    _ag_st = _ag_run(_ag_rerun)
    open('/kaggle/working/ours_agree.json', 'w').write(_ag_js.dumps(_ag_st))
    print('AGREE', _ag_js.dumps(_ag_st), flush=True)
except Exception as _ag_e:
    _ag_tb.print_exc()
    if not _ag_rerun:
        raise
    print('AGREE FAILED -> submission as is', repr(_ag_e), flush=True)
