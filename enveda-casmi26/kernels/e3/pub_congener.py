# ===== Ours (kozykappa): CONGENER - one biosynthetic step from a spectrally linked test neighbour =====
# T unconfident, its MS/MS linked to test molecule S (modified cosine, same ion form, N-1c code) at a precursor difference
# of one CG_TF step: the step applied to S's structure is a candidate for T, at rank 2-3 (weak T) or 3. Rank 1 and
# confident molecules never change; any error keeps submission.csv.
CG_ON, CG_COS, CG_MATCH, CG_CAP_S, CG_VERSION = True, 0.70, 6, 900.0, '1.0.0'
_G = '[OX2H1;$(O[#6]);!$(O[#6]=O):1]>>[O:1]'; _R = '[#6:2][OX2:1]'; _K = '>>[#6:2][O:1]'
_C = '[cH:1]>>[c:1]'; _SUG = lambda x: '[CH1;R1]1[OX2;R1]' + x + '[CH1;R1]([OH])[CH1;R1]1[OH]'
CG_TF = [('hexose_O','C6H10O5', _G + 'C1OC(CO)C(O)C(O)C1O'), ('methyl_O','CH2','[OX2H1;$(O[#6]):1]>>[O:1]C'),
         ('hydroxyl_arom','O',_C + 'O'), ('deoxyhexose_O','C6H10O4', _G + 'C1OC(C)C(O)C(O)C1O'),
         ('pentose_O','C5H8O4', _G + 'C1OCC(O)C(O)C1O'), ('pentose_Of','C5H8O4', _G + 'C1OC(CO)C(O)C1O'),
         ('acetyl_O','C2H2O', _G + 'C(C)=O'), ('glucuronyl_O','C6H8O6', _G + 'C1OC(C(=O)O)C(O)C(O)C1O'),
         ('malonyl_O','C3H2O3', _G + 'C(=O)CC(=O)O'), ('methoxy_arom','CH2O',_C + 'OC'),
         ('hydroxyl_aliph','O','[CX4;!H0;!$(C[OX2]):1]>>[C:1]O'), ('methyl_N','CH2','[NX3;!H0;!$(N[#6]=O):1]>>[N:1]C'),
         ('methyl_c','CH2',_C + 'C'), ('hexose_C','C6H10O5',_C + 'C1OC(CO)C(O)C(O)C1O'),
         ('coumaroyl_O','C9H6O2', _G + 'C(=O)C=Cc1ccc(O)cc1'), ('caffeoyl_O','C9H6O3', _G + 'C(=O)C=Cc1ccc(O)c(O)c1'),
         ('feruloyl_O','C10H8O3', _G + 'C(=O)C=Cc1ccc(O)c(OC)c1'), ('sinapoyl_O','C11H10O4', _G + 'C(=O)C=Cc1cc(OC)c(O)c(OC)c1'),
         ('galloyl_O','C7H4O4', _G + 'C(=O)c1cc(O)c(O)c(O)c1'), ('benzoyl_O','C7H4O', _G + 'C(=O)c1ccccc1'),
         ('sulfate_O','SO3', _G + 'S(=O)(=O)O'), ('prenyl_O','C5H8', _G + 'CC=C(C)C'), ('prenyl_c','C5H8',_C + 'CC=C(C)C'),
         ('hydrogenate_CC','H2','[C;!a:1]=[C;!a:2]>>[C:1]-[C:2]'), ('hydrogenate_CO','H2','[CX3;!a;!$(C(=O)[#7,#8]):1]=[OX1:2]>>[C:1]-[O:2]'),
         ('dehydrogenate','-H2','[CX4;!H0:1]-[CX4;!H0:2]>>[C:1]=[C:2]'), ('oxidize_CHOH','-H2','[CX4;!H0:1]-[OX2H1:2]>>[C:1]=[O:2]'),
         ('dehexose','-C6H10O5', _R + _SUG('[CH1;R1]([CH2][OH])[CH1;R1]([OH])') + _K),
         ('demethyl_O','-CH2', _R + '[CH3]' + _K), ('dehydroxyl_arom','-O','[c:1]-[OX2H1]>>[c:1]'),
         ('dedeoxyhexose','-C6H10O4', _R + _SUG('[CH1;R1]([CH3])[CH1;R1]([OH])') + _K),
         ('depentose','-C5H8O4', _R + _SUG('[CH2;R1][CH1;R1]([OH])') + _K), ('deacetyl_O','-C2H2O', _R + 'C(=O)[CH3]' + _K),
         ('deglucuronyl','-C6H8O6', _R + _SUG('[CH1;R1](C(=O)[OH])[CH1;R1]([OH])') + _K),
         ('demalonyl','-C3H2O3', _R + 'C(=O)[CH2]C(=O)[OH]' + _K), ('demethoxy','-CH2O','[c:1]-[OX2][CH3]>>[c:1]'),
         ('dehydroxyl_aliph','-O','[CX4:1]-[OX2H1]>>[C:1]'), ('demethyl_N','-CH2','[#6:2][NX3:1][CH3]>>[#6:2][N:1]'),
         ('decoumaroyl','-C9H6O2', _R + 'C(=O)[CH]=[CH]c1[cH][cH]c([OH])[cH][cH]1' + _K),
         ('decaffeoyl','-C9H6O3', _R + 'C(=O)[CH]=[CH]c1[cH][cH]c([OH])c([OH])[cH]1' + _K),
         ('deferuloyl','-C10H8O3', _R + 'C(=O)[CH]=[CH]c1[cH][cH]c([OH])c(O[CH3])[cH]1' + _K),
         ('degalloyl','-C7H4O4', _R + 'C(=O)c1[cH]c([OH])c([OH])c([OH])[cH]1' + _K),
         ('desulfate','-SO3', _R + 'S(=O)(=O)[OH]' + _K), ('deprenyl_O','-C5H8', _R + '[CH2][CH]=C([CH3])[CH3]' + _K),
         ('deprenyl_c','-C5H8','[c:2]-[CH2][CH]=C([CH3])[CH3]>>[c:2]'), ('decarboxyl','-CO2','[#6:2]-[CX3](=O)[OX2H1]>>[#6:2]')]


def _cg_mass(f):
    import re
    m = {'C': 12.0, 'H': 1.00782503207, 'N': 14.0030740048, 'O': 15.99491461956, 'S': 31.972071}
    return (-1.0 if f[0] == '-' else 1.0) * sum(m[e] * int(n or 1) for e, n in re.findall(r'([A-Z][a-z]?)(\d*)', f.lstrip('-')))


def _cg_kit():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem, Descriptors
    RDLogger.DisableLog('rdApp.*')
    kc, rx = {}, [(n, _cg_mass(f), AllChem.ReactionFromSmarts(s)) for n, f, s in CG_TF]

    def key(s):   # InChIKey block 1, no stereo (no tautomer step: 0.2-0.4 s per polyphenol)
        if s not in kc:
            try:
                m = Chem.MolFromSmiles(s); Chem.RemoveStereochemistry(m); kc[s] = Chem.MolToInchiKey(m)[:14] or None
            except Exception:
                kc[s] = None
        return kc[s]

    def products(smi, names, cap=60):   # one step from smi: single fragment, sanitised, exact mass checked
        m = Chem.MolFromSmiles(smi) if smi and '.' not in smi else None
        out = {}
        if m is None:
            return out
        m0 = Descriptors.ExactMolWt(m)
        for n, d, r in rx:
            for ps in (r.RunReactants((m,), 200) if n in names else ()):
                try:
                    p = ps[0]; Chem.SanitizeMol(p); s = Chem.MolToSmiles(p)
                    if '.' in s or s in out or abs(Descriptors.ExactMolWt(Chem.MolFromSmiles(s)) - m0 - d) > 2e-3:
                        continue
                    out[s] = n
                except Exception:
                    continue
                if len(out) >= cap:
                    return out
        return out
    return key, products, {n: d for n, d, _ in rx}


def cg_run(work, comp, live, deadline):
    import json, os, sys, time, importlib
    import numpy as np, pandas as pd
    t0 = time.monotonic(); A = dict(version=CG_VERSION); key, products, delta = _cg_kit()
    f = lambda n: dict(pd.read_csv(os.path.join(work, n), dtype=str, keep_default_na=False).values) if os.path.isfile(os.path.join(work, n)) else {}
    L = {str(m): [t for t in x.split(';') if t][:25] for m, x in f('submission.csv').items()}
    te = pd.read_parquet(os.path.join(comp, 'test.parquet')); te['molecule_id'] = te.molecule_id.astype(str)
    ev = os.path.join(work, 'frozen_candidate_evidence.parquet')
    lm = pd.read_parquet(ev, columns=['molecule_id', 'library_max']).astype({'molecule_id': str}).groupby('molecule_id').library_max.max().to_dict() if os.path.isfile(ev) else {}
    pre, aft, bvt = f('submission_pre_apex_extlib.csv'), f('submission_pre_uniq.csv') or f('submission_pre_aprior.csv'), f('submission_before_vt.csv')
    r1 = lambda d, m: (d.get(m) or bvt.get(m) or ';'.join(L[m])).split(';')[0]
    assert lm and pre or not live, 'library / ExtLib evidence files missing'
    conf = {m for m in L if float(lm.get(m, 0.0)) >= 0.825 or (pre and r1(pre, m) != r1(aft, m))} if live else set()
    pos = te.assign(p=te.ionization_mode.astype(str).str.lower().str.startswith('pos')).groupby('molecule_id').p.all().to_dict()
    weak = {m for m in L if m not in conf and bool(pos.get(m, False))}
    ident = {m: r1(aft, m) if m in conf else L[m][0] for m in L}
    A.update(molecules=len(L), confident=len(conf), weak=len(weak), targets=len(L) - len(conf))
    S = build_spectra(te, set(L)); D = np.array(list(delta.values())); N = list(delta)
    cand, npair, nlink = {}, 0, 0
    for a in ('[M+H]+', '[M-H]-'):
        dst = [m for m in L if m not in conf and a in S.get(m, {})]; src = [m for m in L if a in S.get(m, {})]
        if not dst or not src:
            continue
        pq, ps = np.array([S[m][a][2] for m in dst]), np.array([S[m][a][2] for m in src]); H = {}
        dd = pq[:, None] - ps[None, :]; tol = np.maximum(0.003, 8e-6 * np.maximum(pq[:, None], ps[None, :]))
        for k, d in enumerate(D):
            for i, j in zip(*np.nonzero(np.abs(dd - d) <= tol)):
                H.setdefault((int(i), int(j)), []).append(N[k])
        for (i, j), hit in sorted(H.items()):
            t, s0 = dst[i], src[j]; tier = int(live and s0 not in conf)
            if t == s0 or (tier and t not in weak):
                continue
            npair += 1
            if time.monotonic() > deadline:
                raise TimeoutError('CONGENER time budget')
            c, n = modified_cosine(S[t][a], S[s0][a])
            if n < CG_MATCH or c < CG_COS:
                continue
            nlink += 1; q = cand.setdefault(t, {})
            for s, tf in products(ident[s0], set(hit)).items():
                if s not in q or (tier, -c) < (q[s][3], -q[s][0]):
                    q[s] = (c, tf, s0, tier)
    A.update(mass_pairs=npair, linked=nlink, targets_with_products=len(cand), products=sum(map(len, cand.values())))
    vp = os.path.join(work, 'vt_lists.json'); R = json.load(open(vp)) if os.path.isfile(vp) else {}
    try:
        sys.path.insert(0, str(work)); frag = importlib.import_module('frag_rescore')
    except Exception as e:
        frag = None; A['frag'] = repr(e)[:120]
    out, n2, n3, nmv = {}, 0, 0, 0
    for m, P in sorted(cand.items()):
        if time.monotonic() > deadline:
            raise TimeoutError('CONGENER time budget')
        cur = L[m]; ck = [key(x) for x in cur]; smis = [s for s in P if key(s) and key(s) != ck[0]]
        if not smis or len(set(cur)) != len(cur):
            continue
        vt = {key(x): v for x, v in zip((R.get(m) or {}).get('smiles') or [], (R.get(m) or {}).get('s') or [])}; fr = [None] * len(smis)
        try:
            sp = [dict(mz=np.asarray(r.ms2_mzs, float), it=np.asarray(r.ms2_normalized_intensities, float) / max(1e-9, float(np.max(r.ms2_normalized_intensities))),
                       adduct=str(r.adduct), prec=float(r.precursor_mz), mode=1 if str(r.ionization_mode).lower().startswith('pos') else -1)
                  for r in te[te.molecule_id == m].itertuples() if len(r.ms2_mzs)][:12]
            fr = frag.score_molecule(sp, smis)
        except Exception:
            pass
        o = sorted(range(len(smis)), key=lambda i: (P[smis[i]][3], -(key(smis[i]) in vt), -vt.get(key(smis[i]), 0.0), -(fr[i] or 0.0),
                                                     -P[smis[i]][0], N.index(P[smis[i]][1]), smis[i]))
        pick = [smis[i] for i in o if key(smis[i]) in vt or (fr[i] or 0.0) >= 0.15][:2 if m in weak else 1]
        pick = [cur[ck.index(key(s))] if key(s) in ck else s for s in pick]
        head = cur[:1] if m in weak else cur[:2]
        if not pick or all(s in head for s in pick):
            continue
        new = head + [s for s in pick if s not in head]; new = (new + [x for x in cur if x not in new])[:25]
        if new != cur:
            out[m] = new; n2 += m in weak; n3 += m not in weak; nmv += sum(s in cur for s in pick)
    A.update(changed=len(out), weak_rank2=n2, other_rank3=n3, moved_up=nmv, s=round(time.monotonic() - t0, 1))
    return out, A


def cg_apply(work, out, write=True):
    import os, pandas as pd
    p = os.path.join(work, 'submission.csv'); before = open(p, 'rb').read()
    sub = pd.read_csv(p, dtype=str, keep_default_na=False); res = sub.copy()
    res['smiles'] = [';'.join(out[str(m)]) if str(m) in out else x for m, x in zip(sub.molecule_id, sub.smiles)]
    for x, y in zip(sub.smiles, res.smiles):
        a, b = x.split(';'), y.split(';')
        assert b[0] == a[0] and 1 <= len(b) <= 25 and len(set(b)) == len(b) and all(b) and len(set(b) - set(a)) <= 2, (a[:2], b[:3])
    assert len(res) == len(sub) and (res.molecule_id == sub.molecule_id).all()
    if write:
        open(os.path.join(work, 'submission_pre_congener.csv'), 'wb').write(before); res.to_csv(p + '.cg_tmp', index=False)
        assert open(p, 'rb').read() == before, 'submission changed concurrently'
        os.replace(p + '.cg_tmp', p)
    return int((res.smiles != sub.smiles).sum())


def cg_selftest():
    key, products, delta = _cg_kit()
    iq = 'OCC1OC(Oc2c(-c3ccc(O)c(O)c3)oc3cc(O)cc(O)c3c2=O)C(O)C(O)C1O'
    want = [('dehexose', 'O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12', iq), ('deoxyhexose_O', 'CCOC1OC(C)C(O)C(O)C1O', 'CCO'),
            ('methyl_O', 'COc1ccccc1', 'Oc1ccccc1'), ('decaffeoyl', 'CCO', 'CCOC(=O)C=Cc1ccc(O)c(O)c1')]
    for n, w, x in want:
        assert key(w) in {key(s) for s in products(x, {n}, 200)}, n
    assert not products(iq, {'demethyl_O'}) and not products('O=C(O)c1ccccc1', {'hexose_O', 'acetyl_O'})
    assert all(abs(abs(d) - abs(_cg_mass(f))) < 1e-9 for (n, f, _), d in zip(CG_TF, delta.values()))
    return dict(steps=len(delta), isoquercitrin_products=len(products(iq, set(delta), 200)))


try:
    import time as _cg_t, json as _cg_j
    _cg_w, _cg_c = str(globals().get('ROOT', '/kaggle/working')), str(globals().get('COMP', '/kaggle/input'))
    _cg_left = 8.75 * 3600 - (_cg_t.time() - float(globals().get('NB_T0', _cg_t.time()))) - 600
    if not CG_ON:
        print('[congener] disabled', flush=True)
    elif _cg_left < 300:
        print('[congener] skipped: session time guard, %.0f s left' % _cg_left, flush=True)
    elif bool(globals().get('PIPELINE_DONE')):
        _cg_o, _cg_a = cg_run(_cg_w, _cg_c, True, _cg_t.monotonic() + min(CG_CAP_S, _cg_left))
        _cg_a['rows_written'] = cg_apply(_cg_w, _cg_o) if _cg_o else 0
        print('[congener] applied:', _cg_j.dumps(_cg_a), flush=True)
    else:
        _cg_st = cg_selftest()
        _cg_o, _cg_a = cg_run(_cg_w, _cg_c, False, _cg_t.monotonic() + min(CG_CAP_S, _cg_left))
        _cg_a['rows_checked'] = cg_apply(_cg_w, _cg_o, write=False)
        print('[congener] commit dry run ok:', _cg_j.dumps(dict(selftest=_cg_st, **_cg_a)), '| submission.csv untouched', flush=True)
except Exception as _cg_e:
    import traceback as _cg_tb
    _cg_tb.print_exc()
    print('[congener] FAILED, submission.csv untouched:', repr(_cg_e)[:300], flush=True)
