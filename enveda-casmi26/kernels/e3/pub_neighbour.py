# ── Linked-neighbour analogue candidates (ours) ─────────────────────────────────────────────────────────────────────
# Test molecules come in families: the same core with one sugar, methyl, hydroxyl or acetyl group more or less. When two test
# molecules A and B have matching spectra (the network's rule: modified cosine >= 0.6 on >= 6 peaks) and A's answer is
# confident (a library match >= 0.825), we apply each single edit to A's answer, keep the products whose mass fits B's
# precursor, and give B up to two of them at rank 3. Ranks 1 and 2 never change. Offline, on 234 labelled natural products,
# one edit of a linked neighbour's answer reached the true answer for 11 % of molecules (0 % on synthetic screening molecules).
# Any error keeps the submission the pipeline wrote; in the commit run an error stops the commit instead, so it shows there.
import glob as _i1_glob, json as _i1_json, os as _i1_os, shutil as _i1_shutil, time as _i1_time, traceback as _i1_tb
import numpy as _i1_np, pandas as _i1_pd

I1_CFG = {'tau': 0.6, 'min_peaks': 6, 'lib_conf': 0.825, 'ppm': 10.0, 'rank': 3, 'max_per_molecule': 2}
I1_EDITS = {   # reaction SMARTS, one place at a time: the single-step edits of the virtual tier's transform table
    '+CH3 on O': '[O;H1;X2:1]>>[O:1]C', '+CH3 on N': '[N;!H0;!$(N-C=O):1]>>[N:1]C', '+CH3 on c': '[cH:1]>>[c:1]C',
    '+OH on c': '[cH:1]>>[c:1]O', '+OH on C': '[C;X4;!H0:1]>>[C:1]O',
    '+Ac on O': '[O;H1;X2:1]>>[O:1]C(C)=O', '+Ac on N': '[N;!H0;!$(N-C=O):1]>>[N:1]C(C)=O',
    '+hexose': '[O;H1;X2:1]>>[O:1]C1OC(CO)C(O)C(O)C1O', '+deoxyhexose': '[O;H1;X2:1]>>[O:1]C1OC(C)C(O)C(O)C1O',
    '-CH3': '[*:1]-[CH3]>>[*:1]', '-OH': '[#6:1]-[OH]>>[#6:1]', '-Ac': '[O,N:1]-C(=O)-[CH3]>>[*:1]',
    '-hexose': '[O;!R:1]-[C;R1]1-[O;R1]-[C;R1](-[CH2]-[OH])-[C;R1](-[OH])-[C;R1](-[OH])-[C;R1]1-[OH]>>[*:1]',
    '-deoxyhexose': '[O;!R:1]-[C;R1]1-[O;R1]-[C;R1](-[CH3])-[C;R1](-[OH])-[C;R1](-[OH])-[C;R1]1-[OH]>>[*:1]',
    '-H2': '[C;!H0:1]-[C;!H0:2]>>[C:1]=[C:2]', '+H2': '[C:1]=[C:2]>>[C:1]-[C:2]',
}
I1_ADDUCT_MASS = {'[M+H]+': 1.007276, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823, '[M+K]+': 38.963158,
                  '[M-H]-': -1.007276, '[M+CH2O2-H]-': 44.998201}   # precursor m/z = neutral mass + this


def _i1_chem():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem, Descriptors
    RDLogger.DisableLog('rdApp.*')
    return Chem, {k: AllChem.ReactionFromSmarts(v) for k, v in I1_EDITS.items()}, Descriptors


def _i1_key(Chem, mol):
    try:
        return Chem.MolToInchiKey(mol)[:14] or None
    except Exception:
        return None


def _i1_products(Chem, rxns, Desc, smiles, cache):
    """Every single-edit product of a structure: {InChIKey-14: (exact mass, SMILES)}, in edit-table order."""
    if smiles in cache:
        return cache[smiles]
    out, m = {}, Chem.MolFromSmiles(smiles)
    if m is not None:
        for rxn in rxns.values():
            for prods in rxn.RunReactants((m,), maxProducts=200):
                p = prods[0]
                try:
                    Chem.SanitizeMol(p)
                except Exception:
                    continue
                k = _i1_key(Chem, p)
                if k and k not in out:
                    out[k] = (Desc.ExactMolWt(p), Chem.MolToSmiles(p))
    cache[smiles] = out
    return out


def _i1_spectra(te):
    """The network's spectrum preparation (as in N-1c): per molecule and adduct ([M+H]+ / [M-H]- only), the top 120 peaks."""
    SP = {}
    for (m, ad), g in te.groupby(['molecule_id', 'adduct']):
        if str(ad) not in ('[M+H]+', '[M-H]-'):
            continue
        pr = float(_i1_np.median(_i1_pd.to_numeric(g.precursor_mz, errors='coerce')))
        mz = _i1_np.concatenate([_i1_np.asarray(x, float) for x in g.ms2_mzs])
        it = _i1_np.concatenate([_i1_np.asarray(x, float) / max(float(_i1_np.max(x)) if len(x) else 1.0, 1e-9)
                                 for x in g.ms2_normalized_intensities])
        k = mz < pr - 1.5
        mz, it = mz[k], it[k]
        if not len(mz):
            continue
        u, inv = _i1_np.unique(_i1_np.round(mz, 2), return_inverse=True)
        w = _i1_np.zeros(len(u))
        _i1_np.maximum.at(w, inv, it)
        o = _i1_np.argsort(-w)[:120]
        u, w = u[o], _i1_np.sqrt(w[o])
        oo = _i1_np.argsort(u)
        SP.setdefault(str(m), {})[str(ad)] = (u[oo], (w / max(_i1_np.linalg.norm(w), 1e-12))[oo], pr)
    return SP


def _i1_mcos(a, b):
    (ma, ia, pa), (mb, ib, pb) = a, b
    sh, cand = pa - pb, []
    for i in range(len(ma)):
        for off in (0.0, sh):
            lo = _i1_np.searchsorted(mb, ma[i] - off - 0.0101)
            hi = _i1_np.searchsorted(mb, ma[i] - off + 0.0101, 'right')
            for j in range(lo, hi):
                cand.append((ia[i] * ib[j], i, j))
    cand.sort(reverse=True)
    ui, uj, s, n = set(), set(), 0.0, 0
    for v, i, j in cand:
        if i in ui or j in uj:
            continue
        ui.add(i); uj.add(j); s += v; n += 1
    return s, n


def _i1_edges(SP, tau, min_peaks):
    K, E = sorted(SP), []
    for x in range(len(K)):
        for y in range(x + 1, len(K)):
            for ad in set(SP[K[x]]) & set(SP[K[y]]):
                s, n = _i1_mcos(SP[K[x]][ad], SP[K[y]][ad])
                if n >= min_peaks and s >= tau:
                    E.append((K[x], K[y]))
                    break
    return E


def _i1_neutral(te):
    """Neutral mass per molecule from its precursor and adduct (first adduct with a known mass)."""
    out = {}
    for (m, ad), g in te.groupby(['molecule_id', 'adduct']):
        if str(ad) in I1_ADDUCT_MASS and str(m) not in out:
            out[str(m)] = float(_i1_np.median(_i1_pd.to_numeric(g.precursor_mz, errors='coerce'))) - I1_ADDUCT_MASS[str(ad)]
    return out


def i1_self_test():
    """The edits work in this environment's RDKit: quercetin + hexose = a quercetin glucoside (C21H20O12, 464.0955)."""
    Chem, rxns, Desc = _i1_chem()
    prods = _i1_products(Chem, rxns, Desc, 'O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12', {})
    assert any(abs(mw - 464.0955) < 0.001 for mw, _ in prods.values()), 'edit table broken: no hexoside of quercetin'
    return len(prods)


def i1_apply(sub, te, lib_max, cfg=I1_CFG, edges=None):
    """New answer lists. sub: DataFrame molecule_id / smiles (';'-joined ranks); te: test spectra; lib_max: {molecule: best
    library match}; edges: the network if already computed (tests). Returns (new sub, stats). Ranks 1-2 are never touched;
    inserts go to rank cfg['rank']."""
    Chem, rxns, Desc = _i1_chem()
    L = {str(m): [x for x in s.split(';') if x] for m, s in zip(sub.molecule_id, sub.smiles)}
    te = te.assign(molecule_id=te.molecule_id.astype(str))
    E = edges if edges is not None else _i1_edges(_i1_spectra(te), cfg['tau'], cfg['min_peaks'])
    neutral = _i1_neutral(te)
    conf = {m for m in L if float(lib_max.get(m, 0.0) or 0.0) >= cfg['lib_conf'] and L[m]}
    cache, keys, offers = {}, {}, {}
    key = lambda s: keys.setdefault(s, _i1_key(Chem, Chem.MolFromSmiles(s)) if Chem.MolFromSmiles(s) is not None else None)
    for x, y in E:
        for A, B in ((x, y), (y, x)):
            if A not in conf or B in conf or B not in L or B not in neutral:
                continue
            pm = neutral[B]
            for k, (mw, smi) in _i1_products(Chem, rxns, Desc, L[A][0], cache).items():
                if abs(mw - pm) / pm * 1e6 <= cfg['ppm']:
                    offers.setdefault(B, {}).setdefault(k, smi)
    r0 = cfg['rank'] - 1
    changed, inserted_new, moved_up, out = 0, 0, 0, []
    for m, s in zip(sub.molecule_id.astype(str), sub.smiles):
        lst = L[m]
        if m not in offers or len(lst) < 2:
            out.append(s)
            continue
        have = [key(c) for c in lst]
        top = set(have[:r0])
        pick = []
        for k, smi in offers[m].items():          # already in the list below the insert rank: move up (pipeline evidence)
            if k in have[r0:]:
                pick.append((have.index(k), k, lst[have.index(k)]))
        pick = [p for p in sorted(pick)][:cfg['max_per_molecule']]
        for k, smi in offers[m].items():          # then new structures, in edit-table order
            if len(pick) >= cfg['max_per_molecule']:
                break
            if k not in top and k not in [p[1] for p in pick] and k not in have:
                pick.append((999, k, smi))
        if not pick:
            out.append(s)
            continue
        ins = {p[1] for p in pick}
        rest = [c for c, k in zip(lst[r0:], have[r0:]) if k not in ins]
        new = (lst[:r0] + [p[2] for p in pick] + rest)[:25]
        assert new[:r0] == lst[:r0]
        changed += new != lst
        inserted_new += sum(p[0] == 999 for p in pick)
        moved_up += sum(p[0] != 999 for p in pick)
        out.append(';'.join(new))
    stats = {'molecules': len(L), 'edges': len(E), 'confident': len(conf), 'offered': len(offers), 'lists_changed': changed,
             'new_structures': inserted_new, 'moved_up': moved_up}
    return sub.assign(smiles=out), stats


def i1_run(work='/kaggle/working', inp='/kaggle/input'):
    t0 = _i1_time.time()
    sp = _i1_os.path.join(work, 'submission.csv')
    print('[i1] self-test:', i1_self_test(), 'products of quercetin', flush=True)
    tp = sorted(_i1_glob.glob(inp + '/**/test.parquet', recursive=True), key=lambda p: ('mass-spectra' not in p.lower(), len(p)))
    assert tp, 'test.parquet not found'
    te = _i1_pd.read_parquet(tp[0], columns=['molecule_id', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'])
    sub = _i1_pd.read_csv(sp, dtype=str, keep_default_na=False)
    ev = _i1_os.path.join(work, 'frozen_candidate_evidence.parquet')
    lib_max = (_i1_pd.read_parquet(ev, columns=['molecule_id', 'library_max']).assign(molecule_id=lambda d: d.molecule_id.astype(str))
               .groupby('molecule_id').library_max.max().to_dict()) if _i1_os.path.exists(ev) else {}
    new, stats = i1_apply(sub, te, lib_max)
    assert len(new) == len(sub) and list(new.molecule_id) == list(sub.molecule_id)
    _i1_shutil.copy(sp, _i1_os.path.join(work, 'submission_pre_i1.csv'))
    new.to_csv(sp + '.tmp', index=False)
    _i1_os.replace(sp + '.tmp', sp)
    stats['evidence_file'] = _i1_os.path.exists(ev)
    stats['seconds'] = round(_i1_time.time() - t0)
    _i1_json.dump(stats, open(_i1_os.path.join(work, 'i1_audit.json'), 'w'))
    print('[i1] linked-neighbour analogues:', stats, flush=True)
    return stats


_i1_root = str(globals().get('ROOT', '/kaggle/working'))
try:
    i1_run(_i1_root)
except Exception:
    _i1_tb.print_exc()
    _i1_pre = _i1_os.path.join(_i1_root, 'submission_pre_i1.csv')
    if _i1_os.path.exists(_i1_pre):
        _i1_shutil.copy(_i1_pre, _i1_os.path.join(_i1_root, 'submission.csv'))
    if not IS_RERUN:
        raise                                              # commit run: fail here, where we can see it
    print('[i1] FAILED -> the pipeline submission is kept', flush=True)
