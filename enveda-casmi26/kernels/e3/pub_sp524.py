import json, math, os, time, shutil
from pathlib import Path
from functools import lru_cache
from collections import Counter
import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

SP524_MAX_QUERIES = 240
SP524_MAX_SECONDS = 1050
SP524_LIBRARY_GATE = 0.825
_SP_ADDUCTS = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218,
               '[M+NH4]+': 18.033823, '[M+K]+': 38.963158, '[M-H2O+H]+': -17.003289,
               '[M+HCOO]-': 44.998201, '[M+CH2O2-H]-': 44.998201, '[M+CHO2]-': 44.998201,
               '[M+Cl]-': 34.969402, '[M+CH3COO]-': 59.013851}
_SP_TAUT = rdMolStandardize.TautomerEnumerator()

@lru_cache(maxsize=60000)
def _sp524_ident(s):
    try:
        m = Chem.MolFromSmiles(s)
        if m is None:
            return '', '', math.nan
        f = rdMolDescriptors.CalcMolFormula(m)
        mass = rdMolDescriptors.CalcExactMolWt(m)
        Chem.RemoveStereochemistry(m)
        k = Chem.MolToInchiKey(_SP_TAUT.Canonicalize(m))[:14]
        return k, f, mass
    except Exception:
        return '', '', math.nan


def _sp524_float(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _sp524_list(s):
    return [t.strip() for t in s.split(';') if t.strip()][:25]


def _sp524_neutral(test):
    q = test[['molecule_id', 'adduct', 'precursor_mz']].copy()
    q['nm'] = pd.to_numeric(q.precursor_mz, errors='coerce') - q.adduct.map(_SP_ADDUCTS)
    q = q[np.isfinite(q.nm) & (q.nm > 50)]
    out = {}
    for mid, g in q.groupby('molecule_id', sort=False):
        x = g.nm.to_numpy(float)
        med = float(np.median(x))
        if np.max(np.abs(x - med)) / med * 1e6 <= 18:
            out[str(mid)] = med
    return out


def _sp524_select(lst, a, v, nm):
    if len(lst) < 3 or not nm or not math.isfinite(nm):
        return []
    base = [_sp524_ident(s) for s in lst]
    if not base[0][0] or not base[1][0]:
        return []
    positions = {}
    for i, (k, _, _) in enumerate(base):
        if k:
            positions.setdefault(k, i)
    leadkeys = {x[0] for x in base[:3]}
    ar = {}
    a = a if isinstance(a, dict) else {}
    v = v if isinstance(v, dict) else {}
    direct = _sp524_float(a.get('direct'))
    if direct is not None and direct < 0.80:
        pairs = [(str(k), _sp524_float(p)) for k, p in (a.get('cands') or {}).items()]
        pairs = sorted([(k, p) for k, p in pairs if p is not None], key=lambda x: -x[1])
        for i, (k, p) in enumerate(pairs[:5]):
            if p >= -0.5:
                ar[k] = (i, p, a.get('smiles', {}).get(k), pairs[0][1] - pairs[min(1, len(pairs)-1)][1])
    vr = {}
    ss = v.get('smiles') or []
    kk = v.get('keys') or []
    fz = v.get('fz') or []
    vs = v.get('s') or []
    mu, sd = _sp524_float(v.get('fz_mean')), _sp524_float(v.get('fz_sd'))
    tmap = dict(zip(v.get('tower_keys') or [], v.get('tower_fz') or []))
    tvals = [_sp524_float(tmap.get(k)) for k, _, _ in base[:5]]
    tvals = [x for x in tvals if x is not None]
    anchor = max(tvals) if tvals else None
    if mu is not None and sd is not None and sd > 0 and anchor is not None:
        for i, (k, s, f, sc) in enumerate(zip(kk[:5], ss[:5], fz[:5], vs[:5])):
            f, sc = _sp524_float(f), _sp524_float(sc)
            if f is not None and sc is not None and (f-anchor)/sd >= -0.30:
                vr[str(k)] = (i, (f-anchor)/sd, s, sc)
    out = []
    for k in sorted(set(ar) | set(vr)):
        if k in leadkeys:
            continue
        aa, vv = ar.get(k), vr.get(k)
        both = aa is not None and vv is not None
        if not both:
            if aa is not None and not (aa[0] == 0 and aa[1] >= 0.0 and aa[3] >= 0.30):
                continue
            if vv is not None and not (vv[0] == 0 and vv[1] >= 0.35):
                continue
        s = lst[positions[k]] if k in positions else (vv[2] if vv is not None else aa[2])
        if not isinstance(s, str) or not s or ';' in s:
            continue
        ck, formula, mass = _sp524_ident(s)
        if ck != k or not formula or not math.isfinite(mass) or abs((mass-nm)/nm*1e6 + 1.5) > 8.0:
            continue
        refs = []
        seen = set()
        for j, (bk, bf, _) in enumerate(base[:8]):
            if bf == formula and bk and bk != k and bk not in seen:
                refs.append(lst[j]); seen.add(bk)
        if len(refs) < 2 or not (base[0][1] == formula or base[1][1] == formula):
            continue
        priority = (3.0 if both else 0.0) + (1.0/(1+aa[0]) if aa is not None else 0.0) + (1.0/(1+vv[0]) if vv is not None else 0.0)
        out.append(dict(smiles=s, key=k, formula=formula, refs=refs[:4], both=both,
                        priority=priority, same_lead=base[0][1] == formula,
                        old_rank=positions.get(k, 25)+1))
    return sorted(out, key=lambda x: (-x['priority'], x['old_rank'], x['key']))[:3]


def _sp524_decide(lst, candidates, ice, gl):
    if not isinstance(ice, dict) or not isinstance(gl, dict):
        return lst, None
    proposals = []
    for c in candidates:
        s, refs = c['smiles'], c['refs']
        x, y = _sp524_float(ice.get(s)), _sp524_float(gl.get(s))
        ix = [_sp524_float(ice.get(t)) for t in refs]
        gy = [_sp524_float(gl.get(t)) for t in refs]
        if x is None or y is None or any(t is None for t in ix+gy):
            continue
        if min(x, y) < 0.25:
            continue
        dx, dy = x-max(ix), y-max(gy)
        gate = 0.045 if c['both'] else 0.085
        if min(dx, dy) < gate:
            continue
        rank = 3 if c['both'] else 5
        if c['both'] and c['same_lead'] and min(dx, dy) >= 0.10:
            rank = 2
        if not c['same_lead']:
            rank = max(rank, 4)
        if c['old_rank'] <= rank:
            continue
        proposals.append((min(dx, dy)+0.02*c['both'], rank, c, dx, dy))
    if not proposals:
        return lst, None
    _, rank, c, dx, dy = max(proposals, key=lambda t: (t[0], -t[1], t[2]['priority']))
    result = []
    seen = set()
    for s in lst:
        k = _sp524_ident(s)[0]
        if k == c['key'] or (k and k in seen):
            continue
        result.append(s)
        if k:
            seen.add(k)
    result.insert(min(rank-1, len(result)), c['smiles'])
    result = result[:25]
    if not result or result[0] != lst[0] or any(not _sp524_ident(s)[0] for s in result):
        return lst, None
    return result, dict(new_smiles=c['smiles'], new_rank=result.index(c['smiles'])+1,
                        old_rank=c['old_rank'], consensus=c['both'], ice_margin=dx, glacier_margin=dy)


def _sp524_run(work, comp):
    work, comp = Path(work), Path(comp)
    subpath = work/'submission.csv'
    control = work/'submission_0524_control.csv'
    sub = pd.read_csv(subpath, dtype=str, keep_default_na=False)
    sample = pd.read_csv(comp/'sample_submission.csv', dtype=str)
    assert list(sub.columns) == ['molecule_id', 'smiles'] and sub.molecule_id.is_unique
    assert set(sub.molecule_id) == set(sample.molecule_id)
    assert all(1 <= len(s.split(';')) <= 25 and all(s.split(';')) for s in sub.smiles)
    shutil.copyfile(subpath, control)
    counts = Counter()
    t0 = time.time()
    report = dict(status='not run', rdkit=rdBase.rdkitVersion)
    audit = []
    try:
        if rdBase.rdkitVersion != '2026.03.3':
            report['status'] = 'metric RDKit version mismatch; control preserved'
            return
        if not all((work/p).is_file() for p in ('analog_cands.json', 'vt_lists.json', 'frozen_candidate_evidence.parquet')):
            report['status'] = 'missing candidate evidence; control preserved'
            return
        if not all(x in globals() for x in ('_ice_fuse', '_gl_fuse', '_ice_pkg', '_gl_pkg', '_FW_SITE', '_fw_left')):
            report['status'] = 'simulator interfaces unavailable; control preserved'
            return
        deadline = min(t0+SP524_MAX_SECONDS, t0+_fw_left()-60)
        if deadline-t0 < 300:
            report['status'] = 'session guard; control preserved'
            return
        test = pd.read_parquet(comp/'test.parquet')
        masses = _sp524_neutral(test)
        weak = _weak_group(str(work), lib_tau=SP524_LIBRARY_GATE)
        a = json.loads((work/'analog_cands.json').read_text())
        v = json.loads((work/'vt_lists.json').read_text())
        plans = {}
        for row in sub.itertuples(index=False):
            if time.time() > min(deadline-280, t0+100):
                counts['planning_guard'] += 1
                break
            m = str(row.molecule_id)
            if m not in weak or m not in masses:
                continue
            counts['weak_mass_eligible'] += 1
            candidates = _sp524_select(_sp524_list(row.smiles), a.get(m), v.get(m), masses[m])
            if candidates:
                plans[m] = candidates
        selected = sorted(plans, key=lambda m: (-max(c['priority'] for c in plans[m]), m))[:SP524_MAX_QUERIES]
        plans = {m: plans[m] for m in selected}
        counts['planned'] = len(plans)
        if not plans:
            report['status'] = 'no qualified challengers; control preserved'
            return
        pool = {m: list(dict.fromkeys(s for c in cs for s in [c['smiles'], *c['refs']])) for m, cs in plans.items()}
        queries = test[test.molecule_id.astype(str).isin(plans)]
        items = _ice_fuse.build_ice_input(queries, pool, covered_only=True)
        if not items:
            report['status'] = 'no simulator-covered spectra; control preserved'
            return
        glitems = items
        if globals().get('ICEGL_GL_POLICY', 'AS355') != 'AS355':
            allitems = _ice_fuse.build_ice_input(queries, pool, covered_only=False)
            glitems, _ = _fw_gl_items(items, allitems, ICEGL_GL_POLICY)
        import torch
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        left = deadline-time.time()
        b = min(420., (left-140.)/2.)
        if b < 90:
            report['status'] = 'session guard after planning; control preserved'
            return
        ice = _ice_fuse.run_ice(_ice_pkg, items, workdir=str(work/'sp524_ice_work'), device=dev,
                               budget_s=b, site=_FW_SITE, grace_s=30.)
        left = deadline-time.time()
        b = min(420., left-70.)
        if b < 90:
            report['status'] = 'session guard before GLACIER; control preserved'
            return
        gl = _gl_fuse.run_gl(_gl_pkg, glitems, workdir=str(work/'sp524_gl_work'), device=dev,
                            budget_s=b, site=_FW_SITE, wheels=os.path.join(_ice_pkg, 'wheels'), grace_s=30.)
        if not isinstance(ice, dict) or not isinstance(gl, dict):
            report['status'] = 'simulator returned incomplete evidence; control preserved'
            return
        counts['ice_molecules'] = len(ice)
        counts['glacier_molecules'] = len(gl)
        result = sub.copy()
        for i, row in enumerate(sub.itertuples(index=False)):
            if time.time() > deadline:
                counts['application_guard'] += 1
                break
            m = str(row.molecule_id)
            if m not in plans:
                continue
            old = _sp524_list(row.smiles)
            new, event = _sp524_decide(old, plans[m], ice.get(m), gl.get(m))
            if event:
                assert new[0] == old[0] and 1 <= len(new) <= 25
                result.at[i,'smiles'] = ';'.join(new)
                audit.append(dict(molecule_id=m, **event))
        assert result.molecule_id.equals(sub.molecule_id)
        assert all(x.split(';')[0] == y.split(';')[0] for x,y in zip(result.smiles,sub.smiles))
        assert all(1 <= len(s.split(';')) <= 25 and all(s.split(';')) for s in result.smiles)
        tmp = work/'submission.sp524.tmp.csv'
        result.to_csv(tmp,index=False)
        assert pd.read_csv(tmp,dtype=str,keep_default_na=False).equals(result)
        os.replace(tmp,subpath)
        report['status'] = 'applied' if audit else 'no verified promotion; control preserved'
    except Exception as e:
        report['status'] = f'optional stage failed; control preserved: {type(e).__name__}: {e}'
        shutil.copyfile(control,subpath)
        audit.clear()
    finally:
        pd.DataFrame(audit,columns=['molecule_id','new_smiles','new_rank','old_rank','consensus','ice_margin','glacier_margin']).to_csv(work/'parallax_0524_audit.csv',index=False)
        report.update(counts=dict(counts),changed=len(audit),seconds=round(time.time()-t0,2))
        (work/'parallax_0524_report.json').write_text(json.dumps(report,indent=2))
        print('[spectral-parallax]',json.dumps(report),flush=True)

_sp524_run(ROOT, COMP)
