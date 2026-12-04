# NEW: Analog candidate rescue (ACR) — before ICEBERG / GLACIER
import json, math, os, importlib.util, shutil
from pathlib import Path
from collections import Counter
from functools import lru_cache
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

ACR_DIRECT_MAX = 0.80  # original Analog direct-match protection
ACR_MIN_PRED = -1.0   # original VT agreement score floor; heuristic here
ACR_MAX_PPM = 8.0     # baseline MASS_FULL scale
ACR_SLOT = 4          # experimental 1-based insertion position
ACR_TOP_K = 3         # search only among top three generated analogs

def acr_select(lst, info, neutral, identify):
    if not lst or not math.isfinite(neutral) or neutral <= 0:
        return lst, 'missing_mass', None
    direct = float(info.get('direct', float('nan')))
    if not math.isfinite(direct) or direct >= ACR_DIRECT_MAX:
        return lst, 'direct_protected', None
    existing = {identify(s)[0] for s in lst}
    candidates = info.get('structures', [])
    if not candidates:
        return lst, 'no_structures', None
    scores = info.get('cands', {})
    # Compare on the same ranker scale where existing candidates overlap.
    overlap = [float(scores[k]) for k in existing if k in scores and math.isfinite(float(scores[k]))]
    floor = max([ACR_MIN_PRED] + overlap)
    for c in candidates[:ACR_TOP_K]:
        pred = float(c['pred'])
        if not math.isfinite(pred) or pred < floor:
            continue
        k, mass = identify(c['smiles'])
        if not k or k in existing or not math.isfinite(mass):
            continue
        ppm = abs(mass-neutral)/neutral*1e6
        if ppm > ACR_MAX_PPM:
            continue
        out = list(lst)
        # Prefer replacing a duplicate connectivity in the tail, if any.
        seen = set()
        duplicate = []
        for i,s in enumerate(out):
            sk = identify(s)[0]
            if sk and sk in seen and i >= ACR_SLOT-1:
                duplicate.append(i)
            seen.add(sk)
        if len(out) >= 25 and duplicate:
            out.pop(duplicate[-1])
        out.insert(min(ACR_SLOT-1,len(out)), c['smiles'])
        out = out[:25]
        assert out[0] == lst[0] and len(out)<=25
        return out, 'inserted', dict(smiles=c['smiles'], key=k, pred=pred, ppm=ppm,
                                    removed=[s for s in lst if s not in out])
    return lst, 'no_qualified_novel_candidate', None

def acr_run():
    work=Path('/kaggle/working'); path=work/'submission.csv'
    data=json.loads((work/'analog_cands.json').read_text())
    if data and not any('structures' in v for v in data.values()):
        raise RuntimeError('Analog cell not patched: structures missing')
    chem_file, = Path('/kaggle/input').rglob('casmi26-v4b-models/code/casmi/chem.py')
    spec=importlib.util.spec_from_file_location('acr_mass_conversion',str(chem_file))
    cm=importlib.util.module_from_spec(spec); spec.loader.exec_module(cm)
    spectra=pd.read_parquet(Path(COMP)/'test.parquet',columns=['molecule_id','adduct','precursor_mz'])
    spectra['neutral']=cm.neutral_mass(spectra.precursor_mz,spectra.adduct)
    masses=spectra.groupby('molecule_id').neutral.median().dropna().to_dict()
    @lru_cache(maxsize=100000)
    def identify(s):
        m=Chem.MolFromSmiles(s)
        if m is None: return '',float('nan')
        return Chem.MolToInchiKey(m)[:14],rdMolDescriptors.CalcExactMolWt(m)
    sub=pd.read_csv(path,dtype=str,keep_default_na=False)
    out=sub.copy(); audit=Counter(); changes=[]
    for i,row in enumerate(sub.itertuples(index=False)):
        mid=str(row.molecule_id); lst=[s for s in row.smiles.split(';') if s]
        if mid not in data:
            audit['missing_analog']+=1; continue
        new,reason,detail=acr_select(lst,data[mid],float(masses.get(mid,float('nan'))),identify)
        audit[reason]+=1
        if detail is not None:
            out.at[i,'smiles']=';'.join(new); changes.append(dict(molecule_id=mid,**detail))
    assert out.molecule_id.equals(sub.molecule_id)
    assert sum(audit.values())==len(sub)
    assert int((out.smiles!=sub.smiles).sum())==audit['inserted']
    shutil.copyfile(path,work/'submission_pre_acr.csv')
    tmp=work/'submission.acr.tmp.csv'; out.to_csv(tmp,index=False)
    assert pd.read_csv(tmp,dtype=str,keep_default_na=False).equals(out)
    os.replace(tmp,path)
    report=dict(run='hidden' if globals().get('IS_RERUN') else 'commit',total=len(sub),counts=dict(audit),changes=changes)
    (work/'acr_audit.json').write_text(json.dumps(report,indent=2))
    print('[ACR]',report['run'],dict(audit),flush=True)

acr_run()
