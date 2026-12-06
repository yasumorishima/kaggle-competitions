# NEW: Forward consensus leader correction (FCLC)
import json, os, math, shutil
from collections import Counter
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

FCLC_MIN_GAP = 0.02
FCLC_MIN_REL_GAP = 0.15
FCLC_LIB_MAX = 0.75
FCLC_MAX_RANK = 3
FCLC_REQUIRE_ENGINE1 = True

@lru_cache(maxsize=30000)
def fclc_identity(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return '', '', '', ''
    key = Chem.MolToInchiKey(m)[:14]
    tkey = Chem.MolToInchiKey(rdMolStandardize.TautomerEnumerator().Canonicalize(m))[:14]
    return key, tkey, Chem.MolToSmiles(m), rdMolDescriptors.CalcMolFormula(m)

def fclc_score(scores, s):
    if not isinstance(scores, dict):
        return None
    k, tk, cs, _ = fclc_identity(s)
    for key in (s, cs, k, tk):
        if key and key in scores:
            try:
                v = float(scores[key])
                # Only accept scalar, cosine-like scores; unknown formats abstain.
                if math.isfinite(v) and 0 <= v <= 1:
                    return v
            except (TypeError, ValueError):
                pass
    return None

def fclc_choose(cands, ice, gl, evidence, audit):
    if len(cands) < 2 or evidence.empty:
        return 0
    if 'library_max' not in evidence or 'metric_key' not in evidence:
        return 0
    lib = pd.to_numeric(evidence.library_max, errors='coerce').max()
    if not np.isfinite(lib) or lib >= FCLC_LIB_MAX:
        audit['library_protected_or_unknown'] += 1
        return 0
    ids = [fclc_identity(s) for s in cands]
    if not ids[0][3]:
        return 0
    group = [i for i, v in enumerate(ids) if v[3] == ids[0][3]]
    if len(group) < 2:
        return 0
    # Do not confuse multiple representations of the same skeleton.
    if len({ids[i][1] for i in group}) != len(group):
        audit['ambiguous_tautomers'] += 1
        return 0
    a = {i: fclc_score(ice, cands[i]) for i in group}
    b = {i: fclc_score(gl, cands[i]) for i in group}
    if any(a[i] is None or b[i] is None for i in group):
        audit['incomplete_forward_group'] += 1
        return 0
    audit['fully_scored_groups'] += 1
    ia = max(group, key=a.get)
    ib = max(group, key=b.get)
    if ia != ib or ia == 0 or ia >= FCLC_MAX_RANK:
        audit['no_top3_consensus'] += 1
        return 0
    j = ia
    for scores in (a, b):
        runner_up = max(scores[i] for i in group if i != j)
        gap = scores[j] - runner_up
        if gap < FCLC_MIN_GAP or gap < FCLC_MIN_REL_GAP * max(scores[j], 1e-8):
            audit['weak_forward_margin'] += 1
            return 0
    if FCLC_REQUIRE_ENGINE1:
        if 'main_rank' not in evidence:
            return 0
        ranks = pd.to_numeric(evidence.main_rank, errors='coerce')
        support = evidence.metric_key.astype(str).isin(ids[j][:2]) & ranks.eq(1)
        if not support.any():
            audit['no_engine1_support'] += 1
            return 0
    return j

def run_fclc():
    root = Path('/kaggle/working')
    path = root / 'submission.csv'
    evpath = root / 'frozen_candidate_evidence.parquet'
    if globals().get('_FW', {}).get('status') != 'written':
        print('[FCLC] SKIPPED: forward stage did not write results')
        return
    ice, gl = globals().get('_ice_out', {}), globals().get('_gl_out', {})
    if not ice or not gl or not evpath.is_file():
        print('[FCLC] SKIPPED: missing forward scores or evidence')
        return
    ev = pd.read_parquet(evpath)
    needed = {'molecule_id', 'metric_key', 'library_max', 'main_rank'}
    if not needed.issubset(ev.columns):
        raise ValueError(f'Missing evidence columns: {needed-set(ev.columns)}')
    maps = {str(k): g for k, g in ev.groupby('molecule_id', sort=False)}
    sub = pd.read_csv(path, dtype=str, keep_default_na=False)
    col = 'smiles' if 'smiles' in sub else 'predicted_smiles'
    result = sub.copy()
    audit = Counter(total=len(sub), promoted=0, fully_scored_groups=0)
    changes = []
    for i, (mid, raw) in enumerate(zip(sub.molecule_id, sub[col])):
        sep = ';' if ';' in raw else ' '
        cands = [s for s in raw.split(sep) if s]
        if mid not in maps or mid not in ice or mid not in gl:
            audit['missing_molecule_evidence'] += 1
            continue
        j = fclc_choose(cands, ice[mid], gl[mid], maps[mid], audit)
        if j:
            out = [cands[j]] + cands[:j] + cands[j+1:]
            assert Counter(out) == Counter(cands) and len(out) <= 25
            result.at[i, col] = sep.join(out)
            audit['promoted'] += 1
            changes.append({'molecule_id': mid, 'from_rank': j+1})
    assert result.molecule_id.tolist() == sub.molecule_id.tolist()
    assert result.columns.tolist() == sub.columns.tolist()
    print('[FCLC]', json.dumps(dict(audit)), flush=True)
    (root / 'fclc_audit.json').write_text(json.dumps({'counts': dict(audit), 'changes': changes}, indent=2))
    if not audit['fully_scored_groups']:
        print('[FCLC] WARNING: no usable forward score groups; inspect score format')
        for name, data in [('ICE', ice), ('GL', gl)]:
            example = next((v for v in data.values() if isinstance(v, dict) and v), {})
            print(name, 'example keys/types:', [(str(k)[:80], type(v).__name__) for k,v in list(example.items())[:3]])
    if audit['promoted']:
        tmp = root / 'submission_fclc.tmp'
        result.to_csv(tmp, index=False)
        assert pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(result)
        shutil.copy2(path, root / 'submission_before_fclc.csv')
        os.replace(tmp, path)
    print('[FCLC] Final output:', path)

run_fclc()
