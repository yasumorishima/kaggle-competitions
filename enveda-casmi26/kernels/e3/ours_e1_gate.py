# ===== Ours (8 Dec): E1 multi-spectrum adjudication, gated, after the neural rank-1 swap =====
# Public part: swx7ppj "CASMI26 E1 multispectrum adjudication 541" v1 (kernel 150323872, the author gives no further source):
# per-spectrum scores of sanpier's public v1 model, grouped by polarity / adduct / 10 eV collision-energy bin; in each group the
# median of score(rank 2) - score(rank 1); ranks 1 and 2 swap when >= 2 groups are valid and >= 2/3 of them favour rank 2.
# Here the public cell runs in diagnosis mode only (E1_MULTISPEC_ADJUDICATE = False: it writes e1_diag.json and never touches
# submission.csv). Our gate below then swaps ranks 1 and 2 only on lists that
#   - the public rule would swap (reason 'disabled' = gate passed),
#   - sanpier's neural rank-1 swap did not change (snapshot submission_pre_swap.csv, written by our cell before the swap),
#   - have library_max < 0.825 (the base's own library guard), and
#   - still carry the same two leaders as in the diagnosis,
# at most E1_CAP lists, the strongest agreement first (B-win fraction, then valid groups, then the median margin).
# Any error, or a session past E1_MAX_HOURS, keeps submission.csv byte for byte (the commit run raises instead).
import base64 as _e1b64, zlib as _e1zlib, json as _e1json, csv as _e1csv, time as _e1time, traceback as _e1tb
from pathlib import Path as _E1Path

E1_MULTISPEC_ADJUDICATE = False   # the public cell only diagnoses; our gate decides
E1_MIN_GROUPS = 2
E1_GROUP_WIN_FRAC = 2 / 3
E1_CAP = __E1_CAP__
E1_LIB_GUARD = 0.825
E1_MAX_HOURS = 8.2


def _e1_gate(work):
    from rdkit import Chem
    work = _E1Path(work)
    sub = work / 'submission.csv'
    raw = sub.read_bytes()
    with sub.open(encoding='utf-8', newline='') as h:
        reader = _e1csv.DictReader(h)
        fields = reader.fieldnames
        rows = list(reader)
    cur = {r['molecule_id']: r['smiles'] for r in rows}
    pre = {}
    snap = work / 'submission_pre_swap.csv'
    if snap.exists():
        with snap.open(encoding='utf-8', newline='') as h:
            pre = {r['molecule_id']: r['smiles'] for r in _e1csv.DictReader(h)}
    lib = {}
    pool = work / 'cand_pool_summary.csv'
    if pool.exists():
        with pool.open(encoding='utf-8', newline='') as h:
            for r in _e1csv.DictReader(h):
                try:
                    lib[r['molecule_id']] = float(r.get('library_max') or 'nan')
                except ValueError:
                    pass
    diag = _e1json.loads((work / 'e1_diag.json').read_text(encoding='utf-8'))

    def canon(s):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) and s.strip() else None
        return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True) if m is not None else None

    counts = dict(molecules=len(diag), would_swap=0, swap_touched=0, lib_guard=0, leader_mismatch=0,
                  no_snapshot=int(not snap.exists()), eligible=0, swapped=0)
    picks = []
    for d in diag:
        if d.get('reason') != 'disabled':
            continue
        counts['would_swap'] += 1
        mid = str(d['molecule_id'])
        if mid not in cur:
            counts['leader_mismatch'] += 1
            continue
        if not snap.exists() or pre.get(mid) != cur[mid]:
            counts['swap_touched'] += 1
            continue
        lm = lib.get(mid)
        if lm is not None and lm == lm and lm >= E1_LIB_GUARD:
            counts['lib_guard'] += 1
            continue
        toks = cur[mid].split(';')
        if len(toks) < 2 or canon(toks[0]) != d.get('top1_smiles') or canon(toks[1]) != d.get('top2_smiles'):
            counts['leader_mismatch'] += 1
            continue
        margins = [g['median_b_minus_a'] for g in d.get('groups', []) if g.get('winner') == 'B' and g.get('median_b_minus_a') is not None]
        margins.sort()
        med = margins[len(margins) // 2] if margins else 0.0
        picks.append(((d.get('b_win_fraction') or 0.0, d.get('n_valid_groups') or 0, med), mid))
    counts['eligible'] = len(picks)
    picks.sort(reverse=True)
    chosen = [mid for _, mid in picks[:E1_CAP]]
    for r in rows:
        if r['molecule_id'] in chosen:
            toks = r['smiles'].split(';')
            toks[0], toks[1] = toks[1], toks[0]
            r['smiles'] = ';'.join(toks)
    counts['swapped'] = len(chosen)
    if chosen:
        tmp = sub.with_suffix('.e1gate.tmp')
        with tmp.open('w', encoding='utf-8', newline='') as h:
            w = _e1csv.DictWriter(h, fieldnames=fields, lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
        with tmp.open(encoding='utf-8', newline='') as h:
            back = list(_e1csv.DictReader(h))
        assert len(back) == len(rows) and [b['molecule_id'] for b in back] == [r['molecule_id'] for r in rows]
        changed = sum(1 for b in back if b['smiles'] != cur[b['molecule_id']])
        assert changed == len(chosen), (changed, len(chosen))
        tmp.replace(sub)
    return counts, chosen, raw


_e1_t0 = _e1time.time()
_e1_sub = _E1Path('/kaggle/working/submission.csv')
_e1_raw = _e1_sub.read_bytes() if _e1_sub.exists() else None
_e1_h = (_e1time.time() - float(globals()['NB_T0'])) / 3600 if 'NB_T0' in globals() else 0.0
try:
    if _e1_h > E1_MAX_HOURS:
        print('[e1-audit]', _e1json.dumps(dict(status='skipped: session guard', hours=round(_e1_h, 2))), flush=True)
    else:
        exec(compile(_e1zlib.decompress(_e1b64.b64decode(_E1_PUBLIC_Z)).decode('utf-8'), 'e1_public_v1.py', 'exec'), globals())
        _e1_counts, _e1_chosen, _ = _e1_gate('/kaggle/working')
        print('[e1-audit]', _e1json.dumps(dict(status='written' if _e1_chosen else 'unchanged', cap=E1_CAP, live=bool(globals().get('IS_RERUN')),
              seconds=round(_e1time.time() - _e1_t0, 1), **_e1_counts, chosen=_e1_chosen)), flush=True)
except Exception as _e1_e:
    _e1tb.print_exc()
    if _e1_raw is not None:
        _e1_sub.write_bytes(_e1_raw)
    print('[e1-audit]', _e1json.dumps(dict(status='E1 FAILED -> submission.csv kept', error=repr(_e1_e)[:300])), flush=True)
    if not globals().get('IS_RERUN'):
        raise
