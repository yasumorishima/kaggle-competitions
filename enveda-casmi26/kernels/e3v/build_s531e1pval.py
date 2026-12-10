"""Validation kernel (no submission): what the E1 gate (ours_e1_gate.py on s531) and sanpier's neural rank-1 swap do on
held-out molecules with known answers, measured with the real s531 + E1 pipeline (the notebook of e3s531e1-1).

    python build_s531e1pval.py SRC.ipynb [NAME] [nnp=175] [no=175] [seed=0] [meta=SRC_META.json]

SRC is the notebook written by
    ../e3/build.py s531e1-1 base=p477 outer=s531 ownco=1 lfrag=1 onp=1 e1=15
(e3s531e1-1, committed as ../e3/main.ipynb at a9a266b; read it from git, the live file is rewritten by every build).
Writes ./NAME/main.ipynb and kernel-metadata.json (default NAME s531e1pval -> kernel yasunorim/casmi26-s531e1-pval, GPU T4,
private, internet off).

Same harness as build_z527pval.py (12-07 P measurement; same 350 queries for the same seed): the e180v redirect, train.parquet
redirected to a hold-out copy without the queries' timsTOF rows, edits F1 F2 R1 R2 O1 O2 taken from that script unchanged.
Differences:
  O3  new cell between sanpier's swap cell and the E1 cell: val_pre_swap.csv (the e1 snapshot), val_post_swap.csv,
      the pipeline's _weak_group(), library_max (frozen evidence and cand_pool_summary.csv, the gate's own source)
  O4  new cell right after the E1 cell: val_post_e1.csv (live, cap 15); the gate replayed by its own _e1_gate() on copies of
      its inputs at caps 0 / 5 / 10 / 15 / 25 / unlimited (cap 15 checked against the live file), plus the public rule
      without our filters; truth ranks -> val_e1.csv, val_e1_summary.json (per arm: changed, made correct, broken,
      top-1 net, MRR and paired bootstrap; the swap arm = post_swap vs pre_swap)
  O5  markdown: our header replaces cell 0 and the two long upstream markdown cells (1, 2) are shortened to a link line
      (size: SaveKernel refuses >= 1 MB); harness code cells are stored zlib + base64 and exec'd in the notebook globals
Every other cell is byte-identical to SRC (checked at the end and written to build_check.json).
"""
import ast
import base64
import gzip
import hashlib
import json
import os
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
E3 = os.path.join(HERE, "..", "e3")
pos = [a for a in sys.argv[1:] if "=" not in a]
src = pos[0]
name = pos[1] if len(pos) > 1 else "s531e1pval"
_arg = lambda k, d, f=int: next((f(a.split("=", 1)[1]) for a in sys.argv[1:] if a.startswith(k + "=")), d)  # noqa: E731
NNP, NO, SEED = _arg("nnp", 175), _arg("no", 175), _arg("seed", 0)
META = _arg("meta", os.path.join(os.path.dirname(os.path.abspath(src)), "kernel-metadata.json"), str)

raw_src = open(src, encoding="utf-8").read()
nb = json.loads(raw_src)
orig = json.loads(raw_src)
cells = nb["cells"]
S = lambda c: "".join(c["source"]) if isinstance(c["source"], list) else c["source"]  # noqa: E731


def code_cell(s):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s}


def packed(tag, body):
    """A harness code cell stored zlib + base64, exec'd in the notebook globals (keeps the notebook < 1 MB)."""
    z = base64.b64encode(zlib.compress(body.encode("utf-8"), 9)).decode("ascii")
    return (f"# ==== ours (yasunorim, e3v/build_s531e1pval.py): harness cell {tag}, VALIDATION RUN (source in that script) ====\n"
            f"import zlib as _hz, base64 as _hb\n"
            f"exec(compile(_hz.decompress(_hb.b64decode('{z}')).decode('utf-8'), 'pval_{tag}', 'exec'), globals())\n")


def one(pred, what):
    hits = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and pred(S(c))]
    assert len(hits) == 1, (what, hits)
    return hits[0]


# ---------------------------------------------------------------- 0. SRC must be s531 + E1 gate (cap 15)
i_e1 = one(lambda s: s.startswith("_E1_PUBLIC_Z = '"), "E1 cell")
assert "# ===== Ours (8 Dec): E1 multi-spectrum adjudication, gated" in S(cells[i_e1]) and "\nE1_CAP = 15\n" in S(cells[i_e1])
assert S(cells[i_e1 - 1]).startswith("# ===== ours (7 Dec, real attempt from council branch C2, arm a): NEURAL RANK-1 SWAP"), "swap not right before E1"
assert S(cells[i_e1 - 2]).startswith("# ours (8 Dec): snapshot of the answer lists right before sanpier's neural rank-1 swap"), "e1 snapshot"
assert "def _weak_group(work='/kaggle/working', lib_tau=0.825):" in "".join(S(c) for c in cells)
assert "Neural Rank-1 Swap" in S(cells[0]) and cells[1]["cell_type"] == cells[2]["cell_type"] == "markdown"
i_ml = i_e1   # the anchor name used by the shared sections below

# ---------------------------------------------------------------- 1. frozen pipeline (inside FROZEN_B64)
i8 = one(lambda s: "FROZEN_B64 = '" in s, "frozen payload")
s8 = S(cells[i8])
ob = s8.split("FROZEN_B64 = '", 1)[1].split("'", 1)[0]
osha = s8.split("FROZEN_SHA256 = '", 1)[1].split("'", 1)[0]
fz_bytes = gzip.decompress(base64.b64decode(ob))
assert hashlib.sha256(fz_bytes).hexdigest() == osha
fz = json.loads(fz_bytes)
fc_ = fz["cells"]
FROZEN_EDITS = []


def fswap(pred, old, new, n=1, tag=""):
    hits = [c for c in fc_ if c["cell_type"] == "code" and pred(S(c))]
    assert len(hits) == 1, ("frozen cell", old[:60], len(hits))
    s = S(hits[0])
    assert s.count(old) == n, ("frozen anchor", old[:80], s.count(old))
    hits[0]["source"] = s.replace(old, new)
    FROZEN_EDITS.append(tag)


fswap(lambda s: "def _e004_preflight(scope)" in s,
      "    assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}'}\n",
      "    # ours (pval, as e180v): path assert dropped, COMP is the fake test dir /tmp/pval\n", tag="F1")
fswap(lambda s: "COMP = os.path.dirname(find('test.parquet'))" in s,
      "COMP = os.path.dirname(find('test.parquet'))",
      "import e180v_redirect as _e180v; _e180v.install(heavy=True)   # ours (pval, as e180v)\n"
      "COMP = os.path.dirname(find('test.parquet'))\n"
      "print('PVAL frozen COMP', COMP, flush=True)", tag="F2")
nfz = json.dumps(fz, separators=(",", ":")).encode("utf-8")
s8 = s8.replace(ob, base64.b64encode(gzip.compress(nfz, 9, mtime=0)).decode("ascii")).replace(osha, hashlib.sha256(nfz).hexdigest())
cells[i8]["source"] = s8
assert "FROZEN.write_bytes(__import__('gzip').decompress(base64.b64decode(FROZEN_B64)))" in "".join(S(c) for c in cells)

# ---------------------------------------------------------------- 2. redirect module + sitecustomize from build_e180v.py
_tree = ast.parse(open(os.path.join(HERE, "build_e180v.py"), encoding="utf-8").read())
_lit = {t.id: n.value.value for n in _tree.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
        for t in n.targets if isinstance(t, ast.Name)}
REDIRECT, SITE = _lit["REDIRECT"], _lit["SITE"]


def redit(s, old, new):
    assert s.count(old) == 1, ("redirect anchor", old)
    return s.replace(old, new)


# R1: train.parquet too
REDIRECT = redit(REDIRECT, r"(test\.parquet|sample_submission\.csv)$", r"(test\.parquet|train\.parquet|sample_submission\.csv)$")
REDIRECT = redit(REDIRECT, "('test.parquet' not in s and 'sample_submission' not in s.lower())",
                 "('test.parquet' not in s and 'train.parquet' not in s and 'sample_submission' not in s.lower())")
REDIRECT = redit(REDIRECT, "new = os.path.join(_FAKE, 'test.parquet' if m.group(1).lower() == 'test.parquet' else 'sample_submission.csv')",
                 "new = os.path.join(_FAKE, m.group(1).lower())   # ours (pval): test / train / sample_submission")
# R2: hit log
REDIRECT = redit(REDIRECT, "    HITS[m.group(1)] = HITS.get(m.group(1), 0) + 1\n",
                 "    HITS[m.group(1)] = HITS.get(m.group(1), 0) + 1\n"
                 "    try:   # ours (pval): one line per redirected open (pid, file)\n"
                 "        if os.environ.get('E180V_HITLOG'):\n"
                 "            with io.open(os.environ['E180V_HITLOG'], 'a') as _hl:\n"
                 "                _hl.write(f'{os.getpid()} {m.group(1).lower()}\\n')\n"
                 "    except Exception:\n"
                 "        pass\n")
REDIRECT = redit(REDIRECT, "import os, re\n", "import os, re, io\n")
# io.open is wrapped by install(); the log line goes through the wrapper with a path that never matches _RX (no loop)

# ---------------------------------------------------------------- 3. O1: setup cell
CORE = open(os.path.join(HERE, "pval_core.py"), encoding="utf-8").read()
SETUP = (r'''# ==== ours (yasunorim, e3v/build_s531e1pval.py, harness of build_z527pval.py): VALIDATION RUN, never a submission ====
# Query set = "present" molecules: train structures with timsTOF spectra AND spectra on another instrument (positive
# test adducts), __NNP__ enveda-np-examples (NP) + __NO__ enveda-180 (O) structures, seed __SEED__, <= 3 timsTOF spectra each.
# Hold-out (structure x instrument): every timsTOF row of a query structure leaves train.parquet; the copy in /tmp/pval
# is what every cell and child process reads as train.parquet (redirect below). Truth -> /kaggle/working/val_truth.csv.
PVAL = dict(N_NP=__NNP__, N_O=__NO__, SEED=__SEED__)
''' + CORE + r'''
# ---- driver (ours, pval)
import os, sys, glob, json, time, hashlib as _pvh
import pyarrow as pa, pyarrow.parquet as pq
_t0 = time.time()
_FD = '/tmp/pval'
os.makedirs(_FD, exist_ok=True)
_comp = next(p for p in ('/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra',
                         '/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra',
                         '/kaggle/input/enveda-casmi26-molecule-id-mass-spectra') if os.path.isfile(os.path.join(p, 'train.parquet')))
_real = pq.read_schema(os.path.join(_comp, 'test.parquet'))
_meta = pq.read_table(os.path.join(_comp, 'train.parquet'), columns=PVAL_META_COLS).to_pandas()
_st, _qrows = pval_select(_meta, PVAL['N_NP'], PVAL['N_O'], PVAL['SEED'])
_held = set(_st.ik14)
_nrows_full = len(_meta)
del _meta
_qt, _cnt = pval_write_filtered(os.path.join(_comp, 'train.parquet'), os.path.join(_FD, 'train.parquet'), _held, _qrows)
_aud = pval_audit(os.path.join(_FD, 'train.parquet'), _held, _st)
_qd = _qt.to_pandas()
del _qt
_ids = {k: f'm_p{i:04d}' for i, k in enumerate(sorted(_held))}
_qd = _qd.assign(molecule_id=_qd.inchikey14.map(_ids)).sort_values(['molecule_id', 'adduct', 'precursor_mz'], kind='stable').reset_index(drop=True)
_qd['spectrum_id'] = [f's_p{j:05d}' for j in range(len(_qd))]
_tb = pa.Table.from_pandas(_qd[list(_real.names)], preserve_index=False)
try:
    _tb = _tb.cast(_real)
except Exception as _e:
    print('PVAL schema cast failed (kept as built):', repr(_e), flush=True)
pq.write_table(_tb, os.path.join(_FD, 'test.parquet'))
pd.DataFrame({'molecule_id': sorted(_ids.values()), 'smiles': 'CCO'}).to_csv(os.path.join(_FD, 'sample_submission.csv'), index=False)
for _f in os.listdir(_comp):
    if _f not in ('test.parquet', 'train.parquet', 'sample_submission.csv') and not os.path.exists(os.path.join(_FD, _f)):
        os.symlink(os.path.join(_comp, _f), os.path.join(_FD, _f))
_qa = _qd.groupby('molecule_id').adduct.agg(lambda s: sorted(set(s)))
_tru = _qd.drop_duplicates('molecule_id')[['molecule_id', 'inchikey14', 'normalized_smiles', 'molecular_formula']].rename(
    columns={'inchikey14': 'ik14', 'normalized_smiles': 'smiles'}).merge(_st, on='ik14', how='left')
_tru['query_adducts'] = _tru.molecule_id.map(lambda m: '|'.join(_qa[m]))
_tru['n_query_spectra'] = _tru.molecule_id.map(_qd.groupby('molecule_id').size())
_tru['other_same_adduct'] = [bool(set(q.split('|')) & set(o.split('|'))) for q, o in zip(_tru.query_adducts, _tru.other_adducts)]
_tru.sort_values('molecule_id').to_csv('/kaggle/working/val_truth.csv', index=False)
_hold = dict(train_rows_full=_nrows_full, **_cnt, audit=_aud, molecules=len(_tru), spectra=len(_qd),
             sets=_tru.set.value_counts().to_dict(), query_adducts=_qd.adduct.value_counts().to_dict(),
             other_same_adduct=int(_tru.other_same_adduct.sum()), seconds=round(time.time() - _t0, 1), cfg=PVAL)
json.dump(_hold, open('/kaggle/working/val_holdout.json', 'w'), indent=1)
print('PVAL HOLDOUT', json.dumps(_hold), flush=True)
del _qd
# redirect module + sitecustomize for child processes (build_e180v.py's, edits R1 R2)
_SD = '/tmp/e180v_site'
os.makedirs(_SD, exist_ok=True)
open(os.path.join(_SD, 'e180v_redirect.py'), 'w').write(__REDIRECT__)
open(os.path.join(_SD, 'sitecustomize.py'), 'w').write(__SITE__)
os.environ['E180V_DIR'] = _FD
os.environ['E180V_HITLOG'] = '/kaggle/working/val_redirect_hits.log'
os.environ['PYTHONPATH'] = _SD + (os.pathsep + os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else '')
os.environ['KAGGLE_IS_COMPETITION_RERUN'] = '1'
os.environ['CASMI_TEST_PATH'] = os.path.join(_FD, 'test.parquet')
os.environ['CASMI_SAMPLE_PATH'] = os.path.join(_FD, 'sample_submission.csv')
sys.path.insert(0, _SD)
import e180v_redirect as _e180v
_e180v.install(heavy=True)
print('PVAL redirect on | glob train.parquet ->', sorted(glob.glob('/kaggle/input/**/train.parquet', recursive=True), key=len)[:2],
      '| test ->', sorted(glob.glob('/kaggle/input/**/test.parquet', recursive=True), key=len)[:1], flush=True)
assert pq.ParquetFile(os.path.join(_comp, 'train.parquet')).metadata.num_rows == _cnt['rows_out'], 'redirect of train.parquet is not active'


# stage snapshots: after any cell that changed submission.csv (IPython hook; no cell inserted into the pipeline)
def _pval_snap(result=None, _st={'h': None, 'k': 0}):
    try:
        _p = '/kaggle/working/submission.csv'
        if not os.path.isfile(_p):
            return
        with open(_p, 'rb') as _fh:
            _h = _pvh.md5(_fh.read()).hexdigest()
        if _h != _st['h']:
            _st['h'] = _h
            _st['k'] += 1
            os.makedirs('/kaggle/working/val_snap', exist_ok=True)
            _ec = ((getattr(getattr(result, 'info', None), 'raw_cell', '') or ' ')[:60].splitlines() or [''])[0]
            _dst = f"/kaggle/working/val_snap/st{_st['k']:02d}_ec{getattr(result, 'execution_count', 0) or 0}.csv"
            import shutil as _psh
            _psh.copy(_p, _dst)
            print('PVAL snapshot', _dst, '|', _ec, flush=True)
    except Exception as _e:
        print('PVAL snapshot failed', repr(_e), flush=True)


try:
    get_ipython().events.register('post_run_cell', _pval_snap)
    print('PVAL snapshot hook on', flush=True)
except Exception as _e:
    print('PVAL snapshot hook unavailable', repr(_e), flush=True)
''').replace("__NNP__", str(NNP)).replace("__NO__", str(NO)).replace("__SEED__", str(SEED)) \
   .replace("__REDIRECT__", repr(REDIRECT)).replace("__SITE__", repr(SITE))

# ---------------------------------------------------------------- 4. O3 / O4 cells
PRE = r'''# ==== ours (s531e1pval): the lists before / after sanpier's neural rank-1 swap, the weak flag, library_max ====
import json as _pj, os as _po, shutil as _ps, traceback as _ptb
try:
    _ps.copy('/kaggle/working/submission_pre_swap.csv', '/kaggle/working/val_pre_swap.csv')
    _ps.copy('/kaggle/working/submission.csv', '/kaggle/working/val_post_swap.csv')
    for _f in ('c2a_real_audit.json', 'cand_pool_summary.csv'):
        if _po.path.exists('/kaggle/working/' + _f):
            _ps.copy('/kaggle/working/' + _f, '/kaggle/working/val_' + _f)
    _PV_WEAK = sorted(str(m) for m in _weak_group('/kaggle/working'))
    _pv_lm = pd.read_parquet('/kaggle/working/frozen_candidate_evidence.parquet', columns=['molecule_id', 'library_max']) \
        .groupby('molecule_id').library_max.max()
    _pv_cps = {}
    if _po.path.exists('/kaggle/working/cand_pool_summary.csv'):
        _c = pd.read_csv('/kaggle/working/cand_pool_summary.csv', dtype={'molecule_id': str})
        if 'library_max' in _c:
            _pv_cps = {str(m): float(v) for m, v in zip(_c.molecule_id, pd.to_numeric(_c.library_max, errors='coerce'))}
    _pj.dump(dict(weak=_PV_WEAK, library_max={str(k): float(v) for k, v in _pv_lm.items()}, library_max_cps=_pv_cps),
             open('/kaggle/working/val_weak.json', 'w'))
    print('PVAL PRE weak', len(_PV_WEAK), '| library_max', len(_pv_lm), '| cand_pool_summary', len(_pv_cps),
          '| session h', round((time.time() - NB_T0) / 3600, 2), flush=True)
except Exception:
    _ptb.print_exc()
'''

SCORE = r'''# ==== ours (s531e1pval): E1 gate replayed at several caps on the same inputs, the swap's effect, truth ranks ====
import glob as _pg, json as _pj, os as _po, shutil as _ps, time as _pt, traceback as _ptb
import numpy as _pn
from rdkit import Chem as _pC, RDLogger as _pRL
from rdkit.Chem.MolStandardize import rdMolStandardize as _pMS
_pRL.DisableLog('rdApp.*')
_pv_taut = _pMS.TautomerEnumerator()
_pv_kc = {}
_PV_CAPS = [0, 5, 10, 15, 25, 1000000]
_W = '/kaggle/working'


def _pv_key(s):   # the metric's identity: stereo removed, canonical tautomer, InChIKey first block
    if s not in _pv_kc:
        k = None
        try:
            m = _pC.MolFromSmiles(s) if isinstance(s, str) and s else None
            if m is not None:
                _pC.RemoveStereochemistry(m)
                k = _pC.MolToInchiKey(_pv_taut.Canonicalize(m))[:14]
        except Exception:
            k = None
        _pv_kc[s] = k
    return _pv_kc[s]


def _pv_lists(path):
    s = pd.read_csv(path, dtype=str, keep_default_na=False)
    return dict(zip(s.molecule_id.astype(str), s.smiles))


def _pv_rank(l, t):
    ks = [_pv_key(x) for x in str(l).split(';')[:25]]
    return next((i + 1 for i, k in enumerate(ks) if k is not None and k == t), 0)


def _pv_canon(s):
    m = _pC.MolFromSmiles(s) if isinstance(s, str) and s.strip() else None
    return _pC.MolToSmiles(m, canonical=True, isomericSmiles=True) if m is not None else None


def _pv_boot(x, n=10000, seed=0):
    x = _pn.asarray(x, float)
    g = _pn.random.RandomState(seed)
    b = x[g.randint(0, len(x), (n, len(x)))].mean(1)
    return [round(float(x.mean()), 5), round(float(_pn.percentile(b, 2.5)), 5), round(float(_pn.percentile(b, 97.5)), 5),
            round(float(x.sum()), 3), len(x)]


_PV_SUM = {}
try:
    _ps.copy(_W + '/submission.csv', _W + '/val_post_e1.csv')
    if _po.path.exists(_W + '/e1_diag.json'):
        _ps.copy(_W + '/e1_diag.json', _W + '/val_e1_diag.json')
    _t = pd.read_csv(_W + '/val_truth.csv', dtype=str, keep_default_na=False)
    _tk = {m: (_pv_key(s) or i) for m, s, i in zip(_t.molecule_id, _t.smiles, _t.ik14)}
    _wk = _pj.load(open(_W + '/val_weak.json'))
    _weak, _lm, _lmc = set(_wk['weak']), _wk['library_max'], _wk.get('library_max_cps', {})
    if not _lmc and _po.path.exists(_W + '/cand_pool_summary.csv'):   # the gate's own library_max source
        _c = pd.read_csv(_W + '/cand_pool_summary.csv', dtype={'molecule_id': str})
        _lmc = {str(m): float(v) for m, v in zip(_c.molecule_id, pd.to_numeric(_c.library_max, errors='coerce'))}
    L = {'pre_swap': _pv_lists(_W + '/val_pre_swap.csv'), 'post_swap': _pv_lists(_W + '/val_post_swap.csv'),
         'live_e1': _pv_lists(_W + '/val_post_e1.csv')}
    _diag = _pj.loads(open(_W + '/e1_diag.json', encoding='utf-8').read())
    # --- replay: the gate's own function on copies of its inputs, one directory per cap
    _rep = {}
    _cap0 = globals().get('E1_CAP')
    try:
        for cap in _PV_CAPS:
            d = f'/tmp/pval_e1cap_{cap}'
            _po.makedirs(d, exist_ok=True)
            _ps.copy(_W + '/val_post_swap.csv', d + '/submission.csv')
            _ps.copy(_W + '/val_pre_swap.csv', d + '/submission_pre_swap.csv')
            if _po.path.exists(_W + '/cand_pool_summary.csv'):
                _ps.copy(_W + '/cand_pool_summary.csv', d + '/cand_pool_summary.csv')
            _ps.copy(_W + '/e1_diag.json', d + '/e1_diag.json')
            globals()['E1_CAP'] = cap
            cnt, chosen, _ = _e1_gate(d)
            L[f'cap{cap}'] = _pv_lists(d + '/submission.csv')
            _rep[f'cap{cap}'] = dict(counts=cnt, chosen=chosen)
    finally:
        globals()['E1_CAP'] = _cap0
    _live_eq = L['cap15'] == L['live_e1']
    # --- the public rule without our filters (every list whose leaders still match the diagnosis), after the swap
    _pub = dict(L['post_swap'])
    _npub = 0
    for d_ in _diag:
        if d_.get('reason') != 'disabled':
            continue
        m = str(d_['molecule_id'])
        toks = _pub.get(m, '').split(';')
        if len(toks) >= 2 and _pv_canon(toks[0]) == d_.get('top1_smiles') and _pv_canon(toks[1]) == d_.get('top2_smiles'):
            toks[0], toks[1] = toks[1], toks[0]
            _pub[m] = ';'.join(toks)
            _npub += 1
    L['public_all'] = _pub
    # --- ranks
    ids = list(_t.molecule_id)
    R = {a: {m: _pv_rank(L[a].get(m, ''), _tk[m]) for m in ids} for a in L}
    # --- per-molecule table (the gate's filter replayed for labels only; the arms above come from _e1_gate itself)
    D = {str(d_['molecule_id']): d_ for d_ in _diag}
    order = {m: i + 1 for i, m in enumerate(_rep['cap1000000']['chosen'])}
    rows = []
    for r in _t.itertuples(index=False):
        m = r.molecule_id
        d_ = D.get(m, {})
        st = 'no_diag' if not d_ else ('' if d_.get('reason') == 'disabled' else 'public_rule_no')
        if st == '':
            lmc = _lmc.get(m)
            if L['pre_swap'].get(m) != L['post_swap'].get(m):
                st = 'swap_touched'
            elif lmc is not None and lmc == lmc and lmc >= 0.825:
                st = 'lib_guard'
            elif m in order:
                st = 'eligible'
            else:
                st = 'leader_mismatch'
        row = dict(molecule_id=m, set=r.set, weak=m in _weak, library_max=_lm.get(m, float('nan')), library_max_cps=_lmc.get(m, float('nan')),
                   e1_reason=d_.get('reason', ''), gate_status=st, pick_order=order.get(m, 0),
                   b_win_fraction=d_.get('b_win_fraction'), n_valid_groups=d_.get('n_valid_groups'),
                   swap_changed=L['pre_swap'].get(m) != L['post_swap'].get(m))
        for a in L:
            row['rank_' + a] = R[a][m]
        rows.append(row)
    V = pd.DataFrame(rows)
    V.to_csv(_W + '/val_e1.csv', index=False)
    rr = lambda a: _pn.where(_pn.asarray(a) > 0, 1.0 / _pn.maximum(_pn.asarray(a), 1), 0.0)

    def arm(a, base, W=V):
        x, y = W['rank_' + base].values, W['rank_' + a].values
        ch = _pn.array([L[a].get(m) != L[base].get(m) for m in W.molecule_id])
        dd = rr(y) - rr(x)
        return dict(n=len(W), changed=int(ch.sum()), made_correct=int(((y == 1) & (x != 1)).sum()), broke=int(((x == 1) & (y != 1)).sum()),
                    changed_neither=int((ch & (x != 1) & (y != 1)).sum()), rank_up=int((dd > 0).sum()), rank_down=int((dd < 0).sum()),
                    mrr_base=round(float(rr(x).mean()), 5), mrr_arm=round(float(rr(y).mean()), 5), mrr_diff_boot=_pv_boot(dd),
                    molecules_equiv=round(float(dd.sum()), 3))

    _PV_SUM = dict(molecules=len(V), weak=int(V.weak.sum()), sets=V.set.value_counts().to_dict(),
                   e1_reasons=V.e1_reason.value_counts().to_dict(), gate_status=V.gate_status.value_counts().to_dict(),
                   live_cap15_equals_replay=bool(_live_eq), public_all_swaps=_npub,
                   replay={a: v['counts'] for a, v in _rep.items()}, chosen_unlimited=_rep['cap1000000']['chosen'],
                   swap=arm('post_swap', 'pre_swap'), swap_by_set={s: arm('post_swap', 'pre_swap', V[V.set == s]) for s in sorted(V.set.unique())},
                   e1={a: arm(a, 'post_swap') for a in L if a.startswith('cap') or a in ('live_e1', 'public_all')},
                   e1_by_set={s: {a: arm(a, 'post_swap', V[V.set == s]) for a in ('cap15', 'cap1000000', 'public_all')} for s in sorted(V.set.unique())},
                   total_vs_pre_swap={a: arm(a, 'pre_swap') for a in ('cap15', 'cap1000000')},
                   mrr={a: round(float(rr(V['rank_' + a]).mean()), 5) for a in L})
    _stg = {}
    for f in sorted(_pg.glob(_W + '/val_snap/st*.csv')):
        try:
            l_ = _pv_lists(f)
            a_ = _pn.array([_pv_rank(l_.get(m, ''), _tk[m]) for m in ids])
            _stg[_po.path.basename(f)[:-4]] = dict(mrr=round(float(rr(a_).mean()), 4), top1=int((a_ == 1).sum()))
        except Exception as _e:
            _stg[_po.path.basename(f)] = repr(_e)
    _PV_SUM['stages'] = _stg
    try:
        _hl = [l.split() for l in open(_W + '/val_redirect_hits.log')]
        _PV_SUM['redirect_hits'] = dict(lines=len(_hl), by_file=pd.Series([h[1] for h in _hl]).value_counts().to_dict(),
                                        train_pids=len({h[0] for h in _hl if h[1] == 'train.parquet'}))
    except Exception as _e:
        _PV_SUM['redirect_hits'] = repr(_e)
    _PV_SUM['session_hours'] = round((time.time() - NB_T0) / 3600, 2)
    _PV_SUM['status'] = 'ok'
except Exception as _e:
    _ptb.print_exc()
    _PV_SUM['status'] = 'failed: ' + repr(_e)
_pj.dump(_PV_SUM, open(_W + '/val_e1_summary.json', 'w'), indent=1, default=str)
print('PVAL E1 SUMMARY', _pj.dumps({k: _PV_SUM.get(k) for k in ('status', 'molecules', 'weak', 'gate_status', 'live_cap15_equals_replay',
                                                                 'replay', 'swap', 'e1', 'session_hours')}, default=str), flush=True)
'''

# ---------------------------------------------------------------- 5. insert (back to front so indices stay valid)
i_sess = None
for i, c in enumerate(cells):
    if c["cell_type"] != "code":
        continue
    s = S(c)
    if "b85decode('" in s and "lzma" in s:
        import lzma
        try:
            body = lzma.decompress(base64.b85decode(s.split("b85decode('", 1)[1].split("'", 1)[0])).decode("utf-8")
        except Exception:
            continue
        if body.startswith("# ── Session: paths, run mode"):
            assert i_sess is None
            i_sess = i
            assert "COMP = next((p for p in (INPUT / 'competitions/enveda-CASMI26-molecule-id-mass-spectra'," in body
            assert "IS_RERUN = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN'))" in body
assert i_sess is not None and i_sess < i8 < i_e1
COMPCELL = ("# ==== ours (pval): the fake test dir (train.parquet = held-out copy, test = the query spectra) ====\n"
            "COMP = Path('/tmp/pval')\n"
            "print('PVAL COMP', COMP, '| IS_RERUN', IS_RERUN, '| test signature', TEST_SIGNATURE, '| answer rows', len(SAMPLE_IDS), flush=True)\n"
            "assert IS_RERUN and len(SAMPLE_IDS) == __NMOL__\n").replace("__NMOL__", str(NNP + NO))
C_SETUP, C_PRE, C_SCORE = packed("setup", SETUP), packed("pre", PRE), packed("score", SCORE)
for _b in (SETUP, PRE, SCORE):
    compile(_b, "harness", "exec")
cells.insert(i_e1 + 1, code_cell(C_SCORE))
cells.insert(i_e1, code_cell(C_PRE))
cells.insert(i_sess + 1, code_cell(COMPCELL))
cells.insert(i_sess, code_cell(C_SETUP))
cells[0]["source"] = (f"# casmi26 s531 + E1 gate, held-out measurement (yasunorim) -- VALIDATION RUN, not a submission\n\n"
                      f"Held-out queries: {NNP} enveda-np-examples + {NO} enveda-180 train structures that also have other-instrument "
                      f"spectra (the 12-07 P measurement's set); their timsTOF rows are removed from train.parquet for the whole run "
                      f"(seed {SEED}). Pipeline = e3s531e1-1 (sanpier's [CASMI26 LB 0.531 | Neural Rank-1 Swap]"
                      "(https://www.kaggle.com/code/sanpier/casmi26-lb-0-531-neural-rank-1-swap) v2 + our bundle + the E1 public cell of "
                      "swx7ppj [CASMI26 E1 multispectrum adjudication 541](https://www.kaggle.com/code/swx7ppj) v1 in diagnosis mode + our gate), "
                      "unchanged except the harness edits listed in enveda-casmi26/kernels/e3v/build_s531e1pval.py.\n")
cells[1]["source"] = "Upstream notes of sanpier's notebook (0.531): see the linked page (shortened here for the 1 MB limit).\n"
cells[2]["source"] = "Upstream notes of jnliang's e160 (0.526): see the linked page (shortened here for the 1 MB limit).\n"
for c in cells:
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None

# ---------------------------------------------------------------- 6. byte-identity check of every other cell
added = {C_SETUP, COMPCELL, C_PRE, C_SCORE}
kept = [c for c in cells if not (c["cell_type"] == "code" and S(c) in added)]
assert len(kept) == len(orig["cells"]), (len(kept), len(orig["cells"]))
diff = [i for i, (a, b) in enumerate(zip(kept, orig["cells"])) if S(a) != S(b) or a["cell_type"] != b["cell_type"]]
assert diff == [0, 1, 2, i8], diff    # the three markdown cells (O5) and the frozen payload cell (F1 F2) only
_strip = lambda s: s.split("FROZEN_B64 = '", 1)[0] + s.split("FROZEN_B64 = '", 1)[1].split("'", 1)[1]  # noqa: E731
assert _strip(S(kept[i8])).replace(hashlib.sha256(nfz).hexdigest(), osha) == _strip(S(orig["cells"][i8]))
fz_o = json.loads(fz_bytes)
fz_n = json.loads(nfz)
fdiff = [i for i, (a, b) in enumerate(zip(fz_n["cells"], fz_o["cells"])) if S(a) != S(b)]
assert len(fz_n["cells"]) == len(fz_o["cells"]) and len(fdiff) == 2, fdiff
for c in cells:
    if c["cell_type"] == "code":
        compile(S(c), "cell", "exec")
OUT = os.path.join(HERE, name)
os.makedirs(OUT, exist_ok=True)
txt = json.dumps(nb, indent=None, separators=(",", ":"), ensure_ascii=False)
open(os.path.join(OUT, "main.ipynb"), "w", encoding="utf-8").write(txt)
size = os.path.getsize(os.path.join(OUT, "main.ipynb"))
assert size < 1_000_000, size

meta = json.load(open(META))
assert meta["id"] == "yasunorim/casmi26-e3s531e1-1", meta["id"]
meta.update(id="yasunorim/casmi26-s531e1-pval", title="casmi26 s531e1 pval", enable_gpu="true", enable_tpu="false",
            machine_shape="NvidiaTeslaT4", is_private="true", enable_internet="false")
json.dump(meta, open(os.path.join(OUT, "kernel-metadata.json"), "w"), indent=2)
check = dict(src_sha256=hashlib.sha256(raw_src.encode("utf-8")).hexdigest(),
             out_sha256=hashlib.sha256(txt.encode("utf-8")).hexdigest(), bytes=size, cells=len(cells), added_cells=4,
             changed_src_cells=diff, frozen_cells_changed=fdiff, frozen_edits=FROZEN_EDITS, frozen_sha256_new=hashlib.sha256(nfz).hexdigest(),
             frozen_sha256_src=osha, nnp=NNP, no=NO, seed=SEED, caps=[0, 5, 10, 15, 25, "unlimited"])
json.dump(check, open(os.path.join(OUT, "build_check.json"), "w"), indent=1)
print("wrote", meta["id"], json.dumps(check))
