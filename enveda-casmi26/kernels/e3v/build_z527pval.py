"""Validation kernel (no submission): P = P(z527's rank 1 is already the truth | weak group, truth has other-instrument
spectra in train), measured with the real z527 pipeline and, in the same session, what ours_mlibs would do.

    python build_z527pval.py [SRC.ipynb] [NAME] [nnp=175] [no=175] [seed=0] [meta=SRC_META.json]

SRC (default ../e3/main.ipynb) is the notebook written by
    ../e3/build.py z527mlibs base=p477 outer=z527 ownco=1 lfrag=1 onp=1 mlibs=1
(e3z527mlibs-1: z527 + our bundle + the ours_mlibs cell). Writes ./NAME/main.ipynb and kernel-metadata.json
(default NAME z527pval -> kernel yasunorim/casmi26-z527-pval, GPU T4 as z527 itself, private, internet off).

This is the e180v harness (build_e180v.py) pointed at z527; its redirect module and sitecustomize are taken from
build_e180v.py verbatim (read with ast, not copied by hand) and edited as listed. Harness edits, nothing else changes:

  frozen pipeline (inside FROZEN_B64, payload and sha256 rewritten as build_e180v does):
    F1  _e004_preflight: the competition-path assert is dropped (COMP is the fake dir /tmp/pval)          [= e180v]
    F2  before `COMP = os.path.dirname(find('test.parquet'))`: install the redirect with pandas / pyarrow  [= e180v]
    (no GPU-fallback edits: the kernel runs on the T4 like z527; e180v's CPU edits are not applied)
  redirect module (e180v's REDIRECT):
    R1  train.parquet is redirected too (to the held-out copy), besides test.parquet / sample_submission.csv
    R2  every redirected open is appended to a hit log (pid, file) so the run proves which processes read the copy
  outer notebook:
    O1  new cell before the session cell: query selection, hold-out copy of train.parquet, fake test, truth,
        redirect + sitecustomize + env (KAGGLE_IS_COMPETITION_RERUN=1, CASMI_TEST_PATH/SAMPLE_PATH), and an IPython
        post_run_cell hook that saves submission.csv whenever its bytes change (stage snapshots without new cells)
    O2  new cell after the session cell: COMP = Path('/tmp/pval') (e180v patched the same line inside the session
        cell; z527 stores that cell lzma-compressed with a sha256 check, so the assignment moves to its own cell)
    O3  new cell right before the ours_mlibs cell: val_pre_mlibs.csv + the pipeline's own _weak_group() and
        library_max per molecule
    O4  new cells right after the ours_mlibs cell: val_post_mlibs.csv; replay of ours_mlibs' decisions on the pre
        list with a recording wrapper around mlibs_decide (checked against the live cell); scoring -> val_pval.csv,
        val_pval_summary.json (P, the gate's 2x3 table, MRR before/after with a paired bootstrap)
    O5  markdown cell 0: a validation header in front of the original text
  Every other cell is byte-identical to SRC (checked at the end of this script and written to build_check.json).
"""
import ast
import base64
import gzip
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E3 = os.path.join(HERE, "..", "e3")
pos = [a for a in sys.argv[1:] if "=" not in a]
src = pos[0] if len(pos) > 0 else os.path.join(E3, "main.ipynb")
name = pos[1] if len(pos) > 1 else "z527pval"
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


def one(pred, what):
    hits = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and pred(S(c))]
    assert len(hits) == 1, (what, hits)
    return hits[0]


# ---------------------------------------------------------------- 0. SRC must be z527 + ours_mlibs
MLIBS_SRC = open(os.path.join(E3, "ours_mlibs.py"), encoding="utf-8").read()
i_ml = one(lambda s: s == MLIBS_SRC, "ours_mlibs cell (byte-identical to ../e3/ours_mlibs.py)")
assert "def _weak_group(work='/kaggle/working', lib_tau=0.825):" in S(cells[i_ml - 2]), "weak-group helper not 2 cells before mlibs"
assert S(cells[i_ml - 1]).startswith("# ===== Ours (STRAT)"), "STRAT not right before mlibs"
assert "6-Scorer Fusion + Analog N12" in S(cells[0]), "SRC is not the z527 outer"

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
SETUP = (r'''# ==== ours (yasunorim, e3v/build_z527pval.py): VALIDATION RUN, never a submission ====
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
PRE = r'''# ==== ours (pval): the list right before ours_mlibs (= z527's final list), the pipeline's own weak flag and library_max ====
import json as _pj, shutil as _ps, traceback as _ptb
try:
    _ps.copy('/kaggle/working/submission.csv', '/kaggle/working/val_pre_mlibs.csv')
    _PV_WEAK = sorted(str(m) for m in _weak_group('/kaggle/working'))
    _pv_lm = pd.read_parquet('/kaggle/working/frozen_candidate_evidence.parquet', columns=['molecule_id', 'library_max']) \
        .groupby('molecule_id').library_max.max()
    _pj.dump(dict(weak=_PV_WEAK, library_max={str(k): float(v) for k, v in _pv_lm.items()}),
             open('/kaggle/working/val_weak.json', 'w'))
    print('PVAL PRE weak', len(_PV_WEAK), 'of', len(pd.read_csv('/kaggle/working/val_pre_mlibs.csv')),
          '| library_max for', len(_pv_lm), '| session h', round((time.time() - NB_T0) / 3600, 2), flush=True)
except Exception:
    _ptb.print_exc()
'''

REPLAY = r'''# ==== ours (pval): live result of ours_mlibs + replay of its decisions on the same pre list (recording wrapper) ====
# The replay calls the cell's own _mlibs_run on a copy of val_pre_mlibs.csv; mlibs_decide is wrapped (temporarily) to
# record every decision and the truth's own best library score in the same window. Checked: same call order as the
# eligible weak molecules, same leaders, same promotions as the live cell (when it wrote).
import os as _po, json as _pj, shutil as _ps, time as _pt, traceback as _ptb
_PV_REPLAY = dict(status='not run')
try:
    _ps.copy('/kaggle/working/submission.csv', '/kaggle/working/val_post_mlibs.csv')
    _pvt = pd.read_csv('/kaggle/working/val_truth.csv', dtype=str)
    _pv_truth = dict(zip(_pvt.molecule_id, _pvt.ik14))
    _pv_weak = set(_pj.load(open('/kaggle/working/val_weak.json'))['weak'])
    _pv_dir = '/tmp/pval_mlibs_replay'
    _po.makedirs(_pv_dir, exist_ok=True)
    _ps.copy('/kaggle/working/val_pre_mlibs.csv', _po.path.join(_pv_dir, 'submission.csv'))
    _pv_te = pd.read_parquet(_po.path.join(str(COMP), 'test.parquet'), columns=['molecule_id', 'adduct'])
    _pv_order = sorted(set(_pv_te.molecule_id.astype(str)[_pv_te.molecule_id.astype(str).isin(_pv_weak) & _pv_te.adduct.isin(_MLIBS_SH)]))
    _pv_calls = []
    _pv_orig = mlibs_decide

    def _pv_rec(qspecs, lib, lead_ik, gate=None, _o=_pv_orig):
        d = _o(qspecs, lib, lead_ik, gate)
        i = len(_pv_calls)
        mid = _pv_order[i] if i < len(_pv_order) else None
        t = _pv_truth.get(mid)
        st_, mt_ = 0.0, 0
        for (ik, ad), rows in lib.items():
            if ik != t:
                continue
            for s, a in qspecs:
                if s is None or a != ad:
                    continue
                for r, l in rows:
                    sc, m = _mlibs_pair(s, l)
                    if sc > st_ or (sc == st_ and m > mt_):
                        st_, mt_ = sc, m
        _pv_calls.append(dict(molecule_id=mid, lead=lead_ik, reason=d['reason'], promote=d['promote'], ik1=d['ik1'],
                              s1=round(float(d['s1']), 4), s2=round(float(d['s2']), 4), m=int(d['m']), k=int(d['k']),
                              s_lead=round(float(d['s_lead']), 4), true_in_window=any(ik == t for ik, _ in lib),
                              s_true=round(float(st_), 4), m_true=int(mt_), n_window_structures=len({ik for ik, _ in lib})))
        return d

    globals()['mlibs_decide'] = _pv_rec
    try:
        _t = _pt.time()
        _pv_dec, _pv_cnt = _mlibs_run(_pv_dir, _pv_weak, _t + 7200.0)
    finally:
        globals()['mlibs_decide'] = _pv_orig
    _pv_df = pd.DataFrame(_pv_calls)
    _pv_df['promote_smiles'] = _pv_df.molecule_id.map(lambda m: _pv_dec[m][1] if m in _pv_dec else '')
    _pv_df.to_csv('/kaggle/working/val_mlibs_decisions.csv', index=False)
    # checks
    from rdkit import Chem as _pC
    _pre = pd.read_csv('/kaggle/working/val_pre_mlibs.csv', dtype=str, keep_default_na=False)
    _post = pd.read_csv('/kaggle/working/val_post_mlibs.csv', dtype=str, keep_default_na=False)
    def _plain(s):
        m = _pC.MolFromSmiles(s) if s else None
        return _pC.MolToInchiKey(m)[:14] if m is not None else None
    _lead = {m: _plain(l.split(';')[0] if l else '') for m, l in zip(_pre.molecule_id.astype(str), _pre.smiles)}
    _live_r1 = {m for m, a, b in zip(_pre.molecule_id.astype(str), _pre.smiles, _post.smiles) if a.split(';')[0] != b.split(';')[0]}
    _PV_REPLAY = dict(status='ok', calls=len(_pv_calls), eligible=len(_pv_order), counts=dict(_pv_cnt),
                      order_ok=bool(len(_pv_calls) == len(_pv_order) and all(c['lead'] == _lead.get(c['molecule_id']) for c in _pv_calls)),
                      promotions=len(_pv_dec), live_rank1_changed=len(_live_r1),
                      live_equals_replay=bool(_live_r1 == set(_pv_dec)), seconds=round(_pt.time() - _t, 1))
except Exception as _e:
    _ptb.print_exc()
    _PV_REPLAY = dict(status='failed: ' + repr(_e))
print('PVAL REPLAY', _pj.dumps(_PV_REPLAY), flush=True)
_pj.dump(_PV_REPLAY, open('/kaggle/working/val_mlibs_replay.json', 'w'), indent=1)
'''

SCORE = r'''# ==== ours (pval): rank of the truth before / after the gate, P, the gate's table, MRR with a paired bootstrap ====
import glob as _pg, json as _pj, os as _po, numpy as _pn, traceback as _ptb
from rdkit import Chem as _pC, RDLogger as _pRL
from rdkit.Chem.MolStandardize import rdMolStandardize as _pMS
_pRL.DisableLog('rdApp.*')
_pv_taut = _pMS.TautomerEnumerator()
_pv_kc = {}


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


def _pv_ranks(path, tk):
    s = pd.read_csv(path, dtype=str, keep_default_na=False)
    out = {}
    for m, l in zip(s.molecule_id.astype(str), s.smiles):
        if m in tk:
            ks = [_pv_key(x) for x in str(l).split(';')[:25]]
            out[m] = next((i + 1 for i, k in enumerate(ks) if k is not None and k == tk[m]), 0)
    return out, dict(zip(s.molecule_id.astype(str), s.smiles))


def _pv_wilson(k, n):
    if n == 0:
        return None
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * _pn.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(float(p), 4), round(float(c - h), 4), round(float(c + h), 4), int(k), int(n)]


_PV_SUM = {}
try:
    _t = pd.read_csv('/kaggle/working/val_truth.csv', dtype=str, keep_default_na=False)
    _tk = {m: (_pv_key(s) or i) for m, s, i in zip(_t.molecule_id, _t.smiles, _t.ik14)}
    _wk = _pj.load(open('/kaggle/working/val_weak.json'))
    _weak, _lm = set(_wk['weak']), _wk['library_max']
    _rpre, _lpre = _pv_ranks('/kaggle/working/val_pre_mlibs.csv', _tk)
    _rlive, _ = _pv_ranks('/kaggle/working/val_post_mlibs.csv', _tk)
    _dec = pd.read_csv('/kaggle/working/val_mlibs_decisions.csv', dtype=str, keep_default_na=False).set_index('molecule_id') \
        if _po.path.exists('/kaggle/working/val_mlibs_decisions.csv') else pd.DataFrame()
    # the gate arm = ours_mlibs' rule applied to the pre list with the replayed decisions (same code path as the cell)
    _gate_lists = {}
    for m, l in _lpre.items():
        p = _dec.promote[m] if (len(_dec) and m in _dec.index) else ''
        if p and m in _weak:
            keep = []
            for x in [y for y in l.split(';') if y]:
                mm = _pC.MolFromSmiles(x)
                if mm is None or _pC.MolToInchiKey(mm)[:14] != p:
                    keep.append(x)
            _gate_lists[m] = ';'.join(([_dec.promote_smiles[m]] + keep)[:25])
        else:
            _gate_lists[m] = l
    _rgate = {}
    for m, l in _gate_lists.items():
        if m in _tk:
            ks = [_pv_key(x) for x in l.split(';')[:25]]
            _rgate[m] = next((i + 1 for i, k in enumerate(ks) if k is not None and k == _tk[m]), 0)
    rows = []
    for r in _t.itertuples(index=False):
        m = r.molecule_id
        d = _dec.loc[m].to_dict() if (len(_dec) and m in _dec.index) else {}
        p = d.get('promote', '') or ''
        ps = d.get('promote_smiles', '') or ''
        rows.append(dict(molecule_id=m, set=r.set, ik14=r.ik14, weak=m in _weak, library_max=_lm.get(m, float('nan')),
                         rank_pre=_rpre.get(m, 0), rank1_pre=_lpre.get(m, '').split(';')[0], rank_gate=_rgate.get(m, 0),
                         rank_live=_rlive.get(m, 0), mlibs_reason=d.get('reason', 'not_eligible' if m not in _weak else 'no_call'),
                         promoted_ik=p, promoted_smiles=ps, promoted_correct=bool(p) and (_pv_key(ps) == _tk[m] or p == r.ik14),
                         s1=d.get('s1', ''), s2=d.get('s2', ''), m=d.get('m', ''), k=d.get('k', ''), s_lead=d.get('s_lead', ''),
                         s_true=float(d['s_true']) if d.get('s_true', '') != '' else float('nan'),
                         m_true=d.get('m_true', ''), true_in_window=d.get('true_in_window', ''),
                         other_same_adduct=r.other_same_adduct, other_instruments=r.other_instruments,
                         n_query_spectra=r.n_query_spectra))
    V = pd.DataFrame(rows)
    V['possible_duplicate'] = V.s_true >= 0.98       # the truth's kept spectrum matches the query almost exactly
    V.to_csv('/kaggle/working/val_pval.csv', index=False)
    rr = lambda a: _pn.where(_pn.asarray(a) > 0, 1.0 / _pn.maximum(_pn.asarray(a), 1), 0.0)

    def boot(x, n=10000, seed=0):
        x = _pn.asarray(x, float)
        if len(x) == 0:
            return None
        g = _pn.random.RandomState(seed)
        b = x[g.randint(0, len(x), (n, len(x)))].mean(1)
        return [round(float(x.mean()), 5), round(float(_pn.percentile(b, 2.5)), 5), round(float(_pn.percentile(b, 97.5)), 5),
                round(float(x.sum()), 3), len(x)]

    def table(W):
        pc = W.rank_pre == 1
        prom = W.promoted_ik.astype(str) != ''
        ok = W.promoted_correct.astype(bool)
        return {'pre_correct': dict(promote_truth=int((pc & prom & ok).sum()), promote_wrong=int((pc & prom & ~ok).sum()),
                                    untouched=int((pc & ~prom).sum())),
                'pre_wrong': dict(promote_truth=int((~pc & prom & ok).sum()), promote_wrong=int((~pc & prom & ~ok).sum()),
                                  untouched=int((~pc & ~prom).sum()))}

    def block(W):
        return dict(n=len(W), P_rank1_correct=_pv_wilson(int((W.rank_pre == 1).sum()), len(W)),
                    truth_in_top25=int((W.rank_pre > 0).sum()), gate_table=table(W),
                    top1_net=int(((W.rank_gate == 1) & (W.rank_pre != 1)).sum() - ((W.rank_pre == 1) & (W.rank_gate != 1)).sum()),
                    mrr_pre=round(float(rr(W.rank_pre).mean()), 5) if len(W) else None,
                    mrr_gate=round(float(rr(W.rank_gate).mean()), 5) if len(W) else None,
                    mrr_diff_boot=boot(rr(W.rank_gate) - rr(W.rank_pre)))

    Wk = V[V.weak]
    _PV_SUM = dict(
        molecules=len(V), weak=int(V.weak.sum()), weak_by_set=V[V.weak].set.value_counts().to_dict(),
        weak_share_by_set=V.groupby('set').weak.mean().round(3).to_dict(),
        library_max_median_by_set=V.groupby('set').library_max.median().round(3).to_dict(),
        weak_present=block(Wk),
        weak_present_by_set={s: block(Wk[Wk.set == s]) for s in sorted(V.set.unique())},
        weak_present_strict=block(Wk[Wk.s_true > 0]),           # the truth has a scored library spectrum (>= 4 matched, same adduct)
        weak_present_no_dup=block(Wk[~Wk.possible_duplicate]),
        all_molecules=block(V), nonweak=dict(n=int((~V.weak).sum()), P_rank1_correct=_pv_wilson(int(((~V.weak) & (V.rank_pre == 1)).sum()), int((~V.weak).sum()))),
        mlibs_reasons_weak=Wk.mlibs_reason.value_counts().to_dict(),
        gate_live_equals_replay=_PV_REPLAY.get('live_equals_replay'), replay=_PV_REPLAY,
        live_mrr=round(float(rr(V.rank_live).mean()), 5), possible_duplicates=int(V.possible_duplicate.sum()))
    # stage snapshots (the hook's files): MRR / top-1 / P on the weak molecules at every stage
    _stg = {}
    for f in sorted(_pg.glob('/kaggle/working/val_snap/st*.csv')):
        try:
            r_, _ = _pv_ranks(f, _tk)
            a = _pn.array([r_.get(m, 0) for m in V.molecule_id]); w = V.weak.values
            _stg[_po.path.basename(f)[:-4]] = dict(mrr=round(float(rr(a).mean()), 4), top1=int((a == 1).sum()),
                                                  P_weak=round(float((a[w] == 1).mean()), 4) if w.any() else None)
        except Exception as _e:
            _stg[_po.path.basename(f)] = repr(_e)
    _PV_SUM['stages'] = _stg
    try:
        _hl = [l.split() for l in open('/kaggle/working/val_redirect_hits.log')]
        _PV_SUM['redirect_hits'] = dict(lines=len(_hl), by_file=pd.Series([h[1] for h in _hl]).value_counts().to_dict(),
                                        train_pids=len({h[0] for h in _hl if h[1] == 'train.parquet'}))
    except Exception as _e:
        _PV_SUM['redirect_hits'] = repr(_e)
    _PV_SUM['session_hours'] = round((time.time() - NB_T0) / 3600, 2)
    _PV_SUM['time_guard_exceeded'] = bool(_PV_SUM['session_hours'] > float(globals().get('TIME_GUARD_HOURS', 7.5)))
    _PV_SUM['status'] = 'ok'
except Exception as _e:
    _ptb.print_exc()
    _PV_SUM['status'] = 'failed: ' + repr(_e)
_pj.dump(_PV_SUM, open('/kaggle/working/val_pval_summary.json', 'w'), indent=1, default=str)
print('PVAL SUMMARY', _pj.dumps({k: _PV_SUM.get(k) for k in ('status', 'molecules', 'weak', 'weak_present', 'weak_present_by_set',
                                                               'gate_live_equals_replay', 'session_hours')}, default=str), flush=True)
'''

# ---------------------------------------------------------------- 5. insert (back to front so indices stay valid)
i_sess = None
for i, c in enumerate(cells):
    if c["cell_type"] != "code":
        continue
    s = S(c)
    if "b85decode('" in s and "lzma" in s:
        import lzma
        body = lzma.decompress(base64.b85decode(s.split("b85decode('", 1)[1].split("'", 1)[0])).decode("utf-8")
        if body.startswith("# ── Session: paths, run mode"):
            assert i_sess is None
            i_sess = i
            assert "COMP = next((p for p in (INPUT / 'competitions/enveda-CASMI26-molecule-id-mass-spectra'," in body
            assert "IS_RERUN = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN'))" in body
assert i_sess is not None and i_sess < i8 < i_ml
COMPCELL = ("# ==== ours (pval): the fake test dir (train.parquet = held-out copy, test = the query spectra) ====\n"
            "COMP = Path('/tmp/pval')\n"
            "print('PVAL COMP', COMP, '| IS_RERUN', IS_RERUN, '| test signature', TEST_SIGNATURE, '| answer rows', len(SAMPLE_IDS), flush=True)\n"
            "assert IS_RERUN and len(SAMPLE_IDS) == __NMOL__\n").replace("__NMOL__", str(NNP + NO))
cells.insert(i_ml + 1, code_cell(SCORE))
cells.insert(i_ml + 1, code_cell(REPLAY))
cells.insert(i_ml, code_cell(PRE))
cells.insert(i_sess + 1, code_cell(COMPCELL))
cells.insert(i_sess, code_cell(SETUP))
assert cells[0]["cell_type"] == "markdown"
cells[0]["source"] = (f"# casmi26 z527 P measurement (yasunorim) -- VALIDATION RUN, not a submission\n\n"
                      f"Held-out queries: {NNP} enveda-np-examples + {NO} enveda-180 train structures that also have other-instrument "
                      f"spectra; their timsTOF rows are removed from train.parquet for the whole run (seed {SEED}). Pipeline = the "
                      "notebook below (z527 + bundle + ours_mlibs), unchanged except the harness edits listed in "
                      "enveda-casmi26/kernels/e3v/build_z527pval.py.\n\n" + S(cells[0]))
for c in cells:
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None

# ---------------------------------------------------------------- 6. byte-identity check of every other cell
added = {SETUP, COMPCELL, PRE, REPLAY, SCORE}
kept = [c for c in cells if not (c["cell_type"] == "code" and S(c) in added)]
assert len(kept) == len(orig["cells"]), (len(kept), len(orig["cells"]))
diff = [i for i, (a, b) in enumerate(zip(kept, orig["cells"])) if S(a) != S(b) or a["cell_type"] != b["cell_type"]]
assert diff == [0, i8], diff          # the header markdown (O5) and the frozen payload cell (F1 F2) only
# inside the payload cell only FROZEN_B64 / FROZEN_SHA256 changed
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
meta.update(id="yasunorim/casmi26-z527-pval", title="casmi26 z527 pval", enable_gpu="true", enable_tpu="false",
            machine_shape="NvidiaTeslaT4", is_private="true", enable_internet="false")
json.dump(meta, open(os.path.join(OUT, "kernel-metadata.json"), "w"), indent=2)
check = dict(src=os.path.relpath(os.path.abspath(src), HERE), src_sha256=hashlib.sha256(raw_src.encode("utf-8")).hexdigest(),
             out_sha256=hashlib.sha256(txt.encode("utf-8")).hexdigest(), bytes=size, cells=len(cells), added_cells=5,
             changed_src_cells=diff, frozen_cells_changed=fdiff, frozen_edits=FROZEN_EDITS, frozen_sha256_new=hashlib.sha256(nfz).hexdigest(),
             frozen_sha256_src=osha, nnp=NNP, no=NO, seed=SEED)
json.dump(check, open(os.path.join(OUT, "build_check.json"), "w"), indent=1)
print("wrote", meta["id"], json.dumps(check))
