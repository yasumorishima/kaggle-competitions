"""Validation kernel (no submission): the whole e3 pipeline on held-out molecules, two arms paired in one run.

    python build_e180v.py SRC.ipynb NAME [n=400] [seed=0] [acc=tpu|cpu|gpu] [fwb=S] [meta=SRC_META.json]

SRC is a notebook written by ../e3/build.py with fc=1 fw=1 (e.g. i512fwfc). This script writes main.ipynb and
kernel-metadata.json into ./NAME/ (kernel yasunorim/casmi26-e3v-NAME). Nothing of SRC's ranking code changes;
the edits only (1) swap the test for held-out molecules and (2) let the run go on without a GPU:

  * fake test = n molecules of aryanawasthiteykik/casmi26-e180-not-in-train (Enveda-180 timsTOF spectra whose
    structures are NOT in train.parquet, CC BY 4.0), up to 3 spectra per molecule, in /tmp/e180v with the
    competition's test schema (columns missing from that dataset, e.g. collision energy, come from a random
    enveda-180 train row with the same adduct). train.parquet stays the competition's (symlink).
  * redirect: in this kernel and in every child Python process (sitecustomize on PYTHONPATH) the competition's
    test.parquet / sample_submission.csv paths, as returned by glob / pathlib glob and as opened through open(),
    pandas or pyarrow, point at the fake files. KAGGLE_IS_COMPETITION_RERUN=1 (full run, no 12-molecule smoke).
  * no GPU (acc=tpu|cpu): the frozen pipeline's T4 preflight (nvidia-smi) tolerates its absence and its path assert
    is dropped; its final pass accepts ICEBERG / GLACIER ending on their time budget ('budget', as build.py cpu); ICEBERG / GLACIER take the CPU where CUDA is absent; the outer neural scorer gets device 'cpu'.
    On a GPU (acc=gpu) every device stays 'cuda'.
  * pairing: fc (dennis6886's formula_consensus shortlist reranker) and fw (kozykappa's ICE+GL isomer fusion) are
    the last two ranking cells, fc first. submission.csv is saved before fc (S0) and after fc (S1); fw runs once on
    S1 (= arm fwfc). Arm fw = fw's own rerank_multi applied to S0 with the SAME ICE / GL predictions (fc only
    reorders the top 25, so both arms share the candidate set; a replay on S1 must reproduce fw's output exactly,
    checked and logged). fwb > 0 raises fw's two simulator budgets from 1500 s (CPU coverage).
  * scoring: rank of the held-out structure (InChIKey first block) in every saved stage and both arms ->
    val_ranks.csv, val_summary.json.
"""
import base64
import gzip
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
src, name = sys.argv[1], sys.argv[2]
_arg = lambda k, d, f=int: next((f(a.split("=", 1)[1]) for a in sys.argv[3:] if a.startswith(k + "=")), d)  # noqa: E731
N = _arg("n", 400)
SEED = _arg("seed", 0)
ACC = _arg("acc", "tpu", str)
FWB = _arg("fwb", 0.0, float)
assert ACC in ("tpu", "cpu", "gpu"), ACC

nb = json.load(open(src, encoding="utf-8"))
cells = nb["cells"]
S = lambda c: "".join(c["source"]) if isinstance(c["source"], list) else c["source"]  # noqa: E731


def code_cell(s):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s}


def one(pred, what):
    hits = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and pred(S(c))]
    assert len(hits) == 1, (what, hits)
    return hits[0]


# ---------------------------------------------------------------- 1. frozen pipeline (inside FROZEN_B64)
i8 = one(lambda s: "FROZEN_B64 = '" in s, "frozen payload")
s8 = S(cells[i8])
ob = s8.split("FROZEN_B64 = '", 1)[1].split("'", 1)[0]
osha = s8.split("FROZEN_SHA256 = '", 1)[1].split("'", 1)[0]
fz_bytes = gzip.decompress(base64.b64decode(ob))
assert hashlib.sha256(fz_bytes).hexdigest() == osha
fz = json.loads(fz_bytes)
fc_ = fz["cells"]


def fswap(pred, old, new, n=1):
    hits = [c for c in fc_ if c["cell_type"] == "code" and pred(S(c))]
    assert len(hits) == 1, ("frozen cell", old[:60], len(hits))
    s = S(hits[0])
    assert s.count(old) == n, ("frozen anchor", old[:80], s.count(old))
    hits[0]["source"] = s.replace(old, new)


# preflight: the fake test lives in /tmp/e180v; a GPU-less machine has no nvidia-smi
fswap(lambda s: "def _e004_preflight(scope)" in s,
      "    assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}'}\n",
      "    # ours (e180v validation): path assert dropped, COMP is the fake test in /tmp/e180v\n")
fswap(lambda s: "def _e004_preflight(scope)" in s,
      """    gpu = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True).strip()
""",
      """    try:   # ours (e180v): a GPU-less validation machine has no nvidia-smi
        gpu = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True).strip()
    except Exception:
        gpu = 'cpu (no nvidia-smi)'
""")
# ICEBERG / GLACIER: CUDA if present, else the CPU (the runners' time budgets are unchanged)
fswap(lambda s: "ICE_SCORES = ice_fuse.run_ice(" in s, "device='cuda'",
      "device=('cuda' if torch.cuda.is_available() else 'cpu')", 2)
fswap(lambda s: "N1_WORK, N1_SITE, N1_DEVICE, N1_DRIVER_EXTRA = " in s,
      "N1_WORK, N1_SITE, N1_DEVICE, N1_DRIVER_EXTRA = '/kaggle/working/n1_work', '/kaggle/working/ice_site', 'cuda', []",
      "N1_WORK, N1_SITE, N1_DEVICE, N1_DRIVER_EXTRA = '/kaggle/working/n1_work', '/kaggle/working/ice_site', ('cuda' if torch.cuda.is_available() else 'cpu'), []")
# final pass: without a GPU, ICEBERG / GLACIER may end on their time budget (as build.py cpu allows)
fswap(lambda s: "assert _stage_meta['ice'].get('status') == 'ok'" in s,
      "assert _stage_meta['ice'].get('status') == 'ok', _stage_meta['ice']",
      "assert _stage_meta['ice'].get('status') in ('ok', 'budget'), _stage_meta['ice']   # ours (e180v): budget allowed off the GPU")
fswap(lambda s: "assert _stage_meta['glacier'].get('status') == 'ok'" in s,
      "assert _stage_meta['glacier'].get('status') == 'ok', _stage_meta['glacier']",
      "assert _stage_meta['glacier'].get('status') in ('ok', 'budget'), _stage_meta['glacier']   # ours (e180v)")
# the frozen process also redirects pandas / pyarrow reads (its stdlib calls are redirected by sitecustomize)
fswap(lambda s: "COMP = os.path.dirname(find('test.parquet'))" in s,
      "COMP = os.path.dirname(find('test.parquet'))",
      "import e180v_redirect as _e180v; _e180v.install(heavy=True)   # ours (e180v)\n"
      "COMP = os.path.dirname(find('test.parquet'))\n"
      "print('E180V frozen COMP', COMP, flush=True)")
nfz = json.dumps(fz, separators=(",", ":")).encode("utf-8")
s8 = s8.replace(ob, base64.b64encode(gzip.compress(nfz, 9, mtime=0)).decode("ascii")).replace(osha, hashlib.sha256(nfz).hexdigest())
cells[i8]["source"] = s8
assert "FROZEN.write_bytes(__import__('gzip').decompress(base64.b64decode(FROZEN_B64)))" in "".join(S(c) for c in cells)

# ---------------------------------------------------------------- 2. outer notebook
REDIRECT = r'''"""e180v validation redirect: the competition's test.parquet / sample_submission.csv -> the fake test.
Loaded as sitecustomize in child processes (stdlib only) and installed with heavy=True where pandas / pyarrow run."""
import os, re
_FAKE = os.environ.get('E180V_DIR', '')
_RX = re.compile(r'^/kaggle/input/(?:competitions/)?enveda-casmi26-molecule-id-mass-spectra/(test\.parquet|sample_submission\.csv)$', re.I)
_DONE = set()
HITS = {}


def _map(p):
    if not _FAKE:
        return p
    try:
        s = os.fspath(p)
    except TypeError:
        return p
    if not isinstance(s, str) or ('test.parquet' not in s and 'sample_submission' not in s.lower()):
        return p
    m = _RX.match(os.path.normpath(s))
    if m is None:
        try:
            m = _RX.match(os.path.realpath(s))
        except Exception:
            m = None
    if m is None:
        return p
    new = os.path.join(_FAKE, 'test.parquet' if m.group(1).lower() == 'test.parquet' else 'sample_submission.csv')
    HITS[m.group(1)] = HITS.get(m.group(1), 0) + 1
    return new if isinstance(p, str) else type(p)(new)


def _wrap1(f):
    def g(file, *a, **k):
        return f(_map(file), *a, **k)
    g.__wrapped__ = f
    return g


def _patch_pd(pd):
    if not getattr(pd, '_e180v', False):
        pd.read_parquet, pd.read_csv, pd._e180v = _wrap1(pd.read_parquet), _wrap1(pd.read_csv), True


def _patch_pq(pq):
    if not getattr(pq, '_e180v', False):
        pq.read_table, pq.read_schema, pq.read_metadata = _wrap1(pq.read_table), _wrap1(pq.read_schema), _wrap1(pq.read_metadata)
        _pfi = pq.ParquetFile.__init__
        def _pf(self, source, *a, **k):
            return _pfi(self, _map(source), *a, **k)
        pq.ParquetFile.__init__ = _pf
        pq._e180v = True


class _Hook:
    """patch pandas / pyarrow.parquet right after a child process imports them"""
    T = {'pandas': _patch_pd, 'pyarrow.parquet': _patch_pq}
    def find_spec(self, name, path, target=None):
        if name not in self.T:
            return None
        import sys, importlib.util
        try:
            sys.meta_path.remove(self)
        except ValueError:
            return None
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None or not hasattr(spec.loader, 'exec_module'):
            return spec
        _o, _f = spec.loader.exec_module, self.T[name]
        class _L:
            def __init__(s, o): s.o = o
            def create_module(s, sp): return s.o.create_module(sp) if hasattr(s.o, 'create_module') else None
            def exec_module(s, m):
                _o(m)
                try:
                    _f(m)
                except Exception:
                    pass
        spec.loader = _L(spec.loader)
        return spec


def install(heavy=False):
    if not _FAKE:
        return
    import sys
    if 'light' not in _DONE:
        _DONE.add('light')
        import builtins, io, glob, pathlib
        builtins.open = io.open = _wrap1(io.open)
        _gg, _gi = glob.glob, glob.iglob
        glob.glob = lambda *a, **k: [_map(x) for x in _gg(*a, **k)]
        glob.iglob = lambda *a, **k: (_map(x) for x in _gi(*a, **k))
        _pg, _pr = pathlib.Path.glob, pathlib.Path.rglob
        pathlib.Path.glob = lambda self, *a, **k: (_map(x) for x in _pg(self, *a, **k))
        pathlib.Path.rglob = lambda self, *a, **k: (_map(x) for x in _pr(self, *a, **k))
        if 'pandas' in sys.modules:
            _patch_pd(sys.modules['pandas'])
        if 'pyarrow.parquet' in sys.modules:
            _patch_pq(sys.modules['pyarrow.parquet'])
        sys.meta_path.insert(0, _Hook())
    if heavy:
        import pandas as pd, pyarrow.parquet as pq
        _patch_pd(pd)
        _patch_pq(pq)
'''

SITE = r'''# e180v validation (ours): redirect in every child Python process, then chain any other sitecustomize
try:
    import e180v_redirect as _e180v
    _e180v.install(heavy=False)
except Exception as _e:
    import sys as _s
    print('e180v sitecustomize failed', repr(_e), file=_s.stderr)
try:
    import sys as _s, os as _o, importlib.util as _iu
    _me = _o.path.dirname(_o.path.abspath(__file__))
    for _p in _s.path:
        _f = _o.path.join(_p, 'sitecustomize.py')
        if _p and _o.path.abspath(_p) != _me and _o.path.isfile(_f):
            _sp = _iu.spec_from_file_location('_sitecustomize_chained', _f)
            _sp.loader.exec_module(_iu.module_from_spec(_sp))
            break
except Exception:
    pass
'''

SETUP = r'''# ==== ours (yasunorim, e3v/build_e180v.py): VALIDATION RUN on held-out molecules, never a submission ====
# Fake test = N molecules of aryanawasthiteykik/casmi26-e180-not-in-train (Enveda-180 timsTOF spectra of structures
# that are not in train.parquet), up to 3 spectra each, written with the competition's test schema to /tmp/e180v.
# Every later cell and child process reads it in place of the competition's test (e180v_redirect).
E180V = dict(N=__N__, SEED=__SEED__)
import os, sys, glob, json, time, numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
_t0 = time.time()
_FD = '/tmp/e180v'
os.makedirs(_FD, exist_ok=True)
_comp = next(p for p in ('/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra',
                         '/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra',
                         '/kaggle/input/enveda-casmi26-molecule-id-mass-spectra') if os.path.isfile(os.path.join(p, 'train.parquet')))
_real = pq.read_schema(os.path.join(_comp, 'test.parquet'))
_vis = pd.read_parquet(os.path.join(_comp, 'test.parquet'))
_trcols = set(pq.read_schema(os.path.join(_comp, 'train.parquet')).names)
_TADD = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+', '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-']   # the hidden test's 10 adducts
_tcols = [c for c in _real.names if c in _trcols and c not in ('molecule_id', 'spectrum_id', 'adduct', 'precursor_mz', 'ms2_mzs', 'num_peaks')
          and not c.startswith('ms2_')]
_tr = pq.read_table(os.path.join(_comp, 'train.parquet'), columns=sorted(set(_tcols) | {'adduct'}),
                    filters=[('ingest_lib', '=', 'enveda-180')]).to_pandas()
_tr = _tr[_tr.adduct.isin(_TADD)]
_ho = pd.read_parquet(sorted(glob.glob('/kaggle/input/**/e180_not_in_train.parquet', recursive=True), key=len)[0])
_ho = _ho[_ho.adduct.isin(set(_tr.adduct))].reset_index(drop=True)
_r = np.random.RandomState(E180V['SEED'])
_mols = sorted(_r.choice(sorted(_ho.ik14.unique()), E180V['N'], replace=False))
_ho = _ho[_ho.ik14.isin(set(_mols))].sample(frac=1.0, random_state=E180V['SEED']).groupby('ik14', sort=True).head(3)
_ids = {k: f'm_v{i:04d}' for i, k in enumerate(_mols)}
_tr_by = {a: g.reset_index(drop=True) for a, g in _tr.groupby('adduct')}
_rows = []
for _j, _h in enumerate(_ho.sort_values(['ik14']).itertuples(index=False)):
    _g = _tr_by[_h.adduct]
    _t = _g.iloc[_r.randint(len(_g))]
    _v = _vis.iloc[_r.randint(len(_vis))]
    _d = {}
    for _c in _real.names:
        if _c == 'molecule_id':
            _d[_c] = _ids[_h.ik14]
        elif _c == 'spectrum_id':
            _d[_c] = f's_v{_j:05d}'
        elif _c == 'adduct':
            _d[_c] = _h.adduct
        elif _c == 'precursor_mz':
            _d[_c] = float(_h.precursor_mz)
        elif _c == 'ms2_mzs':
            _d[_c] = list(map(float, _h.mzs))
        elif _c == 'num_peaks':
            _d[_c] = len(_h.mzs)
        elif _c == 'ms2_normalized_intensities':
            _d[_c] = list(map(float, _h.intensities))
        elif _c in _tcols:
            _d[_c] = _t[_c]          # same adduct: ionization mode, collision energy, instrument fields
        else:
            _d[_c] = _v[_c]
    _rows.append(_d)
_ft = pd.DataFrame(_rows, columns=list(_real.names))
_tb = pa.Table.from_pandas(_ft, preserve_index=False)
try:
    _tb = _tb.cast(_real)
except Exception as _e:
    print('E180V schema cast failed (kept as built):', repr(_e), flush=True)
pq.write_table(_tb, os.path.join(_FD, 'test.parquet'))
pd.DataFrame({'molecule_id': sorted(_ids.values()), 'smiles': 'CCO'}).to_csv(os.path.join(_FD, 'sample_submission.csv'), index=False)
for _f in os.listdir(_comp):
    if _f not in ('test.parquet', 'sample_submission.csv') and not os.path.exists(os.path.join(_FD, _f)):
        os.symlink(os.path.join(_comp, _f), os.path.join(_FD, _f))
_tru = _ho.drop_duplicates('ik14')[['ik14', 'smiles']].assign(molecule_id=lambda d: d.ik14.map(_ids))
_tru[['molecule_id', 'ik14', 'smiles']].sort_values('molecule_id').to_csv('/kaggle/working/val_truth.csv', index=False)
print('E180V fake test', _ft.molecule_id.nunique(), 'molecules', len(_ft), 'spectra | adducts',
      _ft.adduct.value_counts().to_dict(),
      '| columns from train', _tcols, '| from the visible test', [c for c in _real.names if c not in _tcols and c not in
      ('molecule_id', 'spectrum_id', 'adduct', 'precursor_mz', 'ms2_mzs', 'num_peaks') and not c.startswith('ms2_')], f'{time.time()-_t0:.0f}s', flush=True)
del _tr, _tr_by, _vis
# redirect module + sitecustomize for child processes
_SD = '/tmp/e180v_site'
os.makedirs(_SD, exist_ok=True)
open(os.path.join(_SD, 'e180v_redirect.py'), 'w').write(__REDIRECT__)
open(os.path.join(_SD, 'sitecustomize.py'), 'w').write(__SITE__)
os.environ['E180V_DIR'] = _FD
os.environ['PYTHONPATH'] = _SD + (os.pathsep + os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else '')
os.environ['KAGGLE_IS_COMPETITION_RERUN'] = '1'
os.environ['CASMI_TEST_PATH'] = os.path.join(_FD, 'test.parquet')
os.environ['CASMI_SAMPLE_PATH'] = os.path.join(_FD, 'sample_submission.csv')
sys.path.insert(0, _SD)
import e180v_redirect as _e180v
_e180v.install(heavy=True)
_VDEV = 'cuda' if os.path.exists('/dev/nvidia0') else 'cpu'   # the outer neural scorer's device argument
print('E180V redirect on | glob test.parquet ->', sorted(glob.glob('/kaggle/input/**/test.parquet', recursive=True), key=len)[:2],
      '| device', _VDEV, '| CPUs', os.cpu_count(), flush=True)
'''.replace("__N__", str(N)).replace("__SEED__", str(SEED)).replace("__REDIRECT__", repr(REDIRECT)).replace("__SITE__", repr(SITE))

i_sess = one(lambda s: s.startswith("# ── Session: paths, run mode"), "session cell")
cells.insert(i_sess, code_cell(SETUP))
# the session cell must now see the fake test as a scoring run
i_sess += 1
ss = S(cells[i_sess])
assert ss.count("IS_RERUN = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or TEST_SIGNATURE != ") == 1
_ca = "assert COMP is not None, 'Attach the competition data (enveda-CASMI26-molecule-id-mass-spectra)'"
assert ss.count(_ca) == 1
cells[i_sess]["source"] = ss.replace(_ca, _ca + "\nCOMP = Path('/tmp/e180v')   # ours (e180v): the fake test (train.parquet is a symlink to the competition's)")

# outer neural scorer calls: device argument
nn = 0
for c in cells:
    if c["cell_type"] != "code":
        continue
    s = S(c)
    k = s.count(".parquet', 'cuda'],")
    if k:
        c["source"] = s.replace(".parquet', 'cuda'],", ".parquet', _VDEV],   # ours (e180v): 'cpu' without a GPU")
        nn += k
assert nn == 3, nn

# fc / fw cells
i_fc = one(lambda s: s.startswith('"""Bounded shortlist rerankers') and "formula_consensus" in s, "fc cell")
i_fw = one(lambda s: s.startswith("# ===== Forward MS/MS Isomer Fusion v2"), "fw cell")
assert i_fw == i_fc + 1, (i_fc, i_fw)
if FWB > 0:
    s = S(cells[i_fw])
    assert s.count("_fw_budget(1500.0)") == 2
    cells[i_fw]["source"] = s.replace("_fw_budget(1500.0)", f"_fw_budget({FWB:.1f})   # ours (e180v): CPU coverage")

SNAP = """# ==== ours (e180v): save submission.csv ({tag}) ====
import shutil as _vsh, os as _vos
if _vos.path.isfile('/kaggle/working/submission.csv'):
    _vsh.copy('/kaggle/working/submission.csv', '/kaggle/working/{fn}')
    print('E180V saved {fn}', flush=True)
"""

ARM = r'''# ==== ours (e180v): arm fw (no fc) = fw's own rerank_multi on S0 with the same ICE / GL predictions ====
import json as _vj, pandas as _vpd
from rdkit import Chem as _vC
from rdkit.Chem import rdMolDescriptors as _vrd
_VA = dict(fw_status=str(globals().get('_FW', {}).get('status')), fc_changed_sets=0)
def _v_fw(df, ice, gl):
    out = []
    for _m, _raw in zip(df.molecule_id.astype(str), df.smiles):
        _c = [s for s in str(_raw).split(';') if s]
        if len(_c) < 2:
            out.append(';'.join(_c)); continue
        _t = _c[:25]
        _f = []
        for _s in _t:
            _mm = _vC.MolFromSmiles(str(_s))
            _f.append(_vrd.CalcMolFormula(_mm) if _mm is not None else '')
        _im, _gm = ice.get(_m, {}), gl.get(_m, {})
        _o = _gl_fuse.rerank_multi(_t, None, [1.0 / (i + 1) for i in range(len(_t))], _f,
                                   [_im if isinstance(_im, dict) else {}, _gm if isinstance(_gm, dict) else {}],
                                   [0.5, 0.5], top_n=25, min_covered=2)
        out.append(';'.join([_t[i] for i in _o] + _c[25:]))
    return out
try:
    _s0 = _vpd.read_csv('/kaggle/working/val_S0_prefc.csv', dtype=str, keep_default_na=False)
    _s1 = _vpd.read_csv('/kaggle/working/val_S1_postfc.csv', dtype=str, keep_default_na=False)
    _b = _vpd.read_csv('/kaggle/working/submission.csv', dtype=str, keep_default_na=False)
    _VA['fc_changed_lists'] = int((_s0.smiles != _s1.smiles).sum())
    _VA['fc_changed_top1'] = int((_s0.smiles.str.split(';').str[0] != _s1.smiles.str.split(';').str[0]).sum())
    _VA['fc_changed_sets'] = int(sum(set(a.split(';')[:25]) != set(b.split(';')[:25]) for a, b in zip(_s0.smiles, _s1.smiles)))
    if _VA['fw_status'] == 'written':
        _ice = globals().get('_ice_out') if isinstance(globals().get('_ice_out'), dict) else {}
        _gl = globals().get('_gl_out') if isinstance(globals().get('_gl_out'), dict) else {}
        _rep = _v_fw(_s1, _ice, _gl)
        _VA['replay_equal_fw_output'] = int(sum(a == b for a, b in zip(_rep, _b.smiles)))
        _VA['replay_rows'] = len(_rep)
        _a = _s0.copy(); _a['smiles'] = _v_fw(_s0, _ice, _gl)
    else:   # fw did not write: both arms are the lists before fw
        _a = _s0.copy()
    _a.to_csv('/kaggle/working/val_armA_fw.csv', index=False)
    _b.to_csv('/kaggle/working/val_armB_fwfc.csv', index=False)
    _VA['status'] = 'ok'
except Exception as _ve:
    import traceback; traceback.print_exc()
    _VA['status'] = 'failed: ' + repr(_ve)
print('E180V ARMS', _vj.dumps(_VA), flush=True)
_vj.dump(_VA, open('/kaggle/working/val_arms.json', 'w'), indent=1)
'''

SCORE = r'''# ==== ours (e180v): rank of the held-out structure in every saved stage and both arms ====
import glob as _vg, json as _vj, numpy as _vnp, pandas as _vpd
from rdkit import Chem as _vC, RDLogger as _vRL
_vRL.DisableLog('rdApp.*')
_tru = _vpd.read_csv('/kaggle/working/val_truth.csv', dtype=str)
_tk = dict(zip(_tru.molecule_id, _tru.ik14))
_kc = {}
def _ik(s):
    if s not in _kc:
        _m = _vC.MolFromSmiles(s)
        try:
            _kc[s] = _vC.MolToInchiKey(_m)[:14] if _m is not None else None
        except Exception:
            _kc[s] = None
    return _kc[s]
_files = sorted(_vg.glob('/kaggle/working/val_st*.csv')) + ['/kaggle/working/val_S0_prefc.csv', '/kaggle/working/val_S1_postfc.csv',
                                                             '/kaggle/working/val_armA_fw.csv', '/kaggle/working/val_armB_fwfc.csv']
_R, _sum = {}, {}
for _f in _files:
    try:
        _s = _vpd.read_csv(_f, dtype=str, keep_default_na=False)
    except Exception:
        continue
    _r = {}
    for _m, _l in zip(_s.molecule_id.astype(str), _s.smiles):
        if _m in _tk:
            _ks = [_ik(x) for x in str(_l).split(';')[:25]]
            _r[_m] = next((i + 1 for i, k in enumerate(_ks) if k is not None and k == _tk[_m]), 0)
    _nm = _f.split('/')[-1][:-4]
    _R[_nm] = _r
    _a = _vnp.array(list(_r.values()))
    _sum[_nm] = dict(n=len(_a), top1=int((_a == 1).sum()), mrr=round(float(_vnp.mean(_vnp.where(_a > 0, 1.0 / _vnp.maximum(_a, 1), 0))), 5),
                     hit5=int(((_a > 0) & (_a <= 5)).sum()), hit25=int((_a > 0).sum()))
    print('E180V SCORE', _nm, _sum[_nm], flush=True)
_rk = _vpd.DataFrame(_R); _rk.index.name = 'molecule_id'
_rk.to_csv('/kaggle/working/val_ranks.csv')
if {'val_armA_fw', 'val_armB_fwfc'} <= set(_rk.columns):
    _A, _B = _rk['val_armA_fw'].values, _rk['val_armB_fwfc'].values
    _w, _l = int(((_B == 1) & (_A != 1)).sum()), int(((_A == 1) & (_B != 1)).sum())
    _rr = lambda x: _vnp.where(x > 0, 1.0 / _vnp.maximum(x, 1), 0.0)
    _sum['pair'] = dict(fc_wins_top1=_w, fc_losses_top1=_l, net=_w - _l, mrr_diff=round(float(_vnp.mean(_rr(_B) - _rr(_A))), 5),
                        rank_changed=int((_A != _B).sum()))
    print('E180V PAIR', _sum['pair'], flush=True)
_sum['redirect_hits'] = dict(getattr(_e180v, 'HITS', {}))
_vj.dump(_sum, open('/kaggle/working/val_summary.json', 'w'), indent=1)
'''

# snapshots of every outer stage from the pipeline on, the fc pair files, the arm cell and the scoring cell
i_bundle = one(lambda s: s.startswith("BUNDLE = materialise_sources()"), "bundle cell")
i_clean = one(lambda s: "drop scratch trees from /kaggle/working" in s, "cleanup cell")
assert i_clean == i_fw + 1, (i_clean, i_fw)
cells.insert(i_clean, code_cell(SCORE))
cells.insert(i_clean, code_cell(ARM))
cells.insert(i_fw, code_cell(SNAP.format(tag="after fc, before fw", fn="val_S1_postfc.csv")))
cells.insert(i_fc, code_cell(SNAP.format(tag="before fc", fn="val_S0_prefc.csv")))
k = 0
for i in reversed(range(i_bundle, i_fc)):
    if cells[i]["cell_type"] == "code":
        cells.insert(i + 1, code_cell(SNAP.format(tag=f"after outer cell {i}", fn=f"val_st{i:02d}.csv")))
        k += 1

assert cells[0]["cell_type"] == "markdown"
cells[0]["source"] = (f"# casmi26 e3v {name} (yasunorim) -- VALIDATION RUN, not a submission\n\n"
                      f"Held-out test: {N} molecules of aryanawasthiteykik/casmi26-e180-not-in-train (CC BY 4.0), seed {SEED}. "
                      "Pipeline = the notebook below (" + S(cells[0]).split("\n", 1)[0].lstrip("# ") + "), unchanged except the "
                      "validation edits listed in enveda-casmi26/kernels/e3v/build_e180v.py (fake test + path redirect, CPU "
                      "fallbacks where no GPU, stage snapshots, both arms of the fc pair, scoring).\n\n" + S(cells[0]))
for c in cells:
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
OUT = os.path.join(HERE, name)
os.makedirs(OUT, exist_ok=True)
json.dump(nb, open(os.path.join(OUT, "main.ipynb"), "w", encoding="utf-8"), indent=None, separators=(",", ":"))

meta = json.load(open(_arg("meta", os.path.join(os.path.dirname(src), "meta_fwfc.json"), str)))
meta.update(id=f"yasunorim/casmi26-e3v-{name}", title=f"casmi26 e3v {name}")
meta["dataset_sources"] = list(meta["dataset_sources"]) + ["aryanawasthiteykik/casmi26-e180-not-in-train"]
if ACC == "gpu":
    meta.update(enable_gpu="true", enable_tpu="false", machine_shape="NvidiaTeslaT4")
elif ACC == "tpu":
    meta.update(enable_gpu="false", enable_tpu="true", machine_shape="TpuV5E8")
else:
    meta.update(enable_gpu="false", enable_tpu="false")
    meta.pop("machine_shape", None)
json.dump(meta, open(os.path.join(OUT, "kernel-metadata.json"), "w"), indent=2)
print("wrote", meta["id"], ACC, "n", N, "seed", SEED, "fwb", FWB, "snapshots", k, "cells", len(cells), "bytes",
      os.path.getsize(os.path.join(OUT, "main.ipynb")))
