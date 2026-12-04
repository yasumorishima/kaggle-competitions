"""Validation kernel (no submission): the e3v 400-molecule run plus paired arms for the public 0.521-lineage parts.

    python build_e180p.py SRC_DIR NAME

SRC_DIR holds an e3v notebook written by build_e180v.py (e.g. ./tpu400, fwb=3000). This writes ./NAME/main.ipynb and
kernel-metadata.json (kernel yasunorim/casmi26-e3v-NAME, TPU v5e-8 machine, CPU only). The pipeline, the fake test and
the fw / fwfc arms are unchanged; one cell is added after the arm cell (before scoring):

  * GL policies: H1N1 (the i512 fw cell's own GLACIER output, as in e3v-tpu400) and AS355 (k521's policy: the
    exp355 covered-only GLACIER input = the ICE input; one extra GLACIER run, same budget). ICE is shared.
  * base arm per policy = fw's rerank_multi on S1 (after fc, as fc runs before fw in the 0.521 lineage) with that GL.
  * part arms on each base, public code unchanged (../e3/pub_*.py):
      dualfp  coder057 exp420 v1 cell 37 _nn_dualfp_unlocked on fw's top 25 (as inside the public fw cell)
      fclc    coder057 exp420 v1 cell 38 (forward consensus leader correction), run on submission.csv
      sdr     coder057 exp420 v1 cell 39 (= ../e3/pub_sdr.py), run on submission.csv
      all     dualfp -> fclc -> sdr (the exp420 order)
    submission.csv is restored afterwards. Files val_p_<policy>_<arm>.csv; the scoring cell ranks them too.
  * ICE / GL score dicts are saved (val_ice.json, val_gl_h1n1.json, val_gl_as355.json) for later reading.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E3 = os.path.join(HERE, "..", "e3")
src_dir, name = sys.argv[1], sys.argv[2]
nb = json.load(open(os.path.join(src_dir, "main.ipynb"), encoding="utf-8"))
cells = nb["cells"]
S = lambda c: "".join(c["source"]) if isinstance(c["source"], list) else c["source"]  # noqa: E731


def code_cell(s):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s}


def one(pred, what):
    hits = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and pred(S(c))]
    assert len(hits) == 1, (what, hits)
    return hits[0]


i_arm = one(lambda s: s.startswith("# ==== ours (e180v): arm fw (no fc)"), "arm cell")
i_score = one(lambda s: s.startswith("# ==== ours (e180v): rank of the held-out structure"), "score cell")
assert i_score == i_arm + 1
i_fw = one(lambda s: s.startswith("# ===== Forward MS/MS Isomer Fusion v2"), "fw cell")
assert "_fw_budget(3000.0)" in S(cells[i_fw]), "SRC must be built with fwb=3000"

PUB_DUALFP = open(os.path.join(E3, "pub_dualfp.py"), encoding="utf-8").read()
PUB_FCLC = open(os.path.join(E3, "pub_fclc.py"), encoding="utf-8").read()
PUB_SDR = open(os.path.join(E3, "pub_sdr.py"), encoding="utf-8").read()
assert PUB_FCLC.rstrip().endswith("run_fclc()") and "run_sdr()" in PUB_SDR

PARTS = r'''# ==== ours (e180p): public 0.521-lineage parts (dualfp / FCLC / SDR, code unchanged) as paired arms ====
import json as _pj, os as _pos, shutil as _psh, time as _pt, traceback as _ptb
import pandas as _ppd
_P0 = _pt.time()
_PW = '/kaggle/working'
_PA = dict(status='not run')
_PUB_DUALFP, _PUB_FCLC, _PUB_SDR = __DUALFP__, __FCLC__, __SDR__
exec(_PUB_DUALFP, globals())          # defines _nn_dualfp_unlocked (public, unchanged)


def _p_dump(d, fn):
    try:
        _pj.dump({str(k): ({str(a): (None if b is None else float(b)) for a, b in v.items()} if isinstance(v, dict) else None)
                  for k, v in d.items()}, open(_pos.path.join(_PW, fn), 'w'))
    except Exception as _e:
        print('E180P dump failed', fn, repr(_e), flush=True)


def _p_dualfp(df, ice, gl):
    out = []
    for _m, _raw in zip(df.molecule_id.astype(str), df.smiles):
        _c = [s for s in str(_raw).split(';') if s]
        if len(_c) < 2:
            out.append(';'.join(_c)); continue
        _im, _gm = ice.get(_m, {}), gl.get(_m, {})
        out.append(';'.join(_nn_dualfp_unlocked(_c[:25], _im, _gm) + _c[25:]))
    d = df.copy(); d['smiles'] = out
    return d


def _p_cell(df, src, ice, gl, tag):
    """run a public cell that rewrites /kaggle/working/submission.csv on df; returns the rewritten frame"""
    _sp = _pos.path.join(_PW, 'submission.csv')
    df.to_csv(_sp, index=False)
    ns = dict(globals())
    ns.update(_ice_out=ice, _gl_out=gl, _FW=dict(_FW, status='written'))
    try:
        exec(src, ns)
    except Exception as _e:
        _ptb.print_exc()
        _PA[tag + '_error'] = repr(_e)[:300]
    return _ppd.read_csv(_sp, dtype=str, keep_default_na=False)


try:
    _psh.copy(_pos.path.join(_PW, 'submission.csv'), _pos.path.join(_PW, 'val_p_submission_backup.csv'))
    _s1 = _ppd.read_csv(_pos.path.join(_PW, 'val_S1_postfc.csv'), dtype=str, keep_default_na=False)
    _ice = globals().get('_ice_out') if isinstance(globals().get('_ice_out'), dict) else {}
    _glh = globals().get('_gl_out') if isinstance(globals().get('_gl_out'), dict) else {}
    _gla = {}
    if _FW.get('status') == 'written':
        _b, _g = _fw_budget(3000.0)
        if _b >= 120.0:
            _pt1 = _pt.time()
            _gla = _gl_fuse.run_gl(_gl_pkg, _items, workdir='/kaggle/working/gl_work_as355', device=_dev, budget_s=_b, site=_FW_SITE,
                                   wheels=_pos.path.join(_ice_pkg, 'wheels'), grace_s=_g)
            _gla = _gla if isinstance(_gla, dict) else {}
            _PA['gl_as355'] = dict(budget=round(_b), seconds=round(_pt.time() - _pt1), meta=_fw_meta('/kaggle/working/gl_work_as355', 'gl_out.json'))
    _p_dump(_ice, 'val_ice.json'); _p_dump(_glh, 'val_gl_h1n1.json'); _p_dump(_gla, 'val_gl_as355.json')
    _PA['mols'] = dict(ice=sum(1 for v in _ice.values() if isinstance(v, dict) and v), gl_h1n1=sum(1 for v in _glh.values() if isinstance(v, dict) and v),
                       gl_as355=sum(1 for v in _gla.values() if isinstance(v, dict) and v))
    for _tag, _gl in (('h1n1', _glh), ('as355', _gla)):
        if not _gl:
            _PA[_tag] = 'no GL scores'
            continue
        _base = _s1.copy(); _base['smiles'] = _v_fw(_s1, _ice, _gl)
        _arms = dict(base=_base)
        _arms['dualfp'] = _p_dualfp(_base, _ice, _gl)
        _arms['fclc'] = _p_cell(_base, _PUB_FCLC, _ice, _gl, _tag + '_fclc')
        _arms['sdr'] = _p_cell(_base, _PUB_SDR, _ice, _gl, _tag + '_sdr')
        _arms['all'] = _p_cell(_p_cell(_arms['dualfp'], _PUB_FCLC, _ice, _gl, _tag + '_all_fclc'), _PUB_SDR, _ice, _gl, _tag + '_all_sdr')
        _st = {}
        for _k, _d in _arms.items():
            assert _d.molecule_id.tolist() == _s1.molecule_id.tolist(), (_tag, _k)
            for _x, _y in zip(_d.smiles, _s1.smiles):
                assert sorted(_x.split(';')) == sorted(_y.split(';')), (_tag, _k, 'candidate set')
            _d.to_csv(_pos.path.join(_PW, f'val_p_{_tag}_{_k}.csv'), index=False)
            _st[_k] = dict(lists_changed=int((_d.smiles != _base.smiles).sum()),
                           top1_changed=int((_d.smiles.str.split(';').str[0] != _base.smiles.str.split(';').str[0]).sum()))
        _PA[_tag] = _st
    _PA['status'] = 'ok'
except Exception as _pe:
    _ptb.print_exc()
    _PA['status'] = 'failed: ' + repr(_pe)[:300]
finally:
    _psh.copy(_pos.path.join(_PW, 'val_p_submission_backup.csv'), _pos.path.join(_PW, 'submission.csv'))
_PA['seconds'] = round(_pt.time() - _P0)
print('E180P PARTS', _pj.dumps(_PA, default=str), flush=True)
_pj.dump(_PA, open(_pos.path.join(_PW, 'val_parts.json'), 'w'), indent=1, default=str)
'''.replace("__DUALFP__", repr(PUB_DUALFP)).replace("__FCLC__", repr(PUB_FCLC)).replace("__SDR__", repr(PUB_SDR))

cells.insert(i_score, code_cell(PARTS))
i_score += 1
ss = S(cells[i_score])
old = "'/kaggle/working/val_armA_fw.csv', '/kaggle/working/val_armB_fwfc.csv']"
assert ss.count(old) == 1
cells[i_score]["source"] = ss.replace(old, old + " + sorted(_vg.glob('/kaggle/working/val_p_*_*.csv'))")

cells[0]["source"] = (f"# casmi26 e3v {name} (yasunorim) -- VALIDATION RUN, not a submission: + public parts dualfp / FCLC / SDR "
                      "(coder057 casmi26-exp420-0521-an2-dualfp-sdr v1 cells 37-39, unchanged) as paired arms "
                      "(enveda-casmi26/kernels/e3v/build_e180p.py)\n\n" + S(cells[0]))
OUT = os.path.join(HERE, name)
os.makedirs(OUT, exist_ok=True)
json.dump(nb, open(os.path.join(OUT, "main.ipynb"), "w", encoding="utf-8"), indent=None, separators=(",", ":"))
meta = json.load(open(os.path.join(src_dir, "kernel-metadata.json")))
meta.update(id=f"yasunorim/casmi26-e3v-{name}", title=f"casmi26 e3v {name}")
json.dump(meta, open(os.path.join(OUT, "kernel-metadata.json"), "w"), indent=2)
print("wrote", meta["id"], "cells", len(cells), "bytes", os.path.getsize(os.path.join(OUT, "main.ipynb")))
