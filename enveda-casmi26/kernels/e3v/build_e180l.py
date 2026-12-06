"""Light validation kernel (no submission, CPU, no queue): the e180p part arms without re-running the pipeline.

    python build_e180l.py SRC_DIR NAME [iceb=14000] [glb=6000] [srck=yasunorim/casmi26-e3v-tpu400]

SRC_DIR is an e180p notebook (build_e180p.py, e.g. ./tpu400p). The ranking pipeline is NOT re-run: its saved lists
(val_S0_prefc.csv / val_S1_postfc.csv), frozen_candidate_evidence.parquet and the two neural score tables are read from
the finished e3v kernel `srck` (same 400 held-out molecules, same seed; val_truth.csv is checked to be identical).
Kept cells: configuration, the e180v fake test + redirect, the session cell, then a restore cell (ours), the fw cell
(ICEBERG / GLACIER on S1 exactly as in the pipeline, budgets raised for a 4-core CPU: ICE `iceb` s, GLACIER `glb` s),
the fw / fwfc arm cell, the e180p parts cell (dualfp / FCLC / SDR, public code unchanged; its extra AS355 GLACIER run
also gets `glb`), scoring and cleanup. Writes ./NAME/main.ipynb and kernel-metadata.json (yasunorim/casmi26-e3v-NAME).
On 4 CPU cores ICEBERG / GLACIER cover what their budgets allow; molecules they do not reach have no forward scores,
so the parts (which need them) leave those molecules as they are. The coverage is in the log and val_parts.json.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
src_dir, name = sys.argv[1], sys.argv[2]
_arg = lambda k, d, f=int: next((f(a.split("=", 1)[1]) for a in sys.argv[3:] if a.startswith(k + "=")), d)  # noqa: E731
ICEB = _arg("iceb", 14000)
GLB = _arg("glb", 6000)
SRCK = _arg("srck", "yasunorim/casmi26-e3v-tpu400", str)
nb = json.load(open(os.path.join(src_dir, "main.ipynb"), encoding="utf-8"))
cells = nb["cells"]
S = lambda c: "".join(c["source"]) if isinstance(c["source"], list) else c["source"]  # noqa: E731


def code_cell(s):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s}


def one(pred, what):
    hits = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and pred(S(c))]
    assert len(hits) == 1, (what, hits)
    return cells[hits[0]]


c_cfg = one(lambda s: s.startswith("# ── Configuration"), "config")
c_set = one(lambda s: s.startswith("# ==== ours (yasunorim, e3v/build_e180v.py): VALIDATION RUN"), "setup")
c_ses = one(lambda s: s.startswith("# ── Session: paths, run mode"), "session")
c_fw = one(lambda s: s.startswith("# ===== Forward MS/MS Isomer Fusion v2"), "fw")
c_arm = one(lambda s: s.startswith("# ==== ours (e180v): arm fw (no fc)"), "arm")
c_par = one(lambda s: s.startswith("# ==== ours (e180p): public 0.521-lineage parts"), "parts")
c_sco = one(lambda s: s.startswith("# ==== ours (e180v): rank of the held-out structure"), "score")
c_cln = one(lambda s: "drop scratch trees from /kaggle/working" in s, "cleanup")

fw = S(c_fw)
assert fw.count("_fw_budget(3000.0)   # ours (e180v): CPU coverage") == 2
_i = fw.index("_fw_budget(3000.0)   # ours (e180v): CPU coverage")
fw = (fw[:_i] + f"_fw_budget({ICEB:.1f})   # ours (e180l): 4-core CPU coverage (ICEBERG)" +
      fw[_i + len("_fw_budget(3000.0)   # ours (e180v): CPU coverage"):])
fw = fw.replace("_fw_budget(3000.0)   # ours (e180v): CPU coverage", f"_fw_budget({GLB:.1f})   # ours (e180l): 4-core CPU coverage (GLACIER)")
c_fw["source"] = fw
par = S(c_par)
assert par.count("_fw_budget(3000.0)") == 1
c_par["source"] = par.replace("_fw_budget(3000.0)", f"_fw_budget({GLB:.1f})")

RESTORE = r'''# ==== ours (e180l): restore the pipeline's saved lists from the finished e3v kernel (no pipeline re-run) ====
import glob as _lg, os as _los, shutil as _lsh, subprocess as _lsp, sys as _lsys
import pandas as _lpd
_LW = '/kaggle/working'
def _lfind(fn):
    h = sorted(_lg.glob('/kaggle/input/**/' + fn, recursive=True), key=len)
    h = [p for p in h if 'casmi26-e3v-' in p] or h
    assert h, fn
    return h[0]
for _f in ('val_S0_prefc.csv', 'val_S1_postfc.csv', 'frozen_candidate_evidence.parquet', 'neural_public.parquet', 'neural_ours.parquet'):
    _lsh.copy(_lfind(_f), _los.path.join(_LW, _f))
_lsh.copy(_los.path.join(_LW, 'val_S1_postfc.csv'), _los.path.join(_LW, 'submission.csv'))
_t_old = _lpd.read_csv(_lfind('val_truth.csv'), dtype=str)
_t_new = _lpd.read_csv(_los.path.join(_LW, 'val_truth.csv'), dtype=str)
assert _t_old.equals(_t_new), 'fake test differs from the source kernel'
_s1 = _lpd.read_csv(_los.path.join(_LW, 'val_S1_postfc.csv'), dtype=str)
assert sorted(_s1.molecule_id) == sorted(_t_new.molecule_id)
try:
    import rdkit  # noqa: F401
except Exception:
    from pip._vendor.packaging.tags import sys_tags as _lst
    from pip._vendor.packaging.utils import parse_wheel_filename as _lpw
    _ok = set(_lst())
    _wh = [p for p in sorted(_lg.glob('/kaggle/input/**/rdkit*.whl', recursive=True)) if _ok.intersection(_lpw(_los.path.basename(p))[3])]
    assert _wh, 'no rdkit wheel for this python'
    print(_lsp.run([_lsys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', _wh[0]], capture_output=True, text=True).stdout[-300:])
RUN_PIPELINE, PIPELINE_DONE, PUB_BUNDLE, OURS_BUNDLE = True, True, 'public', 'ours'   # what SDR checks (the bundles differ)
print('E180L restored from the source kernel | molecules', len(_s1), '| IS_RERUN', IS_RERUN, '| CPUs', _los.cpu_count(), flush=True)
'''

md = {"cell_type": "markdown", "metadata": {}, "source":
      f"# casmi26 e3v {name} (yasunorim) -- VALIDATION RUN, not a submission\n\nLight run of the e180p part arms "
      f"(public dualfp / FCLC / SDR from coder057 casmi26-exp420-0521-an2-dualfp-sdr v1, code unchanged) on the 400 held-out "
      f"molecules of aryanawasthiteykik/casmi26-e180-not-in-train: the pipeline's saved lists come from {SRCK}; only ICEBERG / "
      f"GLACIER and the parts run here (enveda-casmi26/kernels/e3v/build_e180l.py). The pipeline cells below are the public "
      f"notebook's, as credited in that run."}
nb["cells"] = [md, c_cfg, c_set, c_ses, code_cell(RESTORE), c_fw, c_arm, c_par, c_sco, c_cln]
OUT = os.path.join(HERE, name)
os.makedirs(OUT, exist_ok=True)
json.dump(nb, open(os.path.join(OUT, "main.ipynb"), "w", encoding="utf-8"), indent=None, separators=(",", ":"))
meta = json.load(open(os.path.join(src_dir, "kernel-metadata.json")))
meta.update(id=f"yasunorim/casmi26-e3v-{name}", title=f"casmi26 e3v {name}", enable_gpu="false", enable_tpu="false")
meta.pop("machine_shape", None)
meta["kernel_sources"] = list(meta.get("kernel_sources", [])) + [SRCK]
json.dump(meta, open(os.path.join(OUT, "kernel-metadata.json"), "w"), indent=2)
print("wrote", meta["id"], "cells", len(nb["cells"]), "bytes", os.path.getsize(os.path.join(OUT, "main.ipynb")), "iceb", ICEB, "glb", GLB)
