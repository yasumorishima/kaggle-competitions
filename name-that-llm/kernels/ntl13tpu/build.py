# ntl13 on TPU: data code of the ntl13 worker (kernels/ntl13/build.py) + our JAX trainer (jax_main.py) -> main.py
#   python3 build.py [copy of the script]
import pathlib, json, sys, subprocess, tempfile
here = pathlib.Path(__file__).resolve().parent; w = pathlib.Path(tempfile.mkdtemp()) / "w.py"
subprocess.run([sys.executable, str(here.parent / "ntl13/build.py"), str(w)], check=True, capture_output=True)
import ast
lit = next(n.args[0].value for n in ast.walk(ast.parse((here.parent / "ntl13/train/main.py").read_text()))
           if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "write")     # the worker as shipped: Open Pool v19 pin + worker
src = lit; assert "_ordered_sha" in src and "MEMBERS" in src; head = src[:src.index("def find_resume():")]
head = head.replace("import os, sys, time, glob, json, math, pickle, datetime\n", 'import os, sys, time, glob, json, math, pickle, datetime\nos.environ.setdefault("TOKENIZERS_PARALLELISM", "true")\n', 1)
pre = '''import importlib.util as _iu, subprocess as _sp, sys as _sy
_miss = [m for m in ("transformers", "safetensors", "tokenizers", "pyarrow", "pandas") if _iu.find_spec(m) is None]
print("missing in the image:", _miss, flush=True)
if _miss: _sp.run([_sy.executable, "-m", "pip", "install", "-q"] + _miss, check=True)
'''
out = pre + head + (here / "jax_main.py").read_text(); compile(out, "main", "exec"); (here / "main.py").write_text(out)
m = json.loads((here.parent / "ntl13/train/kernel-metadata.json").read_text())
m.update(id="yasunorim/ntl13-tpu", title="ntl13-tpu", enable_gpu=False, enable_tpu=True, machine_shape="TpuV5E8", enable_internet=True)
(here / "kernel-metadata.json").write_text(json.dumps(m, indent=1))
if len(sys.argv) > 1: pathlib.Path(sys.argv[1]).write_text(out)
print("wrote", here, len(out))
