# ntl14-dom (torch, T4 x2): header of kernels/ntl10/qlr4_train.py (ours: constants, own LoRA, Reader) + dom_torch.py (ours),
# launched with torch.distributed.run like ntl10.   python3 build.py [copy of the worker] -> kernels/ntl14dom/train
import json, pathlib, sys
here = pathlib.Path(__file__).resolve().parent; T = here.parent / "ntl10"
src = (T / "qlr4_train.py").read_text(); head = src[:src.index("# ---- data (rank 0 only")]
worker = head + (here / "dom_torch.py").read_text(); compile(worker, "worker", "exec")
launcher = f'''# ntl14-dom launcher (yasunorim, kaggle-notes #26): writes the own worker and runs it on every GPU with torch.distributed.run.
import os, sys, time, subprocess
os.makedirs("/kaggle/tmp/dom", exist_ok=True)
W = "/kaggle/tmp/dom/worker.py"
open(W, "w").write({worker!r})
import torch
ng = max(1, torch.cuda.device_count())
env = dict(os.environ, QLR_T0=str(time.time()), QLR_TMP="/kaggle/tmp/dom", QLR_OUT="/kaggle/working/dom", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", TOKENIZERS_PARALLELISM="false")
cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={{ng}}", W]
print("launch", cmd, flush=True)
p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout: print(line, end="", flush=True)
rc = p.wait(); print("worker exit", rc, flush=True)
assert rc == 0, f"worker failed ({{rc}})"
'''
d = here / "train"; d.mkdir(exist_ok=True); (d / "main.py").write_text(launcher)
m = json.loads((T / "train" / "kernel-metadata.json").read_text())
m.update(id="yasunorim/ntl14-dom", title="ntl14-dom", dataset_sources=[], kernel_sources=["yasunorim/ntl13-tpu"])
(d / "kernel-metadata.json").write_text(json.dumps(m, indent=1))
if len(sys.argv) > 1: pathlib.Path(sys.argv[1]).write_text(worker)
print("wrote", d, len(worker))
