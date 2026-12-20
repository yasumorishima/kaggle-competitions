# ntl10 (yasunorim, kaggle-notes #26, 12-19): own Qwen3-4B LoRA reader on the Open Pool v19 (data only), data-parallel on T4 x2 (Kaggle "NvidiaTeslaT4" = the 2-GPU T4 box).
#   python3 build.py train          -> kernels/ntl10/train  (yasunorim/ntl-qlr4-train, GPU T4 x2, no internet, no submission)
#   python3 build.py resume         -> kernels/ntl10/resume (yasunorim/ntl-qlr4-resume: mounts the train kernel's output and
#                                      continues from its resume.pt; only needed if the first run stops before the planned steps)
# The kernel's main.py is a launcher: it writes the worker (pin of the pool v19 + qlr4_train.py) to /kaggle/tmp and runs it with
# torch.distributed.run, one process per GPU (a script kernel may run under ipykernel, where mp.spawn cannot pickle __main__).
import json, re, sys, pathlib
here = pathlib.Path(__file__).parent
which = sys.argv[1] if len(sys.argv) > 1 else "train"
fam = (here.parent / "ntl6" / "ours_famev.py").read_text()
pin = "import hashlib, json\n" + re.search(r"N_V19 = .*?\n", fam).group(0) + re.search(r"PREFIX_SHA = .*?\n", fam).group(0) \
      + re.search(r"_COLS = \[.*?\]\n", fam, re.S).group(0) + re.search(r"def _ordered_sha\(df\):.*?return d\.hexdigest\(\)\n", fam, re.S).group(0)
worker = "# --- pin of the Open Pool v19 (from kernels/ntl6/ours_famev.py) ---\n" + pin + "\n" + (here / "qlr4_train.py").read_text()
env = {"QLR_RESUME": "1"} if which == "resume" else {}
launcher = f'''# ntl10 launcher (yasunorim, kaggle-notes #26): writes the own worker and runs it on every GPU with torch.distributed.run.
import os, sys, time, subprocess
os.makedirs("/kaggle/tmp/qlr4", exist_ok=True)
W = "/kaggle/tmp/qlr4/worker.py"
open(W, "w").write({worker!r})
import torch
ng = max(1, torch.cuda.device_count())
env = dict(os.environ, QLR_T0=str(time.time()), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", TOKENIZERS_PARALLELISM="false", **{env!r})
cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={{ng}}", W]
print("launch", cmd, flush=True)
p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout: print(line, end="", flush=True)
rc = p.wait(); print("worker exit", rc, flush=True)
assert rc == 0, f"worker failed ({{rc}})"
'''
d = here / which; d.mkdir(exist_ok=True); (d / "main.py").write_text(launcher)
meta = {"id": f"yasunorim/ntl-qlr4-{which}", "title": f"ntl-qlr4-{which}", "code_file": "main.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False, "machine_shape": "NvidiaTeslaT4",
        "enable_internet": False, "dataset_sources": ["yasunorim/ntl-pool-v19"],
        "competition_sources": ["name-that-llm"], "kernel_sources": ["yasunorim/ntl-qlr4-train"] if which == "resume" else [],
        "model_sources": ["qwen-lm/qwen-3/Transformers/4b-base/1"]}
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1)); print("wrote", d)
