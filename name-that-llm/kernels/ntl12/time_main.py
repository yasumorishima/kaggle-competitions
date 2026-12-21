# ntl12 timing probe 2 (yasunorim, kaggle-notes #26, 12-21; no submission): cold read speed of the weight files by number of
# threads (every test uses layers nobody read before), then our streaming scorer with the parallel reader, one process per run.
import sys, os, time, json, glob, subprocess
import pandas as pd
sys.path.insert(0, "/kaggle/tmp/ntl12")
import torch, ours_glmflash as M
M.torch = torch
T0 = time.time(); IN = "/kaggle/input"
def log(*a): print(f"[{time.time()-T0:7.0f}s]", *a, flush=True)
if len(sys.argv) > 1 and sys.argv[1] == "run":
    tag, g, ml, nrow = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    tr = pd.read_csv(sorted(glob.glob(f"{IN}/**/train.csv", recursive=True))[0]).sample(nrow, random_state=3)
    M.score_rows(list(tr.text.values), IN, log=log, orders=(0,), max_text=160, key=M.STORE_KEY[tag], group_tok=g, max_layers=ml)
    log("RESULT", tag, "group", g, "layers", ml, "rows", nrow, "peak GB", [round(torch.cuda.max_memory_allocated(i) / 1e9, 2) for i in range(2)]); sys.exit()
os.system("free -g; nproc; df -h /kaggle/input | tail -1")
for tag in ("flash", "glm53"):
    lay = M.find_store(IN, M.STORE_KEY[tag])[0]; L = len(lay)
    log(tag, "layers", L, "total GB", round(sum(os.path.getsize(p) for p in (lay.values() if isinstance(lay, dict) else lay)) / 1e9, 1))
    for j, th in enumerate((8, 32, 64)):
        M.READ_THREADS = th
        for li in (L - 1 - 2 * j, L - 2 - 2 * j):
            t = time.time(); d = M._read_layer(lay[li]); dt = time.time() - t; gb = os.path.getsize(lay[li]) / 1e9; del d
            log("READ", tag, "threads", th, "layer", li, f"{gb:.2f} GB {dt:.1f} s {gb/dt*1000:.0f} MB/s")
for a in (("flash", 24000, 9, 600), ("glm53", 0, 9, 600), ("glm53", 16000, 9, 600), ("flash", 24000, 9, 2700)):
    r = subprocess.run([sys.executable, os.path.abspath(sys.argv[0]) if os.path.exists(sys.argv[0]) else "/kaggle/tmp/ntl12/time_main.py", "run", *map(str, a)]); log("exit", a, r.returncode)
log("done")
