# ntl12 timing probe (yasunorim, kaggle-notes #26, 12-21; no submission, no scores kept): seconds per layer of our own streaming
# scorer with the routed experts dequantised once per small batch (group_tok 0, the 12-19 form) vs. once per group of batches.
import sys, time, json, glob
import pandas as pd
sys.path.insert(0, "/kaggle/tmp/ntl12")
from ours_glmflash import score_rows, STORE_KEY
import torch
T0 = time.time(); IN = "/kaggle/input"
def log(*a): print(f"[{time.time()-T0:7.0f}s]", *a, flush=True)
tr = pd.read_csv(sorted(glob.glob(f"{IN}/**/train.csv", recursive=True))[0]).sample(600, random_state=3)
res = {}
for tag in ("flash", "glm53"):
    for g, tb in ((0, 6144), (24000, 6144), (48000, 6144), (48000, 12288)):
        t = time.time()
        try:
            score_rows(list(tr.text.values), IN, log=log, orders=(0,), max_text=160, key=STORE_KEY[tag], group_tok=g, tok_budget=tb, max_layers=7)
            res[f"{tag} group {g} budget {tb}"] = round(time.time() - t, 1)
        except Exception as e: res[f"{tag} group {g} budget {tb}"] = "ERR " + repr(e)[:200]
        log(tag, g, tb, res[f"{tag} group {g} budget {tb}"], "peak GB", [round(torch.cuda.max_memory_allocated(i) / 1e9, 2) for i in range(torch.cuda.device_count())])
        for i in range(torch.cuda.device_count()): torch.cuda.reset_peak_memory_stats(i)
        torch.cuda.empty_cache()
json.dump(res, open("/kaggle/working/timing.json", "w"), indent=1); log(json.dumps(res)); log("done")
