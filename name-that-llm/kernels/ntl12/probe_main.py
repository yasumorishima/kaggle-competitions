# ntl12 probe (yasunorim, kaggle-notes #26, 12-19): GLM-5.3-Flash / GLM-5.3 token log-probabilities of train.csv rows under our own
# streaming scorer (ours_glmflash.py). Rows: every glm-5.3 / glm-5.3-flash / claude-fable-5 row + ROWS_OTHER per other class.
# Both nibble orders of the int4 experts are carried (the store does not document it); the right one is the one with the
# higher mean log-probability. No submission. Output: lik/<tag>_o{0,1}.npz (F, tok, off) + report.json.
import os, sys, json, time, glob
import numpy as np, pandas as pd
sys.path.insert(0, "/kaggle/tmp/ntl12")
from ours_glmflash import score_rows, FEATS, STORE_KEY
T0 = time.time(); IN = "/kaggle/input"; OUT = "/kaggle/working/lik"; os.makedirs(OUT, exist_ok=True)
def log(*a): print(f"[{time.time()-T0:7.0f}s]", *a, flush=True)
MODE = os.environ.get("NTL12_MODE", "MODE_PLACEHOLDER"); TAG = "TAG_PLACEHOLDER"   # flash | glm53
trf = sorted(glob.glob(f"{IN}/**/name-that-llm/train.csv", recursive=True)) or sorted(glob.glob(f"{IN}/**/train.csv", recursive=True))
tr = pd.read_csv(trf[0])
if MODE == "probe":
    tri = tr[tr.model.isin(["glm-5.3", "glm-5.3-flash", "claude-fable-5"])]
    oth = pd.concat([d.sample(10, random_state=3) for m, d in tr.groupby("model") if m not in ("glm-5.3", "glm-5.3-flash", "claude-fable-5")])
    rows = pd.concat([tri, oth]); orders = (0, 1); mpt = 200_000
else:   # "train": every train row, one nibble order (ORDER)
    rows = tr; orders = (int(os.environ.get("NTL12_ORDER", "ORDER_PLACEHOLDER")),); mpt = 10**7
MAXT = 384 if MODE == "probe" else 160   # 160 text tokens keep the gain on the public sizing scores (+0.043 vs +0.046 at 384)
log("mode", MODE, "rows", len(rows), "orders", orders)
import torch; log("torch", torch.__version__, "gpus", torch.cuda.device_count())
out, npre = score_rows(list(rows.text.values), IN, log=log, orders=orders, max_pass_tokens=mpt, max_text=MAXT, key=STORE_KEY[TAG],
                       group_tok={"flash": 24000, "glm53": 0}[TAG], deadline=T0 + 11 * 3600)
rep = dict(mode=MODE, tag=TAG, max_text=MAXT, ids=rows.id.tolist(), models=rows.model.tolist(), feats=FEATS, n_prefix=npre, orders={})
for o, (F, tok, off) in out.items():
    np.savez_compressed(f"{OUT}/{TAG}_o{o}.npz", F=F, tok=tok, off=off)
    lp = F[:, 1]; rep["orders"][o] = dict(lp_mean=float(np.nanmean(lp)), nan_rows=int(np.isnan(lp).sum()),
        by_model={m: float(np.nanmean(lp[rows.model.values == m])) for m in sorted(rows.model.unique())})
    log("order", o, "mean lp", rep["orders"][o]["lp_mean"])
rep["minutes"] = round((time.time() - T0) / 60, 1); json.dump(rep, open(f"{OUT}/report.json", "w"))
log("done")
