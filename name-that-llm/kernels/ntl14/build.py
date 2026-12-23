# ntl14 (yasunorim, kaggle-notes #26): our Qwen3-4B LoRA reader continued on the pool rows it has not seen yet (all 18 models).
# ntl10 fitted 6,000 rows per model (102,282). The pool v19 holds about 130,000 more usable rows; this run takes exactly those,
# from the ntl10 adapter, one pass, plain 18-way loss. A model with fewer than FLOOR unseen rows (gemini-3.7-flash, qwen3.8-max)
# gets seen rows back up to FLOOR, so that it is not forgotten. GPU fall-back of the "all18" run of kernels/ntl13tpu.
#   python3 build.py [copy of the worker]   -> kernels/ntl14/train (yasunorim/ntl14-unseen4b-train, T4 x2, no submission)
import json, pathlib, sys
here = pathlib.Path(__file__).resolve().parent; T = here.parent / "ntl10"; src = (T / "qlr4_train.py").read_text()
P = [
 ("LR, HLR, EPOCHS, HOLD, R, ALPHA = 256, 6000, 16, 2e-4, 1e-3, 1.0,", "LR, HLR, EPOCHS, HOLD, R, ALPHA = 256, 6000, 16, 1e-4, 3e-4, 1.0,"),
 ("    hold = pd.concat(", "    pool_ = p[~ish]; new_ = pool_.drop(fit.index); assert len(new_) + len(fit) == len(pool_)   # the rows ntl10 did not fit\n"
  "    fl = min(FLOOR, per); part = []\n"
  "    for c in cls:\n"
  "        a, b = new_[new_.model == c], fit[fit.model == c]; part += [a, b.sample(min(max(0, fl - len(a)), len(b)), random_state=2)]\n"
  "    seen_ = len(fit); fit = pd.concat(part); log('seen by ntl10', seen_, 'unseen', len(new_), 'fit now', len(fit))\n"
  "    hold = pd.concat("),
 ("import numpy as np, pandas as pd, torch, torch.distributed as dist\n", "import numpy as np, pandas as pd, torch, torch.distributed as dist\nFLOOR = 3000\n"),
 ("    trainable = [q for n_, q in net.named_parameters() if q.requires_grad]\n",
  "    trainable = [q for n_, q in net.named_parameters() if q.requires_grad]\n"
  "    ini = sorted(glob.glob(f\"{IN}/**/qlr/lora.pt\", recursive=True)); assert len(ini) == 1 or SMOKE, ini\n"
  "    if ini:\n"
  "        sd0 = torch.load(ini[0], map_location=\"cpu\"); own = net.state_dict(); assert set(sd0) == {k for k in own if is_tr(k)}, \"adapter keys differ\"\n"
  "        net.load_state_dict({k: v.to(DEV) for k, v in sd0.items()}, strict=False); log(\"started from\", ini[0], len(sd0))\n"),
]
for a, b in P:
    assert src.count(a) == 1, (src.count(a), a); src = src.replace(a, b)
ns = (T / "build.py").read_text().replace('(here / "qlr4_train.py").read_text()', "SRC14").replace("d = here / which; d.mkdir(exist_ok=True)", "d = OUT14; d.mkdir(exist_ok=True)")
ns = ns.replace('"id": f"yasunorim/ntl-qlr4-{which}", "title": f"ntl-qlr4-{which}"', '"id": "yasunorim/ntl14-unseen4b-train", "title": "ntl14-unseen4b-train"')
x = '["yasunorim/ntl-qlr4-train"] if which == "resume" else []'; assert x in ns and "SRC14" in ns and "OUT14" in ns
ns = ns.replace(x, '["yasunorim/ntl-qlr4-train"]').replace("# ntl10 launcher", "# ntl14 launcher")
rest = sys.argv[1:]; sys.argv = ["build.py", "train"]; g = {"__file__": str(T / "build.py"), "__name__": "__main__", "SRC14": src, "OUT14": here / "train"}
exec(compile(ns, "ntl14_build", "exec"), g)
if rest: pathlib.Path(rest[0]).write_text(g["worker"])
