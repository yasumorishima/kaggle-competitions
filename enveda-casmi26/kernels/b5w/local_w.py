"""Local tool: run the W step exactly as the kernel does (ours_fp2ws.run_w on fp2 v2) and save the weights, so the
paired checks (b5r build_val / build_dump) can read them as fp2.pt. Never part of a kernel.

    python local_w.py MAIN_PY FP2_PT OUT_PT [steps=N]

MAIN_PY: the built kernels/b5w/main.py (its fp2 classes and helpers are imported without running main()).
"""
import os
import sys
import types

main_py, fp2_pt, out_pt = sys.argv[1:4]
kv = dict(a.split("=", 1) for a in sys.argv[4:] if "=" in a)
src = open(main_py, encoding="utf-8").read()
src = src.replace('if __name__ == "__main__":', 'if False:')
m = types.ModuleType("kmain")
m.__file__ = main_py
exec(compile(src, main_py, "exec"), m.__dict__)
import torch  # noqa: E402

sd = torch.load(fp2_pt, map_location="cpu")
net = m.FP2Net(sd["add.weight"].shape[1])
net.load_state_dict(sd)
cfg = {k: (int(v) if v.isdigit() else float(v)) for k, v in kv.items()}
net, st = m.b5w_run(net, cfg)
torch.save(net.state_dict(), out_pt)
print("saved", out_pt, st)
