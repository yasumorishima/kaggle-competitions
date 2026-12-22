# ntl13 (yasunorim, kaggle-notes #26): inside-family Qwen3-4B LoRA reader. Same own worker as kernels/ntl10/qlr4_train.py with:
#   - fit rows: every usable pool row of gpt-5.x (4 models) and gemini-flash (3 models), instead of 6,000 per model over 18;
#   - start: our ntl10 adapter (yasunorim/ntl-qlr4-train) instead of zero;
#   - loss: softmax over the members of the row's own family only (gpt with gpt, gemini-flash with gemini-flash).
# CPU gate: tools/ntl13_famsvc.py (inside-gpt accuracy 0.497 -> 0.557 from 6,000 to all rows; gemini-flash flat).
#   python3 build.py   -> kernels/ntl13/train (yasunorim/ntl13-fam4b-train, GPU T4 x2, no internet, no submission)
import json, sys, pathlib, runpy, re
here = pathlib.Path(__file__).parent; T = here.parent / "ntl10"
src = (T / "qlr4_train.py").read_text()
P = [
 ('import numpy as np, pandas as pd, torch, torch.distributed as dist\n',
  'import numpy as np, pandas as pd, torch, torch.distributed as dist\n'
  'FAMILY = {"gpt": ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"], "gemini": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"]}\n'
  'MEMBERS = [m for v in FAMILY.values() for m in v]\n'),
 ('LR, HLR, EPOCHS, HOLD, R, ALPHA = 256, 6000, 16, 2e-4, 1e-3, 1.0,', 'LR, HLR, EPOCHS, HOLD, R, ALPHA = 256, 10**6, 16, 1e-4, 3e-4, 1.0,'),
 ('    per = SMOKE or PER\n', '    per = SMOKE or PER; p_all = p; keep = p.model.isin(MEMBERS).values; p = p[keep]; ish = ish[keep]\n'),
 ('min(max(20, per // 20), len(d))', 'min(max(20, min(per, 6000) // 20), len(d))'),
 ('    K = len(cls)\n    cnt = ', '    K = len(cls)\n'
  '    fmask = torch.full((K, K), -1e4, device=DEV)   # row = true class, 0 inside its family\n'
  '    for v in FAMILY.values():\n        ii = [cls.index(c) for c in v]\n        for a_ in ii: fmask[a_, ii] = 0.0\n    cnt = '),
 ('loss = lossf(lg.float(), yb) / wsum', 'loss = lossf(lg.float() + fmask[yb], yb) / wsum'),
 ('    trainable = [q for n_, q in net.named_parameters() if q.requires_grad]\n',
  '    trainable = [q for n_, q in net.named_parameters() if q.requires_grad]\n'
  '    ini = sorted(glob.glob(f"{IN}/**/qlr/lora.pt", recursive=True)); assert len(ini) == 1 or SMOKE, ini\n'
  '    if ini:\n'
  '        sd0 = torch.load(ini[0], map_location="cpu"); own = net.state_dict(); assert set(sd0) == {k for k in own if is_tr(k)}, "adapter keys differ"\n'
  '        net.load_state_dict({k: v.to(DEV) for k, v in sd0.items()}, strict=False); log("started from", ini[0], len(sd0))\n'),
 ('    def bacc(lg, y): pr = lg.argmax(1); return', '    def bacc(lg, y):\n        fm = fmask.cpu().numpy(); pr = (lg + fm[y]).argmax(1); y = np.where(np.isin(y, [cls.index(c) for c in MEMBERS]), y, -1); return'),
 ('hold_acc=round(float((Lh.argmax(1) == yh).mean()), 4)',
  'inside={f: [round(float(np.mean([np.mean((L_ + fmask.cpu().numpy()[y_]).argmax(1)[y_ == cls.index(c)] == cls.index(c)) for c in v])), 4) for L_, y_ in ((Lh, yh), (Lt, ytr))] for f, v in FAMILY.items()}'),
]
for a, b in P:
    assert src.count(a) == 1, (src.count(a), a); src = src.replace(a, b)
ns = (T / "build.py").read_text().replace('(here / "qlr4_train.py").read_text()', "SRC13").replace(
    'd = here / which; d.mkdir(exist_ok=True)', 'd = OUT13; d.mkdir(exist_ok=True)').replace('"id": f"yasunorim/ntl-qlr4-{which}", "title": f"ntl-qlr4-{which}"', '"id": "yasunorim/ntl13-fam4b-train", "title": "ntl13-fam4b-train"')
x = '["yasunorim/ntl-qlr4-train"] if which == "resume" else []'; assert x in ns and "SRC13" in ns and "OUT13" in ns
ns = ns.replace(x, '["yasunorim/ntl-qlr4-train"]').replace("# ntl10 launcher", "# ntl13 launcher")
sys.argv = ["build.py", "train"] + sys.argv[1:]
exec(compile(ns, "ntl13_build", "exec"), {"__file__": str(T / "build.py"), "__name__": "__main__", "SRC13": src, "OUT13": here / "train"})
compile(src, "worker", "exec")
if len(sys.argv) > 2: pathlib.Path(sys.argv[2]).write_text(src)
