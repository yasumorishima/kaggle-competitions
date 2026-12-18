"""Build kernels/b5x/main.py = b5's main.py (own CPU line, built by kernels/b5/build.py) + the b5x bundle (bundle.py).

kernels/b5 is not touched: b5/build.py is executed here with its inputs (b1/main.py, lgb_model.txt) read from
kernels/b5 and its output captured instead of written. The bundle then post-processes submission.csv with own parts
that were tested only on public bases before (e3 line): F (ours_frag, decoy-corrected 1-2 bond-cut fragment
explanation), N (ours_nl, neutral-loss naive Bayes), AE (ours_ae + ours_aesite, analog-edit structure at rank 2/1).

    python enveda-casmi26/kernels/b5x/build.py [B5_MODE] [parts=F,AE] [flam=0.5] [fdec=1] [fk=25] [nlam=0.5]
                                               [aep=0.10] [aer1=0.5] [aer1lib=0.7]

B5_MODE is b5/build.py's MODE (default exp50_0.2+tp0.7_0.5 = cocoown-1, LB 0.303). Default parts F,AE: N was
negative in the local pair (b5x_val, np-examples 2 up / 5 down, -0.0027), so it stays out of the bundle.
"""
import base64
import json
import os
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
B5 = os.path.join(HERE, "..", "b5")
E3 = os.path.join(HERE, "..", "e3")
AE = os.path.join(HERE, "..", "..", "eval", "ae")

args = sys.argv[1:]
mode = next((a for a in args if "=" not in a), "exp50_0.2+tp0.7_0.5")
kv = dict(a.split("=", 1) for a in args if "=" in a)
PARTS = [p for p in kv.get("parts", "F,AE").split(",") if p]
CFG = dict(B5X_F_LAM=float(kv.get("flam", 0.5)), B5X_F_DEC=int(kv.get("fdec", 1)), B5X_F_K=int(kv.get("fk", 25)),
           B5X_F_SECS=float(kv.get("fsecs", 10.0)), B5X_F_MIN=float(kv.get("fmin", 150.0)),
           B5X_N_LAM=float(kv.get("nlam", 0.5)), B5X_N_K=int(kv.get("nk", 25)),
           B5X_AE_TAU=float(kv.get("aetau", 0.95)), B5X_AE_P=float(kv.get("aep", 0.10)),
           B5X_AE_R1=float(kv.get("aer1", 0.5)), B5X_AE_R1LIB=float(kv.get("aer1lib", 0.7)),
           B5X_DEADLINE_H=float(kv.get("deadline", 8.0)))

# ---- b5's main.py, built by b5/build.py without writing into kernels/b5 ----
b5src = open(os.path.join(B5, "build.py"), encoding="utf-8").read()
old_here = 'HERE = os.path.dirname(os.path.abspath(__file__))'
old_write = 'open(os.path.join(HERE, "main.py"), "w", encoding="utf-8").write(src)\n'
assert b5src.count(old_here) == 1 and b5src.count(old_write) == 1
b5src = b5src.replace(old_here, "HERE = " + repr(os.path.abspath(B5)), 1).replace(old_write, "", 1)
b5src = b5src.replace('print("wrote", os.path.join(HERE, "main.py"), MODE, len(src), "chars")', "", 1)
_argv = sys.argv
sys.argv = [os.path.join(B5, "build.py"), mode]
ns = {"__name__": "b5build"}
exec(compile(b5src, os.path.join(B5, "build.py"), "exec"), ns)
sys.argv = _argv
src = ns["src"]


def rep(old, new):
    global src
    assert src.count(old) == 1, old
    src = src.replace(old, new, 1)


rep('"""CASMI26 B5 (b3 + fp2 + LightGBM re-ranker). Built from b1 by b5/build.py.',
    '"""CASMI26 B5X = b5 + own bundle (' + "+".join(PARTS) + '). Built by b5x/build.py from b5/build.py ' + mode + '.')
rep("import time\n", "import json\nimport time\n")
# main() records, per molecule, the best library match and the window candidates (the ae pool exclusion)
rep("        smiles = [smi[c] for c in ranked if isinstance(smi.get(c), str)]\n",
    "        B5X_INFO[str(mid)] = (max([lib[c] for c in cands], default=0.0), set(cands))\n"
    "        smiles = [smi[c] for c in ranked if isinstance(smi.get(c), str)]\n")

mods = {"ours_frag.py": open(os.path.join(E3, "ours_frag.py"), encoding="utf-8").read(),
        "ours_nl.py": open(os.path.join(E3, "ours_nl.py"), encoding="utf-8").read(),
        "ours_ae.py": open(os.path.join(E3, "ours_ae.py"), encoding="utf-8").read(),
        "ours_aesite.py": open(os.path.join(E3, "ours_aesite.py"), encoding="utf-8").read(),
        "ours_aelib.py": open(os.path.join(AE, "build_lib.py"), encoding="utf-8").read()}
site_z = base64.b64encode(zlib.compress(open(os.path.join(AE, "ae_site_model.txt"), "rb").read(), 9)).decode("ascii")
head = "\n\nB5X_PARTS = " + repr(PARTS) + "\n" + "".join(f"{k} = {v!r}\n" for k, v in CFG.items())
head += "B5X_SRC = " + repr(mods) + "\n"
head += "B5X_SITE_Z = " + repr(site_z if "AE" in PARTS else "") + "   # zlib + base64 of eval/ae/ae_site_model.txt\n"
bundle = open(os.path.join(HERE, "bundle.py"), encoding="utf-8").read()
anchor = '\n\nif __name__ == "__main__":\n    main()\n'
rep(anchor, head + bundle + '\n\nif __name__ == "__main__":\n    main()\n    if B5X_PARTS:\n        b5x_bundle()\n')

open(os.path.join(HERE, "main.py"), "w", encoding="utf-8").write(src)
print("wrote", os.path.join(HERE, "main.py"), mode, PARTS, json.dumps(CFG), len(src), "chars")
