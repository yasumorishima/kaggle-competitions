"""Build kernels/b5x2/main.py = b5x's main.py (built by kernels/b5x/build.py, not written into kernels/b5x) + bundle2.py.

bundle2.py replaces b5x's single-product AE by the widened AE: up to K analog-edit products with site-model p >= P at
consecutive ranks 2, 3, ... (best one at rank 1 under b5x's rank-1 rule), analog gate TAU. K, P, TAU were chosen on an
exploration half of the local validation and checked on the other half (val_rules.py).

    python enveda-casmi26/kernels/b5x2/build.py [k=3] [p=0.10] [tau=0.95] [any b5x/build.py argument]
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
B5X = os.path.abspath(os.path.join(HERE, "..", "b5x"))
args = sys.argv[1:]
kv = dict(a.split("=", 1) for a in args if "=" in a)
K, P, TAU = int(kv.pop("k", 3)), float(kv.pop("p", 0.10)), float(kv.pop("tau", 0.95))
b5x_args = [a for a in args if "=" not in a] + [f"{k}={v}" for k, v in kv.items()]

src_b = open(os.path.join(B5X, "build.py"), encoding="utf-8").read()
old_here = "HERE = os.path.dirname(os.path.abspath(__file__))\n"
old_write = 'open(os.path.join(HERE, "main.py"), "w", encoding="utf-8").write(src)\n'
assert src_b.count(old_here) == 1 and src_b.count(old_write) == 1
src_b = src_b.replace(old_here, "HERE = " + repr(B5X) + "\n", 1).replace(old_write, "", 1)
old_print = 'print("wrote", os.path.join(HERE, "main.py"), mode, PARTS'
assert src_b.count(old_print) == 1
src_b = src_b.replace(old_print, 'print("b5x part (not written):", mode, PARTS', 1)
_argv = sys.argv
sys.argv = [os.path.join(B5X, "build.py")] + b5x_args
ns = {"__name__": "b5xbuild"}
exec(compile(src_b, os.path.join(B5X, "build.py"), "exec"), ns)
sys.argv = _argv
src = ns["src"]
assert "AE" in ns["PARTS"], "b5x2 widens AE: keep AE in parts"


def rep(old, new):
    global src
    assert src.count(old) == 1, old
    src = src.replace(old, new, 1)


rep('"""CASMI26 B5X = b5 + own bundle (', '"""CASMI26 B5X2 = b5x with the widened AE (K ' + str(K) + ", P " + str(P) + ", TAU " + str(TAU)
    + '; kernels/b5x2/build.py). B5X = b5 + own bundle (')
anchor = '\n\nif __name__ == "__main__":\n    main()\n'
head = f"\n\nB5X2_K, B5X2_P, B5X2_TAU = {K!r}, {P!r}, {TAU!r}\n"
rep(anchor, head + open(os.path.join(HERE, "bundle2.py"), encoding="utf-8").read() + anchor)
open(os.path.join(HERE, "main.py"), "w", encoding="utf-8").write(src)
print("wrote", os.path.join(HERE, "main.py"), json.dumps(dict(K=K, P=P, TAU=TAU)), len(src), "chars")
