"""Build kernels/b5w/main.py = own fp2 fine-tune W (ours_fp2ws.py) on top of b5x (r=0) or of b5r (r=1, default:
b5x + own re-ranker R in slot form, the b5r-1 kernel).

    python enveda-casmi26/kernels/b5w/build.py [r=1] [steps=600]

W runs on CPU inside the kernel before b5's fp2 inference: fp2 v2 (kernel output yasunorim/casmi26-fp2-peak-
transformer) is trained further with BCE + a softmax over truth + up to 15 decoys from the same +-10 ppm window of
the own pool (train structures + own COCONUT), on 6,000 Enveda-180 + 6,000 own-COCONUT structures (np-examples
excluded), 600 steps of 64, then b5's pipeline runs unchanged with the new weights. Any error in W keeps fp2 v2.
B5W_SKIP=1 (local checks only) skips W when fp2.pt already holds the W weights made by local_w.py.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
kv = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
R = int(kv.get("r", 1))
STEPS = int(kv.get("steps", 600))
src = open(os.path.join(HERE, "..", "b5r" if R else "b5x", "main.py"), encoding="utf-8").read()
mod = open(os.path.join(HERE, "ours_fp2ws.py"), encoding="utf-8").read()


def rep(old, new):
    global src
    assert src.count(old) == 1, old
    src = src.replace(old, new, 1)


rep('"""CASMI26 B5', '"""CASMI26 B5W = own fp2 fine-tune W (kernels/b5w, ' + ("on b5r" if R else "on b5x") + ') + B5')
HEAD = r'''

# ==== b5w (kernels/b5w/build.py): own fp2 fine-tune W ====
B5W_NS = {}
exec(compile(''' + repr(mod) + r''', "ours_fp2ws", "exec"), B5W_NS)
B5W_CFG = {"steps": ''' + str(STEPS) + r'''}
B5W_STATS = {}


def b5w_run(net, cfg=None):
    import torch
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    return B5W_NS["run_w"](net, COMP, COCO, fp2_tokens, fp2_bits, formula_mass, log=log, cfg=dict(B5W_CFG, **(cfg or {})))

'''
anchor = "\n\ndef main():"
assert src.count(anchor) == 1
src = src.replace(anchor, HEAD + anchor, 1)
rep('    fp2 = fp2s[0] if fp2s else None\n',
    '    if fp2s and not os.environ.get("B5W_SKIP"):\n'
    '        try:\n'
    '            _w, _st = b5w_run(fp2s[0])\n'
    '            fp2s[0] = _w.eval()\n'
    '            B5W_STATS.update(_st)\n'
    '            log("B5W fine-tuned", _st)\n'
    '        except Exception as _e:  # keep fp2 v2\n'
    '            fp2s[0] = fp2s[0].eval()\n'
    '            log("B5W failed, fp2 v2 kept", repr(_e)[:300])\n'
    '    fp2 = fp2s[0] if fp2s else None\n')
open(os.path.join(HERE, "main.py"), "w", encoding="utf-8").write(src)
print("wrote", os.path.join(HERE, "main.py"), len(src), "r", R, "steps", STEPS)
