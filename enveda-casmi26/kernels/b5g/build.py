"""Build kernels/b5g/main.py = kernels/b5x/main.py (b5x-1, LB 0.315: b5 + own F + own AE) + own gate verifier G.

    python enveda-casmi26/kernels/b5g/build.py [theta=0.3] [model=gate_model.txt]

G (own code, ours_gate.py + gate_model.txt fitted by gate_fit.py on the b5g_val dumps): b5 puts any candidate whose
own library spectrum matches at entropy >= 0.8 at rank 1. When the library holds a spectrum of an isomer / close
analog of the answer but not of the answer (class 2 molecules), that gate fixes a wrong rank 1 for good. For every
gated molecule G predicts P(gated hit is the answer) from the hit's match uniqueness and how the gate-free ranker,
fp2 and analog channels see it against the best other candidate; when P < theta the hit moves to rank 2 and the
gate-free order decides rank 1 and 3..25. Any failure leaves b5's order (the gate as before).
kernels/b5x is not touched (its built main.py is read).
"""
import base64
import os
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
kv = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
THETA = float(kv.get("theta", 0.3))
MODEL = os.path.join(HERE, kv.get("model", "gate_model.txt"))
src = open(os.path.join(HERE, "..", "b5x", "main.py"), encoding="utf-8").read()


def rep(old, new):
    global src
    assert src.count(old) == 1, old
    src = src.replace(old, new, 1)


feat_src = open(os.path.join(HERE, "ours_gate.py"), encoding="utf-8").read()
feat_src = feat_src[feat_src.index("GATE_FEATS ="):]
mz = base64.b64encode(zlib.compress(open(MODEL, "rb").read(), 9)).decode("ascii")
rep('"""CASMI26 B5X = b5 + own bundle (', '"""CASMI26 B5G = b5x + own gate verifier G (theta ' + str(THETA) + '). B5X = b5 + own bundle (')
head = ("\n# ==== b5g gate verifier (yasunorim; appended by kernels/b5g/build.py; own code only) ====\n"
        f"B5G_THETA = {THETA!r}\nB5G_MODEL_Z = {mz!r}   # zlib + base64 of kernels/b5g/gate_model.txt\n"
        "B5G_STATS = {'gated': 0, 'demoted': 0, 'errors': 0}\n\n" + feat_src + "\n\n"
        "def b5g_model():\n"
        "    try:\n"
        "        return lgb.Booster(model_str=zlib.decompress(base64.b64decode(B5G_MODEL_Z)).decode())\n"
        "    except Exception as e:  # noqa: BLE001\n"
        "        log('B5G model failed', repr(e))\n"
        "        return None\n\n\n")
anchor = "\n\ndef main():"
rep(anchor, "\n" + head + "def main():")
rep("import json\nimport time\n", "import base64\nimport json\nimport time\nimport zlib\n")
rep('    ranker = lgb.Booster(model_str=LGB_MODEL)\n',
    '    ranker = lgb.Booster(model_str=LGB_MODEL)\n    gmodel = b5g_model()\n')
old = "            score = {c: (1000.0 + lib[c] if lib[c] >= LIB_GATE else 0.0) + float(pr) for c, pr in zip(cands, pred)}\n"
new = old + (
    "            if gmodel is not None and len(cands) >= 2 and max(lib.values()) >= LIB_GATE:\n"
    "                B5G_STATS['gated'] += 1\n"
    "                try:\n"
    "                    _lv = [lib[c] for c in cands]\n"
    "                    _h, _f = gate_feats(_lv, pred, ll, [ana[c] for c in cands], [len(lib_by_ik.get(c, [])) for c in cands],\n"
    "                                        len(g), str(g.adduct.iloc[0]), float(g.precursor_mz.iloc[0]))\n"
    "                    if float(gmodel.predict(np.array([_f]))[0]) < B5G_THETA:\n"
    "                        _rest = [cands[i] for i in np.argsort(-np.asarray(pred, float), kind='stable') if i != _h]\n"
    "                        _ord = _rest[:1] + [cands[_h]] + _rest[1:]\n"
    "                        score = {c: float(len(_ord) - i) for i, c in enumerate(_ord)}\n"
    "                        B5G_STATS['demoted'] += 1\n"
    "                except Exception as e:  # noqa: BLE001\n"
    "                    B5G_STATS['errors'] += 1\n"
    "                    if B5G_STATS['errors'] <= 3:\n"
    "                        log('B5G error', repr(e))\n")
rep(old, new)
rep('    log("wrote", len(sub), "rows")\n', '    log("wrote", len(sub), "rows")\n    log("B5G", B5G_STATS)\n')
open(os.path.join(HERE, "main.py"), "w", encoding="utf-8").write(src)
print("wrote", os.path.join(HERE, "main.py"), "theta", THETA, len(src), "chars")
