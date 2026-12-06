"""Raw heads and affine-frame heads of the quadratic-node Schur extraction (own model, dqi_cf_model.py) for failed DQI
shots; reports degeneracies before the true weight w (false completion aF=bF=0, zero pivot bF=0, raw extension poles).
usage: python dqi_cf_frame.py fails.jsonl ...   (jsonl rows from dqi_fails.py: weight, pos, vals)
12-04: all 23 failed shots of c1 seed 202 (8 type 1, 15 type 2) show none -> the failures are not in the algebra."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dqi_cf_model import *
def heads(s):
    v = transform(s); n = len(v); H = []
    for i in range(n):
        b = v[i] >> 12; a = (v[i] & M) ^ mul(NODES[i] & M, b); H.append((a, b))
        for j in range(i + 1, n):
            den = v[j] ^ a ^ bmul(NODES[j], b)
            v[j] = bmul(einv(den), KAP[i] ^ KAP[j]) if den else 0
    return H
def frame_events(H, w):
    g = 1; A = B = 0; ev = []
    for i, (a, b) in enumerate(H):
        aF = mul(g, a) ^ A; bF = mul(g, b) ^ B
        if i < w:
            if aF == 0 and bF == 0: ev.append(('false_completion', i))
            elif bF == 0: ev.append(('zero_pivot', i))
        if bF == 0: break
        g = mul(mul(bF, bF), inv(g)); A = aF ^ bF; B = bF
    return ev, i
if __name__ == '__main__':
    for path in sys.argv[1:]:
        for line in open(path):
            r = json.loads(line); s = syndrome(r['pos'], r['vals']); w = r['weight']
            poles, _ = extract(s); early = [p for p in poles if p[0] < w]
            ev, stop = frame_events(heads(s), w)
            print(w, 'early raw poles', early, 'frame events', ev, 'completion at', stop)
