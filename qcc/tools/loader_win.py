# own code (12-10, kaggle-notes #5-case "SAT local"): necessary condition for any local re-synthesis of one ANGLE_k loader
# that replaces a window D of ANDs (L1 or L2, every other AND keeping its lane value) by fewer new ANDs.
# Lane model as loader_xag.py / loader_l2.py. Every AND value is a coordinate mod span(const, address, word bits).
# Needed vectors: both factors of every AND outside D, and the 35 output deltas. Projected onto the D coordinates
# they must be spanned by the new ANDs, so a gain (|N| < |D|) needs rank(M[needed, D]) < |D|.
# Size 1 = global redundancy, size 2/3 = 2->1 / 3->2 windows. Prints the counts; any hit is a SAT candidate.
# usage: python3 -I loader_win.py <angle_k.kmx> <base.npz> <k> [maxsize=3] [dump.bin]
import sys, itertools, time
sys.path.insert(0, '/home/user/kaggle-competitions/qcc/tools')
from loader_l2 import load, Span

def main():
    path, base, k = sys.argv[1], sys.argv[2], int(sys.argv[3]); mx = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    X = load(path, base, k); t0 = time.time(); ands = X['ands']; n = len(ands)
    S = Span()
    for v in X['basis0']: S.add(v, 0)
    for i, a in enumerate(ands):
        assert S.add(a[2], 1 << i), f'AND {i} dependent on earlier values'
    rows = []; owner = []      # coordinate vectors of needed vectors; owner = AND index whose factor it is (-1 = output)
    for i, a in enumerate(ands):
        for f in (a[0], a[1]):
            r, c = S.red(f, 0, True); assert r == 0; rows.append(c); owner.append(i)
    for d in X['delta']:
        r, c = S.red(d, 0, True); assert r == 0; rows.append(c); owner.append(-1)
    R = len(rows)
    # column j as a bitset over rows
    col = [0] * n
    for ri, c in enumerate(rows):
        while c:
            j = (c & -c).bit_length() - 1; col[j] |= 1 << ri; c &= c - 1
    own = [0] * n
    for ri, o in enumerate(owner):
        if o >= 0: own[o] |= 1 << ri
    hits = {s: 0 for s in range(1, mx + 1)}; ex = []
    for i in range(n):
        if col[i] & ~own[i] == 0: hits[1] += 1; ex.append((i,))
    if mx >= 2:
        for i, j in itertools.combinations(range(n), 2):
            m = ~(own[i] | own[j]); a, b = col[i] & m, col[j] & m
            if a == 0 or b == 0 or a == b: hits[2] += 1; ex.append((i, j))
    if mx >= 3:
        for i, j in itertools.combinations(range(n), 2):
            mij = own[i] | own[j]; ci, cj = col[i], col[j]
            for l in range(j + 1, n):
                m = ~(mij | own[l]); a, b, c = ci & m, cj & m, col[l] & m
                if not (a and b and c and a != b and a != c and b != c and a ^ b ^ c): hits[3] += 1; ex.append((i, j, l))
    nl1 = sum(1 for a in ands if a[3])
    if len(sys.argv) > 5:   # dump columns / owner masks for the C scan of size 4 (loader_win4.c)
        W = (R + 63) // 64
        with open(sys.argv[5], 'wb') as fh:
            fh.write(n.to_bytes(4, 'little') + nl1.to_bytes(4, 'little') + W.to_bytes(4, 'little'))
            for v in col + own: fh.write(v.to_bytes(8 * W, 'little'))
    print(f'k {k}: ANDs {n} (L1 {nl1}, L2 {n - nl1}), needed rows {R}, rank-deficient windows by size {hits}, '
          f'examples {ex[:5]} ({time.time() - t0:.0f} s)')

if __name__ == '__main__':
    main()
