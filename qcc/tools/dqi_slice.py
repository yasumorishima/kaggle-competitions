"""(own) print ops [a, b) (op index = line index after the register header) of a kmx(.gz) text; several ranges a:b,..."""
import sys, gzip
f = gzip.open(sys.argv[1], 'rt') if sys.argv[1].endswith('.gz') else open(sys.argv[1])
rng = sorted(tuple(map(int, r.split(':'))) for r in sys.argv[2].split(','))
op = -1; ri = 0
for ln in f:
    if ln.startswith('APPEND_TO_REGISTER') or ln.startswith('REGISTER'): continue
    op += 1
    while ri < len(rng) and op >= rng[ri][1]: ri += 1; print('---')
    if ri >= len(rng): break
    if op >= rng[ri][0]: print(op, ln.rstrip())
