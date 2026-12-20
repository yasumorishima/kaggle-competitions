"""Automatic cycle for Squares in Squares (own code only).

One cycle: pick the n with the fewest weighted tries, run our own smalln.py on
them in parallel worker processes for a time budget, move every improved
packing that our own checker certifies into data/opt, and record the tries in
data/auto/state.json.  The workflow then rebuilds the full submission with
build.py, checks it with check.py, and submits only when the total is below
the last submitted total.

Usage:
  python3 auto.py run MINUTES WORKERS SEC_PER_N
  python3 auto.py decide BUILD_LOG        (prints SUBMIT=yes|no and TOTAL=...)
  python3 auto.py submitted TOTAL         (records a submitted total)
"""
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data')
OPT = os.path.join(DATA, 'opt')
STATE = os.path.join(DATA, 'auto', 'state.json')
NMIN, NMAX = 5, 300
BIG_MIN, BIG_MAX = 325, 1000   # own/globn.py (edge strips + GLOBAL relax), 2026-12-20 (was bign.py)
BIG_SHARE = 0.75               # share of worker slots given to the large n


def load_state():
    if os.path.exists(STATE):
        with open(STATE) as f:
            return json.load(f)
    return {'tries': {}, 'submitted_total': None, 'submits': {}, 'log': []}


def save_state(st):
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    st['log'] = st['log'][-200:]
    with open(STATE, 'w') as f:
        json.dump(st, f, indent=1, sort_keys=True)


def candidates():
    # perfect squares are optimal on the grid; skip them
    return [n for n in range(NMIN, NMAX + 1) if math.isqrt(n) ** 2 != n]


def pick(st, k, big=False):
    # small n move the score most (a gain e costs e/sqrt(n)), so weight tries by sqrt(n)
    tr = st['tries']
    if big:
        # large n: 12-20 gap table -- the gap sits at n = K^2 - d with d/K in
        # [0.75, 2) (K = next integer side), i.e. block positions 0.0-0.63;
        # least tried first
        c = [n for n in range(BIG_MIN, BIG_MAX + 1) if math.isqrt(n) ** 2 != n
             and 0.0 < (n - math.isqrt(n) ** 2) / (2 * math.isqrt(n) + 1) <= 0.70]
        random.shuffle(c)
        c.sort(key=lambda n: tr.get(str(n), 0))
        return c[:k]
    c = candidates()
    random.shuffle(c)
    c.sort(key=lambda n: tr.get(str(n), 0) * math.sqrt(n))
    return c[:k]


_TABLE = {}


def cur_L(n):
    sys.path.insert(0, HERE)
    import build  # noqa: E402
    if not _TABLE:
        best, _ = build.make_table(OPT, log=lambda *a: None)
        _TABLE.update({m: best[m][0] for m in best})
    return _TABLE[n]


def run(minutes, workers, sec_per_n):
    st = load_state()
    out = os.path.join('/tmp', 'sqsq_auto_out')
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    deadline = time.time() + minutes * 60
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               NUMBA_NUM_THREADS='1')
    running = {}
    queue = []
    qbig = []
    done = []
    nbig = max(0, min(workers, round(workers * BIG_SHARE)))
    cur_L(BIG_MIN)  # build the table of current sides once (before the workers start)
    while True:
        now = time.time()
        while len(running) < workers and now + sec_per_n + 60 < deadline:
            busy = set(running.values())
            big = sum(1 for m in busy if m >= BIG_MIN) < nbig
            if big:
                if not qbig:
                    qbig = [n for n in pick(st, workers * 4, big=True) if n not in busy]
                n = qbig.pop(0)
                cmd = [sys.executable, os.path.join(HERE, 'globn.py'), out, str(n), str(sec_per_n),
                       str(random.randrange(1 << 30)), repr(cur_L(n))]
            else:
                if not queue:
                    queue = [n for n in pick(st, workers * 4) if n not in busy]
                n = queue.pop(0)
                cmd = [sys.executable, os.path.join(HERE, 'smalln.py'), out, str(n),
                       str(sec_per_n), str(random.randrange(1 << 30))]
            log = open(os.path.join(out, f'log_n{n}.txt'), 'w')
            p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
            running[p] = n
            st['tries'][str(n)] = st['tries'].get(str(n), 0) + 1
            now = time.time()
        if not running:
            break
        time.sleep(5)
        for p in [p for p in running if p.poll() is not None]:
            done.append(running.pop(p))
    # move certified improvements into data/opt (smalln writes only when it beat the table)
    sys.path.insert(0, HERE)
    import check  # noqa: E402
    import numpy as np  # noqa: E402
    gains = []
    for fn in sorted(os.listdir(out)):
        if not (fn.startswith('n') and fn.endswith('.json')):
            continue
        n = int(fn[1:-5])
        with open(os.path.join(out, fn)) as f:
            d = json.load(f)
        S = np.array(d['squares'], float)
        if len(S) != n:
            continue
        L_new = check.side_length(S[:, 0], S[:, 1], S[:, 2])
        L_old = cur_L(n)
        if L_new < L_old - 1e-9:
            shutil.copy(os.path.join(out, fn), os.path.join(OPT, fn))
            gains.append((n, L_old, float(L_new), (L_old - L_new) / math.sqrt(n)))
    tag = time.strftime('%Y-%m-%dT%H:%MZ', time.gmtime())
    st['log'].append({'t': tag, 'ran': sorted(done), 'improved': [[n, round(a, 6), round(b, 6)] for n, a, b, _ in gains]})
    save_state(st)
    print(f'ran {len(done)} n: {sorted(done)}')
    for n, a, b, g in gains:
        print(f'improved n={n}: {a:.6f} -> {b:.6f}  score -{g:.6f}')
    print(f'IMPROVED={len(gains)}')


def decide(build_log, check_log):
    txt = open(build_log).read()
    m = re.search(r'total=([0-9.]+).*all_ok=(\w+)', txt)
    ck = open(check_log).read()
    st = load_state()
    if not m:
        print('SUBMIT=no\nTOTAL=')
        return
    total, ok = float(m.group(1)), m.group(2) == 'True'
    prev = st.get('submitted_total')
    day = time.strftime('%Y-%m-%d', time.gmtime())
    used = st['submits'].get(day, 0)
    bad = re.search(r'(infeasible|overlap|fail)\D{0,4}([1-9]\d*)', ck, re.I)
    better = prev is None or total < prev - 1e-7
    go = ok and not bad and better and used < 8
    print(f'# total {total:.10f} prev {prev} all_ok {ok} checker_bad {bool(bad)} submits_today {used}')
    print(f'SUBMIT={"yes" if go else "no"}\nTOTAL={total:.10f}')


def submitted(total):
    st = load_state()
    st['submitted_total'] = float(total)
    day = time.strftime('%Y-%m-%d', time.gmtime())
    st['submits'] = {k: v for k, v in st['submits'].items() if k >= day[:8]}
    st['submits'][day] = st['submits'].get(day, 0) + 1
    save_state(st)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'run':
        run(float(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]))
    elif cmd == 'decide':
        decide(sys.argv[2], sys.argv[3])
    elif cmd == 'submitted':
        submitted(sys.argv[2])
