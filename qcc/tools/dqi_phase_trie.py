"""(own) Q-B: the 13-literal phase windows of the DQI circuit (CCX ladder of 10 temps + CCZ, then MBU), grouped by
control set. For each set, the cost of a shared-prefix (trie / unary-iteration) phase oracle under the best variable
order found by search, versus the ladder cost (11 Toffoli-like per window).
usage: python3 dqi_phase_trie.py <slice.txt (ops, no BIT_ lines)> [n random orders]"""
import sys, random, collections, json
lines = open(sys.argv[1]).read().split('\n'); NR = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
wins = []; cur = None; xs = set(); cond = None; depth_push = []
for ln in lines:
    p = ln.split()
    if len(p) < 2: continue
    op = p[1]
    if op == 'PUSH_CONDITION': depth_push.append(p[3] if len(p) > 3 else None); continue
    if op == 'POP_CONDITION': depth_push.pop(); continue
    if op == 'X' and len(p) == 3: xs ^= {p[2]}; continue
    if op in ('CCX', 'CCZ'):
        if cur is None:
            cur = {'start': int(p[0]), 'lits': {}, 'temps': set(), 'cond': depth_push[-1] if depth_push else None, 'n': 0}
        cur['n'] += 1
        qs = p[2:4] if op == 'CCX' else p[2:5]
        for x in qs:
            if x not in cur['temps']: cur['lits'][x] = 0 if x in xs else 1
        if op == 'CCX': cur['temps'].add(p[4])
        else: wins.append(cur); cur = None
sets = collections.defaultdict(list)
for w in wins: sets[tuple(sorted(w['lits']))].append(w)
def cost(order, vals):
    # vals: list of tuples (values in `order`); trie cost with sibling-by-CX: internal nodes at depth d in 2..n-2 (prefix
    # length) that have >=1 child cost 1 Toffoli per distinct (prefix) pair of children -> count distinct prefixes of len
    # k in 2..n-2 whose parent's other child is not already computed ... simple model: each distinct parent with children
    # costs 1 (one Toffoli makes child, the sibling via CX). Leaves: one CCZ(prefix_{n-2}, l_{n-1}, l_n) each.
    n = len(order); c = 0
    for k in range(2, n - 1):  # computing prefixes of length k (k=2 needs CCX of 2 literals)
        par = collections.defaultdict(set)
        for v in vals: par[v[:k - 1]].add(v[k - 1])
        c += len(par) if k > 2 else len({v[:2] for v in vals})
    return c + len(vals)
tot_now = tot_new = 0; out = []
rnd = random.Random(1)
for key, ws in sorted(sets.items(), key=lambda kv: -len(kv[1])):
    vals0 = [tuple(w['lits'][q] for q in key) for w in ws]
    ndup = len(vals0) - len(set(vals0))
    vals0 = sorted(set(vals0))
    best = None
    idx = list(range(len(key)))
    for r in range(NR):
        if r: rnd.shuffle(idx)
        vals = [tuple(v[i] for i in idx) for v in vals0]
        c = cost(idx, vals)
        if best is None or c < best[0]: best = (c, list(idx))
    now = sum(w['n'] for w in ws); tot_now += now; tot_new += best[0]
    out.append({'set': key, 'n': len(ws), 'now': now, 'trie': best[0], 'order': [key[i] for i in best[1]],
                'cond_distinct': len({w['cond'] for w in ws}), 'dup': ndup})
    print(f'{len(ws):4d} windows  distinct {len(vals0):4d}  ladder {now:5d}  trie {best[0]:5d}')
print('windows', len(wins), 'sets', len(sets), 'ladder total', tot_now, 'trie total', tot_new, 'saving', tot_now - tot_new)
json.dump(out, open(sys.argv[1] + '.trie.json', 'w'))
