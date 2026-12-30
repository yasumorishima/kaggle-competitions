# Santa 2026 slow-cooling walks on the target puzzles (yasunorim/santa26-slow, a private CPU kernel).
# The engine is fleongg's public "slow cooling" annealer (Apache-2.0, dataset fleongg/santa-2026-slow-cooling-engine-
# and-programs, attached as an input; it is compiled and run only inside this Kaggle kernel and never copied into our
# repos). What is ours: this driver (which puzzles, starting programs, time split, rounds that continue from the
# engine's end states) and the referee below; every program the engine returns is replayed before it counts.
# Input: competition puzzles.csv + our private dataset santa26-work (pool.csv, targets.txt).
# Output: /kaggle/working/improved.csv (id,program; only puzzles that got shorter) and slow.log.
import csv, glob, json, os, random, subprocess, time
T0 = time.time()
MINUTES = float("__MINUTES__"); SECS = float("__SECS__")
csv.field_size_limit(1 << 30)
def find(pattern):
    hits = [h for h in sorted(glob.glob("/kaggle/input/**/" + pattern, recursive=True)) if "practice" not in h]
    assert hits, pattern
    return hits[0]
puzzles = find("puzzles.csv"); pool = find("pool.csv"); gcg = find("engine/gcg.cpp")
W = "/kaggle/working"; B = "/tmp/slowbin"; os.makedirs(B, exist_ok=True)
log = open(f"{W}/slow.log", "a")
def say(*a):
    print(*a, flush=True); print(*a, file=log, flush=True)
r = subprocess.run(["g++", "-O3", "-march=native", "-std=c++20", "-pthread", gcg, "-o", B + "/anneal"], capture_output=True, text=True)
if r.returncode:   # fall back to the flags of the engine's README
    subprocess.run(["g++", "-O3", "-march=x86-64-v3", "-std=c++20", "-pthread", gcg, "-o", B + "/anneal"], check=True)
cfg_dir = os.path.dirname(gcg); ncpu = os.cpu_count()
say("cpus", ncpu, "built", f"{time.time() - T0:.0f}s")

P = {r["id"]: r for r in csv.DictReader(open(puzzles, encoding="utf-8-sig"))}
S = {r["id"]: json.loads(r["program"]) for r in csv.DictReader(open(pool, encoding="utf-8-sig"))}
def replay(k, prog):
    """Our referee: the scorer's rules (48 registers, positive integers <= limit, exact division, every target seen)."""
    p = P[k]; start = json.loads(p["starting_values"]); lim = int(p["value_limit"]); regs = [None] * 48
    regs[:len(start)] = start; need = set(json.loads(p["targets"])) - set(start)
    for op, i, j, d in prog:
        x, y = regs[i], regs[j]
        assert x is not None and y is not None
        if op == "+": v = x + y
        elif op == "-": v = x - y
        elif op == "*": v = x * y
        elif op == "/": assert x % y == 0; v = x // y
        else: raise AssertionError(op)
        assert 1 <= v <= lim; regs[d] = v; need.discard(v)
    assert not need
    return len(prog)

tf = glob.glob("/kaggle/input/**/targets.txt", recursive=True)
ids = [l.strip() for l in open(tf[0]) if l.strip() in S] if tf else []
ids += [k for k in "__IDS__".split(",") if k in S and k not in ids]
assert ids, "no target ids"
say("targets", len(ids), "pool length on them", sum(len(S[k]) for k in ids))
cur = {k: S[k] for k in ids}          # the state each walk continues from (shorter, or an equal-length end state)
better = {}; rng = random.Random(int(T0)); rnd = 0
with open(B + "/best.csv", "w", newline="") as f:   # read by the engine only to print its excess against our pool
    w = csv.writer(f); w.writerow(["id", "program"])
    for k in ids: w.writerow([k, json.dumps(S[k])])
while True:
    left = MINUTES * 60 - (time.time() - T0) - 600
    secs = min(SECS, left * ncpu / len(ids) / 1.15)
    if secs < 180: break
    rnd += 1; jp = f"{B}/jobs_{rnd}.txt"; op = f"{B}/out_{rnd}.txt"
    with open(jp, "w") as f:
        for k in ids:
            prog = cur[k]; f.write(f"J {k} {int(secs)} {rng.randrange(1, 2**31)} {len(prog)}\n")
            for o, i, j, d in prog: f.write(f"{o} {i} {j} {d}\n")
    say(f"round {rnd}: {len(ids)} jobs x {secs:.0f} s on {ncpu} threads")
    tr = time.time()
    subprocess.run([B + "/anneal", "--puzzles", puzzles, "--best", B + "/best.csv", "--jobs", jp, "--threads", str(ncpu),
                    "--secs", str(int(secs)), "--cyc", str(int(secs)), "--rb", "0.5", "--cfg", os.path.join(cfg_dir, "reheat.cfg"),
                    "--out", op], stdout=open(f"{W}/engine_{rnd}.log", "w"), stderr=subprocess.STDOUT,
                   timeout=max(600, left))
    got = 0
    if os.path.exists(op):
        lines = open(op).read().split("\n"); i = 0
        while i < len(lines):
            a = lines[i].split(); i += 1
            if len(a) != 4 or a[0] != "R": continue
            k, n = a[1], int(a[3]); body = lines[i:i + n]; i += n
            try:
                prog = [[x[0], int(x[1]), int(x[2]), int(x[3])] for x in (l.split() for l in body)]
                replay(k, prog)
            except Exception:
                say("rejected by the referee", k); continue
            if k in cur and len(prog) <= len(cur[k]): cur[k] = prog
            if len(prog) < len(S[k]):
                say(f"  {k}: {len(S[k])} -> {len(prog)}"); S[k] = prog; better[k] = prog; got += 1
    with open(f"{W}/improved.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "program"])
        for k in sorted(better): w.writerow([k, json.dumps(better[k], separators=(",", ":"))])
    if time.time() - tr < secs / 4: say("engine ended too early; stopping"); break
    say(f"round {rnd} done: new {got}, improved puzzles {len(better)}, {(time.time() - T0) / 60:.0f} min")
say("done", len(better), "puzzles", f"{(time.time() - T0) / 60:.1f} min")
