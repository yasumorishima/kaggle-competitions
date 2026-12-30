# Santa 2026 deep single-value rebuild (yasunorim). Own code only: own/lns.cpp + own/deep.cpp are embedded below
# (written for this repo; no third-party code). Runs on a TPU VM for its many CPU cores (the TPU itself is not used).
# Input: competition puzzles.csv + our private dataset santa26-work (pool.csv). Output: /kaggle/working/improved.csv
# (id,program, only puzzles that got shorter, every program replayed) and deep.log.
import csv, glob, json, os, subprocess, sys, time, base64, zlib
T0 = time.time()
MINUTES = float("__MINUTES__")
SRC = json.loads(zlib.decompress(base64.b64decode("__SRC__")).decode())
csv.field_size_limit(1 << 30)
def find(pattern):
    hits = [h for h in sorted(glob.glob("/kaggle/input/**/" + pattern, recursive=True)) if "practice" not in h]
    assert hits, pattern
    return hits[0]
puzzles = find("puzzles.csv"); pool = find("pool.csv")
W = "/kaggle/working"; B = "/tmp/deepbin"; os.makedirs(B, exist_ok=True)
for name, text in SRC.items(): open(os.path.join(B, name), "w").write(text)
subprocess.run(["g++", "-O3", "-march=native", "-fopenmp", "-o", B + "/deep", B + "/deep.cpp"], check=True)
ncpu = os.cpu_count(); print("cpus", ncpu, "built", f"{time.time() - T0:.0f}s", flush=True)
P = {r["id"]: r for r in csv.DictReader(open(puzzles, encoding="utf-8-sig"))}
S = {r["id"]: json.loads(r["program"]) for r in csv.DictReader(open(pool, encoding="utf-8-sig"))}
IDS = [k for k in "__IDS__".split(",") if k in P]   # 12-29: only the target puzzles (a shorter length is published)
ids = sorted(IDS or P, key=lambda k: -len(S[k]))
NP = int("__PROCS__"); th = max(1, ncpu // NP)
parts = [ids[i::NP] for i in range(NP)]
def write_in(path, part):
    with open(path, "w") as f:
        for k in part:
            s = json.loads(P[k]["starting_values"]); t = sorted(set(json.loads(P[k]["targets"]))); pr = S[k]
            f.write(f"{k} {P[k]['value_limit']} {len(s)} {len(t)} {len(pr)}\n{' '.join(map(str, s))}\n{' '.join(map(str, t))}\n")
            for op, i, j, d in pr: f.write(f"{op} {i} {j} {d}\n")
better = {}
for stage, (cmin, shapes, share) in enumerate([(6, 19, 0.20), (7, 4, 0.45), (7, 8, 0.35)]):
    left = MINUTES * 60 - (time.time() - T0) - 300
    if left < 600: break
    deadline = time.time() + min(left, share * MINUTES * 60)
    procs = []
    for i, part in enumerate(parts):
        write_in(f"{B}/in_{i}.txt", part)
        env = dict(os.environ, OMP_NUM_THREADS=str(th), DEADLINE=str(int(deadline)))
        procs.append(subprocess.Popen([B + "/deep", str(cmin), str(shapes), "31"], stdin=open(f"{B}/in_{i}.txt"),
                                      stdout=open(f"{B}/out_{stage}_{i}.txt", "w"), stderr=open(f"{W}/deep_{stage}_{i}.log", "w"), env=env))
    for p in procs: p.wait()
    for i in range(NP):
        for ln in open(f"{B}/out_{stage}_{i}.txt"):
            a = ln.split(); k, n = a[0], int(a[1]); x = a[2:]
            prog = [[x[q], int(x[q + 1]), int(x[q + 2]), int(x[q + 3])] for q in range(0, 4 * n, 4)]
            if n < len(S[k]): S[k] = prog; better[k] = prog
    gain = sum(1 for _ in better)
    print(f"stage {stage} cmin {cmin} shapes {shapes}: improved puzzles so far {len(better)}  {(time.time() - T0) / 60:.0f} min", flush=True)
with open(f"{W}/improved.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["id", "program"])
    for k in sorted(better): w.writerow([k, json.dumps(better[k], separators=(",", ":"))])
print("done", len(better), "puzzles", f"{(time.time() - T0) / 60:.1f} min", flush=True)
