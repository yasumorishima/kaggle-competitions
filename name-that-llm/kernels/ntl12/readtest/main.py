# ntl12 read test (yasunorim, kaggle-notes #26, 12-22; CPU only, no submission): which way of reading the big weight files from
# /kaggle/input is fast? Every test uses files nobody read before and stops after CAP seconds.
import os, time, glob, threading
IN = "/kaggle/input"; CAP = 75; CH = 16 << 20; T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)
os.system("mount | grep -i kaggle; nproc; free -g | head -2")
def stream(path, a, b, t_end, out):      # one file handle, strictly sequential
    n = 0
    with open(path, "rb", buffering=0) as f:
        f.seek(a); buf = bytearray(CH); mv = memoryview(buf); pos = a
        while pos < b and time.time() < t_end:
            k = f.readinto(mv[:min(CH, b - pos)])
            if not k: break
            pos += k; n += k
    out.append(n)
def shared(path, n_th, t_end, out):      # what the current reader does: one handle, scattered preads
    from concurrent.futures import ThreadPoolExecutor
    fd = os.open(path, os.O_RDONLY); size = os.path.getsize(path)
    def part(o):
        if time.time() > t_end: return 0
        b = bytearray(min(CH, size - o)); return os.preadv(fd, [b], o)
    with ThreadPoolExecutor(n_th) as ex: out.append(sum(ex.map(part, range(0, size, CH))))
    os.close(fd)
def run(name, jobs):
    out = []; t = time.time(); th = [threading.Thread(target=f, args=(*a, t + CAP, out)) for f, a in jobs]
    [x.start() for x in th]; [x.join() for x in th]; dt = time.time() - t
    log("READ", name, f"{sum(out)/1e9:.2f} GB {dt:.0f} s = {sum(out)/dt/1e6:.0f} MB/s")
def seg(p, k):
    s = os.path.getsize(p); return [(stream, (p, s * i // k, s * (i + 1) // k)) for i in range(k)]
stores = {}
for p in glob.glob(f"{IN}/**/*.safetensors", recursive=True):
    if os.path.getsize(p) > 1e9: stores.setdefault(os.path.dirname(p), []).append(p)
for d, ps in sorted(stores.items()): log(d, len(ps), "files", round(sum(map(os.path.getsize, ps)) / 1e9, 1), "GB")
for tag in ("flash", "glm53"):
    ds = [sorted(ps) for d, ps in sorted(stores.items()) if ("flash" in d.lower()) == (tag == "flash")]
    if not ds: log("no store", tag); continue
    pool = [ps[i] for i in range(max(map(len, ds))) for ps in ds if i < len(ps)]      # alternate between the mounts
    log(tag, "files", len(pool))
    take = lambda k: [pool.pop() for _ in range(k)]
    run(f"{tag} 1 file 1 stream", seg(take(1)[0], 1))
    run(f"{tag} 1 file 4 streams", seg(take(1)[0], 4))
    run(f"{tag} 1 file 16 streams", seg(take(1)[0], 16))
    run(f"{tag} 4 files 1 stream each", [j for p in take(4) for j in seg(p, 1)])
    run(f"{tag} 4 files 4 streams each", [j for p in take(4) for j in seg(p, 4)])
    run(f"{tag} 8 files 1 stream each", [j for p in take(8) for j in seg(p, 1)])
    run(f"{tag} 1 file shared handle 32", [(shared, (take(1)[0], 32))])
    p = take(1)[0]; run(f"{tag} first read, 1 file 8 streams", seg(p, 8)); run(f"{tag} second read of it", seg(p, 8))
log("done")
