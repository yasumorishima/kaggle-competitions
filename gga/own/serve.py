"""Start the served vision LLM for the slow layer on a Kaggle GPU kernel (ours). own1-1 (12-12) submitted it without
ever running it: the commit run exits after the placeholder, so nothing of the start-up was seen. From own2 on, the
commit run waits for the server and probes it (wait_ready, gate; agent.probe) and fails before submission.

Components (attached as kernel inputs, used as libraries, credited in the kernel's SOURCE.txt):
- the serving library: an offline wheelhouse of an SGLang build (dataset dfranzen/pennyroyal-v253: wheels/,
  requirements.lock, a uv wheel, a CUDA 13 toolchain as wheels);
- the weights: the Intel AutoRound INT4 checkpoint of Qwen3.8-Flash-Next (model
  dfranzen/intel-qwen3.8-flash-next-w4a16-autoround).
Not used: any public notebook's prompts, agent, coach, solver or prebuilt cache tarball (the cache-builder kernel).

What this does, in a background thread so the kernel can start the competition server on time:
  1. find Python 3.12 (the image's, or a python-build-standalone tarball in the inputs), bootstrap uv from its wheel,
     make a venv in /tmp/own-llm and install the locked wheelhouse offline;
  2. make the CUDA runtime findable for the JIT (lib64 link, .so links, libcuda from the driver);
  3. launch `sglang serve` with a small, conservative argument set (no speculative decoding in v1);
  4. publish the URL in os.environ["GGA_OWN_LLM"] at once (the agent's planner simply fails and retries until the
     server answers /health, so games before that are played by the fast layer alone).
Every step logs to /kaggle/working/own_serve.log with its wall time.

own3 (12-12, after own2-1 did not come up in 2,400 s: install 645 s, then 35/38 shards in 28 min):
  - the weights are read into the page cache from the first second, in SGLang's loader order, by our own threads,
    in parallel with the install (prefetch_plan picks the threads and a byte budget from /proc/meminfo, leaving room
    for the PLE embeddings that SGLang keeps in host memory);
  - the venv comes from our own prebuilt archive when one is attached (kernel gga-ownvenv, built by
    gga/own/build.py venv from the same wheelhouse and lock; restore_venv checks the lock's sha256), and the uv
    install is only the fallback, with its cache on the venv's filesystem so files are hard-linked, not copied;
  - SGLang loads the shards one at a time with its own one-shard lookahead prefetch and drops each shard from the
    page cache after use (its default, 8 loader threads each holding a whole shard in host memory next to the
    102 GB of PLE, is what crawled in own2-1).

own6 (12-19, after own5-1 came up at 1,842 s and own4-2 at 1,035 s): in both runs the load ran at ~12 s a shard
until the page cache reached ~72 GB, which is where free memory hit zero next to the 99 GB of anonymous PLE, and at
30-90 s a shard from then on, with Cached flat at 72-73 GB to the end. SGLang's --weight-loader-drop-cache-after-load
did not lower it: its posix_fadvise(DONTNEED) runs inside the generator right after the shard's safe_open block, while
the consumer still holds the last tensor of that shard (an mmap view), so the file's mapped pages are skipped. Once
memory is full every page read needs a reclaim, and the shards touched twice (lookahead read + mmap read) sit on the
active list, so the reclaim takes the lookahead's freshly prefetched pages first: the loader falls back to page
faults on a disk-backed mount. Our own fix (cache_trimmer): a thread that drops each shard SGLang has finished with
(two shards behind the loader, when its mmap is closed), our venv archive, and the wheelhouse, with our own
posix_fadvise(DONTNEED) calls, and logs the page-cache residency of those files (mincore) and the kernel's memory/IO
pressure every minute, so the next log shows whether the cause was this.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

PORT = 8011
PREFIX = Path("/tmp/own-llm")
LOG = Path("/kaggle/working/own_serve.log")
T0 = time.time()
GB = 1 << 30
VENV_TAR = "own-venv.tar.zst"         # our prebuilt venv (kernel gga-ownvenv output), with own-venv.json beside it


def log(msg: str):
    line = f"[serve {time.time() - T0:7.1f}s] {msg}"
    print(line, flush=True)
    try:
        with LOG.open("a") as f:
            f.write(line + "\n")
    except Exception:
        pass


def first(root: Path, pattern: str, want_dir: bool = False):
    for p in sorted(root.rglob(pattern)):
        if p.is_dir() == want_dir:
            return p
    return None


def find_inputs(root=Path("/kaggle/input")):
    lock = next((p for p in sorted(root.rglob("requirements.lock")) if "pennyroyal" in str(p).lower()), None)
    lock = lock or first(root, "requirements.lock")
    wheels = first(lock.parent, "wheels", True) if lock else None
    idx = next((p for p in sorted(root.rglob("model.safetensors.index.json"))
                if "w4a16" in str(p).lower() and "drafter" not in str(p).lower()), None)
    return lock, wheels, (idx.parent if idx else None)


def meminfo() -> dict:
    """/proc/meminfo in bytes (empty when unreadable)."""
    out = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            out[k] = int(v.split()[0]) * 1024
    except Exception:
        pass
    return out


def shard_files(model: Path) -> list:
    """The checkpoint shards in SGLang's loader order (it sorts the paths; SGLANG_SORT_WEIGHT_FILES=0)."""
    import json
    idx = model / "model.safetensors.index.json"
    names = set()
    try:
        names = set(json.loads(idx.read_text())["weight_map"].values())
    except Exception:
        pass
    files = [model / n for n in names if (model / n).is_file()] or list(model.glob("*.safetensors"))
    return sorted(files, key=str)


def prefetch_plan(sizes: list, mem_total: int, mem_avail: int, reserve: int = 112 * GB) -> tuple:
    """(threads, number of leading shards to read, bytes). The budget is what the page cache can hold until SGLang
    gets there: available memory minus a reserve for the PLE embeddings SGLang copies to host memory (about 102 GB
    in BF16 for this checkpoint) and the processes (10 GB). Threads follow the machine's memory: 4 on a big
    machine (each reads a whole shard sequentially in 16 MB blocks), 2 on a small one, none without a budget."""
    budget = max(0, min(mem_total, mem_avail) - reserve)
    n, used = 0, 0
    for sz in sizes:
        if used + sz > budget:
            break
        used += sz
        n += 1
    threads = 0 if n == 0 else (4 if mem_total >= 128 * GB else 2)
    return threads, n, used


def loaded_shards(text: str) -> int:
    """How many shards SGLang has loaded, from the last progress bar in its log (0 when none yet)."""
    hits = re.findall(r"\|\s*(\d+)/(\d+) \[", text[-4000:])
    return int(hits[-1][0]) if hits else 0


def drop_cache(path) -> bool:
    """Ask the kernel to drop a file's clean pages from the page cache (own6). Pages still mapped by a process stay;
    the call is only a hint and never fails the start-up."""
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return False
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        return True
    except (OSError, AttributeError):
        return False
    finally:
        os.close(fd)


_LIBC = None


def resident_bytes(path) -> int:
    """How many bytes of a file are in the page cache now (mmap + mincore through ctypes), -1 when unknown."""
    global _LIBC
    import ctypes
    import mmap as _mm
    try:
        size = os.path.getsize(path)
    except OSError:
        return -1
    if size == 0:
        return 0
    try:
        if _LIBC is None:
            _LIBC = ctypes.CDLL(None, use_errno=True)
            _LIBC.mmap.restype = ctypes.c_void_p
            _LIBC.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_long]
            _LIBC.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            _LIBC.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        page = _mm.PAGESIZE
        fd = os.open(str(path), os.O_RDONLY)
        try:
            addr = _LIBC.mmap(None, size, _mm.PROT_READ, _mm.MAP_SHARED, fd, 0)
            if addr in (None, ctypes.c_void_p(-1).value):
                return -1
            try:
                n = (size + page - 1) // page
                vec = (ctypes.c_ubyte * n)()
                if _LIBC.mincore(ctypes.c_void_p(addr), size, vec) != 0:
                    return -1
                return sum(b & 1 for b in vec) * page
            finally:
                _LIBC.munmap(ctypes.c_void_p(addr), size)
        finally:
            os.close(fd)
    except Exception:
        return -1


def pressure(kind: str) -> str:
    """The kernel's pressure stall line ('some avg10=...') for memory or io, '' when not readable."""
    try:
        line = Path(f"/proc/pressure/{kind}").read_text().splitlines()[0]
        return line.split()[1] if line.startswith("some") else ""
    except Exception:
        return ""


def trim_targets(n_loaded: int, n_shards: int, behind: int = 2) -> range:
    """Shards safe to drop from the page cache: the ones SGLang finished at least `behind` shards ago (its last
    tensor of a shard is still referenced while the next shard starts, so the one just finished keeps its mmap)."""
    return range(0, max(0, min(n_loaded, n_shards) - behind + 1)) if n_loaded >= behind else range(0)


def try_drop_caches() -> str:
    """Best effort: drop all clean page cache (needs a writable /proc/sys; usually refused in a container)."""
    try:
        os.sync()
        with open("/proc/sys/vm/drop_caches", "w") as f:
            f.write("1\n")
        return "ok"
    except Exception as e:
        return f"refused ({type(e).__name__})"


TRIM = os.environ.get("OWN_CACHE_TRIM", "1") != "0"     # own6 switch: 0 = SGLang's own drop only, as own5-1


def cache_trimmer(stop: threading.Event, model: Path, extra=(), every: float = 3.0, log_every: float = 60.0):
    """own6: drop the shards SGLang has finished with (and our extra files) from the page cache while it loads,
    and log their residency and the memory / IO pressure every minute. Stops when `stop` is set (server ready)."""
    files = shard_files(model)
    sg = Path("/kaggle/working/own_sglang.log")
    dropped: set = set()
    calls = 0
    t_log = time.time()
    for p in extra:
        drop_cache(p)
    while not stop.is_set():
        try:
            n = loaded_shards(sg.read_text(errors="replace")) if sg.exists() else 0
        except Exception:
            n = 0
        for i in trim_targets(n, len(files)):
            if i not in dropped or time.time() - t_log >= log_every - every:   # re-drop once a minute
                calls += drop_cache(files[i])
                dropped.add(i)
        if time.time() - t_log >= log_every:
            t_log = time.time()
            try:
                done = [resident_bytes(files[i]) for i in sorted(dropped)]
                ahead = [resident_bytes(f) for f in files[n:n + 2]]
                later = [resident_bytes(f) for f in files[n + 2:]]
                ex = [resident_bytes(p) for p in extra]
                g = lambda xs: sum(max(0, x) for x in xs) / GB
                mi = meminfo()
                log(f"trim: shards {n}/{len(files)}, dropped {len(dropped)} ({calls} calls); resident GB: done"
                    f" {g(done):.1f}, current+next {g(ahead):.1f}, later {g(later):.1f}, extra {g(ex):.1f};"
                    f" free {mi.get('MemFree', 0) / GB:.0f} GB, cached {mi.get('Cached', 0) / GB:.0f} GB;"
                    f" pressure mem {pressure('memory')} io {pressure('io')}")
            except Exception as e:
                log(f"trim log failed: {type(e).__name__}: {e}")
        stop.wait(every)
    STATE["trim"] = {"dropped": len(dropped), "calls": calls}


def _read_file(path: Path, stop: threading.Event, block: int = 16 << 20) -> int:
    n = 0
    with open(path, "rb", buffering=0) as f:
        while not stop.is_set():
            b = f.read(block)
            if not b:
                break
            n += len(b)
    return n


def prefetch(model: Path):
    """Read the first shards into the page cache while the venv is being made (background, best effort)."""
    import concurrent.futures as cf
    files = shard_files(model)
    sizes = [f.stat().st_size for f in files]
    mi = meminfo()
    threads, n, nbytes = prefetch_plan(sizes, mi.get("MemTotal", 0), mi.get("MemAvailable", 0))
    log(f"prefetch plan: MemTotal {mi.get('MemTotal', 0) / GB:.0f} GB, available {mi.get('MemAvailable', 0) / GB:.0f} GB,"
        f" checkpoint {len(files)} shards {sum(sizes) / GB:.1f} GB -> {threads} threads, first {n} shards"
        f" {nbytes / GB:.1f} GB")
    STATE["prefetch"] = {"threads": threads, "shards": n, "planned_gb": round(nbytes / GB, 1), "read_gb": 0.0}
    if not threads:
        return
    stop = threading.Event()
    STATE["prefetch_stop"] = stop
    sg = Path("/kaggle/working/own_sglang.log")
    t, done = time.time(), 0

    def one(i):
        try:
            if sg.exists() and loaded_shards(sg.read_text(errors="replace")) > i:
                return 0                       # SGLang is already past this shard: do not refill what it dropped
        except Exception:
            pass
        return _read_file(files[i], stop)

    with cf.ThreadPoolExecutor(max_workers=threads, thread_name_prefix="own-prefetch") as ex:
        for k, got in enumerate(ex.map(one, range(n)), 1):
            done += got
            STATE["prefetch"]["read_gb"] = round(done / GB, 1)
            if k % 4 == 0 or k == n:
                mi = meminfo()
                el = max(time.time() - t, 1e-6)
                log(f"prefetch {k}/{n} shards {done / GB:.1f} GB in {el:.0f}s ({done / el / 1e6:.0f} MB/s);"
                    f" available {mi.get('MemAvailable', 0) / GB:.0f} GB, cached {mi.get('Cached', 0) / GB:.0f} GB")
    STATE["prefetch"]["s"] = round(time.time() - t, 1)


def py_version(exe):
    try:
        out = subprocess.run([str(exe), "-c", "import sys; print(sys.version_info[0], sys.version_info[1])"],
                             capture_output=True, text=True, timeout=30).stdout.split()
        return int(out[0]), int(out[1])
    except Exception:
        return None


def python312(root=Path("/kaggle/input")):
    for c in ("python3.12", sys.executable, "/usr/bin/python3.12", "/usr/local/bin/python3.12"):
        exe = shutil.which(c) or c
        if Path(exe).exists() and py_version(exe) == (3, 12):
            return exe
    tar = next(iter(sorted(root.rglob("cpython-3.12*x86_64*linux-gnu*.tar.gz"))), None)
    if tar is not None:
        dest = PREFIX / "py312"
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar) as t:
            t.extractall(dest)
        exe = next(iter(sorted(dest.rglob("bin/python3.12"))), None)
        if exe and py_version(exe) == (3, 12):
            return str(exe)
    raise RuntimeError("no Python 3.12 (image or python-build-standalone tarball)")


def run(cmd, env=None, out_log: Path | None = None):
    t = time.time()
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, env=env)
    log(f"{Path(str(cmd[0])).name} {' '.join(map(str, cmd[1:4]))} ... rc={r.returncode} {time.time() - t:.0f}s")
    if out_log is not None:
        try:
            with out_log.open("a") as f:
                f.write(f"$ {' '.join(map(str, cmd))}\n{r.stdout}{r.stderr}\n")
        except Exception:
            pass
    if r.returncode:
        log((r.stdout + r.stderr)[-3000:])
        raise RuntimeError(f"failed: {cmd[:3]}")
    return r


def uv_env(prefix: Path = PREFIX, fast: bool = True) -> dict:
    """uv's settings. fast: the cache on the venv's filesystem (so the default hard-link mode links instead of
    falling back to copying every file across filesystems), no bytecode compilation, one install job per CPU.
    not fast: uv's defaults, as own2-1 ran (the cache under ~/.cache), for the builder's A/B timing."""
    env = dict(os.environ, UV_OFFLINE="1", UV_PYTHON_DOWNLOADS="never", PYTHONNOUSERSITE="1", UV_NO_PROGRESS="1")
    env.pop("PYTHONPATH", None)
    if fast:
        env.update(UV_CACHE_DIR=str(prefix / "uv-cache"), UV_LINK_MODE="hardlink", UV_COMPILE_BYTECODE="0",
                   UV_CONCURRENT_INSTALLS=str(max(4, os.cpu_count() or 4)))
    return env


def uv_binary(wheels: Path, prefix: Path = PREFIX) -> Path:
    uvw = sorted(wheels.glob("uv-*.whl"))
    if len(uvw) != 1:
        raise RuntimeError(f"expected one uv wheel, found {len(uvw)}")
    uv = prefix / "bin/uv"
    if not uv.exists():
        uv.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(uvw[0]) as z:
            name = next(n for n in z.namelist() if n.endswith("/uv") or n == "uv")
            uv.write_bytes(z.read(name))
        uv.chmod(0o755)
    return uv


def install(lock: Path, wheels: Path, prefix: Path = PREFIX, fast: bool = True) -> Path:
    venv = prefix / "venv"
    py = venv / "bin/python"
    env = uv_env(prefix, fast)
    uv = uv_binary(wheels, prefix)
    uvlog = Path(f"/kaggle/working/own_uv{'' if fast else '_default'}.log")
    if not py.exists():
        run([uv, "venv", "--python", python312(), venv], env)
    pip = [uv, "pip", "install", "--python", py, "--no-index", "--find-links", wheels]
    run(pip + ["-v", "-r", lock], env, uvlog)
    sg = sorted(wheels.glob("sglang-*.whl"))
    if len(sg) == 1:
        run(pip + ["--reinstall", "--no-deps", sg[0]], env, uvlog)
    return venv


def file_sha256(p: Path) -> str:
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest()


def find_venv_tar(root=Path("/kaggle/input")):
    return next(iter(sorted(root.rglob(VENV_TAR))), None)


def restore_venv(lock: Path, wheels: Path, root=Path("/kaggle/input"), prefix: Path = PREFIX):
    """Unpack our prebuilt venv when it is attached and was built from this very lock; None otherwise (the caller
    then installs). zstd's command line when the image has it, else the zstandard wheel from the wheelhouse."""
    import json
    tar = find_venv_tar(root)
    if tar is None:
        log("no prebuilt venv attached -> uv install")
        return None
    try:
        man = json.loads((tar.parent / "own-venv.json").read_text())
    except Exception as e:
        log(f"prebuilt venv without a readable own-venv.json ({e}) -> uv install")
        return None
    if man.get("lock_sha256") != file_sha256(lock):
        log("prebuilt venv was built from another lock -> uv install")
        return None
    venv = prefix / "venv"
    if venv.exists():
        shutil.rmtree(venv, ignore_errors=True)
    dest = prefix.parent
    t = time.time()
    try:
        if shutil.which("zstd") and shutil.which("tar"):
            z = subprocess.Popen(["zstd", "-d", "-q", "-c", "-T0", str(tar)], stdout=subprocess.PIPE)
            r = subprocess.run(["tar", "-x", "-C", str(dest)], stdin=z.stdout, capture_output=True, text=True)
            z.stdout.close()
            zr = z.wait()
            if r.returncode or zr:
                raise RuntimeError(f"zstd rc={zr} tar rc={r.returncode} {r.stderr[-500:]}")
            how = "zstd+tar"
        else:
            zw = sorted(wheels.glob("zstandard-*.whl"))
            lib = prefix / "zstd-lib"
            with zipfile.ZipFile(zw[0]) as zf:
                zf.extractall(lib)
            code = ("import sys, tarfile; sys.path.insert(0, sys.argv[1]); import zstandard\n"
                    "with open(sys.argv[2], 'rb') as f, zstandard.ZstdDecompressor().stream_reader(f) as r,"
                    " tarfile.open(fileobj=r, mode='r|') as t:\n"
                    "    t.extractall(sys.argv[3], **({'filter': 'fully_trusted'} if hasattr(tarfile, 'fully_trusted_filter') else {}))\n")
            run([python312(), "-I", "-c", code, lib, tar, dest])
            how = "python zstandard"
        log(f"prebuilt venv {tar} ({tar.stat().st_size / GB:.1f} GB, built {man.get('built', '?')}) unpacked with"
            f" {how} in {time.time() - t:.0f}s")
        run([venv / "bin/python", "-c", "import sglang, torch; print(sglang.__version__, torch.__version__)"])
        return venv
    except Exception as e:
        log(f"prebuilt venv failed ({type(e).__name__}: {e}) -> uv install")
        shutil.rmtree(venv, ignore_errors=True)
        return None


def cuda_env(venv: Path) -> dict:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    cu = next(iter(sorted(venv.glob("lib/python*/site-packages/nvidia/cu13"))), None)
    if cu is not None:
        lib = cu / "lib"
        if not (cu / "lib64").exists():
            (cu / "lib64").symlink_to("lib")
        for so in sorted(lib.glob("*.so.*")):
            link = lib / re.sub(r"\.so\..*$", ".so", so.name)
            if not link.exists() and not link.is_symlink():
                link.symlink_to(so.name)
        if not (lib / "libcuda.so").exists():
            for d in ("/usr/local/nvidia/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/local/nvidia/lib"):
                hits = sorted(p for p in Path(d).glob("libcuda.so*") if p.is_file())
                if hits:
                    (lib / "libcuda.so").symlink_to(hits[0].resolve())
                    break
        env.update(CUDA_HOME=str(cu), PATH=f"{cu}/bin:{venv}/bin:" + env.get("PATH", ""),
                   LD_LIBRARY_PATH=f"{lib}:" + env.get("LD_LIBRARY_PATH", ""))
    else:
        env["PATH"] = f"{venv}/bin:" + env.get("PATH", "")
    # JIT caches on the local disk (no prebuilt cache: the kernels compile on first use, which the self-check times)
    cache = PREFIX / "cache"
    for k, sub in (("TORCHINDUCTOR_CACHE_DIR", "torchinductor"), ("TRITON_CACHE_DIR", "triton"),
                   ("FLASHINFER_WORKSPACE_BASE", "flashinfer"), ("SGLANG_CACHE_DIR", "sglang"),
                   ("TVM_FFI_CACHE_DIR", "tvm_ffi"), ("TILELANG_CACHE_DIR", "tilelang")):
        (cache / sub).mkdir(parents=True, exist_ok=True)
        env.setdefault(k, str(cache / sub))
    env.setdefault("MAX_JOBS", str(max(2, (os.cpu_count() or 4) // 2)))
    env.setdefault("SGLANG_WEIGHT_LOADER_PREFETCH_LOOKAHEAD", "true")   # one shard ahead of the serial loader
    # own4-1 (12-18): with nothing reading in parallel, SGLang still took ~50 s per 4.4 GB shard (v14gpu: 7 s) and
    # 150 s per shard once host memory filled with the BF16 PLE; shards already in the page cache were no faster,
    # so the load was CPU/memory bound, not disk bound. The runs that loaded in 275 s capped the CPU thread pools
    # and turned numpy's huge-page advice off (process settings only, values as in the public launcher we read).
    for k, v in (("OMP_NUM_THREADS", "8"), ("MKL_NUM_THREADS", "8"), ("NUMPY_MADVISE_HUGEPAGE", "0"),
                 ("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"), ("SGLANG_NUMA_BIND_V2", "false"),
                 ("SGLANG_MM_PREPROCESS_DEVICE", "cpu"), ("TOKENIZERS_PARALLELISM", "false")):
        env[k] = v
    return env


def _monitor(stop: threading.Event, every: float = 60.0):
    """Every minute: shards loaded, load average, memory (to see what the load waits on next time)."""
    while not stop.wait(every):
        try:
            mi = meminfo()
            la = Path("/proc/loadavg").read_text().split()[:3]
            try:
                n = loaded_shards(Path("/kaggle/working/own_sglang.log").read_text(errors="replace"))
            except Exception:
                n = -1
            log(f"load: shards {n}/38, loadavg {' '.join(la)}, available {mi.get('MemAvailable', 0) / GB:.0f} GB,"
                f" cached {mi.get('Cached', 0) / GB:.0f} GB, anon {mi.get('AnonPages', 0) / GB:.0f} GB,"
                f" dirty {mi.get('Dirty', 0) / GB:.1f} GB, free {mi.get('MemFree', 0) / GB:.0f} GB,"
                f" psi mem {pressure('memory')} io {pressure('io')}")
        except Exception:
            pass


def serve_args(venv: Path, model: Path) -> list:
    """A conservative argument set: one request at a time (the planner sends at most one), a short context
    (one image + a few hundred tokens of text), no speculative decoding."""
    # Memory values seen to fit this checkpoint on the RTX Pro 6000 (96 GB) in our v14gpu run's SGLang log: the
    # weights take 69.9 GB on the GPU with the PLE embeddings in host memory (on by default for BF16 on CUDA, set
    # here explicitly), a 16-slot mamba state cache 0.9 GB, an FP8 KV cache. 0.80 left about 6 GB for the KV and
    # mamba pools with SGLang's default mamba sizing, which our own start-up never exercised.
    a = [venv / "bin/sglang", "serve", "--model-path", model, "--served-model-name", "own",
         "--host", "127.0.0.1", "--port", PORT, "--trust-remote-code", "--dtype", "bfloat16",
         "--quantization", "auto-round", "--context-length", 8192, "--max-running-requests", 2,
         "--mem-fraction-static", 0.90, "--kv-cache-dtype", "fp8_e4m3", "--max-mamba-cache-size", 16,
         "--ple-offload-embedding", "--reasoning-parser", "qwen3",
         # loading (own3): serial loader + SGLang's own one-shard lookahead prefetch with 4 range readers, each shard
         # dropped from the page cache once copied (own2-1's default multi-thread load crawled at ~110 MB/s)
         "--load-format", "safetensors", "--weight-loader-prefetch-checkpoints",
         "--weight-loader-prefetch-num-threads", 4, "--weight-loader-drop-cache-after-load"]
    if (model / "chat_template.jinja").is_file():
        a += ["--chat-template", model / "chat_template.jinja"]
    return [str(x) for x in a]


def healthy(timeout=2.0) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


STATE = {"proc": None, "error": None, "ready_s": None, "venv": None, "venv_s": None, "prefetch": None,
         "prefetch_stop": None, "trim": None, "drop_caches": None}


def diagnostics():
    mi = meminfo()
    log(f"machine: {os.cpu_count()} CPUs, MemTotal {mi.get('MemTotal', 0) / GB:.0f} GB, available"
        f" {mi.get('MemAvailable', 0) / GB:.0f} GB")
    for d in ("/tmp", "/root", "/kaggle/working", "/dev/shm"):
        try:
            u = shutil.disk_usage(d)
            log(f"disk {d}: free {u.free / GB:.0f} of {u.total / GB:.0f} GB, device {os.stat(d).st_dev}")
        except Exception:
            pass


def _prefetch_safe(model: Path):
    try:
        prefetch(model)
    except Exception as e:
        log(f"prefetch stopped: {type(e).__name__}: {e}")


def _worker():
    try:
        lock, wheels, model = find_inputs()
        log(f"inputs lock={lock} wheels={wheels} model={model}")
        if not (lock and wheels and model):
            raise RuntimeError("missing input: attach the wheelhouse dataset and the w4a16 model")
        diagnostics()
        # own3-1 (12-18): our prefetch read the same shards as SGLang's own lookahead at the same time on a ~200 MB/s
        # disk (12 shards read twice, pre-read shards still took 50 s each) -> off unless OWN_PREFETCH=1
        if os.environ.get("OWN_PREFETCH", "0") == "1":
            threading.Thread(target=_prefetch_safe, args=(model,), name="own-prefetch", daemon=True).start()
        else:
            log("own prefetch off (SGLang's one-shard lookahead only)")
        t = time.time()
        venv = restore_venv(lock, wheels)
        STATE["venv"] = "prebuilt" if venv else "uv"
        venv = venv or install(lock, wheels)
        STATE["venv_s"] = round(time.time() - t, 1)
        log(f"venv ready ({STATE['venv']}) in {STATE['venv_s']}s")
        env = cuda_env(venv)
        extra = []
        if TRIM:    # own6: free the page cache our own steps filled before SGLang starts reading 160 GB of shards
            tar = find_venv_tar()
            extra = [p for p in ([tar] if tar else []) + sorted(wheels.glob("*.whl")) if p.is_file()]
            mi0 = meminfo().get("Cached", 0)
            for p in extra:
                drop_cache(p)
            STATE["drop_caches"] = try_drop_caches()
            log(f"pre-launch trim: {len(extra)} files dropped, drop_caches {STATE['drop_caches']}; cached"
                f" {mi0 / GB:.0f} -> {meminfo().get('Cached', 0) / GB:.0f} GB")
        args = serve_args(venv, model)
        log("launch " + " ".join(args[1:]))
        out = open("/kaggle/working/own_sglang.log", "w")
        STATE["proc"] = subprocess.Popen(args, env=env, stdout=out, stderr=subprocess.STDOUT)
        mon = threading.Event()
        threading.Thread(target=_monitor, args=(mon,), name="own-monitor", daemon=True).start()
        if TRIM:
            threading.Thread(target=cache_trimmer, args=(mon, model, extra), name="own-trim", daemon=True).start()
        else:
            log("own cache trim off (OWN_CACHE_TRIM=0)")
        try:
            thp = Path("/sys/kernel/mm/transparent_hugepage/enabled").read_text().strip()
            log(f"transparent hugepages: {thp}")
        except Exception:
            pass
        while STATE["proc"].poll() is None:
            if healthy():
                mon.set()
                STATE["ready_s"] = round(time.time() - T0, 1)
                log(f"ready at {STATE['ready_s']} s")
                return
            time.sleep(5)
        raise RuntimeError(f"sglang exited rc={STATE['proc'].returncode} (see own_sglang.log)")
    except Exception as e:
        STATE["error"] = f"{type(e).__name__}: {e}"
        log("FAILED " + STATE["error"] + " -> the agent plays with the fast layer only")
        try:
            log("own_sglang.log tail:\n" + Path("/kaggle/working/own_sglang.log").read_text(errors="replace")[-3000:])
        except Exception:
            pass


def wait_ready(timeout_s: float) -> dict:
    """Block until the server answers /health, the worker failed, or timeout_s passed (the commit-run self-check;
    the scoring run never waits). Returns a copy of STATE without the process handle."""
    end = time.time() + timeout_s
    while time.time() < end and STATE["ready_s"] is None and STATE["error"] is None:
        time.sleep(5)
    return {k: v for k, v in STATE.items() if k not in ("proc", "prefetch_stop")}


GATE_READY_S = float(os.environ.get("OWN_GATE_READY_S", "2100"))   # own3-1: the harness only needs our gRPC server
# within 15 min (it starts at once); the LLM may come up later, the fast layer plays until then. 2100 s keeps the
# slow layer on for at least 12 of the 16 ten-minute games.


def gate(state: dict, probe: dict | None, max_ready_s: float = GATE_READY_S, min_parse: float = 0.9,
         max_lat_med: float = 3.0) -> tuple:
    """The self-check verdict: (ok, reasons). ok only when the server came up within max_ready_s and the probe
    parsed at least min_parse of its answers with a median latency of at most max_lat_med seconds."""
    why = []
    if state.get("error"):
        why.append(f"server failed: {state['error']}")
    elif state.get("ready_s") is None:
        why.append("server not ready before the wait ran out")
    elif state["ready_s"] > max_ready_s:
        why.append(f"ready at {state['ready_s']} s > {max_ready_s:.0f} s")
    if not why:
        if not probe or not probe.get("asked"):
            why.append("no probe")
        else:
            if probe.get("parse_rate", 0) < min_parse:
                why.append(f"parse rate {probe.get('parse_rate')} < {min_parse}")
            dp = probe.get("do_play") or []        # own7: on play screens the model must write programs of its own
            if "do_play" in probe and probe.get("direct") and (not dp or sum(dp) < 0.5 * len(dp)):
                why.append(f"own programs on play screens {sum(dp)}/{len(dp)}")
            if probe.get("lat_med") is None or probe["lat_med"] > max_lat_med:
                why.append(f"median latency {probe.get('lat_med')} s > {max_lat_med} s")
    return (not why), why


def start() -> threading.Thread:
    """Start in the background and point the agent at the server (it retries until /health answers)."""
    os.environ["GGA_OWN_LLM"] = f"http://127.0.0.1:{PORT}"
    os.environ["GGA_OWN_MODEL"] = "own"
    th = threading.Thread(target=_worker, name="own-serve", daemon=True)
    th.start()
    return th
