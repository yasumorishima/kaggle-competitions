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


def run(cmd, env=None):
    t = time.time()
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, env=env)
    log(f"{Path(str(cmd[0])).name} {' '.join(map(str, cmd[1:4]))} ... rc={r.returncode} {time.time() - t:.0f}s")
    if r.returncode:
        log((r.stdout + r.stderr)[-3000:])
        raise RuntimeError(f"failed: {cmd[:3]}")
    return r


def install(lock: Path, wheels: Path) -> Path:
    venv = PREFIX / "venv"
    py = venv / "bin/python"
    env = dict(os.environ, UV_OFFLINE="1", UV_PYTHON_DOWNLOADS="never", PYTHONNOUSERSITE="1")
    env.pop("PYTHONPATH", None)
    uvw = sorted(wheels.glob("uv-*.whl"))
    if len(uvw) != 1:
        raise RuntimeError(f"expected one uv wheel, found {len(uvw)}")
    uv = PREFIX / "bin/uv"
    uv.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(uvw[0]) as z:
        name = next(n for n in z.namelist() if n.endswith("/uv") or n == "uv")
        uv.write_bytes(z.read(name))
    uv.chmod(0o755)
    if not py.exists():
        run([uv, "venv", "--python", python312(), venv], env)
    pip = [uv, "pip", "install", "--python", py, "--no-index", "--find-links", wheels]
    run(pip + ["-r", lock], env)
    sg = sorted(wheels.glob("sglang-*.whl"))
    if len(sg) == 1:
        run(pip + ["--reinstall", "--no-deps", sg[0]], env)
    return venv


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
    return env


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
         "--ple-offload-embedding", "--reasoning-parser", "qwen3"]
    if (model / "chat_template.jinja").is_file():
        a += ["--chat-template", model / "chat_template.jinja"]
    return [str(x) for x in a]


def healthy(timeout=2.0) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


STATE = {"proc": None, "error": None, "ready_s": None}


def _worker():
    try:
        lock, wheels, model = find_inputs()
        log(f"inputs lock={lock} wheels={wheels} model={model}")
        if not (lock and wheels and model):
            raise RuntimeError("missing input: attach the wheelhouse dataset and the w4a16 model")
        venv = install(lock, wheels)
        env = cuda_env(venv)
        args = serve_args(venv, model)
        log("launch " + " ".join(args[1:]))
        out = open("/kaggle/working/own_sglang.log", "w")
        STATE["proc"] = subprocess.Popen(args, env=env, stdout=out, stderr=subprocess.STDOUT)
        while STATE["proc"].poll() is None:
            if healthy():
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
    return {k: v for k, v in STATE.items() if k != "proc"}


def gate(state: dict, probe: dict | None, max_ready_s: float = 900.0, min_parse: float = 0.9,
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
