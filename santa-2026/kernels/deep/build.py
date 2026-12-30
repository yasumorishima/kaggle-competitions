"""python3 build.py OUTDIR MINUTES PROCS [IDS] [ACCEL] -> OUTDIR/main.py + kernel-metadata.json for yasunorim/santa26-deep
(ACCEL tpu: TPU VM, CPU cores only (default); cpu: the plain CPU kernel, used when the TPU queue does not move).
Embeds our own sources own/lns.cpp and own/deep.cpp into main.py (no third-party code)."""
import base64, json, os, sys, zlib
here = os.path.dirname(os.path.abspath(__file__)); own = os.path.join(here, "..", "..", "own")
out, minutes, procs = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
src = {n: open(os.path.join(own, n)).read() for n in ("lns.cpp", "deep.cpp")}
b = base64.b64encode(zlib.compress(json.dumps(src).encode(), 9)).decode()
ids = sys.argv[4] if len(sys.argv) > 4 else ""   # comma-separated puzzle ids (empty: all puzzles)
assert all(c.isalnum() or c in "_," for c in ids), "ids: letters, digits, _ , only"
m = open(os.path.join(here, "main.py")).read().replace("__IDS__", ids).replace("__SRC__", b).replace("__MINUTES__", minutes).replace("__PROCS__", procs)
open(os.path.join(out, "main.py"), "w").write(m)
accel = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] else "tpu"
assert accel in ("tpu", "cpu"), "accel: tpu or cpu"
json.dump({"id": "yasunorim/santa26-deep", "title": "santa26-deep", "code_file": "main.py", "language": "python",
           "kernel_type": "script", "is_private": "true", "enable_gpu": "false", "enable_tpu": "true" if accel == "tpu" else "false", "enable_internet": "false",
           "dataset_sources": ["yasunorim/santa26-work"], "competition_sources": ["santa-2026"], "kernel_sources": [],
           "model_sources": [], **({"machine_shape": "TpuV5E8"} if accel == "tpu" else {})}, open(os.path.join(out, "kernel-metadata.json"), "w"), indent=1)
print("built", out)
