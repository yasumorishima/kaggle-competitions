"""Build the Kaggle script kernels of the own agent (ours).

    python -I gga/own/build.py sub   -> gga/kernels/own1/main.py     (the LB submission: own agent + own serve)
    python -I gga/own/build.py eval  -> gga/kernels/owneval/main.py  (GPU practice-ground comparison, no submission)
    python -I gga/own/build.py venv  -> gga/kernels/ownvenv/main.py  (CPU: our prebuilt venv from the wheelhouse)

sub: own_serve starts first (weights prefetch + venv), before the header's own pip installs.
Each main.py = gga/kernels/sub/header.py (finds the competition harness, installs missing gRPC pieces) + our files
embedded as string literals and written to /kaggle/working at run time + a short driver. The organizer's server
loads /kaggle/working/agent.py, which is our agent file itself.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GGA = HERE.parent


def embed(name: str, path: Path) -> str:
    return f"{name} = {path.read_text()!r}\n"


SUB_DRIVER = '''
# ---- ours: the own two-layer agent and its LLM server (gga/own/ in our repo) ----
Path('/kaggle/working/agent.py').write_text(OWN_AGENT)          # the competition server loads Agent from here
print('own agent', len(OWN_AGENT), 'bytes; LLM', os.environ.get('GGA_OWN_LLM'), flush=True)
from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer
GGAInferenceServer().run()
# ---- ours: start-up self-check, commit run only (the scoring rerun never gets here: run() serves until the end) ----
# own1-1 was submitted with a server nobody had seen start. Here the commit run waits for it, asks it 12 times as
# the slow layer does, logs the numbers to /kaggle/working/own_selfcheck.json, and fails (no submission) when the
# server did not come up, came up too late, or answered badly.
if os.getenv('KAGGLE_IS_COMPETITION_RERUN') is None and os.getenv('OWN_SELFCHECK', '1') != '0':
    import json, time
    import agent as _own_agent
    _wait = float(os.getenv('OWN_SELFCHECK_WAIT_S', '2400'))   # gate at 2100 s; 2400 shows how far over
    _state = own_serve.wait_ready(_wait)
    _probe = None
    if _state.get('ready_s') is not None:
        _be = _own_agent.make_backend(os.environ['GGA_OWN_LLM'])
        _probe = _own_agent.probe(_be, n=12)
    _ok, _why = own_serve.gate(_state, _probe)
    _rep = {'ok': _ok, 'why': _why, 'state': _state, 'probe': _probe, 'commit_wall_s': round(time.time() - own_serve.T0, 1)}
    Path('/kaggle/working/own_selfcheck.json').write_text(json.dumps(_rep, indent=1, default=str))
    print('own self-check', json.dumps(_rep, default=str)[:3000], flush=True)
    if not _ok:
        raise SystemExit('own self-check failed: ' + '; '.join(_why))
'''

SUB_PRELUDE = '''# ---- ours: start our LLM server first (weights prefetch + venv + launch in the background; gga/own/serve.py) ----
import os, sys
from pathlib import Path
Path('/kaggle/working/own_serve.py').write_text(OWN_SERVE)
sys.path.insert(0, '/kaggle/working')
import own_serve
own_serve.start()        # the agent plays with its fast layer until /health answers
'''

VENV_DRIVER = '''# Our prebuilt venv for the own agent's LLM server (yasunorim; gga/own/build.py venv). CPU kernel, no submission.
# Installs the attached SGLang wheelhouse (dfranzen/pennyroyal-v253: wheels + requirements.lock, used as a library)
# with our own gga/own/serve.py into /tmp/own-llm/venv, the path the GPU kernel uses, and writes
# /kaggle/working/own-venv.tar.zst + own-venv.json (lock sha256, sizes, timings). Before that it times the uv install
# with uv's defaults (as own2-1 ran it: 645 s on the GPU machine) against our settings, for the diagnosis.
import json, os, shutil, subprocess, sys, time
from pathlib import Path
Path('/kaggle/working/own_serve.py').write_text(OWN_SERVE)
sys.path.insert(0, '/kaggle/working')
import own_serve as S
S.LOG = Path('/kaggle/working/own_venv_build.log')
lock, wheels, _ = S.find_inputs()
assert lock and wheels, 'attach dfranzen/pennyroyal-v253'
S.diagnostics()
rep = {'built': time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime()), 'lock': str(lock),
       'lock_sha256': S.file_sha256(lock), 'python': S.python312(), 'cpus': os.cpu_count()}
if os.getenv('OWN_VENV_AB', '1') == '1':          # A: uv defaults, separate prefix, then removed
    a = Path('/tmp/own-llm-a')
    t = time.time()
    try:
        S.install(lock, wheels, prefix=a, fast=False)
        rep['uv_default_s'] = round(time.time() - t, 1)
    except Exception as e:
        rep['uv_default_error'] = f'{type(e).__name__}: {e}'
    shutil.rmtree(a, ignore_errors=True)
    shutil.rmtree(Path.home() / '.cache/uv', ignore_errors=True)
t = time.time()
venv = S.install(lock, wheels)                     # B: our settings, the real one
rep['uv_fast_s'] = round(time.time() - t, 1)
S.cuda_env(venv)                                   # the CUDA links (lib64, .so) go into the archive
shutil.rmtree(S.PREFIX / 'cache', ignore_errors=True)
shutil.rmtree(S.PREFIX / 'uv-cache', ignore_errors=True)    # the venv keeps its hard-linked files
du = subprocess.run(['du', '-sb', str(venv)], capture_output=True, text=True).stdout.split()
rep['venv_bytes'] = int(du[0]) if du else None
r = subprocess.run([str(venv / 'bin/python'), '-c', 'import sglang, torch; print(sglang.__version__, torch.__version__)'],
                   capture_output=True, text=True)
rep['import_check'] = (r.stdout + r.stderr)[-500:]
out = Path('/kaggle/working') / S.VENV_TAR
code = ("import sys, tarfile, zstandard\\n"
        "c = zstandard.ZstdCompressor(level=3, threads=-1)\\n"
        "with open(sys.argv[1], 'wb') as f, c.stream_writer(f) as w, tarfile.open(fileobj=w, mode='w|', format=tarfile.PAX_FORMAT) as t:\\n"
        "    t.add(sys.argv[2], arcname='own-llm/venv')\\n")
t = time.time()
subprocess.run([str(venv / 'bin/python'), '-I', '-c', code, str(out), str(venv)], check=True)
rep['compress_s'] = round(time.time() - t, 1)
rep['tar_bytes'] = out.stat().st_size
# check: unpack the archive elsewhere the way the GPU kernel does, and time it
chk = Path('/tmp/xcheck'); chk.mkdir(exist_ok=True)
t = time.time()
S.PREFIX, keep = chk / 'own-llm', S.PREFIX
try:
    shutil.copy(out, chk / S.VENV_TAR)
    (chk / 'own-venv.json').write_text(json.dumps(rep))
    v2 = S.restore_venv(lock, wheels, root=chk, prefix=chk / 'own-llm')
    rep['unpack_check_s'] = round(time.time() - t, 1)
    rep['unpack_check_ok'] = v2 is not None
finally:
    S.PREFIX = keep
    shutil.rmtree(chk, ignore_errors=True)
Path('/kaggle/working/own-venv.json').write_text(json.dumps(rep, indent=1))
print('own venv', json.dumps(rep), flush=True)
'''

EVAL_DRIVER = '''
# ---- ours: practice-ground comparison on the GPU (no submission) ----
import json, shutil, subprocess, time
W = Path('/kaggle/working/own'); W.mkdir(parents=True, exist_ok=True)
for name, text in (('agent.py', OWN_AGENT), ('own_serve.py', OWN_SERVE), ('runpg.py', OWN_RUNPG),
                   ('report.py', OWN_REPORT), ('install.py', PR_INSTALL), ('textreader.py', PR_TEXTREADER),
                   ('games.json', PR_GAMES)):
    (W / name).write_text(text)
MINUTES = float(os.environ.get('OWN_EVAL_MINUTES', EVAL_MINUTES))
sys.path.insert(0, str(W))
import own_serve
th = own_serve.start()
kit = Path(_root)                                  # the competition dataset (gga/, kaggle_evaluation/, kit/, assets/)
src0 = next(p.parent for p in sorted(Path('/kaggle/input').rglob('PRACTICE_GAMES.txt')))   # our private dataset
src = Path('/tmp/games'); src.mkdir(exist_ok=True)   # game folders, whether Kaggle unpacked the uploaded zips or not
for p in src0.iterdir():
    if p.is_dir() and not (src / p.name).exists():
        shutil.copytree(p, src / p.name)
    elif p.suffix == '.zip' and not (src / p.stem).exists():
        shutil.unpack_archive(str(p), str(src / p.stem))
for d in list(src.iterdir()):                       # a zip that kept its folder name: lift the folder up
    subs = [x for x in d.iterdir()] if d.is_dir() else []
    if d.is_dir() and not (d / 'index.html').exists() and len(subs) == 1 and (subs[0] / 'index.html').exists():
        tmp = src / (d.name + '.tmp'); subs[0].rename(tmp); d.rmdir(); tmp.rename(d)
pg = Path('/tmp/pg')
cfg = json.loads(PR_GAMES)          # only the games the private dataset holds (licensed ones)
cfg['games'] = {k: v for k, v in cfg['games'].items() if (src / v['slug']).is_dir()}
(W / 'games.js').write_text(PR_OWNJS); (W / 'ownmake.py').write_text(PR_OWNMAKE)
subprocess.run([sys.executable, '-I', str(W / 'ownmake.py'), str(src)], check=True)      # our eight own games
cfg['games'].update(json.loads((src / 'games.json').read_text())['games'])
if EVAL_GAMES:                                      # baked at build time (OWN_EVAL_GAMES); empty = every game
    cfg['games'] = {k: v for k, v in cfg['games'].items() if k in EVAL_GAMES}
print('practice games in the dataset:', sorted(cfg['games']), flush=True)
(W / 'games.json').write_text(json.dumps(cfg))
subprocess.run([sys.executable, str(W / 'install.py'), str(kit), str(src), str(pg), '--config', str(W / 'games.json')], check=True)
subprocess.run(f'pip install -q --no-index --find-links {kit}/kit/wheels playwright', shell=True, check=True)
subprocess.run(f'cp -r {kit}/kit/browsers /tmp/browsers && chmod -R +x /tmp/browsers', shell=True, check=True)
subprocess.run(f'dpkg -i {kit}/kit/debs/*.deb > /dev/null 2>&1 || true', shell=True)
th.join(timeout=40 * 60)                           # wait for the server (install + weights) up to 40 min
print('serve state', own_serve.STATE, flush=True)
env = dict(os.environ, PLAYWRIGHT_BROWSERS_PATH='/tmp/browsers', GGA_SEED_SALT='owneval')
for name, sw in EVAL_SIDES:                         # one part apart (baked at build time: OWN_EVAL_SIDES)
    t = time.time()
    e = dict(env, OWN_TRACE=f'/kaggle/working/trace_{name}', **sw)
    with open(f'/kaggle/working/{name}.log', 'w') as f:
        subprocess.run([sys.executable, str(W / 'runpg.py'), str(pg), '--games', 'private', '--agent',
                        str(W / 'agent.py'), '--minutes', str(MINUTES), '--out', f'/kaggle/working/runs/{name}'],
                       env=e, stdout=f, stderr=subprocess.STDOUT)
    print(name, 'done in', round(time.time() - t), 's', flush=True)
r = subprocess.run([sys.executable, str(W / 'report.py')] + [f'/kaggle/working/runs/{n}' for n, _ in EVAL_SIDES[:2]],
                   capture_output=True, text=True)
print(r.stdout[-6000:], r.stderr[-2000:], flush=True)
Path('/kaggle/working/report.txt').write_text(r.stdout)
'''


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "sub"
    header = (GGA / "kernels/sub/header.py").read_text()
    parts = [header, "\n", embed("OWN_AGENT", HERE / "agent.py"), embed("OWN_SERVE", HERE / "serve.py")]
    if which == "sub":
        out = GGA / "kernels/own1/main.py"
        # own6 switches, baked at build time: OWN_PROGRESS=0 python -I build.py sub drops the own5 progress loop
        # (own4-2's prompt), OWN_CACHE_TRIM=0 drops our page-cache trimmer; OWN_DIRECT=0 (own7) restores own6
        sw = {k: os.environ.get(k, "1") for k in ("OWN_DIRECT", "OWN_PROGRESS", "OWN_CACHE_TRIM")}
        switches = ("# ---- ours: switches (gga/own/build.py) ----\nimport os\n"
                    + "".join(f"os.environ.setdefault({k!r}, {v!r})\n" for k, v in sw.items()))
        print("switches", sw)
        parts = [switches, embed("OWN_SERVE", HERE / "serve.py"), SUB_PRELUDE, "\n", header, "\n",
                 embed("OWN_AGENT", HERE / "agent.py"), SUB_DRIVER]
    elif which == "venv":
        out = GGA / "kernels/ownvenv/main.py"
        parts = [embed("OWN_SERVE", HERE / "serve.py"), VENV_DRIVER]
    elif which == "eval":
        out = GGA / "kernels/owneval/main.py"
        # OWN_EVAL_SIDES="own8:OWN_FIX8=1;own7:OWN_FIX8=0" (default: own7 / own6 by OWN_DIRECT), OWN_EVAL_GAMES="a,b",
        # OWN_EVAL_MINUTES: baked into main.py, so the request alone says what was compared
        spec = os.environ.get("OWN_EVAL_SIDES", "own7:OWN_DIRECT=1;own6:OWN_DIRECT=0")
        sides = [(n, dict(kv.split("=", 1) for kv in rest.split(",") if kv))
                 for n, rest in (x.split(":", 1) for x in spec.split(";") if x)]
        games = [g for g in os.environ.get("OWN_EVAL_GAMES", "").split(",") if g]
        cfg = (f"EVAL_SIDES = {sides!r}\nEVAL_GAMES = {games!r}\n"
               f"EVAL_MINUTES = {os.environ.get('OWN_EVAL_MINUTES', '5')!r}\n")
        print("eval", cfg.replace("\n", " | "))
        parts += [cfg, embed("OWN_RUNPG", HERE / "runpg.py"), embed("OWN_REPORT", HERE / "report.py"),
                  embed("PR_INSTALL", GGA / "practice/install.py"), embed("PR_TEXTREADER", GGA / "practice/textreader.py"),
                  embed("PR_GAMES", GGA / "practice/games.json"),
                  embed("PR_OWNJS", GGA / "practice/ownweb/games.js"),
                  embed("PR_OWNMAKE", GGA / "practice/ownweb/make.py"), EVAL_DRIVER]
    else:
        raise SystemExit("usage: build.py sub|eval")
    text = "".join(parts)
    compile(text, str(out), "exec")
    out.write_text(text)
    print(f"wrote {out} ({len(text)} bytes)")


main()
