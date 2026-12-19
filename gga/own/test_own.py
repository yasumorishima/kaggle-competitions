"""Unit tests for gga/own/agent.py (ours). No game, no browser, no model.

    python -I gga/own/test_own.py [HARNESS_DIR]

HARNESS_DIR (optional): a directory holding the organizer's gga/ package (the scratchpad copy of the kit; never the
repo). With it, every action the agent returns is checked with gga.protocol.validate, as the harness checks it.
"""
import importlib.util
import io
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
if len(sys.argv) > 1:
    sys.path.insert(0, sys.argv[1])
try:
    from gga.protocol import validate
except Exception:
    validate = None

spec = importlib.util.spec_from_file_location("own_agent", HERE / "agent.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)
from PIL import Image, ImageDraw  # noqa: E402

FAILS = []


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        FAILS.append(name)


def jpeg(shift=0, w=320, h=180):
    im = Image.new("RGB", (w, h), (20, 20, 40))
    d = ImageDraw.Draw(im)
    d.rectangle([40 + shift, 60, 80 + shift, 100], fill=(240, 200, 40))
    d.text((120, 20), "PLAY", fill=(255, 255, 255))
    b = io.BytesIO()
    im.save(b, "JPEG")
    return b.getvalue()


def obs(t, img, la=None, info=None, left=0.0):
    info = info or {"description": "Dodge rocks. Score shown at top.", "controls":
                    "Press Space to start. Use the arrow keys to move. Press Space to jump.",
                    "width": 1600, "height": 900, "remaining_s": 600 - t}
    return SimpleNamespace(image=img, elapsed_s=t, info=info, last_action=la if la is not None else {},
                           program_left_s=left)


def valid(a):
    if validate is None:
        return True
    try:
        validate(a.tool, a.params, 1600, 900)
        return True
    except Exception as e:
        print("   invalid:", a.tool, a.params, e)
        return False


# parser
p = A.parse_plan("PHASE: play\nMOVE: left+up\nACT: space\nCLICK: 50,62\nGOAL: reach the door")
check("parse full", p and p.phase == "play" and p.move == ("ArrowLeft", "ArrowUp") and p.act == "Space"
      and p.click == (50.0, 62.0))
p = A.parse_plan("**PHASE**: Menu.\nMOVE: none\nACT: none\nCLICK: 0.5, 0.7\nGOAL: start")
check("parse menu, fractions", p and p.phase == "menu" and p.move == () and p.act is None and p.click == (50.0, 70.0))
check("parse junk -> None", A.parse_plan("I think you should move right.") is None)
check("parse think stripped", A.parse_plan("<think>PHASE: over</think>PHASE: play\nMOVE: teleport") .move == ())
p = A.parse_plan("PHASE: ???\nMOVE: teleport\nACT: launch nukes\nCLICK: 150,20")
check("parse bad fields dropped", p and p.phase == "play" and not p.move and p.act is None and p.click is None)

# hold policy
h = A.HoldPolicy()
check("hold default gap 1 grid", abs(h.gap() - 0.2) < 1e-9 and h.hold_ms(500) == 700)
for v in [0.05] * 30 + [0.45] * 10:
    h.observe({"wall_latency_s": v})
check("hold p90 0.45 -> gap 0.6", abs(h.gap() - 0.6) < 1e-9 and h.hold_ms(500) == 1100)
check("hold clipped", h.hold_ms(5000) == A.HOLD_MAX_MS)
h.observe({"wall_latency_s": None})
check("hold ignores None", len(h.lat) == 40)

# agent, fast layer only
import os  # noqa: E402
os.environ["GGA_OWN_LLM"] = "off"
ag = A.Agent()
ok, t = True, 0.0
acts = []
for i in range(120):
    img = jpeg(shift=(i % 7) * 3 if i < 60 else 0)
    a = ag.step(obs(t, img, la={"wall_latency_s": 0.03, "ok": True} if i else {}), [])
    acts.append(a)
    ok = ok and valid(a)
    t += 0.2
check("fast: 120 steps valid", ok)
check("fast: opens with Space", acts[0].tool == "press_key" and acts[0].params.get("key") == "Space")
check("fast: still screen triggers unstick", ag.stucks >= 1)
# new game resets
a = ag.step(obs(0.2, jpeg(), la={}), [])
check("fast: new game detected", ag.games == 2 and ag.turn == 1)

# agent with the dummy planner: plans arrive asynchronously and step() never waits
os.environ["GGA_OWN_LLM"] = "dummy:0.15"
ag = A.Agent()
ok, t, worst, used = True, 0.0, 0.0, 0
for i in range(150):
    t0 = time.monotonic()
    a = ag.step(obs(t, jpeg(shift=(i % 5) * 4), la={"wall_latency_s": 0.03, "ok": True} if i else {}), [])
    worst = max(worst, time.monotonic() - t0)
    ok = ok and valid(a)
    used += bool(getattr(a, "meta", None) and a.meta.get("plan"))
    t += 0.2
    time.sleep(0.02)
st = ag.planner.stats
check("dummy: actions valid", ok)
check(f"dummy: plans parsed ({st})", st["parsed"] >= 1 and st["asked"] >= 2)
check("dummy: some actions under a plan", used > 0)
check(f"dummy: step never waits for the planner (worst {worst*1000:.0f} ms < 100)", worst < 0.1)

# own5 progress loop: SCORE parsing, spans with outcomes, stall warning, temperature
check("score: parse '1,250' / '$390' / none", A.parse_score("1,250") == 1250 and A.parse_score("$390") == 390
      and A.parse_score("none") is None and A.parse_score("") is None)
pl = A.parse_plan("PHASE: play\nMOVE: right\nACT: space\nCLICK: none\nGOAL: go\nSCORE: 1,200", 1, 3.0)
check("score: parsed into the plan", pl is not None and pl.score == 1200)
check("score: old five-line answers still parse", A.parse_plan("PHASE: play\nMOVE: left", 1, 0).score is None)
pr = A.Progress()
mk = lambda t, mv, sc, ph="play": A.Plan(ph, (mv,) if mv else (), None, None, "", 1, t, "", sc)
pr.add(mk(0, "ArrowRight", 0)); pr.add(mk(2, "ArrowRight", 10)); pr.add(mk(4, "ArrowLeft", 30))
pr.add(mk(6, "ArrowLeft", 30)); pr.add(mk(8, "ArrowUp", 30)); pr.add(mk(10, None, None, "over"))
L = pr.lines(10)
check(f"progress: repeats merged, outcomes noted ({L})",
      any("score 0 -> 30 (+30)" in x for x in L) and any("unchanged at 30" in x for x in L)
      and any("lost" in x for x in L) and pr.lost == 1)
check("progress: no stall yet", not pr.stalled(10))
check("progress: stall after NO_GAIN_S without a rise", pr.stalled(4 + A.NO_GAIN_S + 0.1)
      and any("not working" in x for x in pr.lines(4 + A.NO_GAIN_S + 0.1)))
pr2 = A.Progress()
pr2.add(mk(0, "ArrowRight", None)); pr2.add(mk(30, "ArrowLeft", None))
check("progress: no score on screen -> never stalled", not pr2.stalled(100))
for i in range(20):
    pr.add(mk(20 + 2 * i, ["ArrowUp", "ArrowDown"][i % 2], 30))
check("progress: at most HIST_N finished spans shown", sum(x.startswith("- at") for x in pr.lines(60)) == A.HIST_N)
txt = A.build_user_text({"description": "d", "controls": "c"}, pl, {"elapsed": 5}, pr.lines(60))
check("progress: lines reach the request text", "Results of your recent plans" in txt and "six lines" in txt)

# own4 actor: a fresh in-play plan is carried out directly on most turns; menu plans and stale plans are not
os.environ["GGA_OWN_LLM"] = "off"
ag = A.Agent()
ag.step(obs(0.0, jpeg()), [])
ag.queue = []
fresh = A.Plan("play", ("ArrowRight",), "Space", None, "go right", ag.games, 10.0)
fams = [ag._follow(fresh, 11.0) for _ in range(400)]
share = sum(f is not None for f in fams) / 400
check(f"actor: follows a fresh play plan ~PLAN_FOLLOW of turns ({share:.2f})", abs(share - A.PLAN_FOLLOW) < 0.08)
check("actor: only plan families", set(f for f in fams if f) <= {"plan_move", "plan_act"})
check("actor: stale plan -> bandit", all(ag._follow(fresh, 10.0 + A.FOLLOW_TTL_S + 0.5) is None for _ in range(50)))
check("actor: menu plan -> not followed here",
      all(ag._follow(A.Plan("menu", (), None, (50, 50), "", ag.games, 10.0), 11.0) is None for _ in range(50)))
check("actor: keyboard game ignores plan clicks",
      all(ag._follow(A.Plan("play", (), None, (50, 50), "", ag.games, 10.0), 11.0) is None for _ in range(50)))
ok = True
for i in range(60):
    a = ag._act(ag._follow(fresh, 11.0) or "space", fresh)
    ok = ok and valid(a)
check("actor: followed actions valid", ok)

# a dead http server: no exception, fast layer plays on
os.environ["GGA_OWN_LLM"] = "http://127.0.0.1:9"
ag = A.Agent()
ok = True
for i in range(30):
    a = ag.step(obs(i * 0.2, jpeg(shift=i % 3), la={"wall_latency_s": 0.03} if i else {}), [])
    ok = ok and valid(a)
time.sleep(0.5)
check("dead server: valid actions, failures counted", ok and ag.planner.stats["failed"] >= 1)

# start-up self-check (commit run): probe with the slow layer's own prompt/parser, and the gate's verdict
st = A.probe(A.DummyBackend(latency=0.01, seed=3), n=20)
check(f"probe dummy: counts add up ({st['asked']}, {st['parsed']}, {st['failed']})",
      st["asked"] == 20 and st["parsed"] + st["failed"] == 20 and st["parsed"] >= 14)
check("probe dummy: latency stats", st["lat_med"] is not None and st["lat_p90"] >= st["lat_med"] and st["lat_max"] < 1)
check("probe frames: 3 synthetic 1600x900 screens", len(A.probe_frames()) == 3
      and Image.open(io.BytesIO(A.probe_frames()[0])).size == (1600, 900))
st_dead = A.probe(A.make_backend("http://127.0.0.1:9"), n=3)
check("probe dead server: all failed, errors kept", st_dead["failed"] == 3 and st_dead["parse_rate"] == 0
      and st_dead["errors"])
sspec = importlib.util.spec_from_file_location("own_serve", HERE / "serve.py")
S = importlib.util.module_from_spec(sspec)
sspec.loader.exec_module(S)
good = {"asked": 12, "parse_rate": 1.0, "lat_med": 0.9}
check("gate: ready + good probe -> ok", S.gate({"ready_s": 420.0, "error": None}, good) == (True, []))
check("gate: server failed -> not ok", not S.gate({"ready_s": None, "error": "RuntimeError: x"}, None)[0])
check("gate: not ready -> not ok", not S.gate({"ready_s": None, "error": None}, None)[0])
check("gate: too late -> not ok", not S.gate({"ready_s": 2400.0, "error": None}, good)[0])
check("gate: 1500 s is in time (own3-1: LLM may come up after the harness start)", S.gate({"ready_s": 1500.0, "error": None}, good)[0])
check("gate: low parse -> not ok", not S.gate({"ready_s": 400.0, "error": None}, dict(good, parse_rate=0.5))[0])
check("gate: slow answers -> not ok", not S.gate({"ready_s": 400.0, "error": None}, dict(good, lat_med=6.0))[0])
_v = Path(_tf2.mkdtemp()) if (_tf2 := __import__("tempfile")) else None
S.PREFIX = _v / "own-llm"
_env = S.cuda_env(_v / "venv")
check("cuda env (own4-1 load fix): thread pools capped, numpy huge pages off",
      _env.get("OMP_NUM_THREADS") == "8" and _env.get("NUMPY_MADVISE_HUGEPAGE") == "0"
      and _env.get("SGLANG_WEIGHT_LOADER_PREFETCH_LOOKAHEAD") == "true")
args = S.serve_args(Path("/v"), Path("/m"))
check("serve args: PLE offload, fp8 KV, 16 mamba slots, 0.90",
      "--ple-offload-embedding" in args and args[args.index("--kv-cache-dtype") + 1] == "fp8_e4m3"
      and args[args.index("--max-mamba-cache-size") + 1] == "16" and args[args.index("--mem-fraction-static") + 1] == "0.9")

# own3: start-up within 900 s (prefetch plan, loader progress, shard order, load flags, prebuilt venv checks)
G = S.GB
th, n, nb = S.prefetch_plan([5 * G] * 38, 185 * G, 182 * G)
check("prefetch plan: 185 GB machine -> 4 threads, 14 shards (70 GB) under the PLE reserve", (th, n, nb) == (4, 14, 70 * G))
check("prefetch plan: small machine -> no prefetch", S.prefetch_plan([5 * G] * 38, 100 * G, 95 * G) == (0, 0, 0))
check("prefetch plan: mid machine -> 2 threads", S.prefetch_plan([5 * G] * 38, 126 * G, 124 * G)[0] == 2)
bar = "Multi-thread loading shards:  89% Completed | 34/38 [27:36<02:09, 32.29s/it]Loading safetensors checkpoint shards:  13% Completed | 5/38 [00:40<"
check("loaded shards: last progress bar wins", S.loaded_shards(bar) == 5 and S.loaded_shards("no bar yet") == 0)
import json as _json, tempfile as _tf, shutil as _sh
_tmp = Path(_tf.mkdtemp())
try:
    (_tmp / "m").mkdir()
    for nm in ("model-00010-of-00038.safetensors", "model-00002-of-00038.safetensors", "model-00001-of-00038.safetensors",
               "drafter.safetensors"):
        (_tmp / "m" / nm).write_bytes(b"x" * 10)
    (_tmp / "m" / "model.safetensors.index.json").write_text(_json.dumps({"weight_map": {
        "a": "model-00010-of-00038.safetensors", "b": "model-00001-of-00038.safetensors",
        "c": "model-00002-of-00038.safetensors", "d": "model-00001-of-00038.safetensors"}}))
    check("shard files: index only, sorted like SGLang",
          [f.name for f in S.shard_files(_tmp / "m")] == ["model-00001-of-00038.safetensors",
                                                         "model-00002-of-00038.safetensors", "model-00010-of-00038.safetensors"])
    S.LOG = _tmp / "serve.log"
    lock = _tmp / "requirements.lock"; lock.write_text("sglang==0.5.19\n")
    wh = _tmp / "wheels"; wh.mkdir()
    inp = _tmp / "input"; inp.mkdir()
    check("restore: nothing attached -> None", S.restore_venv(lock, wh, root=inp, prefix=_tmp / "own-llm") is None)
    (inp / S.VENV_TAR).write_bytes(b"not an archive")
    (inp / "own-venv.json").write_text(_json.dumps({"lock_sha256": "0" * 64}))
    check("restore: other lock -> None", S.restore_venv(lock, wh, root=inp, prefix=_tmp / "own-llm") is None)
    (inp / "own-venv.json").write_text(_json.dumps({"lock_sha256": S.file_sha256(lock)}))
    check("restore: broken archive -> None, no half venv left",
          S.restore_venv(lock, wh, root=inp, prefix=_tmp / "own-llm") is None and not (_tmp / "own-llm/venv").exists())
    e = S.uv_env(_tmp / "own-llm", True)
    check("uv env: cache beside the venv, hard links, no bytecode; defaults untouched when not fast",
          e["UV_CACHE_DIR"] == str(_tmp / "own-llm/uv-cache") and e["UV_LINK_MODE"] == "hardlink"
          and e["UV_COMPILE_BYTECODE"] == "0" and "UV_LINK_MODE" not in S.uv_env(_tmp, False))
finally:
    _sh.rmtree(_tmp, ignore_errors=True)
check("serve args: serial load + SGLang lookahead prefetch (4 readers) + drop cache",
      "--weight-loader-prefetch-checkpoints" in args and "--weight-loader-drop-cache-after-load" in args
      and args[args.index("--weight-loader-prefetch-num-threads") + 1] == "4"
      and args[args.index("--load-format") + 1] == "safetensors")


# own6: empty play plans are completed (goal words -> previous plan -> exploration)
import random as _r
KB = {"description": "Collect stars.", "controls": "Arrow keys move. Space jumps."}
e1 = A.parse_plan("PHASE: play\nMOVE: none\nACT: none\nCLICK: none\nGOAL: Move right to collect stars, avoid red enemy.\nSCORE: 130", 1, 10.0)
check("empty play: detected", e1.empty() and e1.phase == "play")
A.complete_play(e1, None, KB, False, _r.Random(1))
check(f"empty play: GOAL words -> ArrowRight ({e1.move}, {e1.filled})", e1.move == ("ArrowRight",) and e1.filled == "goal")
e2 = A.parse_plan("PHASE: play\nMOVE: none\nACT: none\nCLICK: none\nGOAL: jump over the gap", 1, 10.0)
A.complete_play(e2, None, KB, False, _r.Random(1))
check("empty play: 'jump' -> Space", e2.act == "Space" and e2.filled == "goal")
prevp = A.Plan("play", ("ArrowLeft",), "Space", None, "", 1, 4.0)
e3 = A.parse_plan("PHASE: play\nMOVE: none\nACT: none\nCLICK: none\nGOAL: keep going", 1, 10.0)
A.complete_play(e3, prevp, KB, False, _r.Random(1))
check("empty play: no goal words -> previous plan's controls", e3.move == ("ArrowLeft",) and e3.act == "Space"
      and e3.filled == "prev")
e4 = A.parse_plan("PHASE: play\nMOVE: none\nACT: none\nCLICK: none\nGOAL: keep going", 1, 10.0)
A.complete_play(e4, prevp, KB, True, _r.Random(1))
check(f"empty play: stalled -> explore with another key ({e4.move})", e4.filled == "explore" and e4.move
      and e4.move[0] != "ArrowLeft" and e4.act == "Space")
e5 = A.parse_plan("PHASE: play\nMOVE: none\nACT: none\nCLICK: none\nGOAL: keep going", 1, 40.0)
A.complete_play(e5, prevp, KB, False, _r.Random(1))
check("empty play: old previous plan -> explore", e5.filled == "explore")
e6 = A.parse_plan("PHASE: play\nMOVE: none\nACT: none\nCLICK: none\nGOAL: pick the best card", 1, 10.0)
A.complete_play(e6, None, {"controls": "Click a card to select it."}, False, _r.Random(1))
check(f"empty play: mouse-only game -> click spot ({e6.click})", e6.filled == "explore" and e6.click is not None
      and not e6.move and 20 <= e6.click[0] <= 80)
e7 = A.parse_plan("PHASE: play\nMOVE: none\nACT: none\nCLICK: none\nGOAL: go up", 1, 10.0)
A.complete_play(e7, None, {"controls": "WASD to move."}, False, _r.Random(1))
check("empty play: WASD game -> w", e7.move == ("w",))
m1 = A.parse_plan("PHASE: menu\nMOVE: none\nACT: none\nCLICK: none\nGOAL: wait", 1, 10.0)
check("empty play: menu / non-empty plans untouched", A.complete_play(m1, None, KB).filled is None
      and A.complete_play(pl, None, KB).filled is None and A.complete_play(None, None, KB) is None)


class _EmptyPlay:
    def ask(self, system, user, image_b64, temperature=0.2):
        return "PHASE: play\nMOVE: none\nACT: none\nCLICK: none\nGOAL: Move right to collect stars\nSCORE: 130"


stp = A.probe(_EmptyPlay(), n=4)
check(f"probe: empty play answers counted and filled ({stp['empty_play']}, {stp['filled']})",
      stp["empty_play"] == 4 and set(stp["filled"]) == {"goal"} and stp["parse_rate"] == 1.0)
os.environ["GGA_OWN_LLM"] = "off"
plr = A.Planner(None)
check("planner: filled counter present", plr.stats.get("filled") == 0)

# own6: the progress-loop switch restores own4-2's prompt
A.PROGRESS = False
check("switch: OWN_PROGRESS=0 -> five-line prompt, no feedback lines",
      A.system_prompt() is A.SYSTEM_PROMPT_OWN4 and "five lines" in A.build_user_text(KB, pl, {"elapsed": 5}, ["Results x"])
      and "Results x" not in A.build_user_text(KB, pl, {"elapsed": 5}, ["Results x"]))
A.PROGRESS = True
check("switch: default -> six-line prompt", A.system_prompt() is A.SYSTEM_PROMPT and "SCORE" in A.system_prompt())

# own6: our page-cache trimmer
check("trim targets: two shards behind the loader", list(S.trim_targets(5, 38)) == [0, 1, 2, 3]
      and list(S.trim_targets(1, 38)) == [] and list(S.trim_targets(0, 38)) == [] and max(S.trim_targets(38, 38)) == 36)
_t2 = Path(_tf.mkdtemp())
try:
    fb = _t2 / "f.bin"
    fb.write_bytes(os.urandom(8 << 20))
    os.sync()
    open(fb, "rb").read()
    r0 = S.resident_bytes(fb)
    S.drop_cache(fb)
    r1 = S.resident_bytes(fb)
    check(f"drop_cache + resident_bytes: {r0 >> 20} MB -> {r1 >> 20} MB", r0 > 0 and 0 <= r1 < r0)
    check("resident_bytes: missing file -> -1; drop_cache: missing -> False",
          S.resident_bytes(_t2 / "nope") == -1 and S.drop_cache(_t2 / "nope") is False)
    # the trimmer drops finished shards while a fake SGLang log advances, and stops on the event
    (_t2 / "m").mkdir()
    for i in range(1, 7):
        (_t2 / "m" / f"model-0000{i}-of-00006.safetensors").write_bytes(os.urandom(1 << 20))
    S.LOG = _t2 / "serve.log"
    _sg = Path("/kaggle/working/own_sglang.log")
    if _sg.parent.is_dir() and os.access(_sg.parent, os.W_OK):
        _sg.write_text("Loading safetensors checkpoint shards: 50% Completed | 3/6 [00:10<")
        ev = __import__("threading").Event()
        th = __import__("threading").Thread(target=S.cache_trimmer, args=(ev, _t2 / "m", [fb], 0.05, 0.2))
        th.start(); time.sleep(0.6); ev.set(); th.join(2)
        _sg.unlink()
        check(f"trimmer: shards 0-1 dropped at 3/6, stops ({S.STATE.get('trim')})",
              not th.is_alive() and S.STATE["trim"]["dropped"] == 2)
    else:
        print("skip trimmer thread test (no /kaggle/working)")
finally:
    _sh.rmtree(_t2, ignore_errors=True)
args6 = S.serve_args(Path("/v"), Path("/m"))
check("own6: trim switch on by default", S.TRIM is True)

print(f"\n{'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)} (validate={'on' if validate else 'off'})")
sys.exit(1 if FAILS else 0)
