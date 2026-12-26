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

import os as _os  # noqa: E402
_os.environ["OWN_DIRECT"] = "0"      # the tests written for own1-own6 run with the direct actor off; own7's are below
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

# own7: the direct actor (its own module instance, switched on)
_os.environ["OWN_DIRECT"] = "1"
_os.environ["OWN_FIX9"] = "0"         # own7 / own8 tests as written; own9's are at the end (module D9)
spec7 = importlib.util.spec_from_file_location("own_agent7", HERE / "agent.py")
D = importlib.util.module_from_spec(spec7)
spec7.loader.exec_module(D)
_os.environ.pop("OWN_FIX9")


def seq(do, w=1600, h=900):
    return D.compile_prog(D.parse_do(do)[0], w, h)


def held(do):
    return [("+".join(s["keys"] + s["buttons"]), s["duration_ms"]) for s in seq(do)]


check("switch: OWN_DIRECT=0 keeps own6's prompt, 1 asks for a DO program", "DO:" not in A.system_prompt()
      and "DO:" in D.system_prompt() and A.HIST_N == 4)
check("do: holds and chords", held("ArrowRight 600; ArrowRight+Space 300") ==
      [("ArrowRight", 600), ("ArrowRight+Space", 300), ("", 0)])
check("do: repeats are taps with gaps", held("up x2") == [("ArrowUp", 100), ("", 100)] * 2 + [("", 0)])
check("do: 'key 3' = three presses, '1 200' = the digit key", len(held("w 3")) == 7 and held("1 200")[0] == ("1", 200))
check("do: x as a key and as a count", held("x 300")[0] == ("x", 300) and len(held("x x2")) == 5)
check("do: same keys twice -> released in between", held("a 200; a 200") == [("a", 200), ("", 50), ("a", 200), ("", 0)])
c = seq("click 50,58")
check("do: click moves, presses, releases", [s["buttons"] for s in c] == [[], ["left"], [], []] and c[1]["x"] == 800
      and c[1]["y"] == 522)
c = seq("w+click 70,40 500")
check("do: aim and fire while moving", c[0]["keys"] == ["w"] and c[0]["buttons"] == ["left"] and c[0]["x"] == 1120)
c = seq("drag 10,10 90,90")
check("do: drag presses at the start, releases at the end", c[1]["buttons"] == ["left"] and c[-3]["x"] == 1440
      and c[-1]["buttons"] == [])
check("do: units and commas", held("ArrowLeft 0.5s, Space, wait 200ms") ==
      [("ArrowLeft", 500), ("Space", 100), ("", 100), ("", 200), ("", 0)])
check("do: unreadable -> nothing", D.parse_do("teleport 50; ???; none")[0] == [] and D.parse_do("")[0] == [])
check("do: browser keys stay out", D.parse_do("F5; Alt+F4; Meta 200")[0] == [])
check("do: program capped", sum(s["duration_ms"] for s in seq("a 3000; d 3000; w 3000")) <= D.DO_MAX_MS)
bad = 0
for do in ("click 100,100", "click 0,0", "drag 0,0 100,100", "mouse 100,0 50", "rclick 33.3,66.6", "Space x20", "e+q+w+a+s 200",
           "click 120,300", "Enter", "ArrowUp x4; click 20,20; wait 5000", "Shift+ArrowLeft 250", "fire 10,10 900"):
    bad += not valid(D.Action("sequence", {"steps": seq(do)}))
check("do: compiled programs pass the harness's validate", bad == 0)
tw = lambda do, late: D.trim_wait(D.parse_do(do)[0], late)
check("trim_wait: the start delay comes out of the leading wait", tw("wait 500; Space", 0.2)[0]["ms"] == 300
      and tw("wait 200; Space", 0.4)[0]["keys"] == ["Space"] and tw("ArrowRight 400", 0.4)[0]["ms"] == 400)
check("trim_wait: what the first wait cannot absorb comes out of the next; only-wait programs survive",
      [(x["kind"], x["ms"]) for x in tw("wait 100; Space; wait 1500; Space", 0.8)] == [("keys", 100), ("wait", 800), ("keys", 100)]
      and tw("wait 300", 1.0)[0]["ms"] == 50 and tw("ArrowUp 100; wait 500; Space", 0.4)[1]["ms"] == 500)
_pl = D.Planner(None)
_pl.stats["lat"] = [0.5] * 8 + [0.75] * 7
check("lead: p80 answer time to the grid, plus the effect point", abs(_pl.lead() - 1.0) < 1e-9)
check("do: keep stays held, only as the last step", held("ArrowLeft 300; Space keep") == [("ArrowLeft", 300), ("Space", 200)]
      and held("w keep; Space")[-1] == ("", 0) and seq("w+click 50,50 keep")[-1]["buttons"] == ["left"])
if D.FIX8:
    check("own8: a keep of movement keys only is a timed hold, then released",
          held("ArrowLeft 300; ArrowUp keep") == ([("ArrowLeft", 300), ("ArrowUp", D.KEEP_MOVE_MS), ("", 0)] if D.KEEP_MOVE_MS
                                                  else [("ArrowLeft", 300), ("", 0)])
          and held("ArrowRight 2000 keep")[-1] == ("", 0) and held("ArrowUp+Space keep")[-1] != ("", 0)
          and held("ArrowUp keep")[0][0] == "ArrowUp" and held("wait 300; ArrowUp keep")[-2][0] == "ArrowUp")
    _t = D.build_direct_text({"description": "d", "controls": "c"}, {"dead": 3, "dead_keys": ["ArrowDown", "ArrowRight"],
                                                                      "other_keys": ["ArrowUp", "ArrowLeft"]})
    check("own8: the dead keys and the untried ones are named", "ArrowDown, ArrowRight did not move" in _t
          and "Try ArrowUp, ArrowLeft" in _t)
p = D.parse_plan("PHASE: play\nSEE: player left, gap ahead\nGOAL: jump\nDO: ArrowRight 400; ArrowRight+Space 300\nSCORE: 1,250")
check("parse five lines", p and p.score == 1250 and len(p.prog) == 2 and p.do == "ArrowRight 400; ArrowRight+Space 300")
x, y = D.view(jpeg()), D.view(jpeg(shift=6))
check("view sees a 6 px move the still-screen test may miss", D.changed_pct(x, y) > D.DEAD_PCT and D.changed_pct(x, x) == 0)


class Script:
    """A planner that answers from a list, with a delay, and keeps what it was asked."""
    def __init__(self, answers, delay=0.02):
        self.answers, self.delay, self.seen = list(answers), delay, []

    def ask(self, system, user, image, temperature=0.2):
        self.seen.append((user, image, temperature))
        time.sleep(self.delay)
        a = self.answers[min(len(self.seen) - 1, len(self.answers) - 1)]
        if isinstance(a, Exception):
            raise a
        return a


def drive(answers, turns, frame, sleep=0.05, info=None):
    """Runs the agent against a scripted planner with program_left_s kept as the harness does. -> agent, planner, actions"""
    _os.environ["GGA_OWN_LLM"] = "off"
    ag, be = D.Agent(), Script(answers)
    ag.planner = D.Planner(be)
    out, end, okv = [], 0.0, True
    for i in range(turns):
        t = 0.2 * i
        a = ag.step(obs(t, frame(i), la={"wall_latency_s": 0.03, "ok": True} if i else {}, info=info,
                        left=max(0.0, end - t)), [])
        okv = okv and valid(a)
        if a.tool != "skip":
            end = t + 0.2 + sum(s["duration_ms"] for s in a.params.get("steps", [{"duration_ms": 100}])) / 1000
        out.append((t, a))
        time.sleep(sleep)
    return ag, be, out, okv


GO = "PHASE: play\nSEE: x\nGOAL: go\nDO: ArrowRight 600; Space\nSCORE: 10"
ag, be, out, okv = drive([GO], 60, lambda i: jpeg())
progs = [(t, a) for t, a in out if a.meta.get("fam") == "plan_direct"]
others = [a for t, a in out if t > 1.0 and a.tool != "skip" and a.meta.get("fam") != "plan_direct"]
check(f"direct: {len(progs)} programs played as written, valid", okv and len(progs) >= 5 and
      progs[0][1].params["steps"][0] == {"keys": ["ArrowRight"], "buttons": [], "duration_ms": 600})
check("direct: no program is cut short", all(b[0] - a[0] >= 0.8 - 1e-6 for a, b in zip(progs, progs[1:])))
check("direct: two frames sent, the results fed back", isinstance(be.seen[-1][1], list) and len(be.seen[-1][1]) == 2
      and any("nothing changed on the screen" in u for u, _, _ in be.seen))
check("direct: a dead screen is named and the temperature goes up", any("changed nothing on the screen" in u for u, _, _ in be.seen)
      and be.seen[4][2] == D.TEMP_STALL)
check("direct: our unstick inputs only after DEAD_SWEEP dead programs, without r", ag.stucks >= 1 and
      len(progs) >= D.DEAD_SWEEP and all(a.params.get("key") != "r" for a in others))
check("direct: static screen -> waits for the result", not ag._moving() and "The screen waits for you" in be.seen[2][0])

ag, be, out, okv = drive([GO], 60, lambda i: jpeg(shift=(i * 7) % 60))
n_open = sum(a.meta.get("fam") is None and a.tool != "skip" for t, a in out if t > 1.0)
check(f"direct: moving game -> seen as moving, no unstick ({ag.counts})", okv and ag._moving() and n_open == 0
      and any("moves by itself" in u for u, _, _ in be.seen))
ag, be, out, okv = drive(["PHASE: menu\nDO: Space"], 60, lambda i: jpeg(shift=(i * 7) % 60))
check(f"direct: an animated menu that ignores the LLM's key -> our start inputs, Enter included ({ag.counts})", okv and
      any(a.params.get("key") == "Enter" for t, a in out) and ag.stucks >= 1 and ag.d_n >= 2 * D.MENU_SWEEP)
ag, be, out, okv = drive([ConnectionRefusedError()], 80, lambda i: jpeg())
check("direct: dead server -> fast layer plays, requests are spaced", okv and ag.d_n == 0 and ag.counts["fast"] + ag.counts["open"] > 20
      and len(be.seen) <= 4)
ag, be, out, okv = drive([GO] * 4 + [""], 90, lambda i: jpeg(shift=(i * 7) % 60))
late = [a for t, a in out[-15:]]
check("direct: answers stop being usable -> the fast layer takes over", okv and any(a.meta.get("fam") not in (None, "plan_direct")
      or a.tool in ("press_key", "click") for a in late))
a = ag.step(obs(0.0, jpeg(), la={}), [])
check("direct: a new game clears the direct state", ag.d_plan is None and ag.d_n == 0 and not ag.idle_moves)
st7 = D.probe(D.DummyBackend(0.0), 40)
check(f"probe: direct answers counted, a program is required ({st7['parsed']}/{st7['asked']})", 25 <= st7["parsed"] < 40 and st7["do"])
st7 = D.probe(Script(["PHASE: play\nMOVE: right\nGOAL: go"], 0), 6)
check("probe: old-format answers are playable but not programs of the model's own", st7["parsed"] == 6 and not any(st7["do_play"]))
_ok7, _ = S.gate({"ready_s": 800.0}, st7)
check("gate: refuses such a model", not _ok7)
st7 = D.probe(Script(["PHASE: menu\nDO: click 50,58", "PHASE: play\nDO: ArrowRight 600", "PHASE: over\nDO: click 50,58"], 0), 12)
check("gate: accepts a model that writes programs", S.gate({"ready_s": 800.0}, st7)[0] and st7["parsed"] == 12)

# own9: the TRACK line, the reflex layer and move+Space
spec9 = importlib.util.spec_from_file_location("own_agent9", HERE / "agent.py")
D9 = importlib.util.module_from_spec(spec9)
spec9.loader.exec_module(D9)
tr = D9.parse_track("me 20,60 height 45 flap Space avoid")
check("own9: track height / flap / avoid", tr and tr["mode"] == "height" and tr["h"] == 45 and tr["flap"] == "Space" and tr["avoid"])
tr = D9.parse_track("me 50,90 under 47.5,40")
check("own9: track under", tr and tr["mode"] == "under" and tr["tgt"] == (47.5, 40.0) and tr["me"] == (50.0, 90.0))
tr = D9.parse_track("me 17,86 to 34,76 jump ArrowUp")
check("own9: track to / jump", tr and tr["mode"] == "to" and tr["jump"] == "ArrowUp" and not tr["avoid"])
check("own9: none / unreadable / out of range -> no track", D9.parse_track("none") is None and D9.parse_track("me 20,60 to")
      is None and D9.parse_track("me 120,60 to 3,4") is None and D9.parse_track("") is None)
p9 = D9.parse_plan("PHASE: play\nDO: ArrowRight 600; Space\nSCORE: 3\nTRACK: me 10,50 to 80,50")
check("own9: move; Space merged into one held step", p9.prog[0]["keys"] == ["ArrowRight", "Space"] and len(p9.prog) == 1
      and p9.track["mode"] == "to")
check("own9: Space; move merged too, taps of other keys not", D9.parse_do("Space; ArrowLeft 400")[0][0]["keys"] ==
      ["ArrowLeft", "Space"] and len(D9.parse_do("ArrowLeft 400; Enter")[0]) == 2)
check("own9: menu answers carry no track", D9.parse_plan("PHASE: menu\nDO: Space\nTRACK: me 10,50 to 80,50").track is None)
check("own9: prompt asks for TRACK, own8 prompt unchanged", "TRACK:" in D9.system_prompt() and "TRACK:" not in D.system_prompt())


def scene(me, tgt, w=320, h=180, i=0):
    im = Image.new("RGB", (w, h), (20, 30, 60))
    d = ImageDraw.Draw(im)
    rx_ = 20 + (i * 9) % 280                  # a red ball that moves by itself (the game is not waiting)
    d.ellipse([rx_ - 4, 160, rx_ + 4, 168], fill=(230, 50, 50))
    d.ellipse([me[0] - 5, me[1] - 5, me[0] + 5, me[1] + 5], fill=(60, 200, 250))
    d.ellipse([tgt[0] - 4, tgt[1] - 4, tgt[0] + 4, tgt[1] + 4], fill=(250, 220, 50))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=85)
    return b.getvalue()


# a closed loop: the character moves 60 px/s toward the pressed arrows, inputs land one grid point late
ANS9 = "PHASE: play\nSEE: x\nGOAL: get it\nDO: wait 300\nSCORE: 0\nTRACK: me {:.0f},{:.0f} to {:.0f},{:.0f}"
_os.environ["GGA_OWN_LLM"] = "off"
pos, tgt9, pend, act9 = [40.0, 40.0], (260.0, 140.0), [], []


class Track9(Script):
    def ask(self, system, user, image, temperature=0.2):
        self.answers = [ANS9.format(pos[0] / 3.2, pos[1] / 1.8, tgt9[0] / 3.2, tgt9[1] / 1.8)]
        return super().ask(system, user, image, temperature)


ag9 = D9.Agent()
ag9.planner = D9.Planner(Track9([""]))
info9 = {"description": "Collect the coin.", "controls": "Arrow keys move.", "width": 320, "height": 180}
best9 = 1e9
for i in range(60):
    a = ag9.step(obs(0.2 * i, scene(pos, tgt9, i=i), la={"wall_latency_s": 0.01, "ok": True} if i else {}, info=info9), [])
    act9.append(a)
    keys = []
    if pend:                                  # the action decided last grid point plays now
        st = pend.pop(0)
        if st.tool == "sequence" and st.params["steps"][0].get("keys"):
            keys, ms = st.params["steps"][0]["keys"], min(200, st.params["steps"][0]["duration_ms"])
            pos[0] += (("ArrowRight" in keys) - ("ArrowLeft" in keys)) * 60 * ms / 1000
            pos[1] += (("ArrowDown" in keys) - ("ArrowUp" in keys)) * 60 * ms / 1000
    pend.append(a)
    best9 = min(best9, abs(pos[0] - tgt9[0]) + abs(pos[1] - tgt9[1]))
    time.sleep(0.03)
n_rx = sum(1 for a in act9 if (a.meta or {}).get("fam") == "reflex")
check(f"own9: reflex locks on and walks to the target (closest {best9:.0f} px, {n_rx} reflex actions)",
      n_rx >= 20 and best9 < 12 and all(valid(a) for a in act9))
ag9 = D9.Agent()
ag9.planner = D9.Planner(Script([ANS9.format(90, 10, 50, 50)]))     # the point names nothing (background)
for i in range(30):
    a = ag9.step(obs(0.2 * i, scene((40, 40), (260, 140), i=i), la={"wall_latency_s": 0.01, "ok": True} if i else {},
                     info=info9), [])
    time.sleep(0.03)
check(f"own9: no character at the TRACK point -> own8's DO program plays ({ag9.counts})",
      ag9.counts["reflex"] == 0 and ag9.counts["plan"] >= 2 and ag9.rx.why.startswith("no character"))

# own9b: the safety valve (OWN_VALVE=1)
ag9 = D9.Agent()
ag9.step(obs(0.0, scene((40, 40), (260, 140)), la={}, info=info9), [])
class _P:  # a planner stand-in that hands out the answers we set
    def __init__(self): self.p = None
    def current(self): return self.p
ag9.planner = _P()
ag9.rx.plan = "x"                              # the reflex layer counts as active
def _ans(score, phase="play"):
    pl = D9.Plan(phase, game=ag9.games, score=score)
    ag9.planner.p = pl
t9, sc = 0.0, 0
for i in range(70):                            # 70 s of reflex play, score +1 every 2 s
    t9 += 1.0; sc += i % 2; _ans(sc); ok9 = ag9._valve(obs(t9, b""))
_ans(0, "over"); t9 += 1.0; ok_over = ag9._valve(obs(t9, b""))
ag9.rx.plan = None
for i in range(31):                            # the DO trial: score +1 every second (faster)
    t9 += 1.0; sc = i; _ans(sc); ag9._valve(obs(t9, b""))
t9 += 1.0; ok_after = ag9._valve(obs(t9, b""))
check(f"own9b: DO trial after a game over, the faster DO wins and the reflex layer stays off ({ag9.vt}, {ag9.vg})",
      ok9 and not ok_over and not ok_after and ag9.v_off)

print(f"\n{'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)} (validate={'on' if validate else 'off'})")
sys.exit(1 if FAILS else 0)
