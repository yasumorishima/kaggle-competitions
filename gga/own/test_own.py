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

# a dead http server: no exception, fast layer plays on
os.environ["GGA_OWN_LLM"] = "http://127.0.0.1:9"
ag = A.Agent()
ok = True
for i in range(30):
    a = ag.step(obs(i * 0.2, jpeg(shift=i % 3), la={"wall_latency_s": 0.03} if i else {}), [])
    ok = ok and valid(a)
time.sleep(0.5)
check("dead server: valid actions, failures counted", ok and ag.planner.stats["failed"] >= 1)

print(f"\n{'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)} (validate={'on' if validate else 'off'})")
sys.exit(1 if FAILS else 0)
