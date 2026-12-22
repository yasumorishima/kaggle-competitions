"""Execution bench for the own agent (ours): how much of a planner's intent reaches the game, own6 against own7.

    python -I gga/own/simbench.py [seconds=60] [latency=0.6] [seeds=2] [error=0.0] [games=all]

Four toy games of our own, drawn with Pillow and run in real time at 20 fps with the harness's timing (a reply takes
effect at the next grid point; a program plays on). The planner is NOT the LLM: it is an oracle that knows the state
of the frame it was asked about and answers, after `latency` seconds, in the format the agent asks for: the six lines
(MOVE / ACT / CLICK) for own6, a DO program for own7. `error` = share of answers replaced by random inputs. So this
measures execution and closed-loop timing only; it says nothing about how well the real model reads a screen.
"""
import importlib.util
import io
import os
import random
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
W, H, FPS, CELL = 640, 480, 20, 40


class Base:
    info = {}

    def __init__(self, seed):
        self.r, self.score, self.t = random.Random(seed), 0, 0
        self.keys, self.btn, self.ptr = set(), set(), (0, 0)

    def frame(self, keys, btn, ptr):
        down = keys - self.keys
        click = "left" in btn and "left" not in self.btn
        self.keys, self.btn, self.ptr = set(keys), set(btn), ptr
        self.t += 1
        self.tick(down, click)


class Stars(Base):
    """Top-down, continuous: 8 px per frame; touch the star (+1); a drifting enemy takes the player back to the
    corner."""
    ref = 60
    info = {"description": "Collect stars, avoid the red enemy. Score is stars collected.",
            "controls": "Use the arrow keys to move."}

    def __init__(self, seed):
        super().__init__(seed)
        self.p, self.s, self.e, self.v = [60, 60], self.spot(), [400, 300], [4, 3]

    def spot(self):
        return [self.r.randrange(40, W - 40), self.r.randrange(40, H - 40)]

    def tick(self, down, click):
        for k, i, d in (("ArrowLeft", 0, -8), ("ArrowRight", 0, 8), ("ArrowUp", 1, -8), ("ArrowDown", 1, 8)):
            if k in self.keys:
                self.p[i] = min((W, H)[i] - 10, max(10, self.p[i] + d))
        for i in (0, 1):
            self.e[i] += self.v[i]
            if not 20 < self.e[i] < (W, H)[i] - 20:
                self.v[i] *= -1
        if max(abs(self.p[i] - self.s[i]) for i in (0, 1)) < 22:
            self.score, self.s = self.score + 1, self.spot()
        if max(abs(self.p[i] - self.e[i]) for i in (0, 1)) < 22:
            self.p = [20, 20]

    def draw(self, d):
        d.rectangle([self.p[0] - 10, self.p[1] - 10, self.p[0] + 10, self.p[1] + 10], fill=(240, 200, 40))
        d.ellipse([self.s[0] - 10, self.s[1] - 10, self.s[0] + 10, self.s[1] + 10], fill=(90, 230, 90))
        d.ellipse([self.e[0] - 12, self.e[1] - 12, self.e[0] + 12, self.e[1] + 12], fill=(220, 50, 50))

    def snap(self):
        return dict(p=list(self.p), s=list(self.s))

    @staticmethod
    def intent(q):
        dx, dy = q["s"][0] - q["p"][0], q["s"][1] - q["p"][1]
        out = []
        for v, neg, pos in ((dx, "ArrowLeft", "ArrowRight"), (dy, "ArrowUp", "ArrowDown")):
            if abs(v) > 16:
                out.append((neg if v < 0 else pos, abs(v)))
        out.sort(key=lambda a: -a[1])
        return {"move": [k for k, _ in out], "do": "; ".join(f"{k} {int(min(1200, n / 8 * 50))}" for k, n in out)}


class Maze(Base):
    """Tile maze, one step per press, nothing moves by itself; R restarts the maze (as many puzzle games do)."""
    ref = 20
    info = {"description": "Reach the exit of each maze. Score is the number of exits reached.",
            "controls": "Use the arrow keys to move through the maze, one tile per press. Press R to restart the maze."}
    N, M = 15, 11

    def __init__(self, seed):
        super().__init__(seed)
        self.new()

    def new(self):
        r, n, m = self.r, self.N, self.M
        self.wall = {(x, y) for x in range(n) for y in range(m)}
        stack = [(1, 1)]
        self.wall.discard((1, 1))
        while stack:
            x, y = stack[-1]
            opt = [(x + a, y + b, x + a // 2, y + b // 2) for a, b in ((2, 0), (-2, 0), (0, 2), (0, -2))
                   if 0 < x + a < n - 1 and 0 < y + b < m - 1 and (x + a, y + b) in self.wall]
            if not opt:
                stack.pop()
                continue
            a, b, c, e = r.choice(opt)
            self.wall -= {(a, b), (c, e)}
            stack.append((a, b))
        self.p, self.exit = (1, 1), (n - 2, m - 2)

    def tick(self, down, click):
        for k, a, b in (("ArrowLeft", -1, 0), ("ArrowRight", 1, 0), ("ArrowUp", 0, -1), ("ArrowDown", 0, 1)):
            q = (self.p[0] + a, self.p[1] + b)
            if k in down and q not in self.wall:
                self.p = q
        if "r" in down:
            self.p = (1, 1)
        if self.p == self.exit:
            self.score += 1
            self.new()

    def draw(self, d):
        for x, y in self.wall:
            d.rectangle([x * 20, y * 20, x * 20 + 19, y * 20 + 19], fill=(30, 100, 130))
        for (x, y), c in ((self.p, (240, 200, 40)), (self.exit, (90, 230, 90))):
            d.rectangle([x * 20 + 4, y * 20 + 4, x * 20 + 15, y * 20 + 15], fill=c)

    def snap(self):
        return dict(p=self.p, e=self.exit, wall=set(self.wall))

    @staticmethod
    def intent(q):
        dirs = {"ArrowLeft": (-1, 0), "ArrowRight": (1, 0), "ArrowUp": (0, -1), "ArrowDown": (0, 1)}
        prev, todo = {q["p"]: None}, [q["p"]]
        for c in todo:
            for k, (a, b) in dirs.items():
                n = (c[0] + a, c[1] + b)
                if n not in q["wall"] and n not in prev:
                    prev[n] = (c, k)
                    todo.append(n)
        path, c = [], q["e"]
        while prev.get(c):
            c, k = prev[c]
            path.append(k)
        path = path[::-1][:8]
        runs = []
        for k in path:
            if runs and runs[-1][0] == k:
                runs[-1][1] += 1
            else:
                runs.append([k, 1])
        return {"move": path[:1], "do": "; ".join(f"{k} x{n}" for k, n in runs)}


class Buttons(Base):
    """A puzzle with the mouse: click the one lit tile of a 6x4 board (+1), any other tile costs 1; static screen."""
    ref = 40
    info = {"description": "Click the lit tile. A correct click gains a point, a wrong click loses one.",
            "controls": "Click a tile with the left mouse button."}

    def __init__(self, seed):
        super().__init__(seed)
        self.k = (2, 1)

    def tick(self, down, click):
        if click:
            c = (int((self.ptr[0] - 80) // 80), int((self.ptr[1] - 80) // 80))
            if c == self.k:
                self.score += 1
                self.k = (self.r.randrange(6), self.r.randrange(4))
            elif 0 <= c[0] < 6 and 0 <= c[1] < 4:
                self.score = max(0, self.score - 1)

    def draw(self, d):
        for x in range(6):
            for y in range(4):
                d.rectangle([84 + x * 80, 84 + y * 80, 156 + x * 80, 156 + y * 80],
                            fill=(250, 220, 90) if (x, y) == self.k else (50, 60, 90))

    def snap(self):
        return dict(k=self.k)

    @staticmethod
    def intent(q):
        x, y = (120 + q["k"][0] * 80) / W * 100, (120 + q["k"][1] * 80) / H * 100
        return {"click": (x, y), "do": f"click {x:.1f},{y:.1f}"}


class Runner(Base):
    """Side runner: obstacles arrive every 2-3 s at 6 px per frame; Space jumps for 0.7 s. +1 per obstacle cleared, a
    hit takes 3 points."""
    ref = 24
    info = {"description": "Run and jump over the blocks. Score is the number of blocks cleared.",
            "controls": "Press Space to jump."}

    def __init__(self, seed):
        super().__init__(seed)
        self.obs, self.next, self.air = [], 30, 0

    def tick(self, down, click):
        if "Space" in down and self.air == 0:
            self.air = 14
        elif self.air:
            self.air -= 1
        self.next -= 1
        if self.next <= 0:
            self.obs.append(W)
            self.next = self.r.randrange(40, 60)
        self.obs = [x - 6 for x in self.obs]
        for x in list(self.obs):
            if 95 <= x <= 125 and self.air == 0:
                self.obs.remove(x)
                self.score = max(0, self.score - 3)
            elif x < 90:
                self.obs.remove(x)
                self.score += 1

    def draw(self, d):
        d.line([0, 400, W, 400], fill=(200, 200, 200))
        y = 400 - (70 if self.air else 0)
        d.rectangle([90, y - 30, 120, y], fill=(240, 200, 40))
        for x in self.obs:
            d.rectangle([x, 370, x + 14, 400], fill=(220, 50, 50))

    def snap(self):
        return dict(o=list(self.obs))

    @staticmethod
    def intent(q, start=0.0, delay=0.0):
        """Jump when a block is 3 frames before the player. own7: the jumps due from `start` to start + 1.5 s, timed by
        waits from the screenshot (as its request asks); own6: Space when a jump is due within 0.6 s of `delay`."""
        steps, t = [], 0
        for x in sorted(q["o"]):
            due = (x - 125) / 6 - 3
            if start * FPS - 4 <= due < (start + 1.5) * FPS:
                steps += [f"wait {int(max(1, due - t) * 50)}", "Space 100"]
                t = max(due, t + 1) + 2
        near = any(0 < (x - 125) / 6 - delay * FPS < 12 for x in q["o"])
        return {"act": "Space" if near else None, "do": "; ".join(steps) or "wait 600"}


class Oracle:
    """The planner of the bench: answers from the state of the frame it was shown."""

    def __init__(self, A, latency, error, seed):
        self.A, self.latency, self.error, self.r = A, latency, error, random.Random(seed)
        self.game, self.states, self.asked = None, {}, 0

    def ask(self, system, user, image, temperature=0.2):
        t0 = time.monotonic()
        key = image[-1] if isinstance(image, list) else image
        q, self.asked = self.states.get(key), self.asked + 1
        m = re.search(r"lands ([\d.]+) s after", user)
        kw = {"start": float(m.group(1)) if m else 0.0, "delay": self.latency} if self.game is Runner else {}
        it = self.game.intent(q, **kw) if q else {}
        if self.r.random() < self.error:
            k = self.r.choice(["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"])
            c = (self.r.uniform(10, 90), self.r.uniform(10, 90))
            it = {"move": [k], "act": "Space", "click": c, "do": f"{k} 400; Space; click {c[0]:.0f},{c[1]:.0f}"}
        time.sleep(max(0.0, self.latency * self.r.uniform(0.8, 1.3) - (time.monotonic() - t0)))
        if "DO:" in system:
            return f"PHASE: play\nSEE: -\nGOAL: go\nDO: {it.get('do') or 'wait 300'}\nSCORE: none"
        c = it.get("click")
        return (f"PHASE: play\nMOVE: {'+'.join(it.get('move') or []) or 'none'}\nACT: {it.get('act') or 'none'}\n"
                f"CLICK: {f'{c[0]:.1f},{c[1]:.1f}' if c else 'none'}\nGOAL: go\nSCORE: none")


def run(A, Game, seconds, latency, error, seed):
    g = Game(seed)
    ag = A.Agent()
    be = Oracle(A, latency, error, seed + 100)
    be.game = Game
    ag.planner = A.Planner(be)
    info = dict(Game.info, width=W, height=H)
    prog, pt, keys, btn, ptr, left = [], 0, set(), set(), (0, 0), 0.0
    t0, n, la, late = time.monotonic(), int(seconds * FPS / 4), {}, 0
    pending = None
    for i in range(n):
        im = Image.new("RGB", (W, H), (15, 18, 34))
        g.draw(ImageDraw.Draw(im))
        b = io.BytesIO()
        im.save(b, "JPEG", quality=85)
        jpg = b.getvalue()
        k = A.jpeg_for_llm(jpg, A.IMG_SIDE_NOW) if A.DIRECT else A.jpeg_for_llm(jpg)
        be.states[k] = g.snap()
        if len(be.states) > 60:
            be.states.pop(next(iter(be.states)))
        if pending is not None:                      # the previous reply takes effect at this grid point
            prog, pt = pending, 0
        left = max(0, sum(s["f"] for s in prog) - pt) / FPS
        info["remaining_s"] = seconds - i * 0.2
        o = SimpleNamespace(image=jpg, elapsed_s=i * 0.2, info=info, last_action=la, program_left_s=left)
        s0 = time.monotonic()
        a = ag.step(o, [])
        la = {"wall_latency_s": time.monotonic() - s0, "ok": True}
        pending = to_prog(a, ptr)
        for _ in range(4):                           # 4 frames under the running program
            c = 0
            for s in prog:
                if pt < c + s["f"] or s is prog[-1]:
                    keys, btn = set(s["keys"]), set(s["buttons"])
                    ptr = s.get("xy") or ptr
                    break
                c += s["f"]
            g.frame(keys, btn, ptr)
            pt += 1
        wait = t0 + (i + 1) * 0.2 - time.monotonic()
        late += wait < 0
        time.sleep(max(0, wait))
    return g.score, ag, late, be.asked


def to_prog(a, ptr):
    p = a.params
    f = lambda ms: round(ms * FPS / 1000)
    end = {"keys": [], "buttons": [], "f": 0}
    if a.tool == "skip":
        return None
    if a.tool == "press_key":
        return [{"keys": [p["key"]], "buttons": [], "f": f(p.get("hold_ms", 100))}, end]
    if a.tool == "click":
        xy = (p["x"], p["y"])
        return [{"keys": [], "buttons": [p.get("button", "left")], "xy": xy, "f": 1}, dict(end, xy=xy)]
    if a.tool == "sequence":
        return [{"keys": s.get("keys", []), "buttons": s.get("buttons", []), "f": f(s["duration_ms"]),
                 **({"xy": (s["x"], s["y"])} if "x" in s else {})} for s in p["steps"]]
    raise ValueError(a.tool)


def load(direct):
    os.environ["OWN_DIRECT"], os.environ["GGA_OWN_LLM"] = direct, "off"
    spec = importlib.util.spec_from_file_location("own_" + direct, HERE / "agent.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    v = sys.argv[1:] + ["60", "0.6", "2", "0.0", "all"][len(sys.argv) - 1:]
    seconds, latency, seeds, error = float(v[0]), float(v[1]), int(v[2]), float(v[3])
    old, new = load("0"), load("1")
    print(f"{seconds:g} s per game, latency {latency:g} s, error {error:g}; raw score per seed")
    for G in (Stars, Maze, Buttons, Runner):
        if v[4] != "all" and G.__name__ not in v[4]:
            continue
        for name, A in (("own6", old), ("own7", new)):
            res = [run(A, G, seconds, latency, error, 11 + s) for s in range(seeds)]
            print(f"{G.__name__:8s} {name}  {[r[0] for r in res]}  asked {[r[3] for r in res]} "
                  f"counts {res[0][1].counts} stucks {[r[1].stucks for r in res]} moving {res[0][1]._moving()} "
                  f"late grid points {[r[2] for r in res]}", flush=True)


if __name__ == "__main__":
    main()
