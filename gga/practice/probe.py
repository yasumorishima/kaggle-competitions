"""Screen candidate games for the practice ground (kaggle-notes #14): which ones start from the keyboard or
a click, and print a score as text that the generic reader (textreader.py) can read.

For each game directory under ROOT (an unpacked js13kGames zip with index.html), open it in headless
chromium at 1600x1000 over a loopback HTTP server, press Space/Enter and click, then play random arrows,
Space and clicks for SECONDS, and record: the strings the game drew with fillText (last 96), the body
text, page errors, and two screenshots. Nothing here is organizer code; the games are third-party
open-source jam entries kept only in the scratchpad, never in the repo.

    python probe.py ROOT OUT [--seconds 15] [--only slug,slug] [--shard i/n]
"""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import random
import sys
import threading
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parent))
from textreader import TEXT_HOOK_JS  # noqa: E402

KEYS = ["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Space", "Enter", "KeyW", "KeyA", "KeyS", "KeyD",
        "KeyZ", "KeyX"]


def serve(root: Path) -> int:
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(root))
    handler.log_message = lambda *a, **k: None
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv.server_address[1]


def probe(page, url: str, out: Path, seconds: float, rng: random.Random) -> dict:
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)[:200]))
    t0 = time.time()
    rec = {"url": url}
    try:
        page.goto(url, wait_until="load", timeout=20000)
    except Exception as e:  # a game that never loads is screened out
        rec["load_error"] = str(e)[:200]
        return rec
    page.wait_for_timeout(2000)
    page.screenshot(path=str(out / "a.jpg"), type="jpeg", quality=60)
    rec["texts_title"] = page.evaluate("() => globalThis.__ggaTexts ? globalThis.__ggaTexts.canvas() : ''")[-600:]
    vw, vh = 1600, 1000
    page.mouse.click(vw / 2, vh / 2)
    for k in ("Space", "Enter"):
        page.keyboard.press(k)
        page.wait_for_timeout(300)
    end = time.time() + seconds
    while time.time() < end:
        r = rng.random()
        if r < 0.6:
            k = rng.choice(KEYS[:6])
            page.keyboard.down(k)
            page.wait_for_timeout(rng.randint(80, 400))
            page.keyboard.up(k)
        elif r < 0.85:
            page.mouse.click(rng.randint(200, vw - 200), rng.randint(150, vh - 150))
        else:
            page.keyboard.press(rng.choice(KEYS))
        page.wait_for_timeout(rng.randint(50, 200))
    page.screenshot(path=str(out / "b.jpg"), type="jpeg", quality=60)
    rec["texts"] = page.evaluate("() => globalThis.__ggaTexts ? globalThis.__ggaTexts.canvas() : ''")[-1500:]
    rec["text_seq"] = page.evaluate("() => globalThis.__ggaTexts ? globalThis.__ggaTexts.seq() : 0")
    rec["dom"] = page.evaluate("() => globalThis.__ggaTexts ? globalThis.__ggaTexts.dom() : ''")[:1500]
    rec["canvases"] = page.evaluate("() => document.querySelectorAll('canvas').length")
    rec["errors"] = errors[:5]
    rec["wall_s"] = round(time.time() - t0, 1)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seconds", type=float, default=15)
    ap.add_argument("--only", default="")
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    i, n = map(int, a.shard.split("/"))
    slugs = sorted(p.name for p in a.root.iterdir() if (p / "index.html").exists())
    if a.only:
        slugs = [s for s in slugs if s in a.only.split(",")]
    slugs = slugs[i::n]
    port = serve(a.root)
    a.out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, args=["--autoplay-policy=no-user-gesture-required",
                                                          "--mute-audio"])
        for s in slugs:
            d = a.out / s
            if (d / "probe.json").exists():
                continue
            d.mkdir(exist_ok=True)
            ctx = browser.new_context(viewport={"width": 1600, "height": 1000})
            ctx.add_init_script(TEXT_HOOK_JS)
            page = ctx.new_page()
            try:
                rec = probe(page, f"http://127.0.0.1:{port}/{s}/index.html", d, a.seconds, random.Random(s))
            except Exception as e:
                rec = {"probe_error": str(e)[:300]}
            ctx.close()
            (d / "probe.json").write_text(json.dumps(rec, indent=1))
            print(s, rec.get("text_seq"), rec.get("wall_s"), flush=True)
        browser.close()


if __name__ == "__main__":
    main()
