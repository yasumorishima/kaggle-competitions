"""A generic score reader for the practice ground (kaggle-notes #14): the score is the number the game
itself writes as text, read from its own draw calls, never from pixels.

Most small web games (js13kGames entries) print their score with CanvasRenderingContext2D.fillText or
into a DOM element. TEXT_HOOK_JS wraps fillText/strokeText (canvas and OffscreenCanvas) before the
game's script runs and keeps the last strings drawn; DOM text is read from document.body.textContent.
reader_js(...) then defines globalThis.__ggaGroundTruthRead (the organizer reader contract, gga/state.py)
from a per-game regular expression: state "playing" once the pattern has matched, value = the number in
its last match. The organizer observer keeps the best value over the run.

This file holds no organizer code. Used by probe.py (screening) and install.py (games.json + READERS).
"""
from __future__ import annotations

import json

# Installed before the game's own script (page.add_init_script in probe.py; a <script> put at the top
# of the entry HTML by a Hook in install.py). Games that alias ctx methods at start get the wrapped one.
TEXT_HOOK_JS = r"""(() => {
  if (globalThis.__ggaTexts) return;
  const ring = [], MAX = 96;
  let seq = 0;
  const push = s => { s = String(s); if (!s.trim()) return; ring.push(s); seq += 1; if (ring.length > MAX) ring.shift(); };
  const wrap = proto => {
    if (!proto) return;
    for (const name of ['fillText', 'strokeText']) {
      const orig = proto[name];
      if (typeof orig !== 'function' || orig.__gga) continue;
      const f = function (text, ...rest) { try { push(text); } catch (e) {} return orig.call(this, text, ...rest); };
      f.__gga = true;
      proto[name] = f;
    }
  };
  wrap(globalThis.CanvasRenderingContext2D && CanvasRenderingContext2D.prototype);
  wrap(globalThis.OffscreenCanvasRenderingContext2D && OffscreenCanvasRenderingContext2D.prototype);
  Object.defineProperty(globalThis, '__ggaTexts', {value: {
    canvas: () => ring.join(' | '),
    seq: () => seq,
    dom: () => {               // visible-ish text: text nodes outside script/style/noscript
      if (!document.body) return '';
      const out = [], w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT, {acceptNode: n =>
        /^(SCRIPT|STYLE|NOSCRIPT)$/.test(n.parentNode && n.parentNode.nodeName) ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT});
      while (w.nextNode()) { const s = w.currentNode.nodeValue.trim(); if (s) out.push(s); }
      return out.join(' | ');
    },
  }});
})();"""


def reader_js(pattern: str, source: str = "canvas", flags: str = "i", scale: float = 1.0,
              menu_until: str | None = None) -> str:
    """JavaScript defining __ggaGroundTruthRead for one game.

    pattern: a JS regular expression whose first group is the number (e.g. "score[: ]*(\\d+)").
    source:  "canvas" (fillText strings), "dom" (body text) or "both".
    scale:   the value is multiplied by this (e.g. 0.001 for milliseconds shown as seconds' digits).
    menu_until: optional pattern; until it has matched once the state stays "menu" (a title screen
             that shows a stale or demo score).
    """
    args = json.dumps({"p": pattern, "f": flags, "s": source, "k": scale, "m": menu_until})
    return r"""(() => {
  const C = %s;
  const re = new RegExp(C.p, C.f.includes('g') ? C.f : C.f + 'g');
  const mre = C.m ? new RegExp(C.m, C.f.replace('g', '')) : null;
  let started = !mre, last = null;
  const text = () => {
    const T = globalThis.__ggaTexts;
    if (!T) return '';
    return C.s === 'dom' ? T.dom() : C.s === 'both' ? T.canvas() + ' || ' + T.dom() : T.canvas();
  };
  globalThis.__ggaGroundTruthRead = () => {
    const t = text();
    if (!started && mre.test(t)) started = true;
    let m, v = null;
    re.lastIndex = 0;
    while ((m = re.exec(t)) !== null) { const x = parseFloat(String(m[1]).replace(/[,\s]/g, '')); if (Number.isFinite(x)) v = x; if (!m[0]) re.lastIndex += 1; }
    if (v !== null) last = v * C.k;
    if (!started || last === null) return {state: 'menu', value: 0};
    return {state: 'playing', value: last};
  };
})();""" % args
