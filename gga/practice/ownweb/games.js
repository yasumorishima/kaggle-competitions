// Eight small games of our own for the practice ground (GGA). One file, one canvas, no assets, no third-party code.
// The page sets GAME to a key of GAMES. Every game: a title screen, 3 lives where it can be lost, a game-over screen
// that restarts, and "SCORE <n>" drawn with fillText on each play frame (practice/textreader.py reads it).
'use strict';
const W = 640, H = 480, cv = document.createElement('canvas');
cv.width = W; cv.height = H; document.body.style.cssText = 'margin:0;background:#111;overflow:hidden;height:100vh;display:flex;align-items:center;justify-content:center';
cv.style.cssText = 'width:min(100vw,133.33vh);height:min(75vw,100vh)';           // fills the harness's window, whatever its size
document.body.appendChild(cv);
const g = cv.getContext('2d'), keys = new Set();
let mode = 'title', score = 0, lives = 3, T = 0, S = {}, mouse = {x: 0, y: 0, down: false}, over = 0;
const rnd = (a, b) => a + Math.random() * (b - a), ri = (a, b) => Math.floor(rnd(a, b + 1));
const box = (x, y, w, h, c) => { g.fillStyle = c; g.fillRect(x, y, w, h); };
const disc = (x, y, r, c) => { g.fillStyle = c; g.beginPath(); g.arc(x, y, r, 0, 7); g.fill(); };
const txt = (s, x, y, n = 18, c = '#fff', a = 'left') => { g.fillStyle = c; g.font = `bold ${n}px sans-serif`; g.textAlign = a; g.fillText(s, x, y); };
const hit = (a, b, d) => Math.hypot(a.x - b.x, a.y - b.y) < d;
const L = () => keys.has('ArrowLeft') || keys.has('KeyA'), R = () => keys.has('ArrowRight') || keys.has('KeyD');
const U = () => keys.has('ArrowUp') || keys.has('KeyW'), D = () => keys.has('ArrowDown') || keys.has('KeyS');
const die = () => { if (--lives <= 0) { mode = 'over'; over = T; } else if (G.respawn) G.respawn(); };

const GAMES = {
  stars: {title: 'STAR FIELD', start: 'Press SPACE to start', bg: '#10203a',
    init() { S = {p: {x: 60, y: 60}, s: {x: 400, y: 300}, e: [{x: 500, y: 100, a: 3, b: 2}, {x: 200, y: 400, a: -2, b: 3}], safe: 60}; },
    respawn() { S.p = {x: 60, y: 60}; S.safe = 60; },
    tick() { const p = S.p; p.x += (R() - L()) * 4; p.y += (D() - U()) * 4;
      p.x = Math.max(12, Math.min(W - 12, p.x)); p.y = Math.max(40, Math.min(H - 12, p.y));
      if (hit(p, S.s, 26)) { score++; S.s = {x: rnd(30, W - 30), y: rnd(60, H - 30)}; }
      if (S.safe > 0) S.safe--;
      for (const e of S.e) { e.x += e.a; e.y += e.b; if (e.x < 14 || e.x > W - 14) e.a *= -1; if (e.y < 44 || e.y > H - 14) e.b *= -1;
        if (!S.safe && hit(p, e, 24)) { die(); break; } } },
    draw() { txt('★', S.s.x, S.s.y + 10, 32, '#fd3', 'center'); for (const e of S.e) disc(e.x, e.y, 13, '#e33'); disc(S.p.x, S.p.y, 12, S.safe ? '#8cf' : '#3cf'); }},

  hopper: {title: 'COIN HOPPER', start: 'Press ENTER to start', bg: '#1d2b1d',
    init() { S = {p: {x: 40, y: 400, v: 0, g: false}, pl: [[0, 440, 640], [120, 360, 130], [330, 300, 130], [500, 220, 120], [260, 190, 140], [40, 240, 120]], i: 0}; this.coin(); },
    coin() { const o = S.pl[S.i = (S.i + ri(1, 5)) % 6]; S.c = {x: o[0] + rnd(20, o[2] - 20), y: o[1] - 18}; },
    down(k) { if ((k === 'ArrowUp' || k === 'Space' || k === 'KeyW') && S.p.g) { S.p.v = -11.5; S.p.g = false; } },
    tick() { const p = S.p; p.x = Math.max(10, Math.min(W - 10, p.x + (R() - L()) * 4)); p.v = Math.min(12, p.v + .6); const y0 = p.y; p.y += p.v; p.g = false;
      for (const [x, y, w] of S.pl) if (p.v >= 0 && y0 <= y - 14 && p.y >= y - 14 && p.x > x - 8 && p.x < x + w + 8) { p.y = y - 14; p.v = 0; p.g = true; }
      if (hit(p, S.c, 26)) { score++; this.coin(); } },
    draw() { for (const [x, y, w] of S.pl) box(x, y, w, 12, '#8a5'); disc(S.c.x, S.c.y, 10, '#fd3'); box(S.p.x - 10, S.p.y - 14, 20, 28, '#f63'); }},

  gaps: {title: 'GAP FLYER', start: 'Click to start', bg: '#234',
    init() { S = {y: 220, v: 0, q: [{x: 420, y: 220, d: 0}, {x: 700, y: 260, d: 0}]}; },
    respawn() { this.init(); },
    flap() { S.v = -6.2; }, down(k) { if (k === 'Space' || k === 'ArrowUp') this.flap(); }, click() { this.flap(); },
    tick() { S.v += .35; S.y += S.v; for (const q of S.q) { q.x -= 2.6; if (!q.d && q.x < 110) { q.d = 1; score++; } if (q.x < -60) { q.x += 560; q.y = rnd(120, 360); q.d = 0; }
      if (Math.abs(q.x + 25 - 130) < 37 && Math.abs(S.y - q.y) > 72) return die(); } if (S.y > H - 12 || S.y < 30) die(); },
    draw() { for (const q of S.q) { box(q.x, 30, 50, q.y - 85 - 30, '#5b5'); box(q.x, q.y + 85, 50, H, '#5b5'); } disc(130, S.y, 12, '#fd3'); }},

  bricks: {title: 'BRICK WALL', start: 'Press SPACE to start', bg: '#221a33',
    wall() { S.b = []; for (let r = 0; r < 5; r++) for (let c = 0; c < 10; c++) S.b.push({x: 8 + c * 63, y: 60 + r * 22, r}); },
    init() { S = {x: 320}; this.wall(); this.respawn(); }, respawn() { S.o = {x: 320, y: 300, a: rnd(-2, 2), b: 4}; },
    tick() { S.x = Math.max(45, Math.min(W - 45, S.x + (R() - L()) * 7)); const o = S.o; o.x += o.a; o.y += o.b;
      if (o.x < 8 || o.x > W - 8) o.a *= -1; if (o.y < 44) o.b = Math.abs(o.b);
      if (o.b > 0 && o.y > 440 && o.y < 456 && Math.abs(o.x - S.x) < 52) { o.b = -Math.abs(o.b); o.a = (o.x - S.x) / 11; }
      const i = S.b.findIndex(b => o.x > b.x - 6 && o.x < b.x + 64 && o.y > b.y - 6 && o.y < b.y + 24); if (i >= 0) { S.b.splice(i, 1); o.b *= -1; score++; if (!S.b.length) this.wall(); }
      if (o.y > H + 10) die(); },
    draw() { for (const b of S.b) box(b.x, b.y, 58, 18, ['#e55', '#e95', '#ed5', '#5d5', '#59e'][b.r]); box(S.x - 45, 448, 90, 10, '#fff'); disc(S.o.x, S.o.y, 7, '#fff'); }},

  slide: {title: 'DOUBLE UP', start: 'Press ENTER to start', bg: '#3a332a', still: 1,
    init() { S = {b: Array(16).fill(0)}; this.add(); this.add(); },
    add() { const e = S.b.map((v, i) => v ? -1 : i).filter(i => i >= 0); if (e.length) S.b[e[ri(0, e.length - 1)]] = Math.random() < .9 ? 2 : 4; },
    move(k) { const f = {ArrowLeft: (r, c) => r * 4 + c, ArrowRight: (r, c) => r * 4 + 3 - c, ArrowUp: (r, c) => c * 4 + r, ArrowDown: (r, c) => (3 - c) * 4 + r}[k]; if (!f) return;
      const old = S.b.join(); let gain = 0; for (let r = 0; r < 4; r++) { const v = [0, 1, 2, 3].map(c => S.b[f(r, c)]).filter(x => x), o = [];
        while (v.length) { const a = v.shift(); if (v[0] === a) { v.shift(); o.push(a * 2); gain += a * 2; } else o.push(a); } for (let c = 0; c < 4; c++) S.b[f(r, c)] = o[c] || 0; }
      if (S.b.join() !== old) { score += gain; this.add(); }
      if (!S.b.includes(0) && !S.b.some((v, i) => (i % 4 < 3 && S.b[i + 1] === v) || (i < 12 && S.b[i + 4] === v))) { lives = 0; mode = 'over'; over = T; } },
    down(k) { this.move(k); }, tick() {},
    draw() { S.b.forEach((v, i) => { const x = 140 + i % 4 * 92, y = 70 + (i >> 2) * 92; box(x, y, 84, 84, v ? `hsl(${40 - Math.log2(v) * 12},70%,55%)` : '#5a5044'); if (v) txt(v, x + 42, y + 54, 32, '#fff', 'center'); }); }},

  maze: {title: 'MAZE RUNNER', start: 'Press SPACE to start', bg: '#0b0b16', still: 1,
    init() { const n = 15, m = 11, w = Array.from({length: m}, () => Array(n).fill(1)); const dig = (x, y) => { w[y][x] = 0; for (const [a, b] of [[2, 0], [-2, 0], [0, 2], [0, -2]].sort(() => Math.random() - .5))
      if (w[y + b] && w[y + b][x + a] === 1) { w[y + b / 2][x + a / 2] = 0; dig(x + a, y + b); } }; dig(1, 1); S = {w, x: 1, y: 1}; },
    down(k) { const d = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]}[k]; if (!d || S.w[S.y + d[1]][S.x + d[0]]) return; S.x += d[0]; S.y += d[1]; if (S.x === 13 && S.y === 9) { score++; this.init(); } }, tick() {},
    draw() { S.w.forEach((r, y) => r.forEach((v, x) => v && box(20 + x * 40, 38 + y * 40, 40, 40, '#46a'))); box(24 + 13 * 40, 42 + 9 * 40, 32, 32, '#3d5'); disc(40 + S.x * 40, 58 + S.y * 40, 13, '#fd3'); }},

  odd: {title: 'ODD ONE OUT', start: 'Click START', bg: '#222', still: 1, btn: 1,
    init() { this.next(); }, next() { const h = ri(0, 359); S = {h, k: ri(0, 23), d: (h + 40 + ri(0, 60)) % 360}; },
    click(x, y) { const c = Math.floor((x - 80) / 82), r = Math.floor((y - 80) / 92); if (c < 0 || c > 5 || r < 0 || r > 3) return; if (r * 6 + c === S.k) { score++; this.next(); } else { die(); if (mode === 'play') this.next(); } }, tick() {},
    draw() { for (let i = 0; i < 24; i++) box(80 + i % 6 * 82, 80 + Math.floor(i / 6) * 92, 70, 80, `hsl(${i === S.k ? S.d : S.h},70%,50%)`); }},

  mine: {title: 'ORE CLICKER', start: 'Click START', bg: '#2a2320', btn: 1, still: 1,
    init() { S = {gold: 0, pick: 1, bot: 0, t: 0}; }, cost(i) { return i ? 25 * Math.pow(1.5, S.bot) | 0 : 10 * Math.pow(1.6, S.pick - 1) | 0; },
    get(n) { S.gold += n; score += n; },
    click(x, y) { if (Math.hypot(x - 180, y - 250) < 90) this.get(S.pick); for (const i of [0, 1]) if (x > 380 && x < 610 && y > 140 + i * 110 && y < 220 + i * 110 && S.gold >= this.cost(i)) { S.gold -= this.cost(i); i ? S.bot++ : S.pick++; } },
    tick() { if (++S.t % 60 === 0) this.get(S.bot); },
    draw() { disc(180, 250, 90, '#a86'); txt('ORE', 180, 258, 28, '#fff', 'center'); txt('Gold ' + S.gold, 40, 440, 22, '#fd3');
      ['Better pick  (+1 per click)', 'Digger  (+1 per second)'].forEach((s, i) => { box(380, 140 + i * 110, 230, 80, S.gold >= this.cost(i) ? '#385' : '#555'); txt(s, 392, 172 + i * 110, 15); txt('Cost ' + this.cost(i), 392, 200 + i * 110, 15, '#fd3'); }); }},
};
const G = GAMES[GAME];
const begin = () => { mode = 'play'; score = 0; lives = 3; G.init(); };
const go = why => { if (mode === 'title' && (G.btn ? why === 'btn' : G.start.startsWith('Click') ? why === 'click' : why === (G.start.includes('ENTER') ? 'Enter' : 'Space'))) { begin(); return true; }
  if (mode === 'over' && T - over > 40 && (why === 'click' || why === 'btn' || why === 'Space' || why === 'Enter')) { begin(); return true; } return mode !== 'play'; };
addEventListener('keydown', e => { e.preventDefault(); if (e.repeat) return; keys.add(e.code); if (!go(e.code) && G.down) G.down(e.code); });
addEventListener('keyup', e => keys.delete(e.code)); addEventListener('blur', () => keys.clear());
cv.addEventListener('mousedown', e => { const r = cv.getBoundingClientRect(), x = (e.clientX - r.left) * W / r.width, y = (e.clientY - r.top) * H / r.height;
  if (!go(mode === 'title' && Math.abs(x - 320) < 90 && Math.abs(y - 325) < 30 ? 'btn' : 'click') && G.click) G.click(x, y); });
function draw() { box(0, 0, W, H, G.bg);
  if (mode === 'title') { txt(G.title, 320, 190, 48, '#fff', 'center'); if (G.btn) { box(230, 295, 180, 60, '#385'); txt('START', 320, 334, 26, '#fff', 'center'); } else txt(G.start, 320, 330, 24, '#fd3', 'center'); return; }
  G.draw(); txt('SCORE ' + score, 12, 24, 20); if (GAME !== 'slide' && GAME !== 'maze' && GAME !== 'mine' && GAME !== 'hopper') txt('LIVES ' + lives, W - 12, 24, 20, '#fff', 'right');
  if (mode === 'over') { box(140, 170, 360, 130, '#000c'); txt('GAME OVER', 320, 225, 40, '#e55', 'center'); txt('Press SPACE to play again', 320, 270, 20, '#fff', 'center'); } }
let last = performance.now(), acc = 0;            // fixed 60 Hz simulation, whatever the frame rate
(function loop(now) { acc = Math.min(200, acc + Math.max(0, (now || last) - last)); last = now || last;
  while (acc >= 1000 / 60) { acc -= 1000 / 60; T++; if (mode === 'play') G.tick(); } draw(); requestAnimationFrame(loop); })();
