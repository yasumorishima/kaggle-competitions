// node test.mjs  -> the browser model equals the notebook's, and the money rules hold
import { readFileSync } from "node:fs"; import { makeModel, splitGift, matchFor } from "./model.js"; import { PETS } from "./pets.js";
const rd = f => JSON.parse(readFileSync(new URL(f, import.meta.url))), M = makeModel(rd("model.json")), C = rd("check.json"); let bad = 0; const ok = (n, c) => { console.log(c ? "ok  " : "FAIL", n); bad += !c; };
const d = Math.max(...C.x.map((x, i) => Math.abs(M.predictVec(x) - C.p[i]))); ok(`browser = notebook on ${C.x.length} profiles (largest gap ${d.toExponential(1)})`, d < 1e-4);
ok("all features present on every demo pet", PETS.every(p => M.features.every(f => Number.isFinite(p[f]))));
for (const s of [1, 500, 2000, 9999, 50000, 10000000]) { const r = splitGift(s, PETS, M.fairScore), t = r.lines.reduce((a, l) => a + l.sen, 0); ok(`gift of ${s} sen: nothing lost, nobody over goal`, t + r.unused === s && r.lines.every(l => l.sen > 0 && l.sen <= l.pet.goal - l.pet.raised && Number.isInteger(l.sen))); }
const as = x => Object.fromEntries(M.features.map((f, i) => [f, x[i]]));
ok("photos, text, videos, name and care given cannot change a pet's share of the money", [...PETS, ...C.x.map(as)].every(p => [0, 3, 15].every(n => M.fairScore({ ...p, photos: n, words: n * 20, has_name: n > 0, videos: n % 2, vaccinated: 1 + n % 3, dewormed: 1 + n % 2, sterilized: 1 + n % 3 }) === M.fairScore(p))));
ok("match stops at the daily cap, the pool and never goes negative", matchFor(9000, 1e6, 0) === 5000 && matchFor(9000, 1e6, 4000) === 1000 && matchFor(9000, 300, 0) === 300 && matchFor(100, 1e6, 9999) === 0);
ok("everyone at goal: the whole gift is handed back", splitGift(1000, PETS.map(p => ({ ...p, raised: p.goal })), M.fairScore).unused === 1000);
const open = PETS.reduce((a, p) => a + p.goal - p.raised, 0), big = splitGift(500000, PETS, M.fairScore); ok("a large gift reaches every open goal before any is handed back", 500000 - big.unused === Math.min(open, 500000) && big.lines.length === PETS.length);
ok("a small gift goes to four pets", splitGift(2000, PETS, M.fairScore).lines.length === 4);
process.exit(bad ? 1 : 0);
