// The notebook's model, evaluated in the visitor's browser. No server, no API key, nothing about the pet leaves the page.
export function makeModel(m) {
  const leaf = (t, x) => { while (Array.isArray(t)) t = x[t[0]] <= t[1] ? t[2] : t[3]; return t; };
  const fix = v => Math.min(1 - 1e-9, Math.max(1e-9, v)), sig = z => 1 / (1 + Math.exp(-z));
  const vec = p => m.features.map(f => +p[f]);
  const cal = z => { const q = fix(sig(z)); return sig(m.cal[0] * Math.log(q / (1 - q)) + m.cal[1]); };
  const predictVec = x => cal(m.trees.reduce((s, t) => s + leaf(t, x), 0));
  const predict = p => predictVec(vec(p));
  const rank = p => { const v = predict(p); let i = 0; while (i < 100 && m.quantiles[i + 1] <= v) i++; return i; };   // percentile among past pets
  // the score that moves money: photos, videos, text, name and care already given are the same for every pet, so they cannot change a share
  const complete = p => ({ ...p, photos: 5, words: 60, has_name: 1, videos: 0, vaccinated: 2, dewormed: 1, sterilized: 2 });
  const fairScore = p => predict(complete(p));
  // what pushed this pet up or down: swap one answer at a time for the typical pet's
  const typical = { is_cat: 0, age_months: 3, mixed: 1, has_name: 1, gender: 2, size: 2, fur: 1, vaccinated: 2, dewormed: 1, sterilized: 2, health: 1, quantity: 1, fee: 0, photos: 3, videos: 0, words: 50 };
  const reasons = p => m.features.filter(f => p[f] !== typical[f]).map(f => ({ f, d: predict(p) - predict({ ...p, [f]: typical[f] }) })).sort((a, b) => Math.abs(b.d) - Math.abs(a.d));
  return { predict, predictVec, rank, fairScore, complete, reasons, features: m.features, base: m.base };
}

// Splits a gift. Weight = fair chance of waiting x what is still missing from the goal. No pet gets more than it needs.
// A small gift goes to four pets. Only when their goals are full does the rest move on to the next four.
export function splitGift(sen, pets, score, places = 4) {
  const lines = []; let left = sen, rest = pets;
  while (left > 0) { const r = splitOnce(left, rest, score, places); if (!r.lines.length) break; lines.push(...r.lines); left = r.unused; const done = new Set(r.lines.map(l => l.pet.id)); rest = rest.filter(p => !done.has(p.id)); }
  return { lines, unused: left };
}
function splitOnce(sen, pets, score, places) {
  const open = pets.map(p => ({ p, need: Math.max(0, p.goal - p.raised), s: score(p) })).filter(o => o.need > 0);
  const chosen = open.map(o => ({ ...o, w: o.s * (o.need / o.p.goal) })).sort((a, b) => b.w - a.w).slice(0, places);
  let left = Math.min(sen, chosen.reduce((s, o) => s + o.need, 0)); const out = new Map(chosen.map(o => [o, 0]));
  while (left > 0) {
    const act = chosen.filter(o => out.get(o) < o.need), tw = act.reduce((s, o) => s + o.w, 0); if (!act.length) break;
    let given = 0; for (const o of act) { const g = Math.min(o.need - out.get(o), Math.floor(left * o.w / tw)); out.set(o, out.get(o) + g); given += g; }
    if (!given) { out.set(act[0], out.get(act[0]) + left); given = left; } left -= given;
  }
  const lines = chosen.map(o => ({ pet: o.p, sen: out.get(o), score: o.s })).filter(l => l.sen > 0);
  return { lines, unused: sen - lines.reduce((s, l) => s + l.sen, 0) };
}

// Sponsor match with the two rules that make farming it pointless: a cap per supporter per day, and a cap per pool.
export function matchFor(sen, pool, givenToday, capPerDay = 5000) { return Math.max(0, Math.min(sen, pool, capPerDay - givenToday)); }
