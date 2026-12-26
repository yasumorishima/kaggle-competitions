"""Summarize practice-ground runs (ours): per game status, score, steps, reply latency, harness notices, and how
many replies were made under an LLM plan; then the pass/fail lines of the 12-10..13 CPU milestone.

    python -I gga/own/report.py RUN_DIR [BASELINE_RUN_DIR]
"""
import json
import statistics as stx
import sys
from pathlib import Path


def load(run):
    out = {}
    for ep in sorted(Path(run).glob("*/episode.json")):
        g = ep.parent.name
        e = json.loads(ep.read_text())
        lat, notices, refused, plan, fams = [], 0, 0, 0, {}
        sj = ep.parent / "steps.jsonl"
        last_score = None
        pst = None
        if sj.exists():
            for line in sj.read_text().splitlines():
                try:
                    s = json.loads(line)
                except Exception:
                    continue
                if isinstance(s.get("wall_latency_s"), (int, float)):
                    lat.append(s["wall_latency_s"])
                notices += bool(s.get("notice"))
                refused += s.get("ok") is False
                m = s.get("meta") or {}
                plan += bool(m.get("plan"))
                if m.get("pst"):
                    pst = m["pst"]
                if m.get("fam"):
                    fams[m["fam"]] = fams.get(m["fam"], 0) + 1
                if s.get("score") is not None:
                    last_score = s["score"]
        score = e.get("score", last_score)
        out[g] = {"status": e.get("status"), "score": score if score is not None else 0.0, "steps": len(lat),
                  "lat_med": stx.median(lat) if lat else None,
                  "lat_p90": sorted(lat)[int(0.9 * len(lat))] if lat else None,
                  "notices": notices, "refused": refused, "plan": plan, "fams": fams, "pst": pst}
    return out


def show(name, r):
    print(f"== {name}")
    print(f"{'game':24s} {'status':8s} {'steps':>5s} {'score':>6s} {'lat_med':>7s} {'lat_p90':>7s} "
          f"{'notice':>6s} {'refus':>5s} {'plan':>5s} {'rflx':>5s}")
    for g, v in r.items():
        print(f"{g:24s} {str(v['status']):8s} {v['steps']:5d} {v['score']:6.3f} "
              f"{(v['lat_med'] or 0):7.3f} {(v['lat_p90'] or 0):7.3f} {v['notices']:6d} {v['refused']:5d} {v['plan']:5d} {v['fams'].get('reflex', 0):5d}")
    ps = [v["pst"] for v in r.values() if v.get("pst")]
    if ps:
        asked, parsed = sum(p[0] for p in ps), sum(p[1] for p in ps)
        lats = sorted(p[3] for p in ps if p[3] is not None)
        print(f"slow layer: asked {asked}, parsed {parsed} ({parsed / max(asked, 1):.0%}), "
              f"per-game median latency median {lats[len(lats) // 2] if lats else None}")
    sc = [v["score"] for v in r.values()]
    print(f"mean score {stx.mean(sc):.4f} over {len(sc)} games")


def main():
    run = load(sys.argv[1])
    show(sys.argv[1], run)
    base = load(sys.argv[2]) if len(sys.argv) > 2 else None
    if base:
        show(sys.argv[2], base)
        common = sorted(set(run) & set(base))
        d = [run[g]["score"] - base[g]["score"] for g in common]
        print(f"paired diff (run - base) over {len(common)} games: mean {stx.mean(d):+.4f}"
              + (f", sd {stx.stdev(d):.4f}" if len(d) > 1 else ""))
    n = len(run)
    ok = sum(v["status"] == "ok" for v in run.values())
    notices = sum(v["notices"] for v in run.values())
    p90 = max((v["lat_p90"] or 0) for v in run.values()) if run else 0
    print("\nmilestone 12-10..13 (CPU, dummy LLM):")
    print(f"  [{'PASS' if ok == n and n >= 12 else 'FAIL'}] status ok {ok}/{n} (need all, >= 12 games)")
    print(f"  [{'PASS' if notices == 0 else 'FAIL'}] harness notices (timeouts / exceptions / unusable) {notices} (need 0)")
    print(f"  [{'PASS' if p90 <= 0.25 else 'FAIL'}] worst per-game p90 reply latency {p90:.3f} s (need <= 0.25 s)")
    if base:
        m_run = stx.mean(v["score"] for v in run.values())
        m_base = stx.mean(base[g]["score"] for g in run if g in base)
        print(f"  [{'PASS' if m_run >= m_base - 0.02 else 'FAIL'}] mean {m_run:.4f} vs base {m_base:.4f} "
              f"(need >= base - 0.02; one 1-minute run per side, so this only rules out a large loss)")


main()
