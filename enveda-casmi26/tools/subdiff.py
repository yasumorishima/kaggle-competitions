"""subdiff: how far do our e3 submissions differ from the public bases they are built on?

Fetches the newest output of each kernel (ours and the public bases) through
www.kaggle.com/api/v1/kernels/output, saves submission.csv and the run log in a fresh
directory per kernel (downloads are untrusted data: never executed, only parsed as CSV/JSON),
then compares submissions pairwise per molecule:
  top1   molecules whose rank-1 SMILES differs
  top5   molecules whose top-5 SET differs
  rows   molecules with any change in the ranked list (any rank, any candidate)
Rows that are empty / identical across all kernels are reported separately, because the
commit runs only see the visible molecules (smoke); the scoring rerun's output is not
downloadable, so the visible molecules are the proxy for the full 400.

Run with python3 -I.  Usage:
  python3 -I subdiff.py OUTDIR fetch [names]   # download (each kernel in OUTDIR/<owner>__<slug>/)
  python3 -I subdiff.py OUTDIR compare    # print the tables (reads only what fetch saved)
"""
import csv, json, os, re, sys, urllib.request

API = "https://www.kaggle.com/api/v1/kernels/output?userName={}&kernelSlug={}"

OURS = ["e3i512", "e3i512nb", "e3i512nn", "e3j523", "e3g525", "e3c511cg", "e3i512fw",
        "e3x355", "e3k514", "e3d356", "e3i512fwcc", "e3i512fwfc", "e3c511"]
SLUG = {"e3c511cg": "casmi26-e3c511cg", "e3c511": "casmi26-e3c511"}   # older kernels carry no -1
PUBLIC = {   # short name -> owner/slug (credits in kernels/e3/build.py)
    "pub_i512": "ishankarnick/casmi26-lb-0-512-parent-spectrum-evidence",
    "pub_x355": "adityaraj0612/casmi26-exp355-0511-icegl-only",
    "pub_d356": "adityaraj0612/casmi26-exp356-0511-npx038-nlc-icegl",
    "pub_k514": "kozykappa/casmi26-0-514-exp355-ice-gl-guarded-h1n1",
    "pub_k516e": "kozykappa/casmi26-0516-e-overlay-then-ice-gl-isomer-fusion",
    "pub_dennis": "dennis6886/casmi26-parent-spectrum-reranking",
    "pub_j523": "jtheyogi/enveda-casmi26-apex-v2450-linked-analogues-0523",
    "pub_j525": "jtheyogi/enveda-casmi26-apex-grand-ensemble-0525",
    "pub_j522cg": "jtheyogi/enveda-casmi26-apex-sovereign-congener-0522",
    "pub_j520": "jtheyogi/enveda-casmi26-apex-sovereign-0520-ce-fix",
    "pub_r518": "rishabhbafnaiiitd/casmi-2026-sota-0-518-virtual-tier-consensus",
    "pub_c511": "kozykappa/casmi26-0511-combo-vt",
    "pub_mathlete": "mathleteutd/casmi26-dual-neural-stack-neighbour-analogues",
    # public i512 + forward-model (ICE+GL) variants, i.e. what e3i512fw* could be a copy of
    "pub_mfwd": "mathleteutd/casmi26-parent-spectra-forward-model-isomers",
    "pub_a364": "adityaraj0612/casmi26-exp364-parent512-npx038-nlc-icegl",
    "pub_a365": "adityaraj0612/casmi26-exp365-parent512-icegl065-r1lock",
    "pub_a366": "adityaraj0612/casmi26-exp366-parent512-icegl-top40",
    "pub_a370": "adityaraj0612/casmi26-exp370-0514-ice035-gl065",
    "pub_a358": "adityaraj0612/casmi26-exp358-0512-npxlam038-nlc",
    "pub_g28": "goodpjw2008/enveda-casmi-parent-spectra-28-arms-lb-0-512",
    "pub_ac78": "alexchilton/casmi26-0-514-what-moved-the-board-78-arms",
}
# ours -> the public base(s) it is built on (build.py credits)
BASE = {"e3i512": ["pub_i512"], "e3i512nb": ["pub_i512"], "e3i512nn": ["pub_i512"],
        "e3i512fw": ["pub_i512"], "e3i512fwcc": ["pub_i512", "pub_dennis"],
        "e3i512fwfc": ["pub_i512"], "e3x355": ["pub_x355"], "e3d356": ["pub_d356"],
        "e3k514": ["pub_k514"], "e3j523": ["pub_j523"], "e3g525": ["pub_j525"],
        "e3c511cg": ["e3c511"], "e3c511": ["pub_c511"]}
EXTRA = ["submission_pipeline.log", "submission_baseline0465.csv", "submission_before_vt.csv",
         "submission_control_V2.csv", "submission_public0466.csv", "submission_reference.csv"]
LOGPAT = re.compile(r"changed|top1|top-1|leader|ours[ _:]|molecules \d+/\d+|stratum|VT OVERLAY|overlay", re.I)


def kernels():
    out = {n: ("yasunorim", SLUG.get(n, f"casmi26-{n}-1")) for n in OURS}
    out.update({n: tuple(s.split("/", 1)) for n, s in PUBLIC.items()})
    return out


def get(url, path):
    req = urllib.request.Request(url, headers={"User-Agent": "kaggle-client"})
    with urllib.request.urlopen(req, timeout=300) as r, open(path, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)


def fetch(outdir, only=()):
    for name, (owner, slug) in kernels().items():
        if only and name not in only:
            continue
        d = os.path.join(outdir, f"{owner}__{slug}")
        os.makedirs(d, exist_ok=True)
        meta = os.path.join(d, "output.json")
        files, j, tok, page = {}, None, None, 0
        try:
            while True:   # the listing pages at 500 files
                get(API.format(owner, slug) + (f"&pageToken={tok}" if tok else ""), meta + f".{page}")
                jp = json.load(open(meta + f".{page}"))
                j = j or jp
                files.update({f.get("fileName"): f.get("url") for f in jp.get("files") or []})
                tok = jp.get("nextPageToken") if jp.get("hasNextPageToken") else None
                page += 1
                if not tok or page > 40:
                    break
        except Exception as e:
            print(f"{name}: output api failed {e}")
            if j is None:
                continue
        try:
            log = "".join(x.get("data", "") for x in json.loads(j.get("log") or "[]"))
        except Exception:
            log = j.get("log") or ""
        open(os.path.join(d, "run.log.txt"), "w").write(log)
        subs = [k for k in files if k and k.split("/")[-1] == "submission.csv"]
        sub = "submission.csv" if "submission.csv" in files else (subs[0] if subs else None)
        if sub:
            get(files[sub], os.path.join(d, "submission.csv"))
        for x in EXTRA:   # intermediate stages: did our parts change the frozen pipeline's own output?
            if x in files:
                get(files[x], os.path.join(d, x))
        print(f"{name}: {len(files)} files, submission={sub}, log {len(log)} chars, pages={page}")


def load(path):
    sub = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            sub[r["molecule_id"]] = [s for s in (r.get("smiles") or "").split(";") if s]
    return sub


def real(v):   # smoke commits fill the molecules they did not run with the single placeholder 'CCO'
    return len(v) >= 5


def diff(a, b, ids):
    """counts over the molecules that BOTH files actually ranked; returns (top1, top5, rows, n_compared)"""
    t1 = t5 = rows = n = 0
    for m in ids:
        if not (real(a.get(m, [])) and real(b.get(m, []))):
            continue
        n += 1
        x, y = a.get(m, []), b.get(m, [])
        t1 += (x[:1] != y[:1])
        t5 += (set(x[:5]) != set(y[:5]))
        rows += (x != y)
    return t1, t5, rows, n


def compare(outdir):
    subs, logs = {}, {}
    for name, (owner, slug) in kernels().items():
        d = os.path.join(outdir, f"{owner}__{slug}")
        p = os.path.join(d, "submission.csv")
        if os.path.exists(p):
            subs[name] = load(p)
        if os.path.exists(os.path.join(d, "run.log.txt")):
            logs[name] = open(os.path.join(d, "run.log.txt"), errors="replace").read()
    print("## submissions found:", ", ".join(subs) or "none")
    print("## missing:", ", ".join(n for n in kernels() if n not in subs) or "none")
    if not subs:
        return
    ids = sorted(set().union(*[set(s) for s in subs.values()]))
    # 'live' molecules: the list differs between at least two kernels (the rest are fills shared by all)
    live = [m for m in ids if len({tuple(s.get(m, [])) for s in subs.values()}) > 1]
    print(f"## molecules: {len(ids)} in total, {len(live)} differ between some kernels")
    for n, s in subs.items():
        nreal = sum(1 for m in ids if real(s.get(m, [])))
        ph = sum(1 for m in ids if s.get(m, []) and not real(s.get(m, [])))
        print(f"  {n:12s} rows {len(s)} ranked (>=5 candidates) {nreal}, placeholder/short {ph}")
    common = [m for m in ids if all(real(s.get(m, [])) for s in subs.values())]
    print(f"## molecules ranked in every file: {len(common)}")
    print("\n## ours vs its base (top1 / top5-set / any-rank / molecules compared = ranked in both)")
    for o, bs in BASE.items():
        for b in bs:
            if o in subs and b in subs:
                print(f"  {o:12s} vs {b:12s} " + "%d / %d / %d / n=%d" % diff(subs[o], subs[b], ids))
            else:
                print(f"  {o:12s} vs {b:12s} n/a (missing {'ours' if o not in subs else 'base'})")
    names = list(subs)
    print("\n## all pairs on the molecules ranked in both: top1 differs (upper) / any-rank differs (lower)")
    print(" " * 13 + " ".join(f"{n[:9]:>9s}" for n in names))
    for i, a in enumerate(names):
        cells = []
        for j, b in enumerate(names):
            t1, t5, rows, _ = diff(subs[a], subs[b], ids)
            cells.append("." if i == j else str(t1 if j > i else rows))
        print(f"  {a:11s}" + " ".join(f"{c:>9s}" for c in cells))
    print("\n## ours: identical (any-rank, molecules ranked in both) to which public output?")
    pubs = [n for n in names if n.startswith("pub_")]
    for o in [n for n in names if not n.startswith("pub_")]:
        same = [p for p in pubs if diff(subs[o], subs[p], ids)[2] == 0]
        near = min(((diff(subs[o], subs[p], ids), p) for p in pubs if diff(subs[o], subs[p], ids)[3]), default=None)
        print(f"  {o:12s} identical to: {', '.join(same) or 'none'}; nearest {near[1] if near else '-'} {near[0] if near else ''}")
    print("\n## stage by stage, ours vs base (top1 / top5-set / any-rank / n) where both saved the stage file")
    for o, bs in BASE.items():
        for b in bs:
            for x in EXTRA[1:] + ["submission.csv"]:
                pa = os.path.join(outdir, "__".join(kernels()[o]), x)
                pb = os.path.join(outdir, "__".join(kernels()[b]), x)
                if os.path.exists(pa) and os.path.exists(pb):
                    print(f"  {o:12s} vs {b:12s} {x:30s} " + "%d / %d / %d / n=%d" % diff(load(pa), load(pb), ids))
    print("\n## log lines (changes reported by the runs)")
    for n, txt in logs.items():
        hits = [l.strip()[:260] for l in txt.splitlines() if LOGPAT.search(l) and "Warning" not in l]
        print(f"--- {n}: {len(hits)} lines")
        for l in hits[:25]:
            print("   ", l)


if __name__ == "__main__":
    outdir, cmd = sys.argv[1], sys.argv[2]
    fetch(outdir, sys.argv[3:]) if cmd == "fetch" else compare(outdir)
