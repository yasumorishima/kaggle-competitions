"""usage: results.py <task-slug> <out-dir>   download finished runs of a task and print the answers per item."""
import glob, json, os, subprocess, sys, zipfile
import kb
T, O = sys.argv[1], sys.argv[2]
os.makedirs(O, exist_ok=True)
runs = kb.rpc("ListBenchmarkTaskRuns", {"taskSlug": {"taskSlug": T}}).get("runs", [])
items = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), T.replace("hfe-", "") .replace("-", "") + ".items.json"))) if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), T.replace("hfe-", "").replace("-", "") + ".items.json")) else {}


def find(o):
    if isinstance(o, dict):
        if o and all(isinstance(v, dict) and "answers" in v for v in o.values()):
            return o
        for v in o.values():
            x = find(v)
            if x: return x
    elif isinstance(o, list):
        for v in o:
            x = find(v)
            if x: return x
    elif isinstance(o, str) and o.lstrip().startswith("{") and '"answers"' in o:
        try: return find(json.loads(o))
        except Exception: return None


table = {}
for r in runs:
    m = r["modelVersionSlug"]; st = r["state"].split("STATE_")[-1]
    print(f"{r['id']} {m} {st} ${r.get('usage', {}).get('costNanodollars', 0) / 1e9:.3f}")
    if st != "COMPLETED": continue
    d = f"{O}/{r['id']}_{m}"; z = d + ".zip"
    if not os.path.exists(z):
        kb.rpc("DownloadBenchmarkTaskRunOutput", {"runId": r["id"]}, out=z)
    os.makedirs(d, exist_ok=True)
    try: zipfile.ZipFile(z).extractall(d)
    except Exception as e: print("  bad zip", e); continue
    for f in glob.glob(d + "/*.run.json"):
        x = find(json.load(open(f)))
        if x: table[m] = x
json.dump(table, open(f"{O}/answers.json", "w"), indent=1, ensure_ascii=False)
ids = sorted({k for x in table.values() for k in x})
for i in ids:
    gold = next(x[i]["gold"] for x in table.values() if i in x)
    print(f"== {i}  gold={gold}")
    for m, x in table.items():
        if i in x:
            print(f"   {m:28s} " + " || ".join(a.strip().replace(chr(10), ' ')[-45:] for a in x[i]["answers"]))
