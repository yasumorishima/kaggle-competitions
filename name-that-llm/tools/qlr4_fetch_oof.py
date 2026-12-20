# ntl10 (kaggle-notes #26, 12-19): once the GPU session yasunorim/ntl-qlr4-train (own Qwen3-4B LoRA reader) is complete,
# fetch its small outputs (report.json, train_logits.npy, train_ids.csv; not lora.pt / resume.pt) into a NEW directory and run
# tools/dbt_oof.py on the real stack OOF (the ntl9-qlr kernel's ntl9/ OOF, p18famev 0.510), next to the 1.7B reader on the
# same base, so the two are read on the same rows. Picks the submission weight DW by the halves rule:
#   both halves' chosen weights confirm with a positive gain on the other half -> DW = full-data best on the grid;
#   otherwise no DW (do not submit; report).
# The token is read from a file and never printed. Downloads are data only; nothing downloaded is executed.
#   python3 -I qlr4_fetch_oof.py TOKEN_JSON OUT_DIR TRAIN_CSV STACK_OOF_DIR EVIDENCE_NPZ H_NPY QLR17_DIR [KERNEL]
# e.g. (scratchpad S): S/kcli/tok.json S/data/ntl/qlr4_1219 S/data/ntl/dbt/in/name-that-llm/train.csv
#      S/data/ntl/ntl9qlr_out1219/files/ntl9 S/data/ntl/famev1210/own_famev_evidence.npz S/data/ntl/conf1212/p18_confusion_H.npy
#      S/data/ntl/qlr1219
import sys, os, json, subprocess
TOKF, OUT, TRAIN, OD, EV, HN, Q17 = sys.argv[1:8]
KERNEL = sys.argv[8] if len(sys.argv) > 8 else "yasunorim/ntl-qlr4-train"
API = "https://www.kaggle.com/api/v1"; here = os.path.dirname(os.path.abspath(__file__))
GRID = "0.25,0.5,0.75,1,1.5,2,3,4,5,6,8"
tok = json.load(open(TOKF)); tok = tok.get("token") or tok.get("key"); assert tok, "no token"
user, slug = KERNEL.split("/")

def get(url, dest=None, auth=True):
    cmd = ["curl", "-sS", "-L", "--fail", "--max-time", "1800"]
    if auth: cmd += ["-H", f"Authorization: Bearer {tok}"]
    cmd += ["-o", dest or "-", url]
    r = subprocess.run(cmd, capture_output=True, text=dest is None)
    assert r.returncode == 0, f"curl failed ({r.returncode}) for {url.split('?')[0]}: {r.stderr[:300]}"
    return r.stdout

st = json.loads(get(f"{API}/kernels/status?userName={user}&kernelSlug={slug}"))
print("status", KERNEL, st.get("status"), st.get("failureMessage") or "")
if st.get("status") != "complete": sys.exit(f"not complete yet ({st.get('status')}); run again later")
assert not os.path.exists(OUT) or not os.listdir(OUT), f"{OUT} exists and is not empty (use a new directory)"
os.makedirs(OUT, exist_ok=True); files = []; page = None
while True:
    q = f"{API}/kernels/output?userName={user}&kernelSlug={slug}" + (f"&pageToken={page}" if page else "")
    d = json.loads(get(q)); files += d.get("files", [])
    if d.get("log"): open(os.path.join(OUT, "kernel_log.json"), "w").write(d["log"]) if not page else None
    page = d.get("nextPageToken")
    if not page: break
want = {"qlr/report.json", "qlr/train_logits.npy", "qlr/train_ids.csv"}
got = {f["fileName"]: f["url"] for f in files if f.get("fileName") in want}
print("output files", len(files), "wanted found", sorted(got))
assert set(got) == want, f"missing {sorted(want - set(got))}"
for n, u in got.items():
    get(u, os.path.join(OUT, os.path.basename(n)), auth=False)
rep = json.load(open(os.path.join(OUT, "report.json")))
print("report", {k: rep.get(k) for k in ("model", "steps", "steps_planned", "finished", "bad_steps", "oom_events",
                                         "nonfinite_logits", "hold_bacc", "train_bacc", "minutes")})
assert "4b" in rep.get("model", ""), rep.get("model")
if not rep.get("finished", True): print("WARNING: training stopped before the planned steps; a resume run may be better")

def oof(dd, name):
    out = os.path.join(OUT, f"oof_{name}.json")
    r = subprocess.run([sys.executable, "-I", os.path.join(here, "dbt_oof.py"), TRAIN, OD, EV, HN, dd, out, GRID],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.load(open(out))
r4 = oof(OUT, "qwen3_4b"); r17 = oof(Q17, "qwen3_1p7b")
ok = all(r4[f"half{h}"]["confirm_gain"] > 0 for h in (0, 1))
dw = r4["full_best"]["w"] if ok else None
summ = dict(kernel=KERNEL, base_p18famev=r4["p18famev"], reader_alone={"4b": r4["dbt_alone"], "1.7b": r17["dbt_alone"]},
            gain={"4b": r4["full_best"], "1.7b": r17["full_best"]},
            halves={"4b": [r4["half0"], r4["half1"]], "1.7b": [r17["half0"], r17["half1"]]},
            grid={"4b": r4["all"], "1.7b": r17["all"]}, lbdraw={"4b": r4["lbdraw_1600_alpha5"], "1.7b": r17["lbdraw_1600_alpha5"]},
            chosen_dw=dw, rule="both halves confirm > 0 -> full-data best on the grid; else none",
            expected_lb="ntl6-p18famev LB 0.473 + 4B gain (the 1.7B gain on this base, +0.070, came out as +0.065 on LB)")
json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1); print(json.dumps(summ, indent=1))
print("NEXT:", f"(cd kernels/ntl10 && python3 build_sub.py {dw} {KERNEL})" if dw is not None else "no DW: do not submit")
