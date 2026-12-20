# ntl11: fetch the probe's small outputs (lik/report.json, lik/*.npz) from yasunorim/ntl11-lik-probe into a NEW directory.
# The token is read from a file and never printed. Downloads are data only; nothing downloaded is executed.
#   python3 -I lik_fetch.py TOKEN_JSON OUT_DIR [KERNEL]
import sys, os, json, subprocess
TOKF, OUT = sys.argv[1:3]; KERNEL = sys.argv[3] if len(sys.argv) > 3 else "yasunorim/ntl11-lik-probe"
API = "https://www.kaggle.com/api/v1"; tok = json.load(open(TOKF)); tok = tok.get("token") or tok.get("key"); user, slug = KERNEL.split("/")
def get(url, dest=None, auth=True):
    cmd = ["curl", "-sS", "-L", "--fail", "--max-time", "900"] + (["-H", f"Authorization: Bearer {tok}"] if auth else []) + ["-o", dest or "-", url]
    r = subprocess.run(cmd, capture_output=True, text=dest is None); assert r.returncode == 0, f"curl {r.returncode} {url.split('?')[0]}"
    return r.stdout
st = json.loads(get(f"{API}/kernels/status?userName={user}&kernelSlug={slug}")); print("status", st.get("status"))
assert not os.path.exists(OUT) or not os.listdir(OUT), "use a new directory"; os.makedirs(OUT, exist_ok=True)
files, page = [], None
while True:
    d = json.loads(get(f"{API}/kernels/output?userName={user}&kernelSlug={slug}" + (f"&pageToken={page}" if page else "")))
    files += d.get("files", [])
    if d.get("log") and not page: open(os.path.join(OUT, "kernel_log.json"), "w").write(d["log"])
    page = d.get("nextPageToken")
    if not page: break
for f in files:
    n = f.get("fileName", "")
    if n.startswith("lik/") and (n.endswith(".npz") or n.endswith(".json")):
        get(f["url"], os.path.join(OUT, os.path.basename(n)), auth=False); print("got", n)
