"""Push and run Kaggle Benchmarks tasks over the REST API (same calls as `kaggle benchmarks tasks ...`).
Credentials are added by the session's network proxy; nothing secret is stored here."""
import json, subprocess, sys, time

B = "https://www.kaggle.com/api/v1/benchmarks.BenchmarkTasksApiService/"


def rpc(method, body, out=None):
    import tempfile
    tf = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False); json.dump(body, tf); tf.close()
    cmd = ["curl", "-sS", "-m", "180", "-u", ":", "-X", "POST", "-H", "Content-Type: application/json", "--data-binary", "@" + tf.name, B + method]
    if out:
        cmd += ["-L", "-o", out, "-w", "%{http_code}"]
    r = subprocess.run(cmd, capture_output=True, text=True).stdout
    if out:
        return r
    try:
        return json.loads(r)
    except Exception:
        return {"raw": r[:500]}


def push(slug, pyfile):
    src = open(pyfile).read()
    nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src}],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
    return rpc("CreateBenchmarkTask", {"slug": slug, "text": json.dumps(nb)})


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "push":
        print(json.dumps(push(a[1], a[2]))[:1500])
    elif a[0] == "get":
        print(json.dumps(rpc("GetBenchmarkTask", {"slug": {"taskSlug": a[1]}}))[:3000])
    elif a[0] == "run":
        print(json.dumps(rpc("BatchScheduleBenchmarkTaskRuns", {"taskSlugs": [{"taskSlug": a[1]}], "modelVersionSlugs": a[2].split(",")}))[:2000])
    elif a[0] == "runs":
        print(json.dumps(rpc("ListBenchmarkTaskRuns", {"taskSlugs": [{"taskSlug": a[1]}]}), indent=1)[:6000])
    elif a[0] == "call":
        print(json.dumps(rpc(a[1], json.loads(a[2])), indent=1)[:6000])
