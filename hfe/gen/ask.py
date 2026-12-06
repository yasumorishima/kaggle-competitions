"""Ask Kaggle Model Proxy models a set of image tasks several times each and log the answers.
The token is read from a file outside the repo (HFE_TOKEN_FILE); nothing secret is stored here."""
import base64, concurrent.futures as cf, io, json, os, sys, time, urllib.request

TOK = json.load(open(os.environ["HFE_TOKEN_FILE"]))
URL = TOK["baseUri"].rstrip("/") + "/openapi/chat/completions"


def b64(im):
    b = io.BytesIO(); im.save(b, "PNG"); return base64.b64encode(b.getvalue()).decode()


def call(model, prompt, im=None, max_tokens=6000, timeout=300):
    content = [{"type": "text", "text": prompt}]
    if im is not None:
        content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64(im)}})
    body = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Authorization": "Bearer " + TOK["token"], "Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = json.load(r)
            c = d.get("usage", {}).get("cost", {})
            cost = (c.get("input_tokens_cost_nanodollars", 0) + c.get("output_tokens_cost_nanodollars", 0)) / 1e9
            return (d["choices"][0]["message"].get("content") or "").strip(), cost
        except Exception as e:  # noqa
            err = f"ERR {type(e).__name__}: {str(e)[:200]}"
            if hasattr(e, "read"):
                try: err += " " + e.read().decode()[:300]
                except Exception: pass
            time.sleep(3 * (attempt + 1))
    return err, 0.0


def run(tasks, models, n, out, workers=12):
    """tasks: list of dict(id, prompt, image, gold, ok=callable(answer)->bool)."""
    jobs = [(t, m, k) for t in tasks for m in models for k in range(n)]
    rows, total = [], 0.0
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(call, m, t["prompt"], t.get("image")): (t, m, k) for t, m, k in jobs}
        for f in cf.as_completed(futs):
            t, m, k = futs[f]; ans, cost = f.result(); total += cost
            rows.append({"task": t["id"], "model": m, "draw": k, "answer": ans, "gold": str(t["gold"]), "ok": bool(t["ok"](ans)) if not ans.startswith("ERR") else None, "cost": cost})
    json.dump(rows, open(out, "w"), indent=1, ensure_ascii=False)
    print(f"cost ${total:.3f}  calls {len(rows)}")
    for t in tasks:
        print(f"== {t['id']}  gold={t['gold']}")
        for m in models:
            r = [x for x in rows if x["task"] == t["id"] and x["model"] == m]
            okc = sum(1 for x in r if x["ok"]); err = sum(1 for x in r if x["ok"] is None)
            print(f"   {m:38s} {okc}/{len(r)-err} ok" + (f" ({err} err)" if err else "") + "  | " + " || ".join(x["answer"].replace("\n", " ")[-70:] for x in r))
    return rows
