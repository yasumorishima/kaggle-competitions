"""Build a Kaggle Benchmarks screening task from a list of items (id, prompt, gold, PIL image).
Images are embedded as base64 PNG so the task needs no extra packages."""
import base64, io, json


def png(im, colors=128):
    buf = io.BytesIO(); im.convert("P", palette=1, colors=colors).save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


TEMPLATE = '''# %%
import json
import kaggle_benchmarks as kbench
from kaggle_benchmarks.content_types import images

ITEMS = json.loads(r"""__ITEMS__""")
N = __N__
# temperature 1.0 and a new seed per draw (the competition scores at temperature 1.0); the token cap keeps the quota reservation small
EXTRA = __EXTRA__


@kbench.task(name="__SLUG__", description="__DESC__")
def __FUNC__(llm) -> dict:
    out = {}
    for name, it in ITEMS.items():
        ans = []
        for k in range(N):
            try:
                with kbench.chats.new(f"{name}-{k}"):
                    ans.append(str(llm.prompt(it["prompt"], image=images.from_base64(it["png"], format="png"), temperature=1.0, seed=k, **EXTRA)))
            except Exception as e:
                ans.append("ERR " + repr(e)[:200])
        out[name] = {"gold": it["gold"], "answers": ans}
    print("RESULT_JSON " + json.dumps(out))
    return out


__FUNC__.run(kbench.llm)
'''


def build(slug, desc, items, n, path, max_tokens=None):
    d = {i["id"]: {"prompt": i["prompt"], "gold": str(i["gold"]), "png": png(i["image"])} for i in items}
    src = TEMPLATE.replace("__ITEMS__", json.dumps(d)).replace("__N__", str(n)).replace("__EXTRA__", repr({"extra_api_params": {"max_tokens": max_tokens}} if max_tokens else {})).replace("__SLUG__", slug).replace("__DESC__", desc).replace("__FUNC__", slug.replace("-", "_"))
    compile(src, slug, "exec")
    open(path, "w").write(src)
    json.dump({k: {"prompt": v["prompt"], "gold": v["gold"]} for k, v in d.items()}, open(path.replace(".py", ".items.json"), "w"), indent=1)
    return len(src)
