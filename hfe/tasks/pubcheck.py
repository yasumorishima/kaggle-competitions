# %%
# Runs the public HFE split (deepmind/hfe-public, CC-BY-4.0, attached as a Kaggle dataset) on the model
# under test, to see which kinds of task the current models still get wrong. Nothing is redistributed.
import glob, json, os
import kaggle_benchmarks as kbench
from kaggle_benchmarks.content_types import images

N = 2


@kbench.task(name="hfe-pubcheck", description="Public HFE split, 2 draws per prompt, answers recorded for offline grading.")
def hfe_pubcheck(llm) -> dict:
    f = glob.glob("/kaggle/input/**/hfe_public_112.jsonl", recursive=True)
    if not f:
        print("INPUT_TREE", [p for p in glob.glob("/kaggle/input/**", recursive=True)][:40])
        return {"error": "dataset not found"}
    root = os.path.dirname(f[0])
    rows = [json.loads(l) for l in open(f[0]) if l.strip()]
    out = {}
    for r in rows:
        paths = r["image_paths"]
        if isinstance(paths, str):
            paths = json.loads(paths.replace("'", '"')) if paths.strip().startswith("[") else [paths]
        ans = []
        for k in range(N):
            try:
                with kbench.chats.new(f"{r['uuid']}-{k}"):
                    if not paths:
                        a = llm.prompt(r["prompt"])
                    else:
                        for p in paths[:-1]:
                            kbench.user.send(images.from_path(os.path.join(root, p)))
                        a = llm.prompt(r["prompt"], image=images.from_path(os.path.join(root, paths[-1])))
                ans.append(str(a))
            except Exception as e:
                ans.append("ERR " + repr(e)[:300])
        out[r["uuid"]] = {"gold": r["gold_answer"], "answers": ans, "family": r["family_id"], "category": r["category"], "seed": r["is_seed"]}
    print("RESULT_JSON " + json.dumps(out))
    return out


hfe_pubcheck.run(kbench.llm)
