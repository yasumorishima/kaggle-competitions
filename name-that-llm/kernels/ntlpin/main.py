import hashlib, json
N_V19 = 238750
PREFIX_SHA = '65d649066e098194d88ceb950b983f53e4efa408a68386efa1e0d7f2f3aafafa'   # text/model/flag/prompt_group, row order
_COLS = ["text", "model", "flag_train_prompt_regen", "prompt_group", "max_cos_train", "max_sim_train_prompt",
         "flag_near_train_prompt", "n_words"]
def _ordered_sha(df):
    d = hashlib.sha256()
    for r in zip(df.text.tolist(), df.model.tolist(), df.flag_train_prompt_regen.tolist(), df.prompt_group.tolist()):
        d.update(json.dumps(list(r), ensure_ascii=False, separators=(',', ':')).encode('utf-8')); d.update(b'\n')
    return d.hexdigest()

# ntlpin (yasunorim, 12-18): does a versioned dataset_sources entry attach Open Pool v19 (= dataset version 21)?
import glob, pandas as pd
for f in sorted(glob.glob("/kaggle/input/**/ntl_open_pool.parquet", recursive=True)):
    p = pd.read_parquet(f, columns=_COLS); print(f, len(p), "v19 prefix ok" if _ordered_sha(p.iloc[:N_V19]) == PREFIX_SHA else "prefix differs", flush=True)
