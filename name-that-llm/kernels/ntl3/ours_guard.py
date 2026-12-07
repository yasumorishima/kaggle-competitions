# ==== ours (yasunorim): "V1 guard" for the public 0.730 stack (ntl3) ====
# Why (ntl-conf-1, prompt-grouped hold-out of 900 train rows, full test path): balanced accuracy 0.980 after infer.py,
# 0.950 after the "V1 GLM likelihood (PB115)" stage, 0.954 final. V1 changed 37 labels (3 fixed, 30 broken); 22 moved a
# non-GLM label to glm-5.3 / glm-5.3-flash (19 broken), 10 moved a GLM label out of GLM (7 broken), 2 stayed inside the
# GLM pair. Letting V1 change a label only inside {glm-5.3, glm-5.3-flash} gives 0.980 at the V1 stage offline (biased:
# the pretrained readers saw those rows; the leaderboard decides).
# What: after V1 has written its labels (OUT) and its post-V1 log-probs (--post-logits npz: ids, labels, logits, sel_mask),
# every row whose label V1 changed and whose pre-V1 label (argmax of infer.py's final logits = infer.py's label) and V1
# label are not both GLM gets back its pre-V1 label AND its pre-V1 log-probs (log_softmax of the final logits, exactly
# what V1 itself writes for rows it did not select), and its sel_mask is cleared, so the later APEX V2 cell (which
# asserts argmax(post) == labels and uses post - base as V1's evidence) sees a row V1 never touched.
# Pure numpy / pandas; run_guard() does the file I/O and never leaves a half-written pair of files.
import json
import os
import shutil

import numpy as np

GLM = ('glm-5.3', 'glm-5.3-flash')


def log_softmax(z):
    z = np.asarray(z, np.float64)
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def v1_guard(pre_lp, post_lp, sel_mask, labels, scope='changed'):
    """pre_lp: (n, K) pre-V1 log-probs (log_softmax of infer.py's final logits); post_lp: V1's post log-probs (same
    label order); sel_mask: rows V1 scored. scope 'changed': restore only rows whose argmax V1 changed (out of the GLM
    pair); 'all': also restore V1's probabilities on rows whose label it kept, unless both labels are GLM.
    Returns (new_post, new_sel, info) where info has the masks and counts."""
    pre_lp = np.asarray(pre_lp, np.float64); post_lp = np.asarray(post_lp, np.float64)
    sel_mask = np.asarray(sel_mask, bool); labels = list(labels)
    n, k = pre_lp.shape
    assert post_lp.shape == (n, k) and sel_mask.shape == (n,) and len(labels) == k
    assert np.isfinite(pre_lp).all() and np.isfinite(post_lp).all()
    g = np.array([labels.index(c) for c in GLM])
    pre, v1 = pre_lp.argmax(1), post_lp.argmax(1)
    changed = pre != v1
    both_glm = np.isin(pre, g) & np.isin(v1, g)
    if scope == 'changed':
        restore = changed & ~both_glm
    elif scope == 'all':
        restore = (changed | (sel_mask & ~np.isclose(post_lp, pre_lp, atol=1e-9).all(1))) & ~both_glm
    else:
        raise ValueError(scope)
    new_post = post_lp.copy(); new_post[restore] = pre_lp[restore]
    new_sel = sel_mask.copy(); new_sel[restore] = False
    out = new_post.argmax(1)
    assert (out[restore] == pre[restore]).all() and (out[~restore] == v1[~restore]).all()
    info = dict(rows=int(n), selected=int(sel_mask.sum()), selected_after=int(new_sel.sum()), v1_changed=int(changed.sum()),
                restored=int(restore.sum()), restored_label=int((restore & changed).sum()),
                kept_within_glm=int((changed & both_glm).sum()),
                into_glm=int((changed & ~np.isin(pre, g) & np.isin(v1, g)).sum()),
                out_of_glm=int((changed & np.isin(pre, g) & ~np.isin(v1, g)).sum()), scope=scope)
    return new_post, new_sel, dict(info, restore=restore, changed=changed, pre=pre, v1=v1, out=out)


def audit_line(info, status):
    return (f"[GUARD] V1 status {status}: rows {info.get('rows')}, V1-changed {info.get('v1_changed')}, "
            f"restored {info.get('restored')} (labels {info.get('restored_label')}; into GLM {info.get('into_glm')}, "
            f"out of GLM {info.get('out_of_glm')}), kept (within-GLM) {info.get('kept_within_glm')}, "
            f"selected {info.get('selected')} -> {info.get('selected_after')}, scope {info.get('scope')}")


def run_guard(final_logits, post_path, out_path, report_path, test_csv, scope='changed'):
    """Apply the guard to V1's files in place. Raises on any problem; the caller catches it. The files are replaced only
    after both new versions are written and read back, and put back from a copy if anything fails after that."""
    import pandas as pd
    rep = json.loads(open(report_path).read()) if os.path.isfile(report_path) else {}
    status = rep.get('status', 'no report')
    if status != 'applied':   # V1 fell back: OUT is infer.py's own answer and the post npz is absent or stale
        print(audit_line(dict(rows=None, v1_changed=0, restored=0, restored_label=0, into_glm=0, out_of_glm=0,
                              kept_within_glm=0, selected=0, selected_after=0, scope=scope), status) + ' -> nothing to guard', flush=True)
        return None
    ids = pd.read_csv(test_csv, dtype={'id': str}).id.astype(str).tolist()
    with np.load(final_logits, allow_pickle=False) as f:
        f_ids = f['ids'].astype(str).tolist(); f_lab = f['labels'].astype(str).tolist(); z = np.asarray(f['logits'], np.float64)
    with np.load(post_path, allow_pickle=False) as v:
        v_ids = v['ids'].astype(str).tolist(); v_lab = v['labels'].astype(str).tolist()
        post = np.asarray(v['logits'], np.float64)
        sel = np.asarray(v['sel_mask'], bool) if 'sel_mask' in v.files else ~np.isclose(post, log_softmax(z), atol=1e-5).all(1)
        has_sel = 'sel_mask' in v.files
    assert f_ids == v_ids == ids, 'id order of final logits / post logits / test differs'
    assert f_lab == v_lab and len(f_lab) == 18 and sorted(set(f_lab)) == sorted(f_lab), 'label order differs'
    sub = pd.read_parquet(out_path)
    assert sub.columns.tolist() == ['id', 'model'] and sub.id.astype(str).tolist() == ids, 'OUT ids / columns'
    lab = np.asarray(f_lab)
    assert (sub.model.astype(str).to_numpy() == lab[post.argmax(1)]).all(), 'OUT is not the argmax of the post logits'
    new_post, new_sel, info = v1_guard(log_softmax(z), post, sel, f_lab, scope)
    print(audit_line(info, status), flush=True)
    if info['restored'] == 0:
        return info
    assert info['restored'] <= max(info['v1_changed'], 0) or scope == 'all'
    new_sub = pd.DataFrame({'id': sub.id.values, 'model': lab[info['out']]})
    assert new_sub.model.isin(f_lab).all() and new_sub.id.is_unique and len(new_sub) == len(sub)
    tmp_out, tmp_post = out_path + '.guard.parquet', post_path[:-4] + '.guard.npz'
    bak_out, bak_post = out_path + '.preguard.parquet', post_path[:-4] + '.preguard.npz'
    new_sub.to_parquet(tmp_out, index=False)
    kw = dict(ids=np.asarray(ids, dtype=str), labels=np.asarray(f_lab, dtype=str), logits=new_post.astype(np.float64))
    if has_sel:
        kw['sel_mask'] = new_sel
    np.savez_compressed(tmp_post, **kw)
    chk = pd.read_parquet(tmp_out)
    assert chk.id.astype(str).tolist() == ids and chk.model.tolist() == new_sub.model.tolist()
    with np.load(tmp_post, allow_pickle=False) as c:
        assert np.array_equal(c['logits'], new_post) and (not has_sel or np.array_equal(c['sel_mask'], new_sel))
        assert (lab[c['logits'].argmax(1)] == chk.model.to_numpy()).all()
    shutil.copy2(out_path, bak_out); shutil.copy2(post_path, bak_post)
    try:
        os.replace(tmp_post, post_path)
        os.replace(tmp_out, out_path)
    except BaseException:
        shutil.copy2(bak_post, post_path); shutil.copy2(bak_out, out_path)
        raise
    print(f"[GUARD] wrote {out_path} and {post_path}; V1's originals kept as {bak_out} / {bak_post}", flush=True)
    return info


def self_test(seed=0):
    """Synthetic check of v1_guard (no files): restored rows get the pre label and pre log-probs, within-GLM changes and
    untouched rows keep V1's values."""
    labels = ['claude-fable-5', 'claude-opus-4-8', 'gemini-3.7-flash', 'glm-5.3', 'glm-5.3-flash', 'kimi-k3']
    li = {l: i for i, l in enumerate(labels)}
    rng = np.random.default_rng(seed)
    n = 12
    pre = log_softmax(rng.normal(size=(n, 6)))
    want_pre = ['claude-fable-5', 'glm-5.3', 'glm-5.3', 'kimi-k3', 'glm-5.3-flash', 'gemini-3.7-flash',
                'claude-opus-4-8', 'glm-5.3-flash', 'kimi-k3', 'claude-fable-5', 'glm-5.3', 'gemini-3.7-flash']
    want_v1 = ['glm-5.3', 'kimi-k3', 'glm-5.3-flash', 'kimi-k3', 'glm-5.3', 'glm-5.3-flash',
               'claude-opus-4-8', 'glm-5.3-flash', 'glm-5.3-flash', 'claude-opus-4-8', 'glm-5.3', 'gemini-3.7-flash']
    for i, l in enumerate(want_pre):
        pre[i, li[l]] += 6.0
    pre = log_softmax(pre)
    sel = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0], bool)
    post = pre.copy()
    for i, l in enumerate(want_v1):
        if sel[i]:
            post[i] = pre[i] + rng.normal(scale=.3, size=6); post[i, li[l]] += 12.0
    post = log_softmax(post)
    post[~sel] = pre[~sel]
    # row 9 is not selected but its label differs (cannot happen in V1); make it consistent
    want_v1[9] = want_pre[9]
    assert [labels[j] for j in post.argmax(1)] == want_v1
    new_post, new_sel, info = v1_guard(pre, post, sel, labels)
    exp_restore = np.array([1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0], bool)   # 0: non->GLM, 1: GLM->non, 5: non->GLM, 8: non->GLM
    assert np.array_equal(info['restore'], exp_restore), info['restore']
    assert np.allclose(new_post[exp_restore], pre[exp_restore]) and np.allclose(new_post[~exp_restore], post[~exp_restore])
    assert np.array_equal(new_sel, sel & ~exp_restore)
    assert [labels[j] for j in new_post.argmax(1)] == [p if r else v for p, v, r in zip(want_pre, want_v1, exp_restore)]
    assert (info['v1_changed'], info['restored'], info['kept_within_glm'], info['into_glm'], info['out_of_glm']) == (6, 4, 2, 3, 1)
    # nothing changed -> nothing restored; all within GLM -> nothing restored
    assert v1_guard(pre, pre, sel, labels)[2]['restored'] == 0
    return info
