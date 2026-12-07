# ==== ours (yasunorim, build.py mlib=1): the call block, in place of the public one ====
# z527 has no load_weak_group(); its weak-group helper cell (the same 'restpos' definition, the same input files) defines
# _weak_group(), so the shim below returns the same set STRAT used a cell earlier. The run is fail-closed: any error, or any
# change outside the weak group, puts submission.csv back byte for byte (the commit run raises instead, as the public block does).
# One audit line: weak molecules eligible (a spectrum with one of the ten adducts), matched (a library structure within 10 ppm),
# what the public step did or would do (commit = dry run), lists and rank-1 entries actually changed.
if 'load_weak_group' not in globals():
    def load_weak_group():
        return _weak_group()


def _mlib_audited(work='/kaggle/working'):
    import json as _mj, os as _mo, time as _mt
    import pandas as _mp
    t0 = _mt.time()
    sub_path = _mo.path.join(work, 'submission.csv')
    audit_path = _mo.path.join(work, 'mergedlib_audit.json')
    with open(sub_path, 'rb') as fh:
        pre_bytes = fh.read()

    def restore(why):
        with open(sub_path + '.mlib_restore', 'wb') as fh:
            fh.write(pre_bytes)
        _mo.replace(sub_path + '.mlib_restore', sub_path)
        print(f'[mlib] {why}: submission.csv restored unchanged', flush=True)

    try:
        if _mo.path.exists(audit_path):
            _mo.remove(audit_path)
        pre = _mp.read_csv(sub_path, dtype=str, keep_default_na=False)
        weak = set(load_weak_group())
        run_mergedlib(work)
        post = _mp.read_csv(sub_path, dtype=str, keep_default_na=False)
        assert len(post) == len(pre) and (post.molecule_id.astype(str).values == pre.molecule_id.astype(str).values).all(), 'ids changed'
        changed = [m for m, a, b in zip(pre.molecule_id.astype(str), pre.smiles, post.smiles) if a != b]
        r1 = [m for m, a, b in zip(pre.molecule_id.astype(str), pre.smiles, post.smiles) if a.split(';')[0] != b.split(';')[0]]
        outside = [m for m in changed if m not in weak]
        test = _mp.read_parquet(_mo.path.join(str(COMP), 'test.parquet'), columns=['molecule_id', 'adduct'])
        eligible = set(test.molecule_id[test.adduct.isin(_ML_SHIFT)].astype(str)) & weak & set(pre.molecule_id.astype(str))
        aud = {}
        if _mo.path.exists(audit_path):
            with open(audit_path, encoding='utf-8') as fh:
                aud = _mj.load(fh)
        acts = aud.get('actions', {}) or {}
        print('[mlib-audit]', _mj.dumps(dict(
            status=aud.get('status', 'no audit (session guard or early exit)'), live=bool(globals().get('IS_RERUN')),
            method=aud.get('method'), tau_promote=aud.get('tau_promote'), tau_insert=aud.get('tau_insert'),
            validation=aud.get('validation'), molecules=len(pre), weak=len(weak), eligible=len(eligible),
            matched=int(sum(acts.values())), actions=acts, lists_changed=len(changed), rank1_changed=len(r1),
            changed_outside_weak=len(outside), seconds=round(_mt.time() - t0, 1))), flush=True)
        if outside:
            restore(f'{len(outside)} lists changed outside the weak group')
    except Exception:
        import traceback
        traceback.print_exc()
        if not globals().get('IS_RERUN'):
            raise
        restore('MLIB FAILED')


if MERGEDLIB_ON:
    _mlib_audited()
