    # ours (12-08, drl): DreaMS as a mid-list signal only. Rank 1 is never moved and no new structure enters the list:
    # inside each list, the candidates at ranks 2-25 that the DreaMS pool knows are re-ordered among their own slots by the
    # public v4 score 1/(K + chain rank) + W/(KC + cosine rank); candidates the pool does not know keep their slots.
    _rows_changed = 0; _scored_rows = 0; _hit = 0; _miss = 0; _r2_changed = 0; _moved = 0
    _new = _sub.copy()
    for i in range(len(_new)):
        mol = str(_new.iloc[i]['molecule_id'])
        cands = [c.strip() for c in str(_new.iloc[i]['smiles']).split(';') if c.strip()]
        if len(cands) < 3 or len(set(cands)) != len(cands):
            continue
        _zc = _zmol.get(mol)
        if not (_qidx.get(mol) or []) or _zc is None:
            continue
        rows = [_lookup.get(s) for s in cands]
        _hit += sum(r is not None for r in rows); _miss += sum(r is None for r in rows)
        pos = [k for k in range(1, len(cands)) if rows[k] is not None]
        if len(pos) < 2:
            continue
        _cv = _bnorm(np.asarray(_mv[[rows[k] for k in pos]], dtype=np.float32)) @ _zc / _NB
        _o = np.argsort(-_cv, kind='stable')
        _cr = np.empty(len(pos), dtype=np.float64); _cr[_o] = np.arange(1, len(pos) + 1)
        _sc = [1.0 / (DREAMS_K + (pos[j] + 1)) + DREAMS_W / (DREAMS_KC + _cr[j]) for j in range(len(pos))]
        _perm = sorted(range(len(pos)), key=lambda j: (-_sc[j], j))
        out = list(cands)
        for _slot, _j in zip(pos, _perm):
            out[_slot] = cands[pos[_j]]
        assert out[0] == cands[0] and sorted(out) == sorted(cands) and len(out) == len(cands)
        _scored_rows += 1
        if out != cands:
            _rows_changed += 1; _moved += sum(a != b for a, b in zip(out, cands)); _r2_changed += int(out[1] != cands[1])
            _new.at[i, 'smiles'] = ';'.join(out)
    print(f'[drl] mid-list only: scored_rows={_scored_rows} rows_changed={_rows_changed} rank2_changed={_r2_changed} '
          f'slots_moved={_moved} rank1_changed=0', flush=True)
    assert list(_new['molecule_id']) == list(_sub['molecule_id'])
    assert all(str(a).split(';')[0] == str(b).split(';')[0] for a, b in zip(_new['smiles'], _sub['smiles'])), 'rank 1 moved'
