# ==== ours (yasunorim): at most 25 answers per molecule ====
# The MultiCE Stage-1 expansion (public) appends up to 15 pool structures after rank 25 and the B-suite cuts every list back
# to 25. If the B-suite did not run (its own fallback), the lists would stay longer than 25; this cell cuts only those rows
# (first occurrence of each SMILES, order kept) and leaves every other row byte for byte. Any error keeps the file.
try:
    import os as _t_os
    import pandas as _t_pd
    _t_p = '/kaggle/working/submission.csv'
    _t_d = _t_pd.read_csv(_t_p, dtype=str, keep_default_na=False)
    _t_c = 'smiles' if 'smiles' in _t_d.columns else 'predicted_smiles'
    _t_out, _t_n = [], 0
    for _t_v in _t_d[_t_c]:
        _t_sep = ';' if ';' in _t_v else ' '
        _t_l = [x for x in _t_v.split(_t_sep) if x]
        if len(_t_l) > 25:
            _t_n += 1
            _t_v = _t_sep.join(list(dict.fromkeys(_t_l))[:25])
        _t_out.append(_t_v)
    if _t_n:
        _t_d[_t_c] = _t_out
        _t_d.to_csv(_t_p + '.trim_tmp', index=False)
        _t_os.replace(_t_p + '.trim_tmp', _t_p)
    print('TRIM25 rows cut', _t_n, 'of', len(_t_d), flush=True)
except Exception as _t_e:
    print('TRIM25 FAILED -> submission as is', repr(_t_e), flush=True)
