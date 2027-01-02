# (01-02, user approved) Measurement version: the registry rows (STUDYTYPE=2) get one constant value, so their stratum C is
# exactly 0.5 (ties count 0.5) and the displayed public score s gives the trial-stratum C of coxKRLS3 as 2*s - 0.5.
# The trial rows keep the coxKRLS3 predictions unchanged. Own code.
st = te_base.set_index('USUBJID').reindex(sub['USUBJID'])['STUDYTYPE'].values
assert np.isin(st, [1, 2]).all()
sub.loc[st == 2, 'prediction'] = 0.0
sub.to_csv('submission.csv', index=False)
print('probe: registry rows constant', int((st == 2).sum()), 'trial rows kept', int((st == 1).sum()), flush=True)
