# NEW: verify ACR candidates survived final fusion
_a=json.loads(Path('/kaggle/working/acr_audit.json').read_text())
_f=pd.read_csv('/kaggle/working/submission.csv',dtype=str,keep_default_na=False).set_index('molecule_id').smiles
_r=[]
for _c in _a['changes']:
    _l=_f.loc[_c['molecule_id']].split(';')
    _r.append(dict(molecule_id=_c['molecule_id'], final_rank=_l.index(_c['smiles'])+1 if _c['smiles'] in _l else None))
_a['final_ranks']=_r
Path('/kaggle/working/acr_audit.json').write_text(json.dumps(_a,indent=2))
print('[ACR final] inserted=',len(_r),'survived=',sum(x['final_rank'] is not None for x in _r),'top5=',sum(x['final_rank'] is not None and x['final_rank']<=5 for x in _r))
