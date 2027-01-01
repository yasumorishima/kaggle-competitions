"""Component KRel (01-01): NVIDIA Kumo Relational (pretrained, OpenMDW-1.1) reads the raw per-visit record tables linked to each
patient (VS, ECOG, ECG, QS1, QS2, PriorMED, PriorRAD, PriorSUR) next to the clinical columns, instead of only our aggregates.
Target = pseudo restricted mean (as component KT); risk = - mean of the predicted quantiles. Own wrapper code."""
import numpy as np, pandas as pd

REL = ('VS', 'ECOG', 'ECG', 'QS1', 'QS2', 'PriorMED', 'PriorRAD', 'PriorSUR')


def rel_tables(tb, ids, pid_of):
    """per-visit tables restricted to patients `ids`, with an integer patient key; every other column numeric."""
    import sdm
    out = {'patients': sdm.TableTensor.from_pandas(df=pd.DataFrame({'pid': [pid_of[i] for i in ids], 'one': 1.0}), stypes={'pid': 'id', 'one': 'numerical'}, device='cpu')}
    keep = set(ids)
    for k in REL:
        if k not in tb: continue
        d = tb[k][tb[k]['USUBJID'].isin(keep)].copy()
        if not len(d): d = tb[k].iloc[:0].copy()
        d.insert(0, 'pid', d.pop('USUBJID').map(pid_of).astype('int64'))
        num = [c for c in d.columns if c != 'pid']
        d[num] = d[num].apply(pd.to_numeric, errors='coerce').astype(float)
        st = {'pid': 'id'}; st.update({c: 'numerical' for c in num})
        out[k] = sdm.TableTensor.from_pandas(df=d.reset_index(drop=True), stypes=st, device='cpu')
    return out


def krel_risk(model, ids_tr, Xtr, ttr, etr, ids_q, Xq, tb, q=0.7, n_est=8, seed=0, hops=1):
    import sdm, torch
    from tabmember_shim import pseudo_rmst
    ids = list(ids_tr) + list(ids_q); pid_of = {u: i for i, u in enumerate(ids)}
    y = pseudo_rmst(ttr, etr, float(np.quantile(ttr[etr == 1], q)))
    d = pd.DataFrame(np.vstack([np.asarray(Xtr, float), np.asarray(Xq, float)]), columns=[f'c{j}' for j in range(Xtr.shape[1])])
    d.insert(0, 'pid', np.arange(len(ids), dtype='int64')); d['target'] = np.r_[y, np.zeros(len(ids_q))]
    st = {c: 'numerical' for c in d}; st['pid'] = 'id'
    task = sdm.TableTensor.from_pandas(df=d, stypes=st, device='cpu'); nc = len(ids_tr)
    rels = [dict(left_table=k, left_columns='pid', right_table='patients', right_columns='pid') for k in REL if k in tb]
    link = [dict(task_columns='pid', table='patients', table_columns='pid')]
    ctx = sdm.RelatedTables(tables=rel_tables(tb, list(ids_tr), pid_of), relationships=rels, task_links=link)
    qry = sdm.RelatedTables(tables=rel_tables(tb, list(ids_q), pid_of), relationships=rels, task_links=link)
    torch.manual_seed(seed)
    p = model(x_context=task[:nc].drop_columns('target'), y_context=task[:nc, 'target'], x_query=task[nc:].drop_columns('target'),
              related_context_tables=ctx, related_query_tables=qry, num_hops=hops, num_estimators=n_est)
    return -p.to_pandas().values.astype(float).mean(1)
