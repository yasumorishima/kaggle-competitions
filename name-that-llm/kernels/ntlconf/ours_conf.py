# ours (yasunorim): pure helpers for the ntl-conf hold-out kernel (no I/O, no Kaggle paths) - unit-tested locally
import numpy as np
import pandas as pd


def group_split(df, k, fold, seed=0, group_col='prompt_id', label_col='model'):
    """Assign whole groups to k folds, balancing per-class counts; return the sorted group ids of `fold`.
    Greedy: groups in a seeded random order (largest first), each to the fold whose class-count vector stays
    closest to an even share (min squared load after adding it)."""
    assert 1 < k and 0 <= fold < k
    groups = pd.unique(df[group_col])
    rng = np.random.default_rng(seed)
    groups = groups[rng.permutation(len(groups))]
    classes = sorted(df[label_col].unique())
    C = pd.crosstab(df[group_col], df[label_col]).reindex(index=groups, columns=classes, fill_value=0).to_numpy(np.float64)
    order = np.argsort(-C.sum(1), kind='stable')
    load = np.zeros((k, len(classes)))
    where = np.empty(len(groups), int)
    for gi in order:
        cost = ((load + C[gi]) ** 2).sum(1) + 1e-9 * np.arange(k)
        f = int(np.argmin(cost))
        load[f] += C[gi]
        where[gi] = f
    return sorted(groups[where == fold].tolist())


def hold_frames(train, k, fold, seed=0, keep_frac=1.0):
    """-> (fit_train, holdout). Every row of a held-out prompt leaves fit_train, even when keep_frac < 1 drops it
    from the hold-out (so no held-out prompt is ever seen by a fitted part)."""
    held = set(group_split(train, k, fold, seed))
    m = train.prompt_id.isin(held).to_numpy()
    fit, hold = train[~m].reset_index(drop=True), train[m]
    if keep_frac < 1.0:
        rng = np.random.default_rng(seed + 1)
        keep = []
        for _, g in hold.groupby('prompt_id', sort=True):
            n = max(1, int(round(keep_frac * len(g))))
            keep.extend(g.index[np.sort(rng.choice(len(g), n, replace=False))].tolist())
        hold = hold.loc[keep]
    hold = hold.reset_index(drop=True)
    assert not set(fit.prompt_id) & set(hold.prompt_id) and not set(fit.id) & set(hold.id)
    return fit, hold


def balanced_accuracy(y, p, labels):
    """Mean recall over the classes present in y (sklearn's definition)."""
    y, p = np.asarray(y), np.asarray(p)
    rec = [float((p[y == c] == c).mean()) for c in labels if (y == c).any()]
    return float(np.mean(rec)) if rec else float('nan')


def confusion(y, p, labels):
    cm = pd.crosstab(pd.Categorical(y, categories=labels), pd.Categorical(p, categories=labels), dropna=False)
    cm.index.name, cm.columns.name = 'true', 'pred'
    return cm.reindex(index=labels, columns=labels, fill_value=0).astype(int)


def per_class(cm):
    n = cm.sum(1)
    npred = cm.sum(0)
    d = pd.Series(np.diag(cm.to_numpy()), index=cm.index)
    return pd.DataFrame({'n': n, 'n_pred': npred, 'correct': d,
                         'recall': (d / n.where(n > 0)).round(4),
                         'precision': (d / npred.where(npred > 0)).round(4)})


def top_pairs(cm, k=20):
    """The k most frequent ordered (true, pred) off-diagonal pairs, with the share of the true class."""
    rows = []
    for t in cm.index:
        for q in cm.columns:
            if t != q and cm.loc[t, q] > 0:
                rows.append((t, q, int(cm.loc[t, q])))
    out = pd.DataFrame(rows, columns=['true', 'pred', 'count'])
    if out.empty:
        return out.assign(share_of_true=[], family_same=[])
    n = cm.sum(1)
    out['share_of_true'] = (out['count'] / out['true'].map(n)).round(4)
    fam = lambda s: s.split('-')[0]
    out['family_same'] = [fam(a) == fam(b) for a, b in zip(out['true'], out['pred'])]
    return out.sort_values(['count', 'true', 'pred'], ascending=[False, True, True]).head(k).reset_index(drop=True)


def group_boot(y, preds, groups, labels, reps=1000, seed=7):
    """95% prompt-bootstrap intervals of the balanced accuracy of each prediction column in `preds` (dict name ->
    array) and of each column minus the first one (paired: same resampled prompts)."""
    y, groups = np.asarray(y), np.asarray(groups)
    names = list(preds)
    P = {k: np.asarray(v) for k, v in preds.items()}
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    rng = np.random.default_rng(seed)
    S = np.zeros((reps, len(names)))
    for r in range(reps):
        rows = np.concatenate([idx[g] for g in rng.choice(ug, len(ug), replace=True)])
        S[r] = [balanced_accuracy(y[rows], P[k][rows], labels) for k in names]
    out = {}
    for j, k in enumerate(names):
        out[k] = (float(np.percentile(S[:, j], 2.5)), float(np.percentile(S[:, j], 97.5)))
        if j:
            d = S[:, j] - S[:, 0]
            out[f'{k} - {names[0]}'] = (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))
    return out


def baselines(y, labels, seed=20261207, reps=500):
    """Balanced accuracy of a constant majority-class guess and of uniform random guesses (mean of reps)."""
    y = np.asarray(y)
    vc = pd.Series(y).value_counts()
    maj = balanced_accuracy(y, np.full(len(y), vc.index[0], dtype=object), labels)
    rng = np.random.default_rng(seed)
    lab = np.asarray(labels, dtype=object)
    rnd = float(np.mean([balanced_accuracy(y, lab[rng.integers(0, len(lab), len(y))], labels) for _ in range(reps)]))
    return maj, rnd
