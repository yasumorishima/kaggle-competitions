"""Automatic submission of a version promoted by the automatic local validation (own code).

A submission is made ONLY when data/cv/auto/best.json names a new reference: its last history entry (run, new) was
put there by src/autocv.py (obs gain beyond the noise width, P12 not a loss, no alarm; an Optuna version also confirmed
on the held-out third) and that promotion has not been submitted yet. No promotion -> nothing is submitted. A version
is never resubmitted (no seed variants, no repeats), and at most one automatic submission is made per UTC day.

The kernel is built from the promoted recipe on the coxN base, which is the final-candidate line:
  own members of the recipe (autocv.fit_predict: Cox / Weibull / GBDT / forest, rank average) + TAB_W x TabPFN v2
  (tabmember.tab_risk, own pseudo-value target), on nvlib_n.py (no meaning given to masked columns, forum t771591).
The recipe of coxDE gives exactly coxN. Recipes that need component J or M (`extra`) are refused: those parts were
removed on 12-27 because they used a guessed meaning of masked columns (nvlib.py is now the same library as nvlib_n.py).

usage:
  python3 -I autosub.py plan <out_dir> [--mode dry|live] [--force NAME] [--subs submissions.csv] [--today YYYY-MM-DD]
      writes <out_dir>/plan.json and, when there is something to build, <out_dir>/kernel/{main.py,kernel-metadata.json}
      --force NAME builds the kernel of a named candidate (dry mode only: a test of the builder, never submitted)
      --subs  the Kaggle submissions list (CSV from `kaggle competitions submissions -v`) to count today's submissions
  python3 -I autosub.py record <plan.json> <status> [kernel_version] [submission_ref] [note]
      appends one row to data/autosub/submissions.tsv
  python3 -I autosub.py scores <submissions.csv>
      fills status / public score of recorded submissions from the Kaggle list (matched by ref, then by the memo tag)
"""
import sys, os, json, csv, re, time

HERE = os.path.dirname(os.path.abspath(__file__))
NV = os.path.dirname(HERE)
BEST = os.path.join(NV, 'data', 'cv', 'auto', 'best.json')
LEDGER = os.path.join(NV, 'data', 'cv', 'auto', 'ledger.tsv')
CANDS = os.path.join(NV, 'autocv', 'candidates.json')
LOG = os.path.join(NV, 'data', 'autosub', 'submissions.tsv')
COLS = ['date', 'key', 'name', 'kernel', 'version', 'ref', 'status', 'public', 'memo']
OWNER = 'yasunorim'
TAB_W = 2.0
DAILY_KAGGLE = 3
DONE = ('SUBMITTED', 'COMPLETE', 'PENDING', 'ERROR', 'KERNEL_ERROR')   # never tried again for the same promotion
# other statuses (retry, submit_failed) leave the promotion open: the next run tries again (never a second accepted one)
is_done = lambda st: str(st).upper().replace('SUBMISSIONSTATUS.', '') in DONE


def read_log():
    if not os.path.exists(LOG):
        return []
    with open(LOG, encoding='utf-8') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def write_log(rows):
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, COLS, delimiter='\t', extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in COLS})


def slug(name):
    s = re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-')
    return f'novartis-auto-{s}'[:50].rstrip('-')


def ledger_row(run, name):
    if not os.path.exists(LEDGER):
        return {}
    with open(LEDGER, encoding='utf-8') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            if r['run'] == run and r['version'] == name:
                return r
    return {}


def kaggle_today(subs, today):
    """number of submissions (any, manual included) dated today in the Kaggle list; None if the list is not given."""
    if not subs or not os.path.exists(subs):
        return None
    n = 0
    with open(subs, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            d = r.get('date') or r.get('Date') or ''
            n += str(d).startswith(today)
    return n


def build_kernel(name, rec, out):
    """main.py = nvlib_n.py + tabmember.py (library part) + the recipe part of autocv.py + a driver."""
    src = lambda f: open(os.path.join(HERE, f), encoding='utf-8').read()
    tab = src('tabmember.py').split("\nif __name__ == '__main__':")[0]
    ac = src('autocv.py')
    a, b = ac.index('\nAE_PREF = ('), ac.index('\ndef run_cv(')
    core = ac[a:b]
    for k in ('def recipe(', 'def columns(', 'def fit_predict(', 'DEFAULT = dict('):
        assert k in core, f'autocv.py changed: {k} not found'
    rj = json.dumps(rec, sort_keys=True)
    driver = f'''
# ---------------------------------------------------------------- driver (src/autosub.py): promoted version {name}
# Own members of the recipe (autocv.fit_predict) + TAB_W x TabPFN v2 (own pseudo-value target), as coxN.
# Component G = TabPFN v2 ("Built with PriorLabs-TabPFN", Prior Labs License 1.1). If it fails the kernel stops.
import sys, os, json, time, glob, subprocess, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import rankdata
NAME = {name!r}
RECIPE = json.loads({rj!r})
TAB_W = {TAB_W}
USE_TAB = os.environ.get('NV_TAB', '1') != '0'     # NV_TAB=0 only in the dry run on the GitHub runner (no weights there)
if USE_TAB:
    _w = sorted(glob.glob('/kaggle/input/**/tabpfn-2.2.1-*.whl', recursive=True))
    if _w:
        WD = os.path.dirname(_w[0])
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps'] + glob.glob(WD + '/*.whl'), check=True)
    else:
        WD = os.environ['NV_TABPFN']
cands = glob.glob('/kaggle/input/**/train.csv', recursive=True)
ROOT = os.path.dirname(cands[0]) if cands else os.environ.get('NV_ROOT', '.')
print('version', NAME, 'recipe', RECIPE, 'data root', ROOT, flush=True)
r = recipe(RECIPE)
assert not r.get('extra'), 'components J/M are not part of the coxN line'
tr_base, tr_tabs = load_split(ROOT, 'train')
te_base, te_tabs = load_split(ROOT, 'test')
def frame(base, tabs):
    F = build_features(base, tabs)
    if r['feat'] != 'core0':
        F = F.join(partB_features(base, tabs, F.index, late_mode=r['late']))
    return F
Ftr, Fte = frame(tr_base, tr_tabs), frame(te_base, te_tabs)
t = tr_base['PROGRESSDAY'].values.astype(float); e = tr_base['PROGRESS'].values.astype(int)
cols = columns(Ftr, r)
own, = fit_predict(r, Ftr, t, e, [Fte], threads=4)
if len(r['members']) == 1:
    own = rk(own)
pred = np.asarray(own, float)
print('n cols', len(cols), 'members', r['members'], flush=True)
if USE_TAB:
    t0 = time.time()
    tab_te, = tab_risk(Ftr[cols].values, t, e, [Fte.reindex(columns=cols).values], WD)
    assert np.isfinite(tab_te).all() and (len(tab_te) < 3 or np.std(tab_te) > 0)
    print('tabpfn scored', len(tab_te), 'patients in', round(time.time() - t0), 's', flush=True)
    pred = pred + TAB_W * rk(tab_te)
sub = pd.DataFrame({{'USUBJID': Fte.index.values, 'prediction': pred}})
assert len(sub) == len(te_base) and sub['USUBJID'].is_unique and np.isfinite(sub['prediction']).all()
sub.to_csv('submission.csv', index=False)
print(sub.head(), len(sub))
'''
    head = ('# Novartis automatic submission kernel, assembled by src/autosub.py from the repo sources (all own code '
            'except the TabPFN v2 package and weights, used as a component).\nimport sys, os, json, time, hashlib, '
            'warnings, traceback\nimport numpy as np\nimport pandas as pd\nfrom sklearn.model_selection import '
            'StratifiedKFold, train_test_split\nfrom scipy.stats import rankdata, spearmanr\nimport lightgbm as lgb\n')
    os.makedirs(os.path.join(out, 'kernel'), exist_ok=True)
    main = head + src('nvlib_n.py') + '\n' + tab + '\n' + core + '\n' + driver
    compile(main, 'main.py', 'exec')
    open(os.path.join(out, 'kernel', 'main.py'), 'w', encoding='utf-8').write(main)
    meta = dict(id=f'{OWNER}/{slug(name)}', title=slug(name), code_file='main.py', language='python',
                kernel_type='script', is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False,
                dataset_sources=[f'{OWNER}/nv-tabpfn'], competition_sources=['novartis-breastcancer'],
                kernel_sources=[], model_sources=[])
    json.dump(meta, open(os.path.join(out, 'kernel', 'kernel-metadata.json'), 'w'), indent=2)
    return meta['id']


def memo_for(key, name, note, lr):
    f = lambda k: lr.get(k, '?')
    m = (f"auto {name}: autocv promoted it over the reference (run {key.split(':')[0]}). "
         f"Hypothesis: {note or 'recipe change'} lifts the score on the coxN base (own members + TabPFN x{TAB_W:g}). "
         f"d obs {f('d_obs')} [{f('d_obs_lo')},{f('d_obs_hi')}], d P12 {f('d_P12')} [{f('d_P12_lo')},{f('d_P12_hi')}] "
         f"vs {f('ref')}. Own code 100% (component: TabPFN v2 weights; own share about 95%). Built with PriorLabs-TabPFN. [auto {key}]")
    return m.replace('\n', ' ').replace('\t', ' ')[:900]


def plan(out, mode='dry', force=None, subs=None, today=None):
    today = today or time.strftime('%Y-%m-%d', time.gmtime())
    os.makedirs(out, exist_ok=True)
    best = json.load(open(BEST, encoding='utf-8'))
    table = json.load(open(CANDS, encoding='utf-8'))
    cands = {c['name']: c for c in table['candidates']}
    rows = read_log()
    P = dict(action='none', mode=mode, today=today, ref=best.get('ref'))
    def done(reason):
        P['reason'] = reason
        json.dump(P, open(os.path.join(out, 'plan.json'), 'w'), indent=1, ensure_ascii=False)
        print(json.dumps(P, ensure_ascii=False))
        return P
    if force:
        assert mode == 'dry', '--force is a test of the builder: dry mode only'
        key, name, lr = f'force:{force}', force, {}
        L = [x for x in (ledger_row(best.get('last_run', ''), force),) if x]
        lr = L[0] if L else {}
    else:
        h = best.get('history') or []
        if not h:
            return done('no promotion in best.json history: nothing to submit')
        last = h[-1]
        name = last['new']
        if name != best['ref']:
            return done(f'last promotion {name} is not the current reference {best["ref"]}')
        key = f"{last['run']}:{name}"
        if any(x['key'] == key and is_done(x['status']) for x in rows):
            return done(f'promotion {key} already submitted (version unchanged): nothing to submit')
        lr = ledger_row(last['run'], name)
    if name not in cands:
        return done(f'{name} has no recipe in autocv/candidates.json')
    rec = cands[name]['recipe']
    if rec.get('extra'):
        return done(f'{name} needs component J/M (extra={rec["extra"]}): not in the coxN line, refused')
    if not force:
        if any(x['date'] == today and is_done(x['status']) for x in rows):
            return done('one automatic submission per UTC day: already made today')
        n = kaggle_today(subs, today)
        if n is not None and n >= DAILY_KAGGLE:
            return done(f'{n} submissions today on Kaggle (limit {DAILY_KAGGLE}): try on the next run')
    kid = build_kernel(name, rec, out)
    memo = memo_for(key, name, cands[name].get('note', ''), lr)
    P.update(action='submit' if mode == 'live' and not force else 'build', key=key, name=name, kernel=kid,
             recipe=rec, memo=memo)
    open(os.path.join(out, 'memo.txt'), 'w', encoding='utf-8').write(memo + '\n')
    return done('promotion not yet submitted' if not force else 'forced build (dry, never submitted)')


def record(planf, status, version='', ref='', note=''):
    P = json.load(open(planf, encoding='utf-8'))
    rows = read_log()
    rows.append(dict(date=P['today'], key=P.get('key', ''), name=P.get('name', ''), kernel=P.get('kernel', ''),
                     version=version, ref=ref, status=status, public='',
                     memo=(note + ' | ' if note else '') + P.get('memo', '')))
    write_log(rows)


def scores(subs):
    rows = read_log()
    if not rows or not os.path.exists(subs):
        return
    with open(subs, encoding='utf-8') as f:
        K = list(csv.DictReader(f))
    g = lambda r, *ks: next((str(r[k]) for k in ks if k in r and r[k] not in (None, '')), '')
    for x in rows:
        if not is_done(x['status']) or (x['public'] and str(x['status']).upper() != 'PENDING'):
            continue
        for r in K:
            if (x['ref'] and g(r, 'ref') == x['ref']) or (x['key'] and f"[auto {x['key']}]" in g(r, 'description')):
                x['ref'] = x['ref'] or g(r, 'ref')
                st = g(r, 'status').replace('SubmissionStatus.', '')
                x['status'] = st or x['status']
                x['public'] = g(r, 'publicScore', 'public_score')
                break
    write_log(rows)


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'plan':
        o = dict(mode='dry', force=None, subs=None, today=None)
        i = 2
        while i < len(a):
            o[a[i].lstrip('-')] = a[i + 1]; i += 2
        plan(a[1], o['mode'], o['force'] or None, o['subs'], o['today'])
    elif a[0] == 'record':
        record(*a[1:])
    elif a[0] == 'scores':
        scores(a[1])
    else:
        raise SystemExit(__doc__)
