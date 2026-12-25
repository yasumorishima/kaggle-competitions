"""Build main_<seed>.py: one Kaggle CPU script per CV seed that computes the OOF of coxN2's TabPFN RMST member
(tabmember.py variant g) and writes g_<seed>.npz. Used 12-25 to replicate the coxPL paired test on seeds 500-502
(local CPU was ~24 min per fold, Kaggle CPU ~5 min). Not a submission. The repo files are embedded as strings.
usage: python3 build.py <out_dir> 500 501 502"""
import json, os, sys
S = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src')
files = {k: open(os.path.join(S, k)).read() for k in ('nvlib.py', 'autocv.py', 'tabmember.py')}
T = '''# OOF of coxN2's TabPFN RMST member (tabmember.py variant g) for one CV seed, to replicate a paired test on Kaggle CPU.
# Writes g_<seed>.npz. Own code (nvlib.py, autocv.py, tabmember.py from the repo, embedded); TabPFN v2 wheels and weights
# from the private dataset yasunorim/nv-tabpfn (Built with PriorLabs-TabPFN, Prior Labs License 1.1). Not a submission.
import glob, os, subprocess, sys
SEED = "__SEED__"
FILES = ''' + json.dumps(files) + '''
for k, v in FILES.items():
    open(k, 'w').write(v)
w = sorted(glob.glob('/kaggle/input/**/tabpfn-2.2.1-*.whl', recursive=True)); WD = os.path.dirname(w[0])
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps'] + glob.glob(WD + '/*.whl'), check=True)
root = os.path.dirname(glob.glob('/kaggle/input/**/train.csv', recursive=True)[0])
ck = os.path.dirname(glob.glob('/kaggle/input/**/tabpfn-v2-regressor.ckpt', recursive=True)[0])
subprocess.run([sys.executable, 'tabmember.py', root, ck, f'g_{SEED}.npz', SEED, 'g'], check=True, env=dict(os.environ, NV_THREADS='4'))
for k in FILES: os.remove(k)
'''
for sd in sys.argv[2:]:
    open(os.path.join(sys.argv[1], f'main_{sd}.py'), 'w').write(T.replace('__SEED__', sd))
