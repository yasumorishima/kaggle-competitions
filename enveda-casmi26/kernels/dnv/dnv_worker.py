# dnv worker (ours, 12-06): decodes one shard of spectra with aideesis's de novo model, the generation path of
# kernels/e3/ours_dn.py (fp32 encoder, DN_SAMPLES samples, DN_MAX_NEW_TOKENS tokens, best score per InChIKey block),
# on the CPU with a fixed seed. Usage: python dnv_worker.py <job.json>; writes <job.json>.out.json
import json, os, sys, time
from collections import defaultdict

job = json.load(open(sys.argv[1]))
torch_threads = int(job['threads'])
os.environ.setdefault('OMP_NUM_THREADS', str(torch_threads))
import numpy as np
import torch
torch.set_num_threads(torch_threads)
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog('rdApp.*')
from tokenizers import Tokenizer

root = job['root']
sys.path.insert(0, root)
from model_defs import PeakEmbedder, SpectrumEncoder, SmilesDecoder
sys.path.remove(root)

t0 = time.time()
ck = torch.load(os.path.join(root, 'dnv1_best.pt'), map_location='cpu', weights_only=True)
a, vocab, sd = ck['args'], ck['vocab'], ck['model']
dim, heads, layers, ff = int(a['dim']), int(a['heads']), int(a['layers']), int(a['ff'])
tok = Tokenizer.from_file(os.path.join(root, 'bpe.json'))
inv = {v: k for k, v in tok.get_vocab().items()}
pe, enc = PeakEmbedder(dim, 0.1), SpectrumEncoder(dim, heads, layers, ff, 0.1, 'gelu')
dec = SmilesDecoder(dim, vocab, layers, heads, ff, 0.1, 'gelu')
for pre, mod in (('pe.', pe), ('enc.', enc), ('dec.', dec)):
    mod.load_state_dict({k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)})
pe, enc, dec = pe.eval(), enc.eval(), dec.eval()
torch.manual_seed(int(job['seed']))
load_s = time.time() - t0

specs = job['spectra']   # [molecule_id, precursor_mz, mzs, intensities]
rows = []
for mid, pmz, mzs, ints in specs:
    m = np.asarray(mzs, dtype=np.float32); it = np.asarray(ints, dtype=np.float32)
    if len(m) == 0:
        m = np.array([pmz], np.float32); it = np.array([1.], np.float32)
    o = np.argsort(it)[::-1][:191]; m = m[o]; it = it[o]
    it = it / max(float(it.max()), 1e-9)
    rows.append((mid, np.concatenate([[pmz], m]), np.concatenate([[2.0], it])))

best = defaultdict(dict)        # mid -> key -> [score, smiles, count of samples, formula, exact mass]
n_samples = n_valid = done = 0
stop = ''
dec_s = 0.0
BS, NS, MT = int(job['bs']), int(job['samples']), int(job['max_new_tokens'])
with torch.no_grad():
    for s in range(0, len(rows), BS):
        if time.time() > float(job['deadline']):
            stop = 'budget'; break
        chunk = rows[s:s + BS]
        L = max(len(r[1]) for r in chunk)
        mz = torch.zeros(len(chunk), L); iv = torch.zeros(len(chunk), L); mk = torch.zeros(len(chunk), L, dtype=torch.long)
        for i, (_, mm, ii) in enumerate(chunk):
            n = len(mm); mz[i, :n] = torch.as_tensor(mm); iv[i, :n] = torch.as_tensor(ii); mk[i, :n] = 1
        t1 = time.time()
        try:
            h = enc(pe(mz, iv), mk)
            seqs, scores = dec.generate(h, mk, n_samples=NS, max_new_tokens=MT)
        except Exception as e:
            stop = f'decode error {type(e).__name__}: {str(e)[:200]}'; break
        dec_s += time.time() - t1
        scores = scores.float()
        for b in range(seqs.shape[0]):
            mid = chunk[b][0]
            for k in range(seqs.shape[1]):
                n_samples += 1
                ids = [int(t) for t in seqs[b, k, 1:]]
                if 2 in ids:
                    ids = ids[:ids.index(2)]
                smi = ''.join(inv.get(t, '') for t in ids if t not in (0, 1, 2))
                mol = Chem.MolFromSmiles(smi) if smi else None
                if mol is None:
                    continue
                try:
                    key = Chem.MolToInchiKey(mol).split('-')[0]
                except Exception:
                    continue
                if not key:
                    continue
                n_valid += 1
                sc = float(scores[b, k])
                e = best[mid].get(key)
                if e is None:
                    best[mid][key] = [sc, Chem.MolToSmiles(mol), 1, rdMolDescriptors.CalcMolFormula(mol), rdMolDescriptors.CalcExactMolWt(mol)]
                else:
                    e[2] += 1
                    if sc > e[0]:
                        e[0] = sc
        done += len(chunk)
json.dump(dict(shard=job['shard'], spectra=len(rows), done=done, stop=stop or 'complete', samples=n_samples, valid=n_valid,
               load_s=round(load_s, 1), decode_s=round(dec_s, 1), seconds=round(time.time() - t0, 1), best=best),
          open(sys.argv[1] + '.out.json', 'w'))
