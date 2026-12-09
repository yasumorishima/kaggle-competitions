"""Assemble a QCC submission from public kernel outputs (by sha256) plus our edits.

usage: python build.py recipe.json <dir with downloaded kernel outputs> <out dir>
needs kickmix on sys.path when the recipe has edits (KICKMIX env var: the folder holding kickmix.so).

recipe keys:
  members  {path in the submission: sha256}  every file must be found by its sha256
           (11-30) or "name:<source dir prefix>": the file of that path in the named source's output (zip member or
           file), for public notebooks that build their circuits at run time; its sha256 is printed and recorded
  edits    {path: {"base": sha256, "replace": [[old, new], ...], "sha256": result sha256}}
           text edits on the kmx form of the base circuit; each old must occur exactly once
  own      (12-10) {repo path (relative to the repo root) of our own file: sha256}; indexed like a downloaded file, so
           members can name it by its sha256 (our own circuits, e.g. a re-synthesised loader)
  npz_patch (12-10) {path: {"base": sha256, "patch": repo path of an .npz with the arrays to replace, "sha256": result}}
           the base npz with those arrays replaced (np.savez, uncompressed; checked against the result sha256)
"""
import hashlib, io, json, os, shutil, sys, zipfile

def sha(b): return hashlib.sha256(b).hexdigest()

NAMES = {}   # (top dir under root, path in the submission) -> sha256

def index(root):
    """sha256 -> bytes source for every file under root, and inside every zip under root"""
    idx = {}
    for d, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(d, f)
            if f.endswith('.zip'):
                with zipfile.ZipFile(p) as z:
                    for n in z.namelist():
                        if n.endswith('/'): continue
                        h = hashlib.sha256()
                        with z.open(n) as fh:
                            for ch in iter(lambda: fh.read(1 << 24), b''): h.update(ch)
                        idx.setdefault(h.hexdigest(), ('zip', p, n))
                        NAMES.setdefault((os.path.relpath(p, root).split(os.sep)[0], n), h.hexdigest())
            else:
                h = hashlib.sha256()
                with open(p, 'rb') as fh:
                    for ch in iter(lambda: fh.read(1 << 24), b''): h.update(ch)
                idx.setdefault(h.hexdigest(), ('file', p, None))
                _rel = os.path.relpath(p, root).split(os.sep)
                if len(_rel) > 1: NAMES.setdefault((_rel[0], 'F:' + '/'.join(_rel[1:])), h.hexdigest())
    return idx

def read(src):
    kind, p, n = src
    if kind == 'bytes': return p
    if kind == 'file': return open(p, 'rb').read()
    with zipfile.ZipFile(p) as z: return z.read(n)

def main():
    rec = json.load(open(sys.argv[1])); root, out = sys.argv[2], sys.argv[3]
    idx = index(root)
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    for rp, h in rec.get('own', {}).items():
        p = os.path.join(repo, rp); assert sha(open(p, 'rb').read()) == h, f'own file {rp}: sha256 mismatch'
        idx.setdefault(h, ('file', p, None)); print(f'own      {rp:40s} {h[:8]}')
    os.makedirs(out, exist_ok=True)
    for path, e in rec.get('npz_patch', {}).items():
        import numpy as np
        assert e['base'] in idx, f'npz_patch base {path}: not found'
        B = dict(np.load(io.BytesIO(read(idx[e['base']]))))
        Pt = np.load(os.path.join(repo, e['patch']))
        for k in Pt.files:
            assert k in B and B[k].shape == Pt[k].shape and B[k].dtype == Pt[k].dtype, f'npz_patch {path}: array {k}'
            B[k] = Pt[k]
        buf = io.BytesIO(); np.savez(buf, **B); data = buf.getvalue()
        assert sha(data) == e['sha256'], f'npz_patch {path}: sha256 {sha(data)} != {e["sha256"]}'
        idx[e['sha256']] = ('bytes', data, None); print(f'patched  {path:28s} {e["sha256"][:8]}  arrays {Pt.files}')
    for path, h in list(rec['members'].items()):
        if h.startswith('name:'):
            cands = [c.replace('/', '_') for c in h[5:].split('|')]   # first source whose output holds the path
            src = next((c for c in cands if any(t == c for (t, _n) in NAMES)), cands[0])
            hit = sorted(v for (top, n), v in NAMES.items() if top == src and (n == path or n.endswith('/' + path)))   # zip members first
            if not hit:
                hit = sorted(v for (top, n), v in NAMES.items() if top == src and (n == 'F:' + path or n.endswith('/' + path)))
            assert len(set(hit)) == 1, f'{path}: {len(set(hit))} files by name in {src}; names there: ' + repr(sorted({n for (t, n) in NAMES if t == src})[:60]) + ' tops: ' + repr(sorted({t for (t, n) in NAMES}))
            rec['members'][path] = hit[0]; print(f'by name  {path:28s} {hit[0]}  from {src}')
    edits = rec.get('edits', {})
    for path, e in edits.items():   # (11-30) base picked by name; result sha256 '*' = recorded after the edit
        if e['base'].startswith('name:'):
            cands = [c.replace('/', '_') for c in e['base'][5:].split('|')]
            src = next((c for c in cands if any(t == c for (t, _n) in NAMES)), cands[0])
            hit = sorted({v for (t, n), v in NAMES.items() if t == src and (n == path or n.endswith('/' + path))})
            assert len(hit) == 1, f'edit base {path}: {len(hit)} by name in {src}'
            e['base'] = hit[0]; print(f'edit base {path:24s} {hit[0]}  from {src}')
        if e['sha256'] == '*':
            rec['members'][path] = e['sha256'] = '*' + path
    need = set(rec['members'].values()) | {e['base'] for e in edits.values()}
    miss = [h for h in need if h not in idx and h not in {e['sha256'] for e in edits.values()}]
    assert not miss, f'not found by sha256: {miss}'
    for path, h in rec['members'].items():
        dst = os.path.join(out, path); os.makedirs(os.path.dirname(dst) or '.', exist_ok=True)
        if path in edits:
            e = edits[path]; assert e['sha256'] == h
            if h in idx:
                data = read(idx[h])
            else:
                sys.path.insert(0, os.environ['KICKMIX']); import kickmix as km
                tmp = os.path.join(out, '_base.kmb'); open(tmp, 'wb').write(read(idx[e['base']]))
                c = km.Circuit.from_file(tmp, 'kmb'); os.remove(tmp)
                buf = io.BytesIO(); c.to_file(buf, format='kmx'); del c
                txt = buf.getvalue(); del buf
                for old, new in e['replace']:
                    o, n = ('\n' + old + '\n').encode(), ('\n' + new + '\n').encode()
                    assert txt.count(o) == 1, f'edit must match once: {old!r} ({txt.count(o)})'
                    txt = txt.replace(o, n, 1)
                tmp = os.path.join(out, '_edit.kmx'); open(tmp, 'wb').write(txt); del txt
                c = km.Circuit.from_file(tmp, 'kmx'); os.remove(tmp)
                buf = io.BytesIO(); c.to_file(buf, format='kmb'); data = buf.getvalue(); del c, buf
        else:
            data = read(idx[h])
        if h.startswith('*'): h = sha(data); print(f'edited   {path:28s} {h}')
        assert sha(data) == h, f'{path}: sha256 {sha(data)} != {h}'
        open(dst, 'wb').write(data); print(f'{path:28s} {h[:8]}  {len(data):>11,} bytes')
    zp = os.path.join(out, 'submission.zip')
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in sorted(rec['members']): z.write(os.path.join(out, path), path)
    print('wrote', zp, os.path.getsize(zp))

if __name__ == '__main__':
    main()
