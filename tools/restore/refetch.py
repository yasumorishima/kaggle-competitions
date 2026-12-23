# After a new cloud container: fetch the competition data, the Open Pool v19 and our kernel outputs again (Novartis, NTL).
#   python3 -I refetch.py SCRATCHPAD     then:  bash ntl_oof_base.sh SCRATCHPAD
# Kaggle authentication comes from the environment network secret for www.kaggle.com; no token is read here. 429 answers are waited out.
import os,sys,time,urllib.request,urllib.error,json
S=sys.argv[1]; A='https://www.kaggle.com/api/v1/'
for d in ('novartis/dl','ntl/train','ntl/pool_v19'): os.makedirs(f'{S}/data/{d}',exist_ok=True)
def get(u,dest,tries=60):
    if os.path.exists(dest) and os.path.getsize(dest): return True
    for i in range(tries):
        try:
            with urllib.request.urlopen(A+u if not u.startswith('http') else u,timeout=600) as r, open(dest+'.part','wb') as f:
                while (b:=r.read(1<<20)): f.write(b)
            os.replace(dest+'.part',dest); print(time.strftime('%H:%M'),'ok',os.path.basename(dest),os.path.getsize(dest),flush=True); return True
        except urllib.error.HTTPError as e:
            if e.code!=429: print(time.strftime('%H:%M'),e.code,u[:90],flush=True); return False
            time.sleep(max(45,int(e.headers.get('Retry-After') or 0)))
        except Exception as e: print(time.strftime('%H:%M'),type(e).__name__,u[:80],flush=True); time.sleep(45)
    print('gave up',u[:90],flush=True); return False
get('kernels/status?userName=yasunorim&kernelSlug=ntl13-tpu',S+'/data/ntl/tpu_status.json')
get('competitions/data/download-all/novartis-breastcancer',S+'/data/novartis/dl/all.zip')
get('competitions/data/download-all/name-that-llm',S+'/data/ntl/train/all.zip')
get('datasets/download/yasunorim/ntl-pool-v19',S+'/data/ntl/pool_v19/pool.zip')
KEEP=('.npy','.npz','.json','.csv')
for k in ('ntl9-qlr','ntl-qlr4-train','ntl-qlr-train','ntl12-flash-train','ntl12-glm53-train'):
    d=f'{S}/data/ntl/{k}'; os.makedirs(d,exist_ok=True)
    if not get(f'kernels/output?userName=yasunorim&kernelSlug={k}',d+'/_list.json'): continue
    for f in json.load(open(d+'/_list.json')).get('files',[]):
        n=f.get('fileName',''); u=f.get('url','')
        if n.endswith(KEEP) and '..' not in n and u:
            p=os.path.join(d,n); os.makedirs(os.path.dirname(p),exist_ok=True); get(u,p)
    time.sleep(10)
import zipfile
for a,b in (('novartis/dl/all.zip','novartis/raw/x'),('ntl/train/all.zip','ntl/train/x'),('ntl/pool_v19/pool.zip','ntl/pool_v19')):
    z=zipfile.ZipFile(f'{S}/data/{a}'); assert all(not n.startswith('/') and '..' not in n for n in z.namelist()); os.makedirs(f'{S}/data/{b}',exist_ok=True); z.extractall(f'{S}/data/{b}')
print('done',flush=True)
