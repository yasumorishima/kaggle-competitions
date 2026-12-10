import numpy as np, sys, collections
W=16; L=64*W
dz=np.dtype([('op','<i8'),('ln','<i8'),('rank','<i4'),('depth','<i4'),('key','<u8',3),('m','<u8',W)])
dx=np.dtype([('op','<i8'),('grp','<i8'),('rank','<i4'),('cond','<i4'),('key','<u8',2),('m','<u8',W)])
z=np.fromfile(sys.argv[1]+'/ccz.bin',dz); x=np.fromfile(sys.argv[1]+'/ccx.bin',dx)
pc=lambda a: np.unpackbits(a.view(np.uint8),axis=-1).sum(-1)
pz=pc(z['m']); px=pc(x['m'])
print('exec/shot ccz %.2f ccx %.2f total %.2f'%(pz.sum()/L,px.sum()/L,(pz.sum()+px.sum())/L))
print('ccz rank hist',collections.Counter(z['rank'].tolist()))
g=collections.defaultdict(list)
for i,k in enumerate(map(tuple,z['key'].tolist())): g[k].append(i)
sizes=collections.Counter(len(v) for v in g.values()); print('ccz span groups',len(g),'size hist',sorted(sizes.items()))
sav=0; rows=[]
for k,v in g.items():
    if len(v)<2: continue
    xm=np.bitwise_xor.reduce(z['m'][v],axis=0); s=pz[v].sum()-pc(xm)
    sav+=s; rows.append((s/L,len(v),int(z['ln'][v[0]]),int(z['ln'][v[-1]])))
rows.sort(reverse=True); print('CCZ saving/shot %.3f'%(sav/L)); print(rows[:15])
# pairwise overlap stats among same-span groups
gx=collections.defaultdict(list)
for i,gg in enumerate(x['grp'].tolist()): gx[gg].append(i)
savx=0; rx=[]
for k,v in gx.items():
    if len(v)<2: continue
    xm=np.bitwise_xor.reduce(x['m'][v],axis=0); s=px[v].sum()-pc(xm); savx+=s; rx.append((s/L,len(v),int(x['op'][v[0]]),int(x['op'][v[-1]]),int(px[v].sum())))
rx.sort(reverse=True); print('CCX chains>=2',len(rx),'saving/shot %.3f'%(savx/L)); print(rx[:15])
