import os,sys; sys.path.insert(0, os.path.dirname(__file__)); from cur import *
p = CUR.argmax(1); print("cur bacc", round(ba(p),4))
C = np.zeros((K,K),int)
for a,b in zip(y,p): C[a,b]+=1
short=[c.replace('claude-','c-').replace('gemini-','gm-').replace('gpt-','g-').replace('-preview','') for c in cls]
print("recall / top confusions (true -> pred:count)")
for k in range(K):
    row=[(C[k,j],short[j]) for j in range(K) if j!=k and C[k,j]>0]; row.sort(reverse=True)
    print(f"{short[k]:16s} {C[k,k]/C[k].sum():.3f} pred-as-this {C[:,k].sum():4d}  ", row[:4])
loss = (1 - np.diag(C)/C.sum(1))/K
print("bacc loss per class (sum = 1-bacc):", {short[k]: round(loss[k],3) for k in np.argsort(-loss)})
fam_of={c:f for f,cs in FE.FAMILIES.items() for c in cs}; print(FE.FAMILIES)
