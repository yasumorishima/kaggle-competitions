import os, runpy, numpy as np
B = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "base13.py"))
cls,y,g,N,K,ba,boot,halves,fam,S13,P13=[B[k] for k in ("cls","y","g","N","K","ba","boot","halves","fam","S13","P13")]
cl=list(cls); j=cl.index("gemini-3.7-flash")
Fs=fam(S13)
for b in [0,0.25,0.5,0.75,1,1.5,2]:
    T=Fs.copy(); T[:,j]+=b; p=T.argmax(1); print(b, round(ba(p)-ba(P13),4), "rec37",round(np.mean(p[y==j]==j),3), boot(p,P13,B=300) if b in (0.5,1) else "")
# bias applied before fam()
for b in [0.5,1,2,3]:
    T=S13.copy(); T[:,j]+=b; p=fam(T).argmax(1); print("pre",b, round(ba(p)-ba(P13),4))
