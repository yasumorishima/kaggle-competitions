# in-domain calibration on train labels, nested prompt-grouped CV (outer 5 folds by prompt)
import os,sys; sys.path.insert(0, os.path.dirname(__file__)); from cur import *
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression
pb = CUR.argmax(1); print("cur", round(ba(pb),4))
up = np.unique(g); rs=np.random.RandomState(11); fo = {p:i for i,p in enumerate(rs.permutation(up))}; fold = np.array([fo[p]%5 for p in g])
def fit_bias(Sc, yy, it=300, lr=0.5):
    # maximize smoothed balanced log-lik: per-class-mean of log softmax(S+b)[y]
    b=np.zeros(K); w = 1.0/np.bincount(yy,minlength=K)[yy]
    for _ in range(it):
        P=np.exp(log_softmax(Sc+b,1)); G=-(P*w[:,None]).sum(0); np.add.at(G, yy, w); b += lr*G/ w.sum()*K
    return b
S1 = log_softmax(CUR,1)
out={}
# A: bias only
pa=np.zeros(N,int)
for f in range(5):
    tr_=fold!=f; b=fit_bias(S1[tr_], y[tr_]); pa[~tr_]=(S1[~tr_]+b).argmax(1)
out['bias']=(round(ba(pa)-ba(pb),4), boot(pa,pb)); print('bias',out['bias'],flush=True)
# B: multinomial LR stacker over [log_softmax(CUR), Z4, L0, P18] class-balanced
from sklearn.preprocessing import StandardScaler
X = StandardScaler().fit_transform(np.hstack([S1, Z4, log_softmax(L0,1), P18, H]))
S1s=StandardScaler().fit_transform(S1)
for C in [0.003,0.03]:
    pc=np.zeros(N,int)
    for f in range(5):
        tr_=fold!=f; m=LogisticRegression(C=C,max_iter=300,class_weight='balanced'); m.fit(X[tr_],y[tr_]); pc[~tr_]=m.predict(X[~tr_])
    out[f'lr{C}']=(round(ba(pc)-ba(pb),4), boot(pc,pb)); print('lr',C,out[f'lr{C}'],flush=True)
# C: LR on CUR + residual  (only S1 features)
for C in [0.01,0.1]:
    pc=np.zeros(N,int)
    for f in range(5):
        tr_=fold!=f; m=LogisticRegression(C=C,max_iter=300,class_weight='balanced'); m.fit(S1s[tr_],y[tr_]); pc[~tr_]=m.predict(S1s[~tr_])
    out[f'lrS1_{C}']=(round(ba(pc)-ba(pb),4), boot(pc,pb))
print(out,flush=True)
