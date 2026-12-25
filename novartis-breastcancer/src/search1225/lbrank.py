# own CV obs (approx, chained paired deltas from CLAUDE.md, coxDE a1 = 0.6379) vs public-LB order (sortBy=publicScore)
from scipy.stats import spearmanr, kendalltau
cv = dict(cox0=0.6219, coxA=0.6245, coxB=0.6313, coxC=0.6350, coxD=0.6368, coxF=0.6386, coxG=0.6454, coxJ=0.6479,
          coxM=0.6493, coxS=0.6493, coxL=0.6466, coxK=0.6478, coxN=0.6446, coxN2=0.6471)
lb = 'coxG coxN coxK coxL coxN2 coxJ coxF coxS cox0 coxM coxD coxC coxA coxB'.split()
tab = {'coxG','coxN','coxK','coxL','coxN2','coxJ','coxS','coxM'}
def rep(names, tag):
    x = [cv[k] for k in names]; y = [-lb.index(k) for k in names]
    print(tag, len(names), 'spearman %.2f kendall %.2f' % (spearmanr(x, y)[0], kendalltau(x, y)[0]))
rep(lb, 'all'); rep([k for k in lb if k in tab], 'TabPFN'); rep([k for k in lb if k not in tab], 'no-TabPFN')
# group-level: does CV separate the two families on LB?
import numpy as np
print('mean LB rank TabPFN', np.mean([lb.index(k)+1 for k in lb if k in tab]), 'no-TabPFN', np.mean([lb.index(k)+1 for k in lb if k not in tab]))
