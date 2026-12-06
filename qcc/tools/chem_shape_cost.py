# own code: heuristic T x Q of chemistry shapes (R, B, C) at brot 7 with the angle loaders scaled by sqrt(L)
import sys, math
sys.path.insert(0, sys.argv[1])
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
N=76; brot=7; chi=10; J=5
def heur(R,B,C):
    s=SpinFreeData_V1(R=R,B=B,C=C,N=N,chi=chi,beta=brot)
    o=s.outer_state_prep_qubit_cost(); i=s.inner_state_prep_qubit_cost()
    T=s.outer_state_prep()+s.inner_state_prep()+s.givens_rotations()
    return T, o['persistent']+i['persistent'], max(o['temporary'],i['temporary'])
T0,P0,t0=heur(9,127,46); A0=6608; L0=76+9*127
print('base heur',T0,P0,t0,'Q',P0+35+max(t0,82),'T',T0+A0)
def total(R,B,C,model):
    T,P,t=heur(R,B,C); L=76+R*B
    A = A0*(L/L0) if model=='lin' else A0*math.sqrt(L/L0)
    return T+A, P+35+max(t,82)
base=(T0+A0)*(P0+35+max(t0,82))
for R,B,C in [(9,127,46),(9,111,46),(9,95,46),(9,63,46),(9,127,40),(8,127,46),(10,111,46),(9,111,52),(8,111,50),(9,100,46)]:
    for m in ('sqrt',):
        T,Q=total(R,B,C,m); r=T*Q/base
        print(R,B,C,m,'T',round(T),'Q',Q,'TQ ratio %.4f'%r,'breakeven lam_eff %.3f'%(46.9106/r), 'score gain at same lam %.3f'%(33.4*((1/r)**(1/3)-1)))
