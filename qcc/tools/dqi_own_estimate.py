"""(own, Q-C) Static Toffoli / qubit count of dqi_own_gen.py v0 from its structure, with each kickmix primitive's cost
measured in isolation at the target field size. Checked against the generated circuits at b4/b6; then evaluated at
the full size (b12, n70, m4095) and against c12b's break-even (Q^2 T = 2.561e11).
usage: python3.13 -I dqi_own_estimate.py <host dir> <b> <n> <m>"""
import sys, os, math
H, B, N, M = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
sys.path[:0] = [os.path.join(H, 'kickmix')]
import kickmix as km
F = km.GF2Field(B); L = N // 2; WD = (N + 2).bit_length() + 1
def cost(f):
    b = km.CircuitBuilder(); f(b); return b.finish_circuit().operation_statistics().num_toffoli_like
def reg(b, k=B): return b.alloc_qubits(k)
mul = cost(lambda b: b.ixor_gf2_mul(reg(b), reg(b), target=reg(b), field=F))
cmul = cost(lambda b: b.ixor_gf2_mul(reg(b), reg(b), target=reg(b), field=F, control=b.alloc_qubits(1)[0]))
def _inv(b):
    x = reg(b); t = b.init_gf2_inverse(x, field=F); b.del_gf2_inverse(x, target=t, field=F)
inv = cost(_inv)
def _imul(b):
    x, y = reg(b), reg(b); t = b.init_gf2_mul(x, y, field=F); b.del_gf2_mul(x, y, target=t, field=F)
imul = cost(_imul)
eq0 = cost(lambda b: b.flip_if_equal(reg(b), 0, target=b.alloc_qubits(1)[0]))
ltc = cost(lambda b: b.flip_if_less_than(reg(b, WD), L, target=b.alloc_qubits(1)[0]))
ltq = cost(lambda b: b.flip_if_less_than(reg(b, WD), reg(b, WD), target=b.alloc_qubits(1)[0]))
csub = cost(lambda b: b.isub(1, target=reg(b, WD), control=b.alloc_qubits(1)[0]))
mcx3 = cost(lambda b: b.multi_controlled_x(b.alloc_qubits(3), b.alloc_qubits(1)[0]))
step = (2 * ltc + 2 * ltq + 1) + (2 * eq0 + 1) + 1 + (2 * ltq + 2 * eq0 + mcx3) \
     + ((N + 1) * B + (N + 2) * B + WD) + (inv + cmul) + (2 * N + 3) * mul \
     + (N * B + (N + 1) * B + N * B + (N + 1) * B + 2 * csub)
eea = 2 * N * step
roots = (M - N) * (inv + imul + 2 * eq0)
T = eea + roots
Q = N * B + (N + 1) * B + B + 2 * (N + 2) * B + 2 * WD + N * (3 + B) + 3 * B + 8   # + workspace of inverse (rough)
print(f'b={B} n={N} m={M}: primitives mul {mul} cmul {cmul} inv {inv} imul {imul} eq0 {eq0}')
print(f'  static T ~ {T:,} (EEA fwd+rev {eea:,} = {2*N} micro-steps x {step:,}; roots {M-N} x {inv+imul+2*eq0} = {roots:,}); Q ~ {Q:,}')
q2t = Q * Q * T; ref = 900 ** 2 * 316114
print(f'  Q^2 T = {q2t:.3e}  vs c12b 2.561e11 -> ratio {q2t/ref:.1f}, points {11.21*math.log(ref/q2t):+.2f}')
