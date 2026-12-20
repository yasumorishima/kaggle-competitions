"""(own, Q-C) Counting stand-in for km.CircuitBuilder: runs a generator without building the circuit, charging every
call the Toffoli-like count of the same kickmix call measured once on a fresh builder (cached by argument shapes),
and tracking live qubits (+ the call's own transient workspace) for the peak Q. Lets us count the full-size
(b12, n70, m4095) circuits that are too large to build in memory. Checked against real builds at b4/b6/b8.
use: DQI_COUNT=1 python3.13 -I dqi_own_gen1.py ...  (the generator swaps in CountingBuilder)"""
import kickmix as km

def _shape(x):
    if isinstance(x, km.array) or isinstance(x, (list, tuple)):
        items = list(x)
        return ('arr', len(items), type(items[0]).__name__ if items else 'q')
    if isinstance(x, km.q): return ('q',)
    if isinstance(x, km.b): return ('b',)
    if isinstance(x, km.GF2Field): return ('F', x.degree)
    return ('v', x if isinstance(x, (int, bool, str)) else type(x).__name__)

class CountingBuilder:
    def __init__(self):
        self.nq = 0; self.nb = 0; self.live = 0; self.peak = 0; self.tof = 0; self.cache = {}; self.calls = 0
    # allocation
    def _q(self, n):
        a = km.array([km.q(self.nq + i) for i in range(n)]); self.nq += n; self.live += n
        self.peak = max(self.peak, self.live); return a
    def _b(self, n):
        a = km.array([km.b(self.nb + i) for i in range(n)]); self.nb += n; return a
    def alloc_qubits(self, n): return self._q(n)
    def alloc_bits(self, n): return self._b(n)
    def create_quantum_register(self, n, name): return self._q(n)
    def create_classical_register(self, n, name): return self._b(n)
    def free(self, x):
        items = list(x) if isinstance(x, (km.array, list, tuple)) else [x]
        self.live -= sum(1 for t in items if isinstance(t, km.q))
    def finish_circuit(self): return self
    # every other method: cost probe
    def __getattr__(self, name):
        def call(*args, **kw):
            self.calls += 1
            key = (name, tuple(_shape(a) for a in args), tuple(sorted((k, _shape(v)) for k, v in kw.items())))
            if key not in self.cache:
                self.cache[key] = self._probe(name, args, kw)
            tof, transient, ret_len = self.cache[key]
            self.tof += tof
            self.peak = max(self.peak, self.live + transient)
            if isinstance(ret_len, tuple): return tuple(self._q(k) for k in ret_len)
            if ret_len: return self._q(ret_len)
            return None
        return call
    def _probe(self, name, args, kw):
        b = km.CircuitBuilder()
        def mk(x):
            s = _shape(x)
            if s[0] == 'arr':
                return b.alloc_qubits(s[1]) if s[2] == 'q' else b.alloc_bits(s[1])
            if s[0] == 'q': return b.alloc_qubits(1)[0]
            if s[0] == 'b': return b.alloc_bits(1)[0]
            return x
        a2 = [mk(a) for a in args]; k2 = {k: mk(v) for k, v in kw.items()}
        base = b.num_allocated_qubits
        r = getattr(b, name)(*a2, **k2)
        if isinstance(r, tuple): ret_len = tuple(len(t) for t in r); rl = sum(ret_len)
        else: ret_len = len(r) if isinstance(r, km.array) else 0; rl = ret_len
        c = b.finish_circuit()
        transient = max(0, c.num_qubits - base - rl)
        return c.operation_statistics().num_toffoli_like, transient, ret_len
    # reporting
    @property
    def num_qubits(self): return self.peak
    def operation_statistics(self):
        class S: pass
        s = S(); s.num_toffoli_like = self.tof; return s
    def __len__(self): return self.calls
    def to_file(self, *a, **k): pass
