// Own deep single-value rebuild for Santa 2026 (written from scratch; no third-party code; the public idea "rebuild a
// value X from values a few steps away from the rest of the program" was only read in notebook descriptions).
//
// For every value X (target or helper) whose private cone has C >= CMIN instructions, X is rebuilt from the values V that
// remain (not in the cone, not descendants of X) with up to C-1 new values, in shapes one level deeper than the public
// (2,2) split / Horner chain:
//   L1  = one step from V,  L2 = { q o v, q o q : q in L1, v in V }  (Bloom filter, shared by all threads)
//   L3c = { e o w : e in L2, w in V },  L4c = { e o w : e in L3c, w in V }   (membership tested recursively)
//   shapes:  X = d1 o d2 with (d1, d2) in  (L3c, L1) [<=5 new], (L4c, V) [<=5 new], (L3c, L2) [<=6 new], (L4c, L1) [<=6 new]
// Every Bloom hit is re-derived exactly; the new program is register-allocated (<= 48 live) and replayed before it is printed.
//
// usage: ./deep CMIN SHAPES BLOOM_LOG2 < in.txt > better.txt     (SHAPES: bitmask 1=(3,1) 2=(4,0) 4=(3,2) 8=(4,1) 16=(2,2))
#define main lns_main
#include "lns.cpp"
#undef main
#include <omp.h>

static int BL2 = 32; static int SELF = 0; static long DL = 0;
static inline bool late() { return DL && (long)time(nullptr) > DL; }
struct Bloom {
    vector<uint64_t> w; uint64_t mask;
    void init(int lg) { w.assign((1ULL << lg) / 64, 0); mask = (1ULL << lg) - 1; }
    static inline uint64_t mix(uint64_t x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x; }
    inline void add(ll v) { uint64_t h = mix((uint64_t)v), h2 = (h >> 32) | 1;
        for (int i = 0; i < 3; i++) { uint64_t b = (h + i * h2) & mask; __atomic_fetch_or(&w[b >> 6], 1ULL << (b & 63), __ATOMIC_RELAXED); } }
    inline bool has(ll v) const { uint64_t h = mix((uint64_t)v), h2 = (h >> 32) | 1;
        for (int i = 0; i < 3; i++) { uint64_t b = (h + i * h2) & mask; if (!((w[b >> 6] >> (b & 63)) & 1)) return false; } return true; }
};

struct Ctx {
    vector<ll> V; FMap HS; vector<ll> q; vector<Step> qs; FMap QM; Bloom B;
    // exact: is d in L2 (or L1 or V)? returns steps (0..2)
    bool exactL2(ll d, vector<Step>& st) const {
        st.clear(); if (HS.get(d) >= 0) return true;
        int i = QM.get(d); if (i >= 0) { st = {qs[i]}; return true; }
        for (ll v : V) { bool f = false;
            inv(d, v, [&](ll e, char op, int ord) { if (f) return; int j = QM.get(e); if (j >= 0) { st = {qs[j], mk(e, v, op, ord)}; f = true; } });
            if (f) return true; }
        if (d % 2 == 0) { int j = QM.get(d / 2); if (j >= 0) { st = {qs[j], {d / 2, d / 2, '+'}}; return true; } }
        ll r = (ll)sqrtl((long double)d); for (ll x = max(1LL, r - 1); x <= r + 1; x++) if ((LL)x * x == d) { int j = QM.get(x); if (j >= 0) { st = {qs[j], {x, x, '*'}}; return true; } }
        return false;
    }
    // exact: d in L(k)c (k>=2); appends steps
    bool exactL(int k, ll d, vector<Step>& st) const {
        if (k == 2) return exactL2(d, st);
        if (exactL(k - 1, d, st)) return true;
        for (ll w : V) { bool f = false;
            inv(d, w, [&](ll e, char op, int ord) { if (f) return; if (!hasL(k - 1, e)) return; vector<Step> s2; if (exactL(k - 1, e, s2)) { s2.push_back(mk(e, w, op, ord)); st = s2; f = true; } });
            if (f) return true; }
        return false;
    }
    // Bloom-level membership (may give false positives; exactL confirms)
    bool hasL(int k, ll d) const {
        if (k == 2) return B.has(d);
        if (hasL(k - 1, d)) return true;
        for (ll w : V) { bool f = false; inv(d, w, [&](ll e, char, int) { if (!f && hasL(k - 1, e)) f = true; }); if (f) return true; }
        return false;
    }
};

int main(int argc, char** argv) {
    int CMIN = argc > 1 ? atoi(argv[1]) : 6; int SH = argc > 2 ? atoi(argv[2]) : 3; if (argc > 3) BL2 = atoi(argv[3]);
    int nth = omp_get_max_threads(); SELF = getenv("SELFTEST") ? 1 : 0; DL = getenv("DEADLINE") ? atol(getenv("DEADLINE")) : 0;
    string id; long totalGain = 0;
    while (cin >> id) {
        Puz P; P.id = id; int ns, nt, np; cin >> P.L >> ns >> nt >> np; LIM = P.L;
        P.start.resize(ns); for (auto& x : P.start) cin >> x;
        P.tg.resize(nt); for (auto& x : P.tg) cin >> x;
        St S; S.ns = ns; vector<int> rg(NREG, -1);
        for (int i = 0; i < ns; i++) { S.nodes.push_back({P.start[i], 0, -1, -1}); rg[i] = i; }
        for (int k = 0; k < np; k++) { string op; int i, j, d; cin >> op >> i >> j >> d;
            int a = rg[i], b = rg[j]; S.nodes.push_back({apply(op[0], S.nodes[a].v, S.nodes[b].v), op[0], a, b}); rg[d] = S.nodes.size() - 1; }
        set<ll> T(P.tg.begin(), P.tg.end()); for (ll s : P.start) T.erase(s); S.T = &T;
        const int orig = np; auto t0 = chrono::steady_clock::now(); int tried = 0;
        bool again = true;
        while (again && !late()) { again = false; S.index();
            for (int X = ns; X < S.N && !again && !late(); X++) {
                vector<int> R = {X}; vector<char> inX, desc;
                // private cone of X (for a helper too): X plus helpers used only inside
                inX.assign(S.N, 0); inX[X] = 1;
                for (int x = X - 1; x >= ns; x--) { if (S.isT[x]) continue; bool all = !S.cons[x].empty(); for (int z : S.cons[x]) if (!inX[z]) { all = false; break; } if (all) inX[x] = 1; }
                int C = 0; for (int x = ns; x < S.N; x++) C += inX[x];
                if (C < CMIN) continue;
                desc.assign(S.N, 0); desc[X] = 1; for (int x = X + 1; x < S.N; x++) if (S.nodes[x].op && (desc[S.nodes[x].a] || desc[S.nodes[x].b])) desc[x] = 1; desc[X] = 0;
                tried++;
                Ctx Cx; unordered_set<ll> seen;
                for (int x = 0; x < S.N; x++) if (!inX[x] && !desc[x] && seen.insert(S.nodes[x].v).second) Cx.V.push_back(S.nodes[x].v);
                Cx.HS.init(Cx.V.size()); for (size_t i = 0; i < Cx.V.size(); i++) Cx.HS.put(Cx.V[i], i);
                Cx.QM.init(Cx.V.size() * Cx.V.size() * 2 + 16);
                for (size_t i = 0; i < Cx.V.size(); i++) for (size_t j = i; j < Cx.V.size(); j++)
                    combos(Cx.V[i], Cx.V[j], [&](ll v, char op, int ord) { if (Cx.HS.get(v) >= 0) return; if (Cx.QM.put(v, Cx.q.size())) { Cx.q.push_back(v); Cx.qs.push_back(ord ? Step{Cx.V[j], Cx.V[i], op} : Step{Cx.V[i], Cx.V[j], op}); } });
                Cx.B.init(BL2);
                const ll tX = S.nodes[X].v; const int nq = Cx.q.size(), nv = Cx.V.size();
                #pragma omp parallel for schedule(dynamic, 256)
                for (int i = 0; i < nq; i++) { ll qq = Cx.q[i]; Cx.B.add(qq);
                    for (ll v : Cx.V) combos(qq, v, [&](ll d, char, int) { Cx.B.add(d); });
                    LL s2 = (LL)qq + qq; if (okv(s2)) Cx.B.add((ll)s2); LL m2 = (LL)qq * qq; if (okv(m2)) Cx.B.add((ll)m2); }
                for (ll v : Cx.V) Cx.B.add(v);
                // search: X = d1 o d2 ; enumerate d2 over its level, test d1 = inv(X, d2) in L3c / L4c
                volatile bool found = false; vector<Step> best; int bestN = C;
                auto tryD2 = [&](ll d2, int k1) {  // d1 in L(k1)c
                    inv(tX, d2, [&](ll d1, char op, int ord) {
                        if (found || !Cx.hasL(k1, d1)) return;
                        vector<Step> s1, s2;
                        if (!Cx.exactL(k1, d1, s1) || !Cx.exactL2(d2, s2)) return;
                        vector<Step> st = s1; for (auto& x : s2) st.push_back(x); st.push_back(mk(d1, d2, op, ord));
                        // count distinct new values
                        unordered_set<ll> nv2; vector<Step> uniq;
                        for (auto& x : st) { ll v = apply((char)x[2], x[0], x[1]); if (Cx.HS.get(v) >= 0 && v != tX) continue; if (nv2.insert(v).second) uniq.push_back(x); }
                        #pragma omp critical
                        { if (!found && (int)uniq.size() < bestN + SELF) { best = uniq; bestN = uniq.size(); found = true; } }
                    });
                };
                if (SH & 1) {  // (L3c, L1)
                    #pragma omp parallel for schedule(dynamic, 64)
                    for (int i = 0; i < nq; i++) if (!found && !late()) tryD2(Cx.q[i], 3);
                }
                if ((SH & 2) && !found) {  // (L4c, V)
                    #pragma omp parallel for schedule(dynamic, 1)
                    for (int i = 0; i < nv; i++) if (!found) tryD2(Cx.V[i], 4);
                }
                if ((SH & 16) && !found) {  // (L2, L2): X = d1 o d2, both at most two steps away
                    #pragma omp parallel for schedule(dynamic, 16)
                    for (int i = 0; i < nq; i++) { if (found || late()) continue; ll qq = Cx.q[i];
                        for (ll v : Cx.V) combos(qq, v, [&](ll d2, char, int) { if (!found) tryD2(d2, 2); }); }
                }
                if ((SH & 4) && !found && C >= 7 - SELF) {  // (L3c, L2): enumerate L2 = q o v
                    #pragma omp parallel for schedule(dynamic, 16)
                    for (int i = 0; i < nq; i++) { if (found || late()) continue; ll qq = Cx.q[i];
                        for (ll v : Cx.V) combos(qq, v, [&](ll d2, char, int) { if (!found) tryD2(d2, 3); }); }
                }
                if ((SH & 8) && !found && C >= 7 - SELF) {  // (L4c, L1)
                    #pragma omp parallel for schedule(dynamic, 16)
                    for (int i = 0; i < nq; i++) if (!found && !late()) tryD2(Cx.q[i], 4);
                }
                fprintf(stderr, "%s X=%d C=%d V=%d L1=%d %s %.0fs\n", P.id.c_str(), X, C, nv, nq, found ? "FOUND" : "-", chrono::duration<double>(chrono::steady_clock::now() - t0).count());
                if (!found) continue;
                if (SELF) { fprintf(stderr, "   self: %zu new\n", best.size()); continue; }
                // the rebuilt X: remove cone, add steps; rederive keeps consumers re-pointed by value
                vector<Node> nn;
                if (!rebuild(S, P, inX, best, nn)) { fprintf(stderr, "%s X=%d registers do not fit\n", P.id.c_str(), X); continue; }
                vector<array<ll, 4>> prog; regalloc(ns, nn, &prog);
                if (!replay(P, prog) || (int)prog.size() >= (int)S.nodes.size() - ns) continue;
                S.nodes = nn; again = true;
                fprintf(stderr, "%s improved: len %zu (orig %d)\n", P.id.c_str(), prog.size(), orig);
            }
        }
        int nl = S.nodes.size() - ns;
        fprintf(stderr, "%s done len %d orig %d tried %d threads %d\n", P.id.c_str(), nl, orig, tried, nth);
        if (nl < orig) {
            vector<array<ll, 4>> prog; regalloc(ns, S.nodes, &prog);
            if (replay(P, prog)) { totalGain += orig - nl;
                printf("%s %zu", P.id.c_str(), prog.size());
                for (auto& in : prog) printf(" %c %lld %lld %lld", (char)in[0], in[1], in[2], in[3]);
                printf("\n"); fflush(stdout); }
        }
    }
    fprintf(stderr, "total gain %ld\n", totalGain);
}
