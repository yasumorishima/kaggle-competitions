// Own local re-derivation search for Santa 2026 (written from scratch for this repo; no third-party code).
//
// Idea: for each target t of a program, X(t) = t plus every non-target ancestor that is used only inside X(t)
// (the instructions that die if t is dropped). Re-derive t from the values that remain (excluding descendants of t)
// with an EXHAUSTIVE search of depth 1..3 (all shapes: a.b, (a.b).c, ((a.b).c).d, (a.b).(c.d)). If the depth is smaller
// than |X(t)|, the program gets |X(t)| - depth instructions shorter. Registers are re-allocated (<= 48 live values) and
// the result is replayed before it is accepted.
//
// in : lines "id L ns nt np" / starts / targets / np lines "op i j d"   (op in + - * /)
// out: one line per improved puzzle: "id n op i j d op i j d ..."
#include <bits/stdc++.h>
using namespace std;
typedef long long ll; typedef __int128 LL;
static const int NREG = 48;

struct Node { ll v; char op; int a, b; };  // a,b: node ids (-1 for start values)

static ll LIM;
static inline bool okv(LL v) { return v >= 1 && v <= (LL)LIM; }
// all values x op y in range (x,y any order); calls f(value, op, which_order)
template <class F> static inline void combos(ll x, ll y, F f) {
    LL s = (LL)x + y; if (okv(s)) f((ll)s, '+', 0);
    if (x > y) f(x - y, '-', 0); else if (y > x) f(y - x, '-', 1);
    LL m = (LL)x * y; if (okv(m)) f((ll)m, '*', 0);
    if (x % y == 0 && x / y >= 1) f(x / y, '/', 0);
    if (y % x == 0 && y / x >= 1) f(y / x, '/', 1);
}
// candidates u such that u op c == t or c op u == t (u needed, c given)
template <class F> static inline void inv(ll t, ll c, F f) {
    if (t > c) f(t - c, '+', 0);                 // u + c
    { LL u = (LL)t + c; if (okv(u)) f((ll)u, '-', 0); }   // u - c
    if (c > t) f(c - t, '-', 1);                 // c - u
    if (t % c == 0) f(t / c, '*', 0);            // u * c
    { LL u = (LL)t * c; if (okv(u)) f((ll)u, '/', 0); }   // u / c
    if (c % t == 0) f(c / t, '/', 1);            // c / u
}


// open-addressing hash map ll -> int (keys >= 1)
struct FMap {
    vector<ll> k; vector<int> v; size_t m = 0;
    void init(size_t n) { size_t c = 16; while (c < 2 * n + 16) c <<= 1; k.assign(c, 0); v.assign(c, -1); m = c - 1; }
    static inline size_t h(ll x) { unsigned long long z = (unsigned long long)x * 0x9E3779B97F4A7C15ULL; return (size_t)(z ^ (z >> 29)); }
    inline int get(ll x) const { size_t i = h(x) & m; while (k[i]) { if (k[i] == x) return v[i]; i = (i + 1) & m; } return -1; }
    inline bool put(ll x, int val) { size_t i = h(x) & m; while (k[i]) { if (k[i] == x) return false; i = (i + 1) & m; } k[i] = x; v[i] = val; return true; }
};
static double D4_SECONDS = 120;
static int ALLNODES = 0;
static long N_D4 = 0, N_D4_TIMEOUT = 0;  // stats  // also re-derive shared helper values, not only targets
struct Deriv { int depth; vector<array<ll, 3>> steps; };  // steps: (x, y, opcode) computing new values in order
// opcode: '+', '-', '*', '/' with x op y

static ll apply(char op, ll x, ll y) { return op == '+' ? x + y : op == '-' ? x - y : op == '*' ? x * y : x / y; }

// find pair (x,y in V) with x op y == u; returns true and fills
static bool pairOf(ll u, const vector<ll>& V, const unordered_set<ll>& HS, array<ll, 3>& st) {
    for (ll c : V) {
        bool found = false;
        inv(u, c, [&](ll w, char op, int ord) {
            if (found || !HS.count(w)) return;
            // ord 0: w op c ; ord 1: c op w
            if (op == '+') st = {w, c, '+'};
            else if (op == '-') st = ord ? array<ll, 3>{c, w, '-'} : array<ll, 3>{w, c, '-'};
            else if (op == '*') st = {w, c, '*'};
            else st = ord ? array<ll, 3>{c, w, '/'} : array<ll, 3>{w, c, '/'};
            found = true;
        });
        if (found) return true;
        // x op x forms
    }
    if (u % 2 == 0 && HS.count(u / 2)) { st = {u / 2, u / 2, '+'}; return true; }
    ll r = (ll)sqrtl((long double)u); for (ll q = max(1LL, r - 1); q <= r + 1; q++) if ((LL)q * q == u && HS.count(q)) { st = {q, q, '*'}; return true; }
    return false;
}
static array<ll,3> mk(ll w, ll c, char op, int ord) {
    if (op == '+' || op == '*') return {w, c, op};
    return ord ? array<ll,3>{c, w, op} : array<ll,3>{w, c, op};
}

static bool derive(ll t, const vector<ll>& V, int maxd, Deriv& out) {
    unordered_set<ll> HS(V.begin(), V.end());
    if (HS.count(t)) { out.depth = 0; return true; }
    array<ll, 3> st;
    if (maxd >= 1 && pairOf(t, V, HS, st)) { out.depth = 1; out.steps = {st}; return true; }
    if (maxd < 2) return false;
    // Q: all one-step values -> one way to make them
    unordered_map<ll, array<ll, 3>> Q; Q.reserve(V.size() * V.size() * 3);
    for (size_t i = 0; i < V.size(); i++) for (size_t j = i; j < V.size(); j++)
        combos(V[i], V[j], [&](ll v, char op, int ord) { if (!HS.count(v) && !Q.count(v)) Q[v] = ord ? array<ll,3>{V[j], V[i], op} : array<ll,3>{V[i], V[j], op}; });
    // depth 2: t = q op c  (c in V)  or q op q
    for (ll c : V) {
        bool f = false; array<ll,3> s1, s2;
        inv(t, c, [&](ll w, char op, int ord) { if (f) return; auto it = Q.find(w); if (it != Q.end()) { f = true; s1 = it->second; s2 = mk(w, c, op, ord); } });
        if (f) { out.depth = 2; out.steps = {s1, s2}; return true; }
    }
    for (auto& kv : Q) { ll q = kv.first; LL s = (LL)q + q, m = (LL)q * q;
        if (s == t) { out.depth = 2; out.steps = {kv.second, {q, q, '+'}}; return true; }
        if (m == t) { out.depth = 2; out.steps = {kv.second, {q, q, '*'}}; return true; } }
    if (maxd < 3) return false;
    // depth 3a: t = (q op q2) with q,q2 in Q
    for (auto& kv : Q) {
        ll q = kv.first; bool f = false; array<ll,3> s2, s3;
        inv(t, q, [&](ll w, char op, int ord) { if (f || w == q) return; auto it = Q.find(w); if (it != Q.end()) { f = true; s2 = it->second; s3 = mk(w, q, op, ord); } });
        if (f) { out.depth = 3; out.steps = {kv.second, s2, s3}; return true; }
    }
    // depth 3b: t = w op c, w = q op e (c,e in V)
    for (ll c : V) {
        bool f = false; array<ll,3> s1, s2, s3;
        inv(t, c, [&](ll w, char op, int ord) {
            if (f || HS.count(w) || Q.count(w)) return;
            for (ll e : V) {
                inv(w, e, [&](ll q, char op2, int ord2) { if (f) return; auto it = Q.find(q); if (it != Q.end()) { f = true; s1 = it->second; s2 = mk(q, e, op2, ord2); s3 = mk(w, c, op, ord); } });
                if (f) return;
            }
        });
        if (f) { out.depth = 3; out.steps = {s1, s2, s3}; return true; }
    }
    // depth 3c (reuse of q) is not searched
    // depth 4 (meet in the middle over one-step values Q)
    if (maxd < 4) return false;
    {
        vector<ll> qv; vector<array<ll,3>> qs; for (auto& kv : Q) { qv.push_back(kv.first); qs.push_back(kv.second); }
        FMap F; F.init(qv.size()); for (size_t i = 0; i < qv.size(); i++) F.put(qv[i], (int)i);
        auto t0 = chrono::steady_clock::now(); N_D4++;
        auto late = [&]() { bool l = chrono::duration<double>(chrono::steady_clock::now() - t0).count() > D4_SECONDS; if (l) N_D4_TIMEOUT++; return l; };
        // S1: t = w op c, w = q1 op q2
        for (ll c : V) {
            bool f = false; array<ll,3> s1, s2, s3, s4;
            inv(t, c, [&](ll w, char op, int ord) {
                if (f || HS.count(w) || F.get(w) >= 0) return;
                for (size_t i = 0; i < qv.size() && !f; i++) {
                    ll q1 = qv[i];
                    inv(w, q1, [&](ll q2, char op2, int ord2) { if (f || q2 == q1) return; int j = F.get(q2); if (j >= 0) { f = true; s1 = qs[i]; s2 = qs[j]; s3 = mk(q2, q1, op2, ord2); s4 = mk(w, c, op, ord); } });
                }
            });
            if (f) { out.depth = 4; out.steps = {s1, s2, s3, s4}; return true; }
            if (late()) return false;
        }
        // S3 (chain, the widest depth-4 shape): t = ((q op c) op e) op f, by meet in the middle:
        // backward map w1 -> (e, f, ops) over all e, f in V; forward over q in Q, c in V.
        {
            struct Bk { ll e, f, w2; char op1, op2; int o1, o2; };
            vector<Bk> bk; FMap BM; vector<ll> keys;
            for (ll f : V) inv(t, f, [&](ll w2, char op2, int o2) {
                if (HS.count(w2)) return;
                for (ll e : V) inv(w2, e, [&](ll w1, char op1, int o1) { if (!HS.count(w1)) { keys.push_back(w1); bk.push_back({e, f, w2, op1, op2, o1, o2}); } });
            });
            BM.init(keys.size()); for (size_t i = 0; i < keys.size(); i++) BM.put(keys[i], (int)i);
            for (size_t i = 0; i < qv.size(); i++) {
                ll q = qv[i];
                for (ll c : V) {
                    int hit = -1; ll w1v = 0; char opx = 0; int ox = 0;
                    combos(q, c, [&](ll w1, char op, int ord) { if (hit >= 0) return; int b = BM.get(w1); if (b >= 0) { hit = b; w1v = w1; opx = op; ox = ord; } });
                    if (hit >= 0) {
                        Bk& B = bk[hit];
                        array<ll,3> s2 = ox ? array<ll,3>{c, q, opx} : array<ll,3>{q, c, opx};
                        out.depth = 4; out.steps = {qs[i], s2, mk(w1v, B.e, B.op1, B.o1), mk(B.w2, B.f, B.op2, B.o2)}; return true;
                    }
                }
                if ((i & 1023) == 0 && late()) return false;
            }
        }
        // S2: t = w op q2, w = q1 op c
        for (size_t j = 0; j < qv.size(); j++) {
            ll q2 = qv[j]; bool f = false; array<ll,3> s1, s2, s3, s4;
            inv(t, q2, [&](ll w, char op, int ord) {
                if (f || HS.count(w) || F.get(w) >= 0) return;
                for (ll c : V) { if (f) return;
                    inv(w, c, [&](ll q1, char op2, int ord2) { if (f || q1 == q2) return; int i = F.get(q1); if (i >= 0) { f = true; s1 = qs[i]; s2 = mk(q1, c, op2, ord2); s3 = qs[j]; s4 = mk(w, q2, op, ord); } });
                }
            });
            if (f) { out.depth = 4; out.steps = {s1, s2, s3, s4}; return true; }
            if ((j & 1023) == 0 && late()) return false;
        }
    }
    return false;
}

struct Puz { string id; ll L; vector<ll> start; vector<ll> tg; vector<array<ll,4>> prog; };

// program as node list; rebuild instruction list with register allocation; returns empty on failure
static bool regalloc(const vector<ll>& start, const vector<Node>& nodes, vector<array<ll,4>>& prog) {
    int ns = start.size(), N = nodes.size();
    vector<int> last(N, -1);
    for (int x = ns; x < N; x++) { last[nodes[x].a] = max(last[nodes[x].a], x); last[nodes[x].b] = max(last[nodes[x].b], x); }
    vector<int> reg(N, -1); vector<int> holder(NREG, -1);
    for (int i = 0; i < ns; i++) { reg[i] = i; holder[i] = i; }
    prog.clear();
    for (int x = ns; x < N; x++) {
        int ra = reg[nodes[x].a], rb = reg[nodes[x].b];
        if (ra < 0 || rb < 0) return false;
        int d = -1;
        for (int r = 0; r < NREG && d < 0; r++) { int h = holder[r]; if (h < 0 || last[h] <= x) d = r; }
        if (d < 0) return false;
        if (holder[d] >= 0) reg[holder[d]] = -1;
        // operands whose last use is x stay readable for this instruction (read before write)
        holder[d] = x; reg[x] = d;
        prog.push_back({(ll)nodes[x].op, ra, rb, d});
    }
    return true;
}
static bool replay(const Puz& P, const vector<array<ll,4>>& prog) {
    vector<ll> R(NREG, 0); vector<char> def(NREG, 0);
    for (size_t i = 0; i < P.start.size(); i++) { R[i] = P.start[i]; def[i] = 1; }
    set<ll> need(P.tg.begin(), P.tg.end()); for (ll s : P.start) need.erase(s);
    for (auto& in : prog) {
        int i = in[1], j = in[2], d = in[3]; if (!def[i] || !def[j]) return false;
        ll a = R[i], b = R[j]; LL v;
        char op = (char)in[0];
        if (op == '+') v = (LL)a + b; else if (op == '-') v = (LL)a - b; else if (op == '*') v = (LL)a * b;
        else { if (a % b) return false; v = a / b; }
        if (v < 1 || v > (LL)P.L) return false;
        R[d] = (ll)v; def[d] = 1; need.erase((ll)v);
    }
    return need.empty();
}

int main(int argc, char** argv) {
    int maxd = argc > 1 ? atoi(argv[1]) : 3; if (argc > 2) D4_SECONDS = atof(argv[2]);
    int minCone = argc > 3 ? atoi(argv[3]) : 2;
    if (argc > 4) ALLNODES = atoi(argv[4]);
    string id;
    while (cin >> id) {
        Puz P; P.id = id; int ns, nt, np; cin >> P.L >> ns >> nt >> np; LIM = P.L;
        P.start.resize(ns); for (auto& x : P.start) cin >> x;
        P.tg.resize(nt); for (auto& x : P.tg) cin >> x;
        for (int k = 0; k < np; k++) { string op; ll i, j, d; cin >> op >> i >> j >> d; P.prog.push_back({(ll)op[0], i, j, d}); }
        int orig = np;
        // build nodes
        vector<Node> nodes; vector<int> rg(NREG, -1);
        for (int i = 0; i < ns; i++) { nodes.push_back({P.start[i], 0, -1, -1}); rg[i] = i; }
        for (auto& in : P.prog) { int a = rg[in[1]], b = rg[in[2]]; char op = (char)in[0];
            nodes.push_back({apply(op, nodes[a].v, nodes[b].v), op, a, b}); rg[in[3]] = nodes.size() - 1; }
        set<ll> T(P.tg.begin(), P.tg.end());
        bool improved = true; int rounds = 0;
        while (improved && rounds < 50) {
            improved = false; rounds++;
            int N = nodes.size();
            vector<vector<int>> cons(N);
            for (int x = ns; x < N; x++) { cons[nodes[x].a].push_back(x); cons[nodes[x].b].push_back(x); }
            map<ll, int> first; for (int x = ns; x < N; x++) if (T.count(nodes[x].v) && !first.count(nodes[x].v)) first[nodes[x].v] = x;
            set<int> tn; for (auto& kv : first) tn.insert(kv.second);
            vector<int> cand(tn.begin(), tn.end());
            if (ALLNODES) for (int x = ns; x < N; x++) if (!tn.count(x)) cand.push_back(x);
            for (int t : cand) {
                vector<char> inX(N, 0); inX[t] = 1; int cX = 1; bool ch = true;
                while (ch) { ch = false;
                    for (int x = N - 1; x >= ns; x--) if (inX[x]) for (int y : {nodes[x].a, nodes[x].b}) {
                        if (y < ns || inX[y] || tn.count(y)) continue;
                        bool all = true; for (int z : cons[y]) if (!inX[z]) { all = false; break; }
                        if (all) { inX[y] = 1; cX++; ch = true; } } }
                // also: non-target values computed but never used (dead) are free removals
                if (cX < max(2, minCone)) continue;
                vector<char> desc(N, 0); desc[t] = 1;
                for (int x = t + 1; x < N; x++) if (desc[nodes[x].a] || desc[nodes[x].b]) desc[x] = 1;
                int minCons = N; for (int z : cons[t]) minCons = min(minCons, z);
                vector<ll> V; unordered_map<ll, int> where;
                for (int x = 0; x < N; x++) if (!inX[x] && !desc[x] && x < minCons) { if (!where.count(nodes[x].v)) { where[nodes[x].v] = x; V.push_back(nodes[x].v); } }
                Deriv D;
                if (!derive(nodes[t].v, V, min(maxd, cX - 1), D)) continue;
                if (D.depth >= cX) continue;
                // rebuild: nodes not in X, insert new steps at the position minCons (or at end)
                vector<Node> nn; vector<int> mp(N, -1);
                int ins = (minCons == N) ? N : minCons;
                auto emitNew = [&]() {
                    unordered_map<ll, int> loc;  // value -> new node id (prefer existing)
                    for (auto& kv : where) if (mp[kv.second] >= 0) loc[kv.first] = mp[kv.second];
                    int last = -1;
                    for (auto& s : D.steps) {
                        int a = loc.count(s[0]) ? loc[s[0]] : -1, b = loc.count(s[1]) ? loc[s[1]] : -1;
                        if (a < 0 || b < 0) return false;
                        nn.push_back({apply((char)s[2], s[0], s[1]), (char)s[2], a, b});
                        last = nn.size() - 1; loc[nn.back().v] = last;
                    }
                    mp[t] = last; return true;
                };
                bool ok = true;
                for (int x = 0; x < N && ok; x++) {
                    if (x == ins) ok = emitNew();
                    if (inX[x]) continue;
                    if (x < ns) { nn.push_back(nodes[x]); mp[x] = x; continue; }
                    int a = mp[nodes[x].a], b = mp[nodes[x].b];
                    if (a < 0 || b < 0) { ok = false; break; }
                    nn.push_back({nodes[x].v, nodes[x].op, a, b}); mp[x] = nn.size() - 1;
                }
                if (ok && ins == N) ok = emitNew();
                if (!ok) continue;
                vector<array<ll,4>> prog;
                if (!regalloc(P.start, nn, prog)) continue;
                if (!replay(P, prog)) continue;
                if ((int)prog.size() >= (int)nodes.size() - ns) continue;
                nodes = nn; improved = true;
                fprintf(stderr, "%s target %lld cone %d -> depth %d (len %zu)\n", P.id.c_str(), nodes[mp[t]].v, cX, D.depth, prog.size());
                break;
            }
        }
        fprintf(stderr, "%s d4 tried %ld timeout %ld\n", P.id.c_str(), N_D4, N_D4_TIMEOUT);
        int nl = nodes.size() - ns;
        if (nl < orig) {
            vector<array<ll,4>> prog; regalloc(P.start, nodes, prog);
            if (replay(P, prog)) {
                printf("%s %zu", P.id.c_str(), prog.size());
                for (auto& in : prog) printf(" %c %lld %lld %lld", (char)in[0], in[1], in[2], in[3]);
                printf("\n"); fflush(stdout);
            }
        }
    }
}
