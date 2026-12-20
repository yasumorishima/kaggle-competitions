// Own joint large-neighbourhood search (LNS) with simulated annealing for Santa 2026 (written from scratch; no third-party code).
//
// State: the program as a DAG of values. Move: pick k targets (k = 1..KMAX, chosen so that they share ancestors), remove
// them together with every helper value used only inside that group (their joint exclusive cone, C instructions), then
// re-derive the k targets one after another from the values that remain PLUS the values already re-derived in this move
// (so new helpers are shared inside the group: the order of targets and the reuse form a new DAG). Each target is derived
// with an exhaustive search of depth 1..3 (all shapes a.b, (a.b).c, ((a.b).c).d, (a.b).(c.d), w+w, w*w), the value set
// is shuffled so equal-depth alternatives differ between tries. Several target orders are tried. The new cost replaces C;
// moves are accepted by simulated annealing on the program length (plateau moves always), registers are re-allocated
// (<= 48 live) and every accepted state is replayed. Only programs shorter than the input are printed.
//
// in : lines "id L ns nt np" / starts / targets / np lines "op i j d"   (same as rederive.cpp)
// out: "id n op i j d ..." for improved puzzles.   usage: ./lns SECONDS_PER_PUZZLE KMAX T0 SEED
#include <bits/stdc++.h>
using namespace std;
typedef long long ll; typedef __int128 LL;
static const int NREG = 48;
static ll LIM;
static mt19937_64 rng(1);
static inline bool okv(LL v) { return v >= 1 && v <= (LL)LIM; }
template <class F> static inline void combos(ll x, ll y, F f) {
    LL s = (LL)x + y; if (okv(s)) f((ll)s, '+', 0);
    if (x > y) f(x - y, '-', 0); else if (y > x) f(y - x, '-', 1);
    LL m = (LL)x * y; if (okv(m)) f((ll)m, '*', 0);
    if (x % y == 0 && x / y >= 1) f(x / y, '/', 0);
    if (y % x == 0 && y / x >= 1) f(y / x, '/', 1);
}
// u such that (u op c == t) or (c op u == t); ord 0: u op c, ord 1: c op u
template <class F> static inline void inv(ll t, ll c, F f) {
    if (t > c) f(t - c, '+', 0);
    { LL u = (LL)t + c; if (okv(u)) f((ll)u, '-', 0); }
    if (c > t) f(c - t, '-', 1);
    if (t % c == 0) f(t / c, '*', 0);
    { LL u = (LL)t * c; if (okv(u)) f((ll)u, '/', 0); }
    if (c % t == 0) f(c / t, '/', 1);
}
struct FMap {  // ll(>=1) -> int, open addressing
    vector<ll> k; vector<int> v; size_t m = 0;
    void init(size_t n) { size_t c = 16; while (c < 2 * n + 16) c <<= 1; k.assign(c, 0); v.assign(c, -1); m = c - 1; }
    static inline size_t h(ll x) { unsigned long long z = (unsigned long long)x * 0x9E3779B97F4A7C15ULL; return (size_t)(z ^ (z >> 29)); }
    inline int get(ll x) const { size_t i = h(x) & m; while (k[i]) { if (k[i] == x) return v[i]; i = (i + 1) & m; } return -1; }
    inline bool put(ll x, int val) { size_t i = h(x) & m; while (k[i]) { if (k[i] == x) return false; i = (i + 1) & m; } k[i] = x; v[i] = val; return true; }
};
typedef array<ll, 3> Step;  // x, y, op  (x op y)
static Step mk(ll w, ll c, char op, int ord) { if (op == '+' || op == '*') return {w, c, op}; return ord ? Step{c, w, op} : Step{w, c, op}; }
static ll apply(char op, ll x, ll y) { return op == '+' ? x + y : op == '-' ? x - y : op == '*' ? x * y : x / y; }

// value set with one-step closure Q
struct VS {
    vector<ll> V; FMap HS;
    vector<ll> qv; vector<Step> qs; FMap QM; vector<pair<ll,int>> sorted;
    void build(const vector<ll>& vals, int maxd) {
        sorted.clear(); V = vals; shuffle(V.begin(), V.end(), rng);
        HS.init(V.size()); for (size_t i = 0; i < V.size(); i++) HS.put(V[i], i);
        qv.clear(); qs.clear();
        if (maxd < 2) return;
        QM.init(V.size() * V.size() * 2 + 16);
        for (size_t i = 0; i < V.size(); i++) for (size_t j = i; j < V.size(); j++)
            combos(V[i], V[j], [&](ll v, char op, int ord) {
                if (HS.get(v) >= 0) return;
                if (QM.put(v, qv.size())) { qv.push_back(v); qs.push_back(ord ? Step{V[j], V[i], op} : Step{V[i], V[j], op}); }
            });
    }
};
static bool d1(ll t, const VS& S, Step& st) {
    for (ll c : S.V) { bool f = false;
        inv(t, c, [&](ll w, char op, int ord) { if (!f && S.HS.get(w) >= 0) { st = mk(w, c, op, ord); f = true; } });
        if (f) return true; }
    if (t % 2 == 0 && S.HS.get(t / 2) >= 0) { st = {t / 2, t / 2, '+'}; return true; }
    ll r = (ll)sqrtl((long double)t); for (ll q = max(1LL, r - 1); q <= r + 1; q++) if ((LL)q * q == t && S.HS.get(q) >= 0) { st = {q, q, '*'}; return true; }
    return false;
}
static bool d2(ll t, const VS& S, vector<Step>& out) {
    for (ll c : S.V) { bool f = false;
        inv(t, c, [&](ll w, char op, int ord) { if (f) return; int i = S.QM.get(w); if (i >= 0) { f = true; out = {S.qs[i], mk(w, c, op, ord)}; } });
        if (f) return true; }
    if (t % 2 == 0) { int i = S.QM.get(t / 2); if (i >= 0) { out = {S.qs[i], {t / 2, t / 2, '+'}}; return true; } }
    ll r = (ll)sqrtl((long double)t); for (ll q = max(1LL, r - 1); q <= r + 1; q++) if ((LL)q * q == t) { int i = S.QM.get(q); if (i >= 0) { out = {S.qs[i], {q, q, '*'}}; return true; } }
    return false;
}
static bool d3(ll t, const VS& S, vector<Step>& out) {
    // (a.b).(c.d)
    for (size_t i = 0; i < S.qv.size(); i++) { ll q = S.qv[i]; bool f = false;
        inv(t, q, [&](ll w, char op, int ord) { if (f || w == q) return; int j = S.QM.get(w); if (j >= 0) { f = true; out = {S.qs[i], S.qs[j], mk(w, q, op, ord)}; } });
        if (f) return true; }
    // ((a.b).e).c
    for (ll c : S.V) { bool f = false;
        inv(t, c, [&](ll w, char op, int ord) {
            if (f || S.HS.get(w) >= 0 || S.QM.get(w) >= 0) return;
            for (ll e : S.V) { inv(w, e, [&](ll q, char op2, int ord2) { if (f) return; int i = S.QM.get(q); if (i >= 0) { f = true; out = {S.qs[i], mk(q, e, op2, ord2), mk(w, c, op, ord)}; } }); if (f) return; }
        });
        if (f) return true; }
    // w+w, w*w with w of depth 2
    if (t % 2 == 0) { vector<Step> o; if (S.HS.get(t / 2) < 0 && S.QM.get(t / 2) < 0 && d2(t / 2, S, o)) { out = o; out.push_back({t / 2, t / 2, '+'}); return true; } }
    return false;
}
// depth >= 4: t = A*B (+|-) r with A, B, r taken from V (cost 0) or the one-step set Q (cost 1), and r also of depth 2.
// For every A the products nearest to t are found by binary search over the sorted value list (KNB neighbours of t/A).
static int KNB = 6;
static int dprod(ll t, VS& S, int maxd, vector<Step>& out) {
    if (S.sorted.empty()) {
        for (size_t i = 0; i < S.V.size(); i++) S.sorted.push_back({S.V[i], -1});
        for (size_t i = 0; i < S.qv.size(); i++) S.sorted.push_back({S.qv[i], (int)i});
        sort(S.sorted.begin(), S.sorted.end());
    }
    auto& A_ = S.sorted; int n = A_.size();
    int best = maxd + 1; ll bA = 0, bB = 0, bR = 0; int bAi = -1, bBi = -1; vector<Step> bRst; char bsign = 0;
    auto costOf = [&](ll x, int& qi) -> int { if (S.HS.get(x) >= 0) { qi = -1; return 0; } int i = S.QM.get(x); if (i >= 0) { qi = i; return 1; } return 9; };
    long ties = 0;
    auto take = [&](int c, ll A, ll B, int ai, int bi, ll r, char sg, const vector<Step>& rs) {
        if (c < best) { best = c; ties = 1; } else if (c == best) { ties++; if (rng() % ties) return; } else return;
        bA = A; bB = B; bAi = ai; bBi = bi; bR = r; bsign = sg; bRst = rs;
    };
    static const vector<Step> NONE;
    for (int ia = 0; ia < n; ia++) {
        ll A = A_[ia].first; if (A < 2) continue; int cA = A_[ia].second < 0 ? 0 : 1;
        if ((LL)A * A > (LL)t * 2) break;
        if (cA + 2 > best) continue;
        ll B0 = t / A;
        int pos = lower_bound(A_.begin(), A_.end(), make_pair(B0, INT_MIN)) - A_.begin();
        for (int ib = max(0, pos - KNB); ib < min(n, pos + KNB); ib++) {
            ll B = A_[ib].first; if (B < A) continue; int cB = A_[ib].second < 0 ? 0 : 1;
            int base = cA + (B == A && cA ? 0 : cB) + 1;
            if (base > best) continue;
            LL P = (LL)A * B; if (P > (LL)LIM) continue;
            if (P == t) { take(base, A, B, A_[ia].second, A_[ib].second, 0, 0, NONE); continue; }
            ll r = (ll)(P > t ? P - t : t - P); char sg = P > t ? '-' : '+';
            if (base + 1 > best) continue;
            int qi; int cr = costOf(r, qi);
            if ((r == A && cA) || (r == B && cB)) cr = 0;
            if (cr <= 1) { take(base + cr + 1, A, B, A_[ia].second, A_[ib].second, r, sg, cr == 1 ? vector<Step>{S.qs[qi]} : NONE); continue; }
            if (base <= 2 && base + 3 <= best) { vector<Step> o; if (d2(r, S, o)) take(base + 3, A, B, A_[ia].second, A_[ib].second, r, sg, o); }
        }
    }
    if (best > maxd) return -1;
    out.clear();
    if (bAi >= 0) out.push_back(S.qs[bAi]);
    if (bBi >= 0 && !(bB == bA && bAi >= 0)) out.push_back(S.qs[bBi]);
    out.push_back({bA, bB, '*'});
    if (bR) { for (auto& s : bRst) { ll v = apply((char)s[2], s[0], s[1]); if (v != bA && v != bB) out.push_back(s); }
        ll P = bA * bB; out.push_back(bsign == '+' ? Step{P, bR, '+'} : Step{P, bR, '-'}); }
    return out.size();
}
// minimal-depth derivation of t (depth <= maxd); returns depth or -1
static int derive(ll t, VS& S, int maxd, vector<Step>& out, bool built2) {
    out.clear();
    if (S.HS.get(t) >= 0) return 0;
    if (maxd < 1) return -1;
    Step st; if (d1(t, S, st)) { out = {st}; return 1; }
    if (maxd < 2) return -1;
    if (d2(t, S, out)) return 2;
    if (maxd < 3) return -1;
    if (d3(t, S, out)) return 3;
    if (maxd < 4) return -1;
    return dprod(t, S, maxd, out);
}

struct Node { ll v; char op; int a, b; };
struct Puz { string id; ll L; vector<ll> start; vector<ll> tg; };

static bool regalloc(int ns, const vector<Node>& nodes, vector<array<ll, 4>>* prog) {
    int N = nodes.size();
    vector<int> last(N, -1);
    for (int x = ns; x < N; x++) { last[nodes[x].a] = max(last[nodes[x].a], x); last[nodes[x].b] = max(last[nodes[x].b], x); }
    vector<int> reg(N, -1); int holder[NREG]; for (int r = 0; r < NREG; r++) holder[r] = -1;
    for (int i = 0; i < ns; i++) { reg[i] = i; holder[i] = i; }
    if (prog) prog->clear();
    for (int x = ns; x < N; x++) {
        int ra = reg[nodes[x].a], rb = reg[nodes[x].b];
        if (ra < 0 || rb < 0) return false;
        int d = -1;
        for (int r = 0; r < NREG && d < 0; r++) { int h = holder[r]; if (h < 0 || last[h] <= x) d = r; }
        if (d < 0) return false;
        if (holder[d] >= 0) reg[holder[d]] = -1;
        holder[d] = x; reg[x] = d;
        if (prog) prog->push_back({(ll)nodes[x].op, ra, rb, d});
    }
    return true;
}
static bool replay(const Puz& P, const vector<array<ll, 4>>& prog) {
    vector<ll> R(NREG, 0); vector<char> def(NREG, 0);
    for (size_t i = 0; i < P.start.size(); i++) { R[i] = P.start[i]; def[i] = 1; }
    set<ll> need(P.tg.begin(), P.tg.end()); for (ll s : P.start) need.erase(s);
    for (auto& in : prog) {
        int i = in[1], j = in[2], d = in[3]; if (!def[i] || !def[j]) return false;
        ll a = R[i], b = R[j]; LL v; char op = (char)in[0];
        if (op == '+') v = (LL)a + b; else if (op == '-') v = (LL)a - b; else if (op == '*') v = (LL)a * b;
        else { if (a % b) return false; v = a / b; }
        if (v < 1 || v > (LL)P.L) return false;
        R[d] = (ll)v; def[d] = 1; need.erase((ll)v);
    }
    return need.empty();
}

static int DMAX = 7;


// ---------- state and the joint remove / re-derive move ----------
struct St {
    int ns; vector<Node> nodes; set<ll>* T;
    int N; vector<vector<int>> cons; vector<int> tnodes; vector<char> isT; vector<bitset<1024>> anc;
    void index() {
        N = nodes.size(); cons.assign(N, {}); isT.assign(N, 0); tnodes.clear();
        for (int x = ns; x < N; x++) { cons[nodes[x].a].push_back(x); if (nodes[x].b != nodes[x].a) cons[nodes[x].b].push_back(x); }
        unordered_set<ll> seen; for (int x = 0; x < ns; x++) seen.insert(nodes[x].v);
        for (int x = ns; x < N; x++) if (T->count(nodes[x].v) && !seen.count(nodes[x].v)) { seen.insert(nodes[x].v); tnodes.push_back(x); isT[x] = 1; }
        anc.assign(N, bitset<1024>());
        for (int x = ns; x < N; x++) { anc[x] = anc[nodes[x].a] | anc[nodes[x].b]; anc[x].set(nodes[x].a); anc[x].set(nodes[x].b); }
    }
    // removal set of R: R plus helpers used only inside; returns C. desc: descendants of R (kept, but not usable)
    int removal(const vector<int>& R, vector<char>& inX, vector<char>& desc) const {
        inX.assign(N, 0); desc.assign(N, 0); for (int t : R) inX[t] = 1;
        for (int x = N - 1; x >= ns; x--) {
            if (inX[x] || isT[x]) continue;
            if (cons[x].empty()) { inX[x] = 1; continue; }
            bool all = true; for (int z : cons[x]) if (!inX[z]) { all = false; break; }
            if (all) inX[x] = 1;
        }
        for (int t : R) desc[t] = 1;
        for (int x = ns; x < N; x++) if (!inX[x] && (desc[nodes[x].a] || desc[nodes[x].b])) desc[x] = 1;
        for (int t : R) desc[t] = 0;
        int C = 0; for (int x = ns; x < N; x++) C += inX[x]; return C;
    }
    // cut a helper h: h, all its descendants, and every helper used only inside; targets inside must regrow (R out)
    int removalCut(int h, vector<char>& inX, vector<char>& desc, vector<int>& R) const {
        inX.assign(N, 0); desc.assign(N, 0); inX[h] = 1;
        for (int x = h + 1; x < N; x++) if (nodes[x].op && (inX[nodes[x].a] || inX[nodes[x].b])) inX[x] = 1;
        for (int x = N - 1; x >= ns; x--) {
            if (inX[x] || isT[x]) continue;
            if (cons[x].empty()) { inX[x] = 1; continue; }
            bool all = true; for (int z : cons[x]) if (!inX[z]) { all = false; break; }
            if (all) inX[x] = 1;
        }
        R.clear(); for (int x = ns; x < N; x++) if (inX[x] && isT[x]) R.push_back(x);
        int C = 0; for (int x = ns; x < N; x++) C += inX[x]; return C;
    }
};
static long ST_TRY = 0, ST_ACC = 0, ST_EQ = 0, ST_RA = 0, ST_NOD = 0; static long HIST[8] = {0}; static long NCUT = 0;

// rebuild: remove inX, add new steps (pre + per-target), re-point kept consumers of removed values. false if not schedulable.
static bool rebuild(const St& S, const Puz& P, const vector<char>& inX, const vector<Step>& steps, vector<Node>& nn) {
    int N = S.N, ns = S.ns; const auto& nodes = S.nodes;
    vector<Node> pool; vector<double> key; unordered_map<ll, int> loc; vector<int> mp(N, -1);
    for (int x = 0; x < N; x++) if (!inX[x]) { mp[x] = pool.size(); pool.push_back(nodes[x]); key.push_back(x); }
    for (int x = 0; x < N; x++) if (!inX[x] && !loc.count(nodes[x].v)) loc[nodes[x].v] = mp[x];
    int cnt = 0;
    for (auto& s : steps) {
        auto ia = loc.find(s[0]), ib = loc.find(s[1]); if (ia == loc.end() || ib == loc.end()) return false;
        int a = ia->second, b = ib->second; ll v = apply((char)s[2], s[0], s[1]);
        pool.push_back({v, (char)s[2], a, b}); key.push_back(max(key[a], key[b]) + 0.0001 * (++cnt));
        if (!loc.count(v)) loc[v] = pool.size() - 1;
    }
    for (int x = ns; x < N; x++) if (!inX[x]) {
        for (int w = 0; w < 2; w++) { int o = w ? nodes[x].b : nodes[x].a; int m;
            if (mp[o] >= 0) m = mp[o]; else { auto it = loc.find(nodes[o].v); if (it == loc.end()) return false; m = it->second; }
            if (w) pool[mp[x]].b = m; else pool[mp[x]].a = m; }
    }
    int M = pool.size(), base0 = M - cnt;
    auto build = [&](const vector<double>& kk) {
        vector<int> perm(M); iota(perm.begin(), perm.end(), 0);
        stable_sort(perm.begin(), perm.end(), [&](int i, int j) { return kk[i] < kk[j]; });
        vector<int> iv(M); for (int i = 0; i < M; i++) iv[perm[i]] = i;
        nn.assign(M, Node());
        for (int i = 0; i < M; i++) { Node nd = pool[perm[i]]; if (nd.op) { nd.a = iv[nd.a]; nd.b = iv[nd.b]; } nn[i] = nd; }
        for (int i = 0; i < ns; i++) if (nn[i].op != 0 || nn[i].v != P.start[i]) return false;
        for (int i = ns; i < M; i++) if (nn[i].a >= i || nn[i].b >= i) return false;
        return regalloc(ns, nn, nullptr);
    };
    // kept consumers of a re-derived value must come after it: push them (and their descendants) after the new node
    for (int it = 0; it < 3; it++) { bool ch = false;
        for (int i = ns; i < M; i++) { double k = max(key[pool[i].a], key[pool[i].b]); if (key[i] <= k) { key[i] = k + 0.00001; ch = true; } }
        if (!ch) break; }
    if (build(key)) return true;
    vector<double> k2 = key;
    for (int i = M - 1; i >= base0; i--) {
        double mc = 1e18; for (int j = 0; j < M; j++) if (j != i && pool[j].op && (pool[j].a == i || pool[j].b == i)) mc = min(mc, k2[j]);
        if (mc < 1e17) k2[i] = max(key[i], mc - 0.000001 * (M - i));
    }
    return build(k2);
}

// re-derive the targets R (after removal) in several orders; pre: steps that are added first (shared helpers).
// returns best total cost (pre included) or -1; steps out.
static int rederiveGroup(const St& S, const vector<int>& R, const vector<char>& inX, const vector<char>& desc, const vector<Step>& pre, int cap, int nOrd, vector<Step>& outSteps) {
    vector<ll> vals; unordered_set<ll> seen;
    for (int x = 0; x < S.N; x++) if (!inX[x] && !desc[x] && seen.insert(S.nodes[x].v).second) vals.push_back(S.nodes[x].v);
    for (auto& s : pre) { ll v = apply((char)s[2], s[0], s[1]); if (!seen.count(s[0]) || !seen.count(s[1])) return -1; if (seen.insert(v).second) vals.push_back(v); }
    int bestCost = cap + 1; vector<int> ord(R.size()); iota(ord.begin(), ord.end(), 0);
    for (int o = 0; o < nOrd; o++) {
        shuffle(ord.begin(), ord.end(), rng);
        vector<ll> cur = vals; int cost = pre.size(); vector<Step> steps = pre; bool ok = true;
        for (size_t q = 0; q < ord.size() && ok; q++) {
            ll tv = S.nodes[R[ord[q]]].v; int left = ord.size() - q - 1;
            int maxd = min(DMAX, bestCost - 1 - cost - left);
            if (maxd < 0) { ok = false; break; }
            VS V; V.build(cur, maxd); vector<Step> st; int d = derive(tv, V, maxd, st, true);
            if (d < 0) { ok = false; break; }
            cost += d; for (auto& x : st) { steps.push_back(x); cur.push_back(apply((char)x[2], x[0], x[1])); }
        }
        if (ok && cost < bestCost) { bestCost = cost; outSteps = steps; }
    }
    return bestCost <= cap ? bestCost : -1;
}

// enumerate helpers h (one step from V) used by derivations of t of cost <= cap; m[h] = min cost of such a derivation
static void enumH(ll t, VS& S, int cap, unordered_map<ll, int>& m) {
    auto rec = [&](ll h, int c) { if (c > cap) return; auto it = m.find(h); if (it == m.end() || it->second > c) m[h] = c; };
    if (S.sorted.empty()) {
        for (size_t i = 0; i < S.V.size(); i++) S.sorted.push_back({S.V[i], -1});
        for (size_t i = 0; i < S.qv.size(); i++) S.sorted.push_back({S.qv[i], (int)i});
        sort(S.sorted.begin(), S.sorted.end());
    }
    auto cost = [&](ll x) { if (S.HS.get(x) >= 0) return 0; if (S.QM.get(x) >= 0) return 1; return 9; };
    // t = q op c, t = q op w (w in Q)
    for (size_t i = 0; i < S.qv.size(); i++) { ll q = S.qv[i];
        inv(t, q, [&](ll w, char, int) { int cw = cost(w); if (cw <= 1) { rec(q, 2 + cw); if (cw == 1 && w != q) rec(w, 3); } }); }
    auto& A_ = S.sorted; int n = A_.size();
    for (int ia = 0; ia < n; ia++) {
        ll A = A_[ia].first; if (A < 2) continue; int cA = A_[ia].second < 0 ? 0 : 1;
        if ((LL)A * A > (LL)t * 2) break;
        ll B0 = t / A; int pos = lower_bound(A_.begin(), A_.end(), make_pair(B0, INT_MIN)) - A_.begin();
        for (int ib = max(0, pos - KNB); ib < min(n, pos + KNB); ib++) {
            ll B = A_[ib].first; if (B < A) continue; int cB = A_[ib].second < 0 ? 0 : 1;
            LL P = (LL)A * B; if (P > (LL)LIM || P == t) continue;
            ll r = (ll)(P > t ? P - t : t - P); int cr = cost(r); if (cr > 1) continue;
            int c = cA + cB + cr + 2;
            if (cA) rec(A, c); if (cB) rec(B, c); if (cr) rec(r, c);
        }
    }
}
static Step stepOf(VS& S, ll h) { int i = S.QM.get(h); return S.qs[i]; }

int main(int argc, char** argv) {
    double SEC = argc > 1 ? atof(argv[1]) : 30; int KMAX = argc > 2 ? atoi(argv[2]) : 3;
    double T0 = argc > 3 ? atof(argv[3]) : 0.3; rng.seed(argc > 4 ? atoll(argv[4]) : 1); if (argc > 5) DMAX = atoi(argv[5]); if (argc > 6) KNB = atoi(argv[6]);
    double PSHARE = argc > 7 ? atof(argv[7]) : 0.0; double PCUT = getenv("PCUT") ? atof(getenv("PCUT")) : 0.0; int KCUT = getenv("KCUT") ? atoi(getenv("KCUT")) : 4; bool DIAG = PSHARE >= 2; if (DIAG) PSHARE = 0.3; int SCAN1 = argc > 8 ? atoi(argv[8]) : 0; int CONSTRUCT = argc > 9 ? atoi(argv[9]) : 0;
    string id;
    while (cin >> id) {
        Puz P; P.id = id; int ns, nt, np; cin >> P.L >> ns >> nt >> np; LIM = P.L;
        P.start.resize(ns); for (auto& x : P.start) cin >> x;
        P.tg.resize(nt); for (auto& x : P.tg) cin >> x;
        St S; S.ns = ns; vector<int> rg(NREG, -1);
        for (int i = 0; i < ns; i++) { S.nodes.push_back({P.start[i], 0, -1, -1}); rg[i] = i; }
        for (int k = 0; k < np; k++) { string op; int i, j, d; cin >> op >> i >> j >> d;
            int a = rg[i], b = rg[j]; S.nodes.push_back({apply(op[0], S.nodes[a].v, S.nodes[b].v), op[0], a, b}); rg[d] = S.nodes.size() - 1; }
        const int orig = np;
        set<ll> T(P.tg.begin(), P.tg.end()); for (ll s : P.start) T.erase(s); S.T = &T;
        vector<Node> best = S.nodes; int bestLen = orig, curLen = orig;
        auto t0 = chrono::steady_clock::now();
        auto el = [&]() { return chrono::duration<double>(chrono::steady_clock::now() - t0).count(); };
        long nShare = 0, nShareCand = 0;
        if (CONSTRUCT) {  // build from scratch: cheapest target first (exhaustive depth <= DMAX); grow the base when nothing is reachable
            vector<ll> cur(P.start.begin(), P.start.end()); vector<Step> all; set<ll> rem = T; int grow = 0;
            ll tmax = *T.rbegin();
            while (!rem.empty() && (int)all.size() < 2000) {
                VS V; V.build(cur, 2);
                int bc = 99; ll bt = 0; vector<Step> bs; int ties = 0;
                vector<ll> rv(rem.begin(), rem.end()); shuffle(rv.begin(), rv.end(), rng); if (rv.size() > 6) rv.resize(6);
                for (ll t : rv) { vector<Step> st; int d = derive(t, V, min(DMAX, bc), st, true);
                    if (d < 0) continue; if (d < bc) { bc = d; bt = t; bs = st; ties = 1; } else if (d == bc && rng() % (++ties) == 0) { bt = t; bs = st; } }
                if (bc <= DMAX) { for (auto& x : bs) { all.push_back(x); cur.push_back(apply((char)x[2], x[0], x[1])); } rem.erase(bt); continue; }
                // growth: the Q value whose square is nearest (in log) to a random remaining target's square root band
                ll tt = *next(rem.begin(), rng() % rem.size()); double goal = pow((double)tt, 0.5 * (1.0 + 0.0 * grow));
                double ml = 0; for (ll v : cur) ml = max(ml, (double)v);
                double g = min(goal, ml * ml); ll bh = 0; double bd = 1e18;
                for (size_t i = 0; i < V.qv.size(); i++) { double d = fabs(log((double)V.qv[i]) - log(g)) + (rng() % 1000) * 1e-4; if (d < bd) { bd = d; bh = V.qv[i]; } }
                all.push_back(V.qs[V.QM.get(bh)]); cur.push_back(bh); grow++;
            }
            (void)tmax;
            // to nodes
            vector<Node> nn; unordered_map<ll, int> loc;
            for (int i = 0; i < ns; i++) { nn.push_back({P.start[i], 0, -1, -1}); if (!loc.count(P.start[i])) loc[P.start[i]] = i; }
            for (auto& x : all) { ll v = apply((char)x[2], x[0], x[1]); nn.push_back({v, (char)x[2], loc[x[0]], loc[x[1]]}); if (!loc.count(v)) loc[v] = nn.size() - 1; }
            bool ra = regalloc(ns, nn, nullptr);
            fprintf(stderr, "%s construct len %zu (pool %d) grow %d regalloc %d\n", P.id.c_str(), nn.size() - ns, orig, grow, (int)ra);
            if (ra) { S.nodes = nn; curLen = nn.size() - ns; }
        }
        if (SCAN1) {  // (b) single-target pass with the deep product shapes: every target, every target pair sharing ancestors
            bool any = true; int rounds = 0;
            while (any && rounds++ < 5) { any = false; S.index();
                vector<vector<int>> groups;
                if (SCAN1 != 3) for (int t : S.tnodes) groups.push_back({t});
                if (SCAN1 == 3) for (int x = ns; x < S.N; x++) if (!S.isT[x]) groups.push_back({x});
                if (SCAN1 >= 2) for (size_t i = 0; i < S.tnodes.size(); i++) for (size_t j = i + 1; j < S.tnodes.size(); j++)
                    if ((S.anc[S.tnodes[i]] & S.anc[S.tnodes[j]]).count() > 0) groups.push_back({S.tnodes[i], S.tnodes[j]});
                for (auto& R : groups) {
                    vector<char> inX, desc; int C = S.removal(R, inX, desc);
                    if (C <= (int)R.size()) continue;
                    vector<Step> steps; int cost = rederiveGroup(S, R, inX, desc, {}, C - 1, R.size() == 1 ? 1 : 2, steps);
                    if (cost < 0) continue;
                    vector<Node> nn; if (!rebuild(S, P, inX, steps, nn)) continue;
                    vector<array<ll, 4>> prog; regalloc(ns, nn, &prog);
                    if (!replay(P, prog)) continue;
                    S.nodes = nn; curLen = nn.size() - ns; best = nn; bestLen = curLen; any = true;
                    fprintf(stderr, "%s scan R=%zu C=%d -> %d len %d\n", P.id.c_str(), R.size(), C, cost, curLen);
                    break;
                }
            }
        }
        if (DIAG) {  // diagnostic scan: for every target, helpers h giving a derivation at its own cone cost; count shared h
            S.index(); unordered_map<ll, vector<int>> useH; long sumC = 0; int nt1 = 0;
            for (int t : S.tnodes) {
                vector<char> iX, dS; int Ct = S.removal({t}, iX, dS); sumC += Ct;
                vector<ll> vv; unordered_set<ll> sn;
                for (int x = 0; x < S.N; x++) if (!iX[x] && !dS[x] && sn.insert(S.nodes[x].v).second) vv.push_back(S.nodes[x].v);
                VS W; W.build(vv, 2); unordered_map<ll, int> mt; enumH(S.nodes[t].v, W, Ct, mt);
                if (!mt.empty()) nt1++;
                for (auto& kv : mt) useH[kv.first].push_back(t);
            }
            int sh2 = 0, sh3 = 0, got = 0;
            for (auto& kv : useH) if (kv.second.size() >= 2) {
                sh2++; if (kv.second.size() >= 3) sh3++;
                // verify jointly
                vector<int> R = kv.second; if (R.size() > 4) R.resize(4);
                vector<char> inX, desc; int C = S.removal(R, inX, desc);
                vector<ll> vr; unordered_set<ll> sr; for (int x = 0; x < S.N; x++) if (!inX[x] && !desc[x] && sr.insert(S.nodes[x].v).second) vr.push_back(S.nodes[x].v);
                VS VR; VR.build(vr, 2); if (VR.QM.get(kv.first) < 0) continue;
                vector<Step> pre = {stepOf(VR, kv.first)}, steps;
                int cost = rederiveGroup(S, R, inX, desc, pre, C - 1, 4, steps);
                if (cost >= 0) { vector<Node> nn; if (rebuild(S, P, inX, steps, nn)) { got++; S.nodes = nn; S.index(); curLen = nn.size() - ns;
                    fprintf(stderr, "%s share h=%lld R=%zu C=%d -> %d\n", P.id.c_str(), kv.first, R.size(), C, cost); break; } }
            }
            fprintf(stderr, "%s diag targets %zu with_h %d sumC %ld shared_h2 %d shared_h3 %d gains %d len %d\n", P.id.c_str(), S.tnodes.size(), nt1, sumC, sh2, sh3, got, curLen);
            if (curLen < bestLen) { vector<array<ll, 4>> prog; regalloc(ns, S.nodes, &prog); if (replay(P, prog)) { best = S.nodes; bestLen = curLen; } else { S.nodes = best; curLen = bestLen; } }
        }
        while (el() < SEC) {
            double temp = T0 * (1 - el() / SEC);
            S.index();
            vector<int> R; vector<Step> pre; vector<char> inX, desc;
            int t0n = S.tnodes[rng() % S.tnodes.size()];
            bool share = (rng() % 1000) < PSHARE * 1000;
            bool cut = !share && (rng() % 1000) < PCUT * 1000;
            int Ccut = -1;
            if (cut) {
                vector<int> hs; for (int x = ns; x < S.N; x++) if (!S.isT[x] && S.cons[x].size() >= 2) hs.push_back(x);
                if (hs.empty()) continue;
                int h = hs[rng() % hs.size()];
                Ccut = S.removalCut(h, inX, desc, R);
                if (R.empty() || (int)R.size() > KCUT) continue;
                NCUT++;
            } else if (share) {
                // shared-helper move: helpers h that give t0 an equal-cost derivation; find other targets that also use h
                vector<int> R0 = {t0n}; int C0 = S.removal(R0, inX, desc);
                vector<ll> vals; unordered_set<ll> seen;
                for (int x = 0; x < S.N; x++) if (!inX[x] && !desc[x] && seen.insert(S.nodes[x].v).second) vals.push_back(S.nodes[x].v);
                VS V; V.build(vals, 2); unordered_map<ll, int> m0; enumH(S.nodes[t0n].v, V, C0, m0);
                if (m0.empty()) continue;
                // pick other targets close in the DAG, test which also use some h of m0 at their own cone cost
                vector<int> others; for (int t : S.tnodes) if (t != t0n) others.push_back(t);
                shuffle(others.begin(), others.end(), rng); if (others.size() > 8) others.resize(8);
                unordered_map<ll, int> cntH;
                for (int t : others) {
                    vector<char> iX, dS; int Ct = S.removal({t}, iX, dS);
                    vector<ll> vv; unordered_set<ll> sn;
                    for (int x = 0; x < S.N; x++) if (!iX[x] && !dS[x] && sn.insert(S.nodes[x].v).second) vv.push_back(S.nodes[x].v);
                    VS W; W.build(vv, 2); unordered_map<ll, int> mt; enumH(S.nodes[t].v, W, Ct, mt);
                    for (auto& kv : mt) if (m0.count(kv.first)) { cntH[kv.first]++; }
                    // remember which targets use which h
                    for (auto& kv : mt) if (m0.count(kv.first) && cntH[kv.first] == 1) {}
                    if (!mt.empty()) for (auto& kv : mt) if (m0.count(kv.first)) { R.push_back(t); break; }
                }
                nShareCand += R.size();
                if (R.empty()) continue;
                // choose the h shared by most
                ll hb = 0; int hc = 0; for (auto& kv : cntH) if (kv.second > hc || (kv.second == hc && rng() % 2)) { hb = kv.first; hc = kv.second; }
                R.insert(R.begin(), t0n); if (R.size() > 4) R.resize(4);
                S.removal(R, inX, desc);
                vector<ll> vr; unordered_set<ll> sr; for (int x = 0; x < S.N; x++) if (!inX[x] && !desc[x] && sr.insert(S.nodes[x].v).second) vr.push_back(S.nodes[x].v);
                VS VR; VR.build(vr, 2); if (VR.QM.get(hb) < 0) continue;
                pre = {stepOf(VR, hb)}; nShare++;
            } else {
                int k = 1 + rng() % KMAX; R = {t0n};
                if (k > 1) {
                    vector<pair<int, int>> sc;
                    for (int t : S.tnodes) if (t != t0n) sc.push_back({-(int)(S.anc[t] & S.anc[t0n]).count() * 16 - (int)(rng() % 16), t});
                    sort(sc.begin(), sc.end());
                    int pool = min((int)sc.size(), 3 * k);
                    vector<int> pick; for (int i = 0; i < pool; i++) pick.push_back(sc[i].second);
                    shuffle(pick.begin(), pick.end(), rng);
                    for (int i = 0; i < k - 1 && i < (int)pick.size(); i++) R.push_back(pick[i]);
                }
            }
            int C = cut ? Ccut : S.removal(R, inX, desc);
            vector<Step> steps;
            int cost = rederiveGroup(S, R, inX, desc, pre, C + 1, R.size() <= 2 ? 2 : 3, steps);
            ST_TRY++;
            if (cost < 0) { ST_NOD++; continue; }
            int delta = cost - C; HIST[min(7, max(0, delta + 3))]++;
            if (delta > 0 && !(temp > 0 && exp(-delta / temp) > (rng() % 1000000) / 1e6)) continue;
            vector<Node> nn;
            if (!rebuild(S, P, inX, steps, nn)) { ST_RA++; continue; }
            int newLen = nn.size() - ns;
            ST_ACC++; if (newLen == curLen) ST_EQ++;
            S.nodes = nn; curLen = newLen;
            if (curLen < bestLen) {
                vector<array<ll, 4>> prog; regalloc(ns, S.nodes, &prog);
                if (replay(P, prog) && (int)prog.size() == curLen) { best = S.nodes; bestLen = curLen;
                    fprintf(stderr, "%s %.1fs len %d (orig %d)%s\n", P.id.c_str(), el(), bestLen, orig, share ? " [share]" : cut ? " [cut]" : ""); }
                else { fprintf(stderr, "%s replay failed\n", P.id.c_str()); S.nodes = best; curLen = bestLen; }
            }
        }
        fprintf(stderr, "%s done best %d orig %d  tries %ld acc %ld eq %ld ra_fail %ld noderiv %ld share %ld/%ld cut %ld hist(-3..+4) %ld %ld %ld %ld %ld %ld %ld %ld\n", P.id.c_str(), bestLen, orig, ST_TRY, ST_ACC, ST_EQ, ST_RA, ST_NOD, nShare, nShareCand, NCUT, HIST[0],HIST[1],HIST[2],HIST[3],HIST[4],HIST[5],HIST[6],HIST[7]);
        ST_TRY = ST_ACC = ST_EQ = ST_RA = ST_NOD = NCUT = 0; for (auto& h : HIST) h = 0;
        if (bestLen < orig) {
            vector<array<ll, 4>> prog; regalloc(ns, best, &prog);
            if (replay(P, prog)) {
                printf("%s %zu", P.id.c_str(), prog.size());
                for (auto& in : prog) printf(" %c %lld %lld %lld", (char)in[0], in[1], in[2], in[3]);
                printf("\n"); fflush(stdout);
            }
        }
    }
}
