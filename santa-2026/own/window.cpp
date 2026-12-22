// Own "window layer with lifetimes" rebuild for Santa 2026 (written from scratch; no third-party code).
//
// layer.cpp showed that one fixed shared layer (always live, <= 44 values) cannot reach the pool: the pool's shared
// values are born and die along the program. Here the layer is local in time: a WINDOW of W targets (consecutive in
// program order, or the targets that share the most ancestors with a seed target) is cut out together with every helper
// used only inside the window (S.removal). The window is then re-solved as its own small layer problem:
//   state = an ordered list H of new values (each one step from the kept values + earlier H), every window target is
//   either in H (cost 0) or derived privately from kept values + H (exhaustive depth 1..3 + A*B+-r up to depth 7);
//   cost  = |H| + sum of private costs  (to beat: C = size of the cut)
//   moves = add a value one step from kept+H (random pair, or an intermediate of a target's private derivation, which
//           can then be shared), remove a value of H (dependents are re-made in one step if possible, else dropped),
//           simulated annealing on the cost.
// Kept values whose consumers were all cut die earlier, so the window's new values can use those registers: every new
// program is rebuilt in place (rebuild), register-allocated (<= 48 live) and replayed before it is accepted. Equal-cost
// windows are accepted too (plateau), so later windows see a different program.
//
// in : rederive/lns text format.  out: "id n op i j d ..." for improved puzzles.
// usage: ./window SECONDS_PER_PUZZLE WMAX SECONDS_PER_WINDOW T0 SEED
#define main lns_main
#include "lns.cpp"
#undef main

struct HV { ll v; Step s; };
static unordered_set<ll> KEEP;  // kept (usable) values of the current window

// try to make v in one step from the set `pre` (hash set); returns false if impossible
static bool oneStep(ll v, const unordered_set<ll>& pre, const vector<ll>& preV, Step& s) {
    for (ll c : preV) { bool f = false;
        inv(v, c, [&](ll w, char op, int ord) { if (!f && pre.count(w)) { s = mk(w, c, op, ord); f = true; } });
        if (f) return true; }
    if (v % 2 == 0 && pre.count(v / 2)) { s = {v / 2, v / 2, '+'}; return true; }
    ll r = (ll)sqrtl((long double)v); for (ll q = max(1LL, r - 1); q <= r + 1; q++) if ((LL)q * q == v && pre.count(q)) { s = {q, q, '*'}; return true; }
    return false;
}
// make H consistent: every value one step from kept + earlier H (re-made if its step broke, else dropped)
static void repair(vector<HV>& H, const vector<ll>& keptV) {
    unordered_set<ll> pre(KEEP); vector<ll> preV(keptV); vector<HV> out;
    for (auto& h : H) {
        if (pre.count(h.v)) continue;
        if (!(pre.count(h.s[0]) && pre.count(h.s[1]))) { Step s; if (!oneStep(h.v, pre, preV, s)) continue; h.s = s; }
        out.push_back(h); pre.insert(h.v); preV.push_back(h.v);
    }
    H.swap(out);
}
// cost of the window state; per-target private steps out. An unreachable target costs DMAX+1 plus a residual term
// (how close the nearest product of two values of kept+H(+1 step) gets), so the search has a slope; such states are
// marked infeasible (cost >= 1000) and are never turned into a program.
static double resid(ll t, VS& S) {
    if (S.sorted.empty()) { for (ll v : S.V) S.sorted.push_back({v, -1}); for (size_t q = 0; q < S.qv.size(); q++) S.sorted.push_back({S.qv[q], (int)q}); sort(S.sorted.begin(), S.sorted.end()); }
    double br = (double)t;
    for (auto& pa : S.sorted) { ll A = pa.first; if (A < 2) continue; if ((LL)A * A > (LL)t * 2) break;
        int pos = lower_bound(S.sorted.begin(), S.sorted.end(), make_pair(t / A, INT_MIN)) - S.sorted.begin();
        for (int ib = max(0, pos - 1); ib < min((int)S.sorted.size(), pos + 2); ib++) { LL P2 = (LL)A * S.sorted[ib].first; double r = fabs((double)((LL)t - P2)); if (r < br) br = r; } }
    return log2(br + 1) / 8.0;
}
static double evalW(const vector<HV>& H, const vector<ll>& keptV, const vector<ll>& tg, int cap, vector<vector<Step>>& st) {
    vector<ll> L(keptV); for (auto& h : H) L.push_back(h.v);
    VS S; S.build(L, 2); double tot = H.size(); bool feas = true; st.assign(tg.size(), {});
    for (size_t i = 0; i < tg.size(); i++) {
        int d = derive(tg[i], S, DMAX, st[i], true);
        if (d < 0) { feas = false; tot += DMAX + 1 + resid(tg[i], S); st[i].clear(); } else tot += d;
    }
    (void)cap;
    return feas ? tot : tot + 1000;
}

// guided move (12-22): pick a target t and a value A of kept+H, aim at q = t / A, and add the B = x*y (+- z), x,y,z in
// kept+H, that leaves the smallest |t - A*B|. Adds B (one or two values); derive() then closes t = A*B +- r.
static bool guided(ll t, const vector<ll>& pool, vector<HV>& H2) {
    vector<ll> so(pool); sort(so.begin(), so.end()); so.erase(unique(so.begin(), so.end()), so.end());
    double br = 1e300; ll X = 0, Y = 0, Z = 0; char zo = 0;
    auto near = [&](ll w, auto&& f) { int k = lower_bound(so.begin(), so.end(), w) - so.begin(); for (int i = max(0, k - 1); i < min((int)so.size(), k + 1); i++) f(so[i]); };
    for (int tr = 0; tr < 6; tr++) {
        ll A = so[rng() % so.size()]; if (A < 2 || t / A < 4) continue; ll q = t / A;
        auto tryB = [&](LL B, ll x, ll y, ll z, char o) { if (B < 1 || B > LIM) return; double r = fabs((double)((LL)t - (LL)A * B)) * (1 + (rng() % 1000) / 200.0); if (r < br) { br = r; X = x; Y = y; Z = z; zo = o; } };
        for (ll x : so) { if (x < 2 || (LL)x * x > (LL)q * 4) continue;
            near(q / x, [&](ll y) { LL B = (LL)x * y; if (B > LIM) return; tryB(B, x, y, 0, 0); ll d = q - (ll)B;
                if (d > 0) near(d, [&](ll z) { tryB(B + z, x, y, z, '+'); }); else if (d < 0) near(-d, [&](ll z) { if (B > z) tryB(B - z, x, y, z, '-'); }); }); }
    }
    if (br > 1e299) return false;
    ll P = X * Y; H2.push_back({P, {X, Y, '*'}});
    if (zo) H2.push_back({zo == '+' ? P + Z : P - Z, {P, Z, zo}});
    return true;
}

int main(int argc, char** argv) {
    double SEC = argc > 1 ? atof(argv[1]) : 60; int WMAX = argc > 2 ? atoi(argv[2]) : 6;
    double WSEC = argc > 3 ? atof(argv[3]) : 2.0; double T0 = argc > 4 ? atof(argv[4]) : 0.5;
    rng.seed(argc > 5 ? atoll(argv[5]) : 1);
    string id;
    while (cin >> id) {
        Puz P; P.id = id; int ns, nt, np; cin >> P.L >> ns >> nt >> np; LIM = P.L;
        P.start.resize(ns); for (auto& x : P.start) cin >> x;
        P.tg.resize(nt); for (auto& x : P.tg) cin >> x;
        St S; S.ns = ns; vector<int> rg(NREG, -1);
        for (int i = 0; i < ns; i++) { S.nodes.push_back({P.start[i], 0, -1, -1}); rg[i] = i; }
        for (int k = 0; k < np; k++) { string op; int i, j, d; cin >> op >> i >> j >> d;
            int a = rg[i], b = rg[j]; S.nodes.push_back({apply(op[0], S.nodes[a].v, S.nodes[b].v), op[0], a, b}); rg[d] = S.nodes.size() - 1; }
        set<ll> T(P.tg.begin(), P.tg.end()); for (ll s : P.start) T.erase(s); S.T = &T;
        const int orig = np; int curLen = np; vector<Node> best = S.nodes; int bestLen = np;
        auto t0 = chrono::steady_clock::now(); auto el = [&]() { return chrono::duration<double>(chrono::steady_clock::now() - t0).count(); };
        long nWin = 0, nEq = 0, nBetter = 0, nRA = 0, nSkip = 0; long sumC = 0;
        while (el() < SEC) {
            S.index(); int K = S.tnodes.size(); if (K < 2) break;
            int W = 2 + rng() % max(1, WMAX - 1); W = min(W, K);
            vector<int> R;
            if (rng() % 2) { int s = rng() % (K - W + 1); for (int q = 0; q < W; q++) R.push_back(S.tnodes[s + q]); }
            else { int seed = S.tnodes[rng() % K]; vector<pair<int,int>> sc;
                for (int t : S.tnodes) if (t != seed) sc.push_back({-(int)((S.anc[t] & S.anc[seed]).count() * 16 + rng() % 16), t});
                sort(sc.begin(), sc.end()); R.push_back(seed); for (int q = 0; q < W - 1 && q < (int)sc.size(); q++) R.push_back(sc[q].second); }
            vector<char> inX, desc; int C = S.removal(R, inX, desc);
            if (C <= (int)R.size()) { nSkip++; continue; }
            nWin++; sumC += C;
            vector<ll> keptV; KEEP.clear();
            for (int x = 0; x < S.N; x++) if (!inX[x] && !desc[x] && KEEP.insert(S.nodes[x].v).second) keptV.push_back(S.nodes[x].v);
            vector<ll> tg; for (int t : R) tg.push_back(S.nodes[t].v);
            // initial H: the cut values in program order (targets included; a target in H costs 0)
            vector<HV> H; for (int x = ns; x < S.N; x++) if (inX[x]) H.push_back({S.nodes[x].v, {S.nodes[S.nodes[x].a].v, S.nodes[S.nodes[x].b].v, S.nodes[x].op}});
            repair(H, keptV);
            static int FROM0 = getenv("FROM0") ? atoi(getenv("FROM0")) : 0;
            if (FROM0) H.clear();  // diagnostic: rebuild the window from nothing (can the search get back to C?)
            vector<vector<Step>> st; double cur = evalW(H, keptV, tg, C + 3, st);
            if (cur > C && !FROM0) continue;  // should not happen
            double start = cur;
            double bestW = 1e9; vector<HV> bestH; vector<vector<Step>> bestSt;
            auto w0 = chrono::steady_clock::now(); auto wel = [&]() { return chrono::duration<double>(chrono::steady_clock::now() - w0).count(); };
            static int NMV = getenv("NOGUIDE") ? 4 : 7;  // 4..6 = guided
            while (wel() < WSEC) {
                double temp = T0 * (1 - wel() / WSEC);
                vector<HV> H2 = H; int mv = rng() % NMV;
                if (mv == 0 && !H2.empty()) { H2.erase(H2.begin() + rng() % H2.size()); repair(H2, keptV); }
                else if (mv == 1) {  // promote an intermediate of a private derivation into H (sharable)
                    vector<pair<int,int>> c; for (size_t i = 0; i < st.size(); i++) for (size_t j = 0; j < st[i].size(); j++) c.push_back({i, j});
                    if (c.empty()) continue; auto pr = c[rng() % c.size()];
                    for (int j = 0; j <= pr.second; j++) { Step s = st[pr.first][j]; ll v = apply((char)s[2], s[0], s[1]);
                        bool dup = KEEP.count(v); for (auto& h : H2) if (h.v == v) dup = true; if (!dup) H2.push_back({v, s}); }
                    repair(H2, keptV);
                } else if (mv >= 4) {
                    vector<ll> pool(keptV); for (auto& h : H2) pool.push_back(h.v);
                    if (!guided(tg[rng() % tg.size()], pool, H2)) continue;
                    repair(H2, keptV);
                    if (rng() % 2 && H2.size() > 2) { H2.erase(H2.begin() + rng() % (H2.size() - 1)); repair(H2, keptV); }  // swap
                } else {  // add a random value one step from kept + H (prefer recent / H values as one operand)
                    vector<ll> pool(keptV); for (auto& h : H2) pool.push_back(h.v);
                    ll a = (!H2.empty() && rng() % 2) ? H2[rng() % H2.size()].v : pool[rng() % pool.size()]; ll b = pool[rng() % pool.size()];
                    vector<pair<ll, Step>> c; combos(a, b, [&](ll v, char op, int ord) { c.push_back({v, ord ? Step{b, a, op} : Step{a, b, op}}); });
                    if (c.empty()) continue; auto pk = c[rng() % c.size()];
                    if (KEEP.count(pk.first)) continue; bool dup = false; for (auto& h : H2) if (h.v == pk.first) dup = true; if (dup) continue;
                    // insert at a random position after its operands
                    if (mv == 3 && !H2.empty()) { H2.insert(H2.begin() + rng() % (H2.size() + 1), HV{pk.first, pk.second}); repair(H2, keptV); }
                    else H2.push_back({pk.first, pk.second});
                }
                vector<vector<Step>> st2; double nw = evalW(H2, keptV, tg, 0, st2);
                if (nw <= cur || (temp > 0 && exp(-(nw - cur) / temp) > (rng() % 1000000) / 1e6)) { H = H2; st = st2; cur = nw;
                    if (cur < bestW) { bestW = cur; bestH = H; bestSt = st; } }
            }
            static int DIAGW = getenv("DIAGW") ? atoi(getenv("DIAGW")) : 0;
            if (DIAGW) fprintf(stderr, "  win W=%zu C=%d start %.1f best %.1f |H| %zu\n", R.size(), C, start, bestW, bestH.size());
            if (bestW > C) continue;
            if (bestW == C && rng() % 3) continue;  // plateau: sometimes
            vector<Step> steps; for (auto& h : bestH) steps.push_back(h.s); for (auto& s : bestSt) for (auto& x : s) steps.push_back(x);
            vector<Node> nn; if (!rebuild(S, P, inX, steps, nn)) { nRA++; continue; }
            vector<array<ll, 4>> prog; if (!regalloc(ns, nn, &prog) || !replay(P, prog)) { nRA++; continue; }
            S.nodes = nn; curLen = nn.size() - ns;
            if (bestW < C) { nBetter++; fprintf(stderr, "%s window W=%zu C=%d -> %.0f  len %d  (%.0fs)\n", P.id.c_str(), R.size(), C, bestW, curLen, el()); }
            else nEq++;
            if (curLen < bestLen) { bestLen = curLen; best = nn; }
        }
        fprintf(stderr, "%s done pool %d -> %d  windows %ld (avg cut %.1f) better %ld plateau %ld regfail %ld skip %ld\n", P.id.c_str(), orig, bestLen,
                nWin, nWin ? (double)sumC / nWin : 0.0, nBetter, nEq, nRA, nSkip);
        if (bestLen < orig) {
            vector<array<ll, 4>> prog; regalloc(ns, best, &prog);
            if (replay(P, prog)) { printf("%s %zu", P.id.c_str(), prog.size()); for (auto& in : prog) printf(" %c %lld %lld %lld", (char)in[0], in[1], in[2], in[3]); printf("\n"); fflush(stdout); }
        }
    }
}
