// Own "middle layer" formulation for Santa 2026 (written from scratch; no third-party code).
// A program = a shared LAYER (values built one step each from starts and earlier layer values; they stay live) plus, for
// every target, its own private derivation from the layer (temporaries that die at once). Cost = |layer| + sum_t cost_t.
//   1. read the pool program, split it into layer (values used by 2+ targets or by other layer values) and private cones;
//      re-derive each target from the layer alone (exhaustive depth 1..3 + A*B+-r up to depth 7) -> how faithful the split is.
//   2. anneal the layer: remove a layer value (and layer values that cannot be re-made in one step without it), add a value
//      one step from the layer, or swap; every target whose derivation used a removed value, or (on add) every target,
//      is re-derived. Live-layer size is capped (LMAX) so the result can fit 48 registers next to the temporaries.
//   3. the best layer is turned into a program (layer in build order, then each target's steps), register-allocated and
//      replayed; printed only if shorter than the input.
// usage: ./layer SECONDS LMAX T0 SEED < in.txt > better.txt
#define main lns_main
#include "lns.cpp"
#undef main

struct Layer {
    vector<ll> vals; vector<Step> how;  // how[i] builds vals[i] from earlier values (starts have op 0)
};
static int NS0; static int FROM_SCRATCH = 0;

// derive each target from the layer value set; returns total private cost and per-target steps
static int evalTargets(const vector<ll>& L, const vector<ll>& tg, vector<vector<Step>>& st, vector<int>& cost, const vector<int>* only) {
    VS S; S.build(L, 2); int tot = 0;
    for (size_t i = 0; i < tg.size(); i++) {
        if (only && !(*only)[i]) { tot += cost[i]; continue; }
        vector<Step> s; int d = derive(tg[i], S, DMAX, s, true);
        if (d < 0) {  // surrogate for unreachable targets: how close the nearest product of two layer(+1 step) values gets
            if (S.sorted.empty()) { for (ll v : S.V) S.sorted.push_back({v, -1}); for (size_t q = 0; q < S.qv.size(); q++) S.sorted.push_back({S.qv[q], (int)q}); sort(S.sorted.begin(), S.sorted.end()); }
            double br = 1e30; ll t = tg[i];
            for (auto& pa : S.sorted) { ll A = pa.first; if (A < 2) continue; if ((LL)A * A > (LL)t * 2) break;
                int pos = lower_bound(S.sorted.begin(), S.sorted.end(), make_pair(t / A, INT_MIN)) - S.sorted.begin();
                for (int ib = max(0, pos - 1); ib < min((int)S.sorted.size(), pos + 2); ib++) { LL P2 = (LL)A * S.sorted[ib].first; double r = fabs((double)((LL)t - P2)); if (r < br) br = r; } }
            if (br > 1e29) br = (double)t;
            d = 8 + (int)(log2(br + 1) / 4); s.clear(); }
        cost[i] = d; st[i] = s; tot += d;
    }
    return tot;
}

int main(int argc, char** argv) {
    double SEC = argc > 1 ? atof(argv[1]) : 60; int LMAX = argc > 2 ? atoi(argv[2]) : 44; double T0 = argc > 3 ? atof(argv[3]) : 1.0;
    rng.seed(argc > 4 ? atoll(argv[4]) : 1); FROM_SCRATCH = argc > 5 ? atoi(argv[5]) : 0;
    string id;
    while (cin >> id) {
        Puz P; P.id = id; int ns, nt, np; cin >> P.L >> ns >> nt >> np; LIM = P.L; NS0 = ns;
        P.start.resize(ns); for (auto& x : P.start) cin >> x;
        P.tg.resize(nt); for (auto& x : P.tg) cin >> x;
        St S; S.ns = ns; vector<int> rg(NREG, -1);
        for (int i = 0; i < ns; i++) { S.nodes.push_back({P.start[i], 0, -1, -1}); rg[i] = i; }
        for (int k = 0; k < np; k++) { string op; int i, j, d; cin >> op >> i >> j >> d;
            int a = rg[i], b = rg[j]; S.nodes.push_back({apply(op[0], S.nodes[a].v, S.nodes[b].v), op[0], a, b}); rg[d] = S.nodes.size() - 1; }
        set<ll> T(P.tg.begin(), P.tg.end()); for (ll s : P.start) T.erase(s); S.T = &T; S.index();
        // private = union of exclusive cones of all targets (target nodes with no consumer outside their cone)
        vector<char> priv(S.N, 0);
        for (int t : S.tnodes) { vector<char> inX, desc; S.removal({t}, inX, desc);
            bool external = false; for (int z : S.cons[t]) if (!inX[z]) external = true;
            if (external) continue;  // a target used by others stays in the layer
            for (int x = ns; x < S.N; x++) if (inX[x]) priv[x] = 1; }
        vector<ll> L; unordered_set<ll> inL;
        for (int x = 0; x < S.N; x++) if (!priv[x] && inL.insert(S.nodes[x].v).second) L.push_back(S.nodes[x].v);
        if (FROM_SCRATCH) { L.assign(P.start.begin(), P.start.end()); inL = unordered_set<ll>(L.begin(), L.end()); }
        vector<ll> tg; for (ll t : T) if (!inL.count(t)) tg.push_back(t);
        vector<vector<Step>> st(tg.size()); vector<int> cost(tg.size(), 0);
        int priv0 = evalTargets(L, tg, st, cost, nullptr);
        int layerN = (int)L.size() - ns;
        // peak live of the layer if kept alive all along = |L|
        fprintf(stderr, "%s pool %d  layer %d (live %zu) + private %d = %d  (unreachable targets %ld)\n", P.id.c_str(), np, layerN, L.size(), priv0, layerN + priv0,
                count(cost.begin(), cost.end(), 99));
        // ---- anneal the layer ----
        int cur = layerN + priv0, best = cur; vector<ll> bestL = L; auto bestSt = st; auto bestCost = cost;
        auto t0 = chrono::steady_clock::now(); auto el = [&]() { return chrono::duration<double>(chrono::steady_clock::now() - t0).count(); };
        long moves = 0, acc = 0;
        while (el() < SEC) {
            double temp = T0 * (1 - el() / SEC); moves++;
            vector<ll> L2 = L; int mv = rng() % 3;
            if (mv != 1 && (int)L2.size() > ns) {  // remove a non-start layer value
                int i = ns + rng() % (L2.size() - ns); L2.erase(L2.begin() + i);
                // drop layer values that can no longer be made in one step from earlier ones (keep order)
                for (bool ch = true; ch;) { ch = false; unordered_set<ll> pre;
                    for (size_t j = 0; j < L2.size(); j++) { if ((int)j >= ns) { bool ok = false;
                            for (ll a : pre) { for (ll b : pre) { combos(a, b, [&](ll v, char, int) { if (v == L2[j]) ok = true; }); if (ok) break; } if (ok) break; }
                            if (!ok) { L2.erase(L2.begin() + j); ch = true; break; } }
                        pre.insert(L2[j]); } }
            }
            if (mv != 0) {  // add a value one step from the layer (random pair, random op)
                if ((int)L2.size() >= LMAX) continue;
                ll a = L2[rng() % L2.size()], b = L2[rng() % L2.size()]; vector<ll> c;
                combos(a, b, [&](ll v, char, int) { c.push_back(v); });
                if (c.empty()) continue; ll v = c[rng() % c.size()];
                if (find(L2.begin(), L2.end(), v) != L2.end()) continue; L2.push_back(v);
            }
            vector<vector<Step>> st2 = st; vector<int> cost2 = cost;
            int pr = evalTargets(L2, tg, st2, cost2, nullptr);
            int nw = (int)L2.size() - ns + pr;
            if (nw <= cur || (temp > 0 && exp(-(nw - cur) / temp) > (rng() % 1000000) / 1e6)) { L = L2; st = st2; cost = cost2; cur = nw; acc++;
                if (cur < best) { best = cur; bestL = L; bestSt = st; bestCost = cost; } }
        }
        fprintf(stderr, "%s anneal best %d (start %d, pool %d) moves %ld acc %ld layer %zu\n", P.id.c_str(), best, layerN + priv0, np, moves, acc, bestL.size());
        if (best >= np) continue;
        // ---- build the program: layer values in order, then targets ----
        vector<Step> steps; unordered_set<ll> have(P.start.begin(), P.start.end());
        for (size_t j = ns; j < bestL.size(); j++) { ll v = bestL[j]; bool done = false;
            for (ll a : have) { for (ll b : have) { combos(a, b, [&](ll w, char op, int ord) { if (!done && w == v) { steps.push_back(ord ? Step{b, a, op} : Step{a, b, op}); done = true; } }); if (done) break; } if (done) break; }
            have.insert(v); }
        for (auto& s : bestSt) for (auto& x : s) steps.push_back(x);
        vector<Node> nn; unordered_map<ll, int> loc;
        for (int i = 0; i < ns; i++) { nn.push_back({P.start[i], 0, -1, -1}); if (!loc.count(P.start[i])) loc[P.start[i]] = i; }
        bool okb = true;
        for (auto& x : steps) { if (!loc.count(x[0]) || !loc.count(x[1])) { okb = false; break; } ll v = apply((char)x[2], x[0], x[1]);
            nn.push_back({v, (char)x[2], loc[x[0]], loc[x[1]]}); if (!loc.count(v)) loc[v] = nn.size() - 1; }
        vector<array<ll, 4>> prog;
        if (!okb || !regalloc(ns, nn, &prog) || !replay(P, prog)) { fprintf(stderr, "%s build/registers failed\n", P.id.c_str()); continue; }
        printf("%s %zu", P.id.c_str(), prog.size()); for (auto& in : prog) printf(" %c %lld %lld %lld", (char)in[0], in[1], in[2], in[3]); printf("\n"); fflush(stdout);
    }
}
