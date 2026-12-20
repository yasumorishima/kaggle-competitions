// Own joint re-derivation of TWO targets through one shared new helper (written from scratch; reuses rederive.cpp).
//
// For terminal targets t1, t2 (no consumers), X = joint dead cone of {t1, t2}. Look for a new value u and a, b in the
// remaining values V (t1 may serve as b, t2 as a) with t1 = u op a and t2 = u op b. u costs 1 step if u = x op y
// (x, y in V) or 2 steps if u = (x op y) op z. The rebuild is d(u) + 2 steps; accepted when shorter than |X|.
// Matching is by hashing: A = {u : u op a = t1}, B = {u : u op b = t2}, A ∩ B.
#define main rederive_main
#include "rederive.cpp"
#undef main

int main() {
    string id;
    while (cin >> id) {
        Puz P; P.id = id; int ns, nt, np; cin >> P.L >> ns >> nt >> np; LIM = P.L;
        P.start.resize(ns); for (auto& x : P.start) cin >> x;
        P.tg.resize(nt); for (auto& x : P.tg) cin >> x;
        for (int k = 0; k < np; k++) { string op; ll i, j, d; cin >> op >> i >> j >> d; P.prog.push_back({(ll)op[0], i, j, d}); }
        vector<Node> nodes; vector<int> rg(NREG, -1);
        for (int i = 0; i < ns; i++) { nodes.push_back({P.start[i], 0, -1, -1}); rg[i] = i; }
        for (auto& in : P.prog) { int a = rg[in[1]], b = rg[in[2]]; char op = (char)in[0];
            nodes.push_back({apply(op, nodes[a].v, nodes[b].v), op, a, b}); rg[in[3]] = nodes.size() - 1; }
        set<ll> T(P.tg.begin(), P.tg.end());
        int orig = np; bool improved = true; int rounds = 0; long tried = 0, matches = 0;
        while (improved && rounds < 50) {
            improved = false; rounds++;
            int N = nodes.size();
            vector<vector<int>> cons(N);
            for (int x = ns; x < N; x++) { cons[nodes[x].a].push_back(x); cons[nodes[x].b].push_back(x); }
            map<ll, int> first; for (int x = ns; x < N; x++) if (T.count(nodes[x].v) && !first.count(nodes[x].v)) first[nodes[x].v] = x;
            set<int> tn; for (auto& kv : first) tn.insert(kv.second);
            vector<int> term; for (int t : tn) if (cons[t].empty()) term.push_back(t);
            auto cone = [&](vector<int> seeds, vector<char>& inX) {
                inX.assign(N, 0); int c = 0; for (int s : seeds) { inX[s] = 1; c++; }
                bool ch = true;
                while (ch) { ch = false;
                    for (int x = N - 1; x >= ns; x--) if (inX[x]) for (int y : {nodes[x].a, nodes[x].b}) {
                        if (y < ns || inX[y] || tn.count(y)) continue;
                        bool all = true; for (int z : cons[y]) if (!inX[z]) { all = false; break; }
                        if (all) { inX[y] = 1; c++; ch = true; } } }
                return c;
            };
            for (size_t p = 0; p < term.size() && !improved; p++) for (size_t q = p + 1; q < term.size() && !improved; q++) {
                int t1 = term[p], t2 = term[q]; vector<char> inX; int cJ = cone({t1, t2}, inX);
                if (cJ < 4) continue;
                tried++;
                vector<ll> V; unordered_set<ll> HS;
                for (int x = 0; x < N; x++) if (!inX[x] && HS.insert(nodes[x].v).second) V.push_back(nodes[x].v);
                ll v1 = nodes[t1].v, v2 = nodes[t2].v;
                unordered_map<ll, array<ll,3>> A;  // u -> step making t1 from u
                vector<ll> Va = V; Va.push_back(v2);
                for (ll a : Va) inv(v1, a, [&](ll u, char op, int ord) { if (!HS.count(u) && u != v2) A.emplace(u, mk(u, a, op, ord)); });
                vector<ll> Vb = V; Vb.push_back(v1);
                bool done = false;
                for (ll b : Vb) {
                    if (done) break;
                    inv(v2, b, [&](ll u, char op, int ord) {
                        if (done) return; auto it = A.find(u); if (it == A.end()) return;
                        matches++;
                        // order: t1 uses t2 or t2 uses t1, not both
                        bool t1usesT2 = (it->second[0] == v2 || it->second[1] == v2), t2usesT1 = (b == v1);
                        if (t1usesT2 && t2usesT1) return;
                        Deriv D; if (!derive(u, V, min(2, cJ - 3), D) || D.depth == 0) return;
                        if (D.depth + 2 >= cJ) return;
                        vector<array<ll,3>> st = D.steps;
                        array<ll,3> s1 = it->second, s2 = mk(u, b, op, ord);
                        if (t1usesT2) { st.push_back(s2); st.push_back(s1); } else { st.push_back(s1); st.push_back(s2); }
                        // rebuild: keep nodes not in X, append new steps
                        vector<Node> nn; vector<int> mp(N, -1); unordered_map<ll, int> loc;
                        for (int x = 0; x < N; x++) { if (inX[x]) continue;
                            if (x < ns) { nn.push_back(nodes[x]); mp[x] = x; }
                            else nn.push_back({nodes[x].v, nodes[x].op, mp[nodes[x].a], mp[nodes[x].b]}), mp[x] = nn.size() - 1;
                            if (!loc.count(nodes[x].v)) loc[nodes[x].v] = mp[x]; }
                        for (auto& s : st) { if (!loc.count(s[0]) || !loc.count(s[1])) return;
                            nn.push_back({apply((char)s[2], s[0], s[1]), (char)s[2], loc[s[0]], loc[s[1]]}); loc[nn.back().v] = nn.size() - 1; }
                        vector<array<ll,4>> prog;
                        if (!regalloc(P.start, nn, prog) || !replay(P, prog)) return;
                        if ((int)prog.size() >= (int)nodes.size() - ns) return;
                        fprintf(stderr, "%s pair %lld %lld cone %d -> %d\n", P.id.c_str(), v1, v2, cJ, (int)st.size());
                        nodes = nn; done = true;
                    });
                }
                if (done) improved = true;
            }
        }
        fprintf(stderr, "%s pairs tried %ld matches %ld\n", P.id.c_str(), tried, matches);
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
