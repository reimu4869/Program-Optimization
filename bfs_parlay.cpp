#include <bits/stdc++.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <limits.h>
#include <assert.h>
#include <math.h>
#include <random>
#include <omp.h>

#include "settings.hpp"
#include "generator/make_graph.h"

#include "parlay/parallel.h"
#include "parlay/sequence.h"
#include "parlay/primitives.h"

// ===============================
// BFSBlitz parameters
// ===============================
static const int ALPHA = 23;   // TD -> BU
static const int BETA  = 30;   // BU -> TD

using namespace std;

// =========================
// CSR Graph
// =========================
struct CSRGraph {
    uint64_t V;
    long long E;
    vector<uint64_t> row_ptr;
    vector<uint64_t> col_idx;
};

// =========================
// pick random root
// =========================
uint64_t pick_random_root(const CSRGraph& G) {
    if (G.V == 0) throw runtime_error("Graph has no vertices");
    mt19937_64 rng(random_device{}());
    uniform_int_distribution<uint64_t> dist(0, G.V - 1);
    int ot = 0;
    while (true) {
        uint64_t root = dist(rng);
        uint64_t deg = G.row_ptr[root + 1] - G.row_ptr[root];
        if (deg != 0) return root;
        if((ot++) > 100){ cout << "ot in root select" << endl; exit(1); }
    }
}

// =========================
// Build CSR using Parlay
// =========================
CSRGraph buildCSR_parlay(int64_t local_nedges, packed_edge* edges_raw, uint64_t nvertexs) {
    using pii = pair<uint64_t,uint64_t>;

    // decode edges
    auto edges = parlay::tabulate(local_nedges*2, [&](size_t i) -> pii {
        int64_t id = i >> 1; bool rev = i & 1;
        uint64_t u = get_v0_from_edge(&edges_raw[id]);
        uint64_t v = get_v1_from_edge(&edges_raw[id]);
        if (u==v || u>=nvertexs || v>=nvertexs) return {UINT64_MAX, UINT64_MAX};
        return rev ? pii{v,u} : pii{u,v};
    });
    edges = parlay::filter(edges,[&](pii e){ return e.first!=UINT64_MAX; });

    // sort + unique
    parlay::sort_inplace(edges);
    edges = parlay::unique(edges);

    // degree count with atomics
    vector<atomic<uint64_t>> deg(nvertexs);
    for (auto &d: deg) d.store(0);
    parlay::parallel_for(0, edges.size(), [&](size_t i){
        deg[edges[i].first].fetch_add(1);
    });

    vector<uint64_t> deg_vec(nvertexs);
    parlay::parallel_for(0, nvertexs, [&](size_t i){ deg_vec[i]=deg[i].load(); });

    auto row_ptr = parlay::scan_inclusive(deg_vec);

    // fill col_idx
    auto col_idx = parlay::sequence<uint64_t>(edges.size());
    vector<atomic<uint64_t>> write_ptr(row_ptr.size());
    parlay::parallel_for(0, row_ptr.size(), [&](size_t i){ write_ptr[i].store(row_ptr[i]); });
    parlay::parallel_for(0, edges.size(), [&](size_t i){
        uint64_t u = edges[i].first;
        uint64_t pos = write_ptr[u].fetch_sub(1);
        col_idx[pos-1] = edges[i].second;
    });

    CSRGraph G;
    G.V = nvertexs; G.E = edges.size();
    G.row_ptr.assign(row_ptr.begin(), row_ptr.end());
    G.col_idx.assign(col_idx.begin(), col_idx.end());
    return G;
}

// ===============================
// frontier <-> bitset
// ===============================
parlay::sequence<char> frontier_to_bitset(const parlay::sequence<uint64_t>& frontier, size_t V) {
    parlay::sequence<char> bits(V, 0); // 分配并初始化为 0
    parlay::parallel_for(0, frontier.size(), [&](size_t i) {
        // frontier[i] 在合法范围内（假设 frontier 内容合法）
        bits[frontier[i]] = 1;
    });
    return bits; // 返回按值的 sequence（Parlay 会把内部结果分配好）
}

// 把位图 (char) 转回 frontier（索引序列）。
// 注意：parlay::pack_index 在你的 Parlay 版本中只接受单个布尔序列参数。
// 所以先把 char -> bool (flags)，再调用 pack_index。
parlay::sequence<uint64_t> bitset_to_frontier(const parlay::sequence<char>& bits) {
    size_t n = bits.size();
    parlay::sequence<bool> flags(n);
    parlay::parallel_for(0, n, [&](size_t i) {
        flags[i] = (bits[i] != 0);
    });
    // pack_index 将返回一个已正确分配大小的 sequence<uint64_t>
    return parlay::pack_index(flags);
}

// ===============================
// create partitions evenly
// ===============================
parlay::sequence<pair<uint64_t,uint64_t>> create_partitions(const parlay::sequence<uint64_t>& frontier, int num_threads) {
    uint64_t sz = frontier.size();
    parlay::sequence<pair<uint64_t,uint64_t>> parts;
    if (sz==0) return parts;
    int chunk = (sz+num_threads-1)/num_threads;
    for (uint64_t i=0;i<sz;i+=chunk) parts.push_back({i,min(i+chunk,sz)});
    return parts;
}

// ===============================
// TopDown BFS
// ===============================
parlay::sequence<uint64_t> run_topdown(const CSRGraph &G, const parlay::sequence<uint64_t>& frontier,
                                      parlay::sequence<char>& visited, parlay::sequence<int>& dist) {
    int T = parlay::num_workers();
    auto parts = create_partitions(frontier, T);
    parlay::sequence<parlay::sequence<uint64_t>> local_next(T);

    parlay::parallel_for(0, parts.size(), [&](size_t p){
        int tid = p % T;
        auto &localF = local_next[tid];
        auto range = parts[p];
        for (uint64_t idx=range.first; idx<range.second; idx++) {
            uint64_t u = frontier[idx];
            int du = dist[u];
            for (int i=G.row_ptr[u]; i<G.row_ptr[u+1]; i++){
                uint64_t v = G.col_idx[i];
                if (!visited[v] && !__sync_lock_test_and_set(&visited[v],1)){
                    dist[v]=du+1; localF.push_back(v);
                }
            }
        }
    });
    return parlay::flatten(local_next);
}

// ===============================
// BottomUp BFS
// ===============================
parlay::sequence<uint64_t> run_bottomup(const CSRGraph &G, const parlay::sequence<char>& frontier_bits,
                                       parlay::sequence<char>& visited, parlay::sequence<int>& dist) {
    uint64_t V = G.V;
    int T = parlay::num_workers();
    parlay::sequence<parlay::sequence<uint64_t>> local_next(T);

    parlay::parallel_for(0,V,[&](size_t v){
        if (visited[v]) return;
        for (int i=G.row_ptr[v]; i<G.row_ptr[v+1]; i++){
            uint64_t u = G.col_idx[i];
            if (frontier_bits[u]) {
                if (!visited[v] && !__sync_lock_test_and_set(&visited[v],1)){
                    dist[v] = dist[u]+1;
                    local_next[v%T].push_back(v);
                }
                break;
            }
        }
    });
    return parlay::flatten(local_next);
}

// ===============================
// BFSBlitz main
// ===============================
parlay::sequence<int> bfs_blitz(const CSRGraph &G, uint64_t source) {
    size_t V = G.V;
    parlay::sequence<char> visited(V, 0);
    parlay::sequence<int> dist(V, INT_MAX);
    visited[source] = 1;
    dist[source] = 0;

    // 明确分配 frontier 的大小为 1，然后写入 source
    parlay::sequence<uint64_t> frontier(1);
    frontier[0] = source;

    parlay::sequence<char> frontier_bits; // 延后分配，仅在需要时创建
    bool isTD = true;
    size_t prev_size = 0;
    bool isDenseGraph = (G.E / (double)G.V >= 10.0);

    while (frontier.size() > 0) {
        size_t sz = frontier.size();
        if (isDenseGraph) {
            if (isTD) {
                if (sz > (G.V - sz) / ALPHA) {
                    // 转为位图表示 —— frontier_to_bitset 会分配长度为 V 的位图
                    isTD = false;
                    frontier_bits = frontier_to_bitset(frontier, V);
                }
            } else {
                if (sz < prev_size && sz < G.V / BETA) {
                    isTD = true;
                    // 将位图转换回索引序列
                    frontier = bitset_to_frontier(frontier_bits);
                }
            }
        } else {
            isTD = true;
        }
        prev_size = sz;

        parlay::sequence<uint64_t> next; // 由 run_topdown / run_bottomup 返回（应为已分配好大小）
        if (isTD) {
            // run_topdown 必须返回一个由 parlay 原语（如 pack 或者预先分配并写入）构造出的 sequence
            next = run_topdown(G, frontier, visited, dist);
        } else {
            next = run_bottomup(G, frontier_bits, visited, dist);
        }

        // 如果当前为底向（BottomUp）并且我们得到了 next（索引），为下次可能转换为位图做准备
        if (!isTD) {
            frontier_bits = frontier_to_bitset(next, V);
        }
        frontier = std::move(next); // 使用 move（避免不必要拷贝）
    }

    return dist;
}
// ===============================
// main
// ===============================
int main(int argc, char** argv){
#ifndef GRAPH5000_TYPE
    if (argc<2){ cerr<<"Usage: ./bfsblitz <edge_list.txt>\n"; return 1;}
    string fname=argv[1];
    int source=atoi(argv[2]);

    cout<<"Loading graph...\n";
    CSRGraph G = load_graph_from_edge_list(fname);
    cout<<"Graph loaded: V="<<G.V<<"  E="<<G.E<<"\n";

#else
    int nlog=16, scale=16;
    uint64_t nvertexs = 1ll<<nlog;
    int64_t local_nedges; packed_edge* _local_edges=NULL;
    make_graph(nlog, scale*nvertexs, 2, 3, &local_nedges, &_local_edges);
    cout<<"Genreate graph...\n";
    CSRGraph G = buildCSR_parlay(local_nedges, _local_edges, nvertexs);
    free(_local_edges);
    cout<<"Graph generated: V="<<G.V<<"  E="<<G.E<<"  E/V="<<G.E/(double)G.V<<"\n";
#endif

    uint64_t root = pick_random_root(G);
    if (root<0 || root>=G.V){ cerr<<"Invalid source node\n"; return 1;}

    cout<<"BFSBlitz begin\n";
    double t1 = omp_get_wtime();
    auto dist = bfs_blitz(G, root);
    double t2 = omp_get_wtime();
    cout<<"BFSBlitz finished in "<<(t2-t1)<<" sec\n";
    cout<<"BFSBlitz TEPS = "<<G.E/(t2-t1)/1e9<<" GTEPS (B)\n";

    int reachable=0;
    for (int d: dist) if (d<INT_MAX) reachable++;
    cout<<"Reachable vertices: "<<reachable<<"\n";
    return 0;
}