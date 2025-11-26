#include "settings.hpp"
// #include "bitmap.hpp"

#include "generator/make_graph.h"

#include "parlay/parallel.h"
#include "parlay/sequence.h"
#include "parlay/primitives.h"


// ===============================
// BFSBlitz parameters
// ===============================
static const int ALPHA = 23;   // TD -> BU
static const int BETA  = 30;   // BU -> TD


uint64_t pick_random_root(const CSRGraph& G) {
    if (G.V == 0) {
        throw std::runtime_error("Graph has no vertices");
    }

    std::mt19937_64 rng(std::random_device{}());
    std::uniform_int_distribution<uint64_t> dist(0, G.V - 1);
    int ot = 0;
    while (true) {
        uint64_t root = dist(rng);

        // degree = row_ptr[u+1] - row_ptr[u]
        uint64_t deg = G.row_ptr[root + 1] - G.row_ptr[root];

        if (deg != 0) {
            return root;
        }
        if((ot++) > 100){
            cout << "ot in root select" << endl;
            exit(1);
        }

        // if deg == 0, loop to pick again
    }
}


CSRGraph buildCSR_parlay(
    int64_t local_nedges,
    packed_edge* edges_raw,
    uint64_t nvertexs
) {
    using pii = std::pair<uint64_t,uint64_t>;

    // 1. parallel decode packed_edge
    auto edges = parlay::tabulate(local_nedges * 2, [&](size_t i) -> pii {
        int64_t id = i >> 1;
        bool rev = i & 1;

        uint64_t u = get_v0_from_edge(&edges_raw[id]);
        uint64_t v = get_v1_from_edge(&edges_raw[id]);

        if (u == v || u >= nvertexs || v >= nvertexs)
            return {UINT64_MAX, UINT64_MAX};

        return rev ? pii{v, u} : pii{u, v};
    });

    edges = parlay::filter(edges, [&](pii e){
        return e.first != UINT64_MAX;
    });

    // 2. parallel sort + unique
    parlay::sort_inplace(edges);
    edges = parlay::unique(edges);

    // 3. degree count by histogram using std::atomic
    std::vector<std::atomic<uint64_t>> deg(nvertexs);
    for(auto &d : deg) d.store(0, std::memory_order_relaxed);

    parlay::parallel_for(0, edges.size(), [&](size_t i){
        deg[edges[i].first].fetch_add(1, std::memory_order_relaxed);
    });

    // convert atomic vector to regular vector for scan
    std::vector<uint64_t> deg_vec(nvertexs);
    parlay::parallel_for(0, nvertexs, [&](size_t i){
        deg_vec[i] = deg[i].load(std::memory_order_relaxed);
    });

    // prefix sum
    auto row_ptr = parlay::scan_inclusive(deg_vec);

    // 4. fill col_idx
    auto col_idx = parlay::sequence<uint64_t>(edges.size());

    // use atomic write_ptr for concurrent updates
    std::vector<std::atomic<uint64_t>> write_ptr(row_ptr.size());
    parlay::parallel_for(0, row_ptr.size(), [&](size_t i){
        write_ptr[i].store(row_ptr[i], std::memory_order_relaxed);
    });

    parlay::parallel_for(0, edges.size(), [&](size_t i){
        uint64_t u = edges[i].first;
        uint64_t pos = write_ptr[u].fetch_sub(1, std::memory_order_relaxed);
        col_idx[pos - 1] = edges[i].second;
    });

    // 5. convert to CSRGraph
    CSRGraph G;
    G.V = nvertexs;
    G.E = edges.size();
    G.row_ptr.assign(row_ptr.begin(), row_ptr.end());
    G.col_idx.assign(col_idx.begin(), col_idx.end());

    return G;
}


// =========================
// CSR Graph for Graph500 generator
// =========================

CSRGraph buildCSRFromGraph500(
        int64_t local_nedges,
        packed_edge* _local_edges,
        uint64_t nvertexs
) {
    vector<pair<uint64_t, uint64_t>> edges;
    edges.resize(local_nedges * 2);

    // ============================
    // 1. 并行转换 packed_edge → edges
    // ============================
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < local_nedges; i++) {
        uint64_t u = get_v0_from_edge(&_local_edges[i]);
        uint64_t v = get_v1_from_edge(&_local_edges[i]);

        if (u == v || u >= nvertexs || v >= nvertexs) {
            edges[2*i]     = {UINT64_MAX, UINT64_MAX};  // 无效边
            edges[2*i + 1] = {UINT64_MAX, UINT64_MAX};
        } else {
            edges[2*i]     = {u, v};
            edges[2*i + 1] = {v, u};
        }
    }

    // 去除无效边
    // edges.erase(
    //     remove(edges.begin(), edges.end(),
    //            pair<uint64_t,uint64_t>{UINT64_MAX,UINT64_MAX}),
    //     edges.end());

    // 1. parallel mark
    vector<char> valid(edges.size());
    #pragma omp parallel for
    for (size_t i = 0; i < edges.size(); i++) {
        valid[i] = !(edges[i].first == UINT64_MAX &&
                    edges[i].second == UINT64_MAX);
    }

    // 2. prefix sum to compute new index
    vector<size_t> prefix(edges.size());
    prefix[0] = valid[0];
    for (size_t i = 1; i < edges.size(); i++)
        prefix[i] = prefix[i-1] + valid[i];

    // 3. allocate new buffer
    size_t new_size = prefix.back();
    vector<pair<uint64_t,uint64_t>> new_edges(new_size);

    // 4. scatter-copy
    #pragma omp parallel for
    for (size_t i = 0; i < edges.size(); i++) {
        if (valid[i]) {
            size_t pos = prefix[i] - 1;
            new_edges[pos] = edges[i];
        }
    }

    edges.swap(new_edges);

    // ============================
    // 2. sort + unique（串行或依赖 C++ 并行库）
    // ============================
    sort(edges.begin(), edges.end());
    edges.erase(unique(edges.begin(), edges.end()), edges.end());

    // ============================
    // 3. 构建 CSR  — 统计度数（并行）
    // ============================
    CSRGraph G;
    G.V = nvertexs;
    G.E = edges.size();

    G.row_ptr.assign(G.V + 1, 0);

    // 使用每线程局部计数器减少 contention
    int threads = omp_get_max_threads();
    vector<vector<uint64_t>> local_deg(threads, vector<uint64_t>(G.V, 0));

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        auto& deg = local_deg[tid];

        #pragma omp for schedule(static)
        for (size_t i = 0; i < edges.size(); i++) {
            uint64_t u = edges[i].first;
            deg[u]++;
        }
    }

    // 汇总 local_deg → G.row_ptr
    for (int t = 0; t < threads; t++) {
        for (uint64_t i = 0; i < G.V; i++)
            G.row_ptr[i] += local_deg[t][i];
    }

    // ============================
    // 4. prefix sum（必须串行）
    // ============================
    for (uint64_t i = 1; i <= G.V; i++)
        G.row_ptr[i] += G.row_ptr[i - 1];

    // ============================
    // 5. 填充 col_idx（并行）
    // ============================
    G.col_idx.resize(G.E);
    vector<uint64_t> write_ptr = G.row_ptr;  // 拷贝，用于线程安全“尾插”

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < edges.size(); i++) {
        uint64_t u = edges[i].first;
        uint64_t pos = __sync_fetch_and_add(&write_ptr[u], -1);
        G.col_idx[pos - 1] = edges[i].second;
    }

    return G;
}
// =========================
// load edge list (u v) pair
// support 1-based or 0-based
// =========================
CSRGraph load_graph_from_edge_list(const string &filename) {
    vector<pair<uint64_t,uint64_t>> edges;
    edges.reserve(1000000);

    ifstream fin(filename);
    if(!fin) {
        cerr << "Cannot open file\n";
        exit(1);
    }

    uint64_t u,v;
    uint64_t maxv = -1;

    while(fin >> u >> v) {
        // adjust to 0-based if needed
        if (u < 0 || v < 0) continue;
        if (u > 100000000 || v > 100000000) continue;

        // detect if 1-based
        if (u == 0 || v == 0) {
            // assume already 0-based
        } else {
            // convert to 0-based for BFS convenience
            u--; v--;
        }

        edges.emplace_back(u,v);
        edges.emplace_back(v,u); // undirected
        maxv = max(maxv, max(u,v));
    }

    uint64_t V = maxv + 1;
    long long E = edges.size();

    // build CSR
    CSRGraph G;
    G.V = V;
    G.E = E;
    G.row_ptr.assign(V+1,0);
    G.col_idx.resize(E);

    // count degrees
    for (auto &e: edges) {
        G.row_ptr[e.first]++;
    }
    // prefix sum
    for(int i=1;i<=V;i++)
        G.row_ptr[i] += G.row_ptr[i-1];

    // fill col_idx
    vector<uint64_t> counter(V,0);
    for (auto &e: edges) {
        uint64_t u2 = e.first;
        uint64_t pos = G.row_ptr[u2] - (++counter[u2]);
        G.col_idx[pos] = e.second;
    }

    return G;
}

// ===============================
// helper: convert vector frontier -> bitset
// ===============================
Bitmap frontier_to_bitmap(const vector<uint64_t>& frontier, int V) {
    Bitmap bits(V);
    for (uint64_t u : frontier)
        bits.set(u);
    return bits;
}

// ===============================
// helper: convert bitset -> vector frontier
// ===============================
vector<uint64_t> bitmap_to_frontier(const Bitmap& bits) {
    vector<uint64_t> f;
    f.reserve(bits.n / 4); // 经验：frontier 通常远小于 V

    for (uint64_t v = 0; v < (uint64_t)bits.n; v++)
        if (bits.test(v))
            f.push_back(v);

    return f;
}

// ===============================
// Dynamic partitioning (Algorithm 5)
// Here simplified: evenly cut into P parts
// ===============================
vector<pair<uint64_t,uint64_t>> create_partitions(const vector<uint64_t>& frontier, int num_threads) {
    uint64_t sz = frontier.size();
    vector<pair<uint64_t,uint64_t>> parts;
    if (sz == 0) return parts;

    int chunk = (sz + num_threads - 1) / num_threads;
    for (uint64_t i=0;i<sz;i+=chunk) {
        uint64_t L = i;
        uint64_t R = min(i+chunk, sz);
        parts.emplace_back(L, R);
    }
    return parts;
}

// ===============================
// TopDown BFS (Algorithm 3)
// ===============================
vector<uint64_t> run_topdown(
        const CSRGraph &G,
        const vector<uint64_t> &frontier,
        vector<atomic_bool> &visited,
        vector<int> &dist
) {
    uint64_t V = G.V;
    int T = omp_get_max_threads();

    vector<pair<uint64_t,uint64_t>> parts = create_partitions(frontier, T);
    vector<vector<uint64_t>> local_next(T);

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        auto &localF = local_next[tid];

        #pragma omp for schedule(dynamic)
        for (int p=0;p<(int)parts.size();p++) {
            uint64_t L = parts[p].first;
            uint64_t R = parts[p].second;
            for(uint64_t idx=L; idx<R; idx++) {
                uint64_t u = frontier[idx];
                int start = G.row_ptr[u];
                int end   = G.row_ptr[u+1];
                int du = dist[u];

                // serial inner loop
                for (int i=start; i<end; i++) {
                    int v = (int)G.col_idx[i];
                    // first do a relaxed read to avoid heavy sync
                    if (!visited[v].load(std::memory_order_relaxed)) {
                        bool expected = false;
                        // try to set visited[v] to true exactly once (CAS)
                        if (visited[v].compare_exchange_strong(expected, true,
                                std::memory_order_acq_rel, std::memory_order_relaxed)) {
                            dist[v] = du + 1;
                            localF.push_back(v);
                        }
                    }
                }
            }
        }
    }

    // merge
    vector<uint64_t> next;
    size_t total = 0;
    for (auto &t : local_next) total += t.size();
    next.reserve(total);
    for (auto &t : local_next)
        next.insert(next.end(), t.begin(), t.end());
    return next;
}

// ===============================
// BottomUp BFS (Algorithm 4)
// ===============================
vector<uint64_t> run_bottomup(
        const CSRGraph &G,
        const Bitmap &frontier_bits,
        vector<atomic_bool> &visited_atomic,   // 原子数组（全局共用）
        const vector<char> &visited_snapshot,  // 只读快照（非原子）
        vector<int> &dist
) {
    uint64_t V = G.V;
    int T = omp_get_max_threads();

    vector<vector<uint64_t>> local_next(T);
    for (int i = 0; i < T; i++) local_next[i].reserve(2048);

    // obtain raw pointer to frontier bitmap words
    const uint64_t* fb = frontier_bits.data.data(); // 假设 Bitmap 提供 raw()

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        auto &localF = local_next[tid];

        #pragma omp for schedule(static)
        for (uint64_t v = 0; v < V; v++) {

            // use snapshot for fast read
            if (visited_snapshot[v]) continue;

            int start = (int)G.row_ptr[v];
            int end   = (int)G.row_ptr[v+1];

            for (int eid = start; eid < end; eid++) {
                uint64_t u = G.col_idx[eid];

                // bitmap test without function-call overhead
                if (fb[u >> 6] & (1ULL << (u & 63))) {

                    // attempt to mark the global atomic visited only when needed
                    bool expected = false;
                    if (visited_atomic[v].compare_exchange_strong(expected, true,
                            std::memory_order_acq_rel, std::memory_order_relaxed)) {
                        // success: we are the thread that discovered v
                        dist[v] = dist[u] + 1;
                        localF.push_back(v);
                    }
                    // whether or not we set it, break -- v is now discovered by someone or was discovered
                    break;
                }
            }
        }
    }

    // merge local_next into a single vector
    vector<uint64_t> next;
    size_t total = 0;
    for (auto &vv : local_next) total += vv.size();
    next.reserve(total);
    for (auto &vv : local_next)
        next.insert(next.end(), vv.begin(), vv.end());

    return next;
}
// ===============================
// BFSBlitz: Algorithm 1 + Algorithm 2
// ===============================
pair<vector<int>, int> bfs_blitz(const CSRGraph &G, uint64_t source, BFSStats* stats)
{
    uint64_t V = G.V;

    vector<atomic_bool> visited(V);
    vector<int> dist(V, INT_MAX);

    #pragma omp parallel for
    for (uint64_t i=0;i<V;i++) visited[i] = false;

    visited[source] = true;
    dist[source] = 0;

    vector<uint64_t> frontier = {source};
    Bitmap frontier_bits;   // modified

    bool isTD = true;
    uint64_t prev_size = 0;
    uint64_t exp = 0;
    int it = 0;

    bool isDenseGraph = (G.E / (double)G.V >= 10);

    while (true) {
        #ifdef BFSBLITZ_ENABLE_STATS
            if (stats) stats->iterations++;
        #endif
            it++;
            uint64_t sz = frontier.size();
            exp +=sz;
            // ===== Debug: record frontier size before any operation =====
            // cout << "[DEBUG] BEFORE direction switch: frontier.size() = " << sz 
            //      << ", prev_size = " << prev_size << endl;
        
            // ===== direction switching =====
            if (isDenseGraph) {
                if (isTD) {
                    if (sz > (G.V - exp) / ALPHA) {
                        isTD = false;
                        BFSBLITZ_TIME_START(td_conv);
                        frontier_bits = frontier_to_bitmap(frontier, V);
                        BFSBLITZ_TIME_END(stats->td_convert_time, td_conv);
        
                        // ===== Debug: after converting to bitmap =====
                        // cout << "[DEBUG] AFTER frontier_to_bitmap: frontier.size() = " 
                        //      << frontier.size() << ", prev_size = " << prev_size << endl;
                    }
                } else {
                    if (sz < prev_size && sz < G.V / BETA) {
                        isTD = true;
        
                        BFSBLITZ_TIME_START(buconv);
                        frontier = bitmap_to_frontier(frontier_bits);
                        BFSBLITZ_TIME_END(stats->bu_convert_time, buconv);
        
                        // ===== Debug: after converting to vector =====
                        // cout << "[DEBUG] AFTER bitmap_to_frontier: frontier.size() = " 
                        //      << frontier.size() << ", prev_size = " << prev_size << endl;
                    }
                }
            } else {
                isTD = true;  // sparse graph: always TD
            }
        
            prev_size = sz;
        
            // ===== BFS layer execution =====
            vector<uint64_t> next;
        
            if (isTD) {
                BFSBLITZ_COUNT_TD(stats); 
                BFSBLITZ_TIME_START(td);
                next = run_topdown(G, frontier, visited, dist);
                BFSBLITZ_TIME_END(stats->td_time, td);
        
                frontier = next;
        
                // ===== Debug: after top-down BFS =====
                // cout << "[DEBUG] AFTER run_topdown: frontier.size() = " 
                //      << frontier.size() << ", prev_size = " << prev_size << endl;
            } else {
                BFSBLITZ_COUNT_BU(stats);
                BFSBLITZ_TIME_START(bu);
                // next = run_bottomup(G, frontier_bits, visited, dist);
                // build snapshot (as above)
                vector<char> visited_snapshot(V);
                #pragma omp parallel for schedule(static)
                for (uint64_t i = 0; i < V; ++i)
                    visited_snapshot[i] = visited[i].load(std::memory_order_relaxed) ? 1 : 0;

                // call bottomup with snapshot
                next = run_bottomup(G, frontier_bits, visited, visited_snapshot, dist);
                BFSBLITZ_TIME_END(stats->bu_time, bu);
        
                frontier_bits = frontier_to_bitmap(next, V);
                frontier = next;
        
                // ===== Debug: after bottom-up BFS =====
                // cout << "[DEBUG] AFTER run_bottomup: frontier.size() = " 
                //      << frontier.size() << ", prev_size = " << prev_size << endl;
            }
        
            if (next.empty()) break;
            if(it > 30) break;
        }

    return {dist, it};
}


// ===============================
// main()
// ===============================
int main(int argc, char** argv){
#ifndef GRAPH5000_TYPE
    if (argc < 3) {
        cerr << "Usage: ./bfsblitz <edge_list.txt> <source>\n";
        return 1;
    }

    string fname = argv[1];
    int source = atoi(argv[2]);

    cout << "Loading graph...\n";
    CSRGraph G = load_graph_from_edge_list(fname);
    cout << "Graph loaded: V="<<G.V<<" E="<<G.E<<"\n";
#else
    if (argc < 3) {
        cerr << "Usage: ./bfsblitz <nlog> <scale>\n";
        return 1;
    }

    CmdArgs args = parse_cmd_args(argc, argv);

    int nlog  = args.nlog;
    int scale = args.scale;
    uint64_t nvertexs = 1ll << nlog;
    int64_t local_nedges;
    packed_edge* _local_edges = NULL;
    make_graph(nlog, scale * nvertexs, 2, 3, &local_nedges, &_local_edges);

    CSRGraph G = buildCSRFromGraph500(local_nedges, _local_edges, nvertexs);
    free(_local_edges);
    cout << "Graph generated: V="<<G.V<<"  E="<<G.E
         << " E/V=" << G.E/(double)G.V << "\n";
#endif

    cout << "BFSBlitz begin\n";

#ifdef BFSBLITZ_ENABLE_STATS
    BFSStats stats;
    BFSStats* stats_ptr = &stats;
#else
    BFSStats* stats_ptr = nullptr;
#endif
    vector<int> dist;
    for(int T = 0; T < 1; )
    {    
        uint64_t root = pick_random_root(G);
        pair<vector<int>, int> tmp;
        double t1 = omp_get_wtime();
#ifdef BFS_BASELINE
        tmp = bfs_baseline(G, root);
#else
        tmp = bfs_blitz(G, root, stats_ptr);
#endif
        double t2 = omp_get_wtime();
        dist = tmp.first;
        int it = tmp.second;
        if(it < 5){
            T--;
#ifdef BFSBLITZ_ENABLE_STATS
            stats.clear();
#endif
            continue;
        }
        T++;

        cout << "BFSBlitz finished in " << (t2-t1) << " sec\n";
        cout << "BFSBlitz TEPS = " << G.E/(t2-t1)/(1e9) << "B " << G.E/(t2-t1)/(1e6) << "M\n";

        ofstream fout("bfs_results.txt", ios::app); // 追加模式
        if(fout.is_open()){
            fout << nlog << " " 
                 << G.E/(t2-t1)/(1e9) << "B " 
                 << G.E/(t2-t1)/(1e6) << "M " 
                 << (t2-t1) << "s " 
                 << G.E << " "
                 << G.V << " "
                 << G.E/(double)G.V<<"\n";
            fout.close();
        } else {
            cerr << "Failed to open bfs_results.txt" << endl;
        }
    }

    #ifdef BFSBLITZ_ENABLE_STATS
    cout << "\n===== BFSBlitz Stats =====\n";
    cout << "Iterations:          " << stats.iterations << "\n";
    cout << "TopDown time:        " << stats.td_time << " sec\n";
    cout << "BottomUp time:       " << stats.bu_time << " sec\n";
    cout << "TD->BU convert time: " << stats.td_convert_time << " sec\n";
    cout << "BU->TD convert time: " << stats.bu_convert_time << " sec\n";

    // ===== 新增输出 =====
    cout << "TopDown count:       " << stats.td_count << "\n";
    cout << "BottomUp count:      " << stats.bu_count << "\n";

    cout << "==========================\n";
    #endif

    int reachable = 0;
    for (int d : dist) if (d < INT_MAX) reachable++;
    cout << "Reachable vertices: " << reachable << "\n";

    return 0;
}
