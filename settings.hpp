#include <bits/stdc++.h>
#include <omp.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <limits.h>
#include <assert.h>
#include <math.h>
#include <random>
#include <atomic>
#include <vector>
#include <fstream>


using namespace std;

#define GRAPH5000_TYPE

// #define BFS_BASELINE

#define WRITE_FILE

// #include <bits/stdc++.h>
// #include <omp.h>
// using namespace std;

// ===============================
#define BFSBLITZ_ENABLE_STATS   // 注释掉此行即可完全关闭统计
// ===============================

#ifdef BFSBLITZ_ENABLE_STATS

#define BFSBLITZ_TIMER_VAR(name) double name = 0.0;
#define BFSBLITZ_TIME_START(t) double t##_start = omp_get_wtime();
#define BFSBLITZ_TIME_END(t,s) t += omp_get_wtime() - s##_start;

// ====== 新增：统计 TD / BU 次数 ======
#define BFSBLITZ_COUNT_TD(stats) (stats)->td_count++
#define BFSBLITZ_COUNT_BU(stats) (stats)->bu_count++

#else

#define BFSBLITZ_TIMER_VAR(name)
#define BFSBLITZ_TIME_START(t)
#define BFSBLITZ_TIME_END(t,s)

// no-op versions
#define BFSBLITZ_COUNT_TD(stats)
#define BFSBLITZ_COUNT_BU(stats)

#endif

struct CmdArgs {
    int nlog = 20;
    int scale = 16;
};


struct BFSStats {
    int iterations = 0;          // BFS 迭代次数
    double td_time = 0.0;        // TopDown 总时间
    double bu_time = 0.0;        // BottomUp 总时间
    double td_convert_time = 0.0; // frontier -> bitset
    double bu_convert_time = 0.0; // bitset -> frontier

    int td_count = 0;            // TopDown 执行次数
    int bu_count = 0;            // BottomUp 执行次数

    void clear() {
        iterations = 0;
        td_time = 0.0;
        bu_time = 0.0;
        td_convert_time = 0.0;
        bu_convert_time = 0.0;
        td_count = 0;
        bu_count = 0;
    }
};

// =========================
// CSR Graph
// =========================
struct CSRGraph {
    uint64_t V;
    long long E;
    vector<uint64_t>row_ptr;
    vector<uint64_t> col_idx;
};

// ========== Baseline BFS (No optimization) ==========
pair<vector<int>, int> bfs_baseline(const CSRGraph &G, uint64_t source) {
    vector<int> dist(G.V, INT_MAX);
    vector<char> visited(G.V, 0);

    queue<uint64_t> frontier;

    // init
    dist[source] = 0;
    visited[source] = 1;
    int it = 0;
    frontier.push(source);

    // Standard level-synchronous BFS
    while (!frontier.empty()) {
        it++;
        uint64_t u = frontier.front();
        frontier.pop();

        // Explore all neighbors of u
        for (uint64_t eid = G.row_ptr[u]; eid < G.row_ptr[u+1]; ++eid) {
            uint64_t v = G.col_idx[eid];

            if (!visited[v]) {
                visited[v] = 1;
                dist[v] = dist[u] + 1;
                frontier.push(v);
            }
        }
    }

    return {dist,it};
}


// struct Bitmap {
//     int n;              // number of vertices
//     vector<uint64_t> data;  // packed bits (64 bits per block)
//     Bitmap() : n(0) {}
//     Bitmap(int n_) : n(n_), data((n + 63) / 64, 0ULL) {}

//     inline void set(int v) {
//         data[v >> 6] |= (1ULL << (v & 63));
//     }

//     inline bool test(int v) const {
//         return data[v >> 6] & (1ULL << (v & 63));
//     }

//     inline void reset() {
//         std::fill(data.begin(), data.end(), 0ULL);
//     }
// };

// ===============================
// Bitmap
// ===============================
struct Bitmap {
    uint64_t n;
    vector<uint64_t> data;

    Bitmap() : n(0) {}
    Bitmap(uint64_t n_) : n(n_), data((n_ + 63) / 64, 0ULL) {}

    inline void reset(uint64_t n_) {
        n = n_;
        data.assign((n_ + 63) / 64, 0ULL);
    }

    inline void clear() {
        std::fill(data.begin(), data.end(), 0ULL);
    }

    inline void set(uint64_t v) {
        data[v >> 6] |= (1ULL << (v & 63));
    }

    inline bool test(uint64_t v) const {
        return (data[v >> 6] >> (v & 63)) & 1ULL;
    }

    inline const uint64_t* raw() const {
        return data.data();
    }
};

CmdArgs parse_cmd_args(int argc, char** argv) {
    CmdArgs args;

    if (argc == 1) {
        // no args → keep defaults
        cout << "Using default nlog=20, scale=16\n";
    }
    else if (argc == 2) {
        // only nlog
        args.nlog = atoi(argv[1]);
        cout << "Using nlog=" << args.nlog << ", scale=16 (default)\n";
    }
    else if (argc == 3) {
        args.nlog = atoi(argv[1]);
        args.scale = atoi(argv[2]);
        cout << "Using nlog=" << args.nlog << ", scale=" << args.scale << "\n";
    }
    else {
        cerr << "Usage: ./bfsblitz <nlog> <scale>\n";
        exit(1);
    }

    return args;
}