// B5 / patch 0011: ranked ids of ggml_top_k(k=2051) on CUDA, hashed per case, and compared with a host
// stable partial sort (CUB radix key order, signed zeros equal, ties by index). Widths >= 131072 and %8 == 0
// with one row take the grouped path; 306433 (not %8), 2 rows and k=2050 must take the stock path.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

static uint64_t fnv(const void * p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t * b = (const uint8_t *) p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
static uint32_t radix_key(uint32_t bits) {
    if ((bits << 1) == 0) bits = 0;
    return bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
}

int main() {
    ggml_backend_t be = ggml_backend_cuda_init(0);
    struct Case { int width, nrows, k; const char * note; };
    std::vector<Case> cases = {
        {131072, 1, 2051, "grouped path"}, {262144, 1, 2051, "grouped path"}, {306432, 1, 2051, "grouped path"},
        {1048576, 1, 2051, "grouped path"},
        {306433, 1, 2051, "stock: width % 8 != 0"}, {131064, 1, 2051, "stock: width < 131072"},
        {131072, 2, 2051, "stock: 2 rows"}, {131072, 1, 2050, "stock: k != 2051"},
    };
    const char * pname[] = {"random-bits", "signed-zeros", "all-neg-inf", "sparse-1/17", "ties-x4", "real-scores"};
    bool all_ref = true;
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const Case & c = cases[ci];
        ggml_init_params ip = { 8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.width, c.nrows);
        ggml_tensor * top = ggml_top_k(ctx, in, c.k);
        ggml_cgraph * g = ggml_new_graph(ctx);
        ggml_build_forward_expand(g, top);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        std::vector<uint32_t> s((size_t) c.width * c.nrows);
        std::vector<int32_t> got((size_t) c.k * c.nrows);
        std::vector<int> idx(c.width);
        std::mt19937 rng(17 + (unsigned) ci);
        for (int p = 0; p < 6; ++p) {
            for (size_t i = 0; i < s.size(); ++i) {
                switch (p) {
                    case 0: s[i] = rng(); break;
                    case 1: s[i] = (i & 1) ? 0x80000000u : 0; break;
                    case 2: s[i] = 0xff800000u; break;
                    case 3: s[i] = (i % 17) ? 0xff800000u : 0x3f800000u; break;
                    case 4: s[i] = 0x40000000u + ((i / 4) % 1001); break;
                    case 5: { float f = std::normal_distribution<float>(0.0f, 3.0f)(rng); memcpy(&s[i], &f, 4); } break;
                }
            }
            ggml_backend_tensor_set(in, s.data(), 0, s.size() * 4);
            ggml_backend_graph_compute(be, g);
            ggml_backend_tensor_get(top, got.data(), 0, got.size() * 4);
            bool ref = true;
            for (int r = 0; r < c.nrows && ref; ++r) {
                const uint32_t * row = s.data() + (size_t) r * c.width;
                std::iota(idx.begin(), idx.end(), 0);
                std::partial_sort(idx.begin(), idx.begin() + c.k, idx.end(), [&](int l, int rr) {
                    const uint32_t a = radix_key(row[l]), b = radix_key(row[rr]);
                    return a != b ? a > b : l < rr;
                });
                ref = std::equal(idx.begin(), idx.begin() + c.k, got.begin() + (size_t) r * c.k);
            }
            all_ref &= ref;
            printf("case=%02zu width=%d rows=%d k=%d pattern=%-12s ids_hash=%016llx ref=%s  # %s\n", ci, c.width, c.nrows, c.k, pname[p],
                   (unsigned long long) fnv(got.data(), got.size() * 4), ref ? "ok" : "BAD", c.note);
            fflush(stdout);
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    printf(all_ref ? "ALL REF OK\n" : "REF MISMATCH\n");
    return 0;
}
