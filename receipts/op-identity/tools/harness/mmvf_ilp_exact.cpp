// Op-level proof + timing for GGML_CUDA_MMVF_ILP (short-rows single step) and GGML_CUDA_MMVF_MULTI_ROW (R rows per
// block). One graph per case holds K independent matvecs over K distinct random weights (so the timing is the kernels,
// not one graph launch per op); the hash covers every output byte. Run under each env setting: the hash column must be
// identical across runs, the us/op column is the speed.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <cstring>
#include <vector>

static uint64_t fnv(const void * p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t * b = (const uint8_t *) p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
static uint64_t rng = 0x9E3779B97F4A7C15ull;
static float frand() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (float)((int64_t)(rng >> 11) % 2000001 - 1000000) / 1e6f; }

int main() {
    ggml_backend_t be = ggml_backend_cuda_init(0);
    struct Case { int ncols, nrows, ntok; ggml_type t; const char * what; };
    std::vector<Case> cases = {
        {256,  8192, 1, GGML_TYPE_BF16, "hc_{attn,ffn}_up (short rows)"},
        {8192, 260,  1, GGML_TYPE_BF16, "hc down|inject (split form)"},
        {8192, 256,  1, GGML_TYPE_BF16, "hc down / output_hc_down"},
        {8192, 4,    1, GGML_TYPE_BF16, "hc inject"},
        {2048, 64,   1, GGML_TYPE_BF16, "ssm_beta|alpha"},
        {2048, 32,   1, GGML_TYPE_BF16, "ssm_beta"},
        {2048, 512,  1, GGML_TYPE_BF16, "indexer q_proj"},
        {2048, 128,  1, GGML_TYPE_BF16, "indexer k_proj"},
        {256,  2048, 1, GGML_TYPE_BF16, "ple_value-like (short rows)"},
        {2048, 256,  1, GGML_TYPE_F32,  "ffn_gate_inp"},
        {2048, 1,    1, GGML_TYPE_F32,  "ffn_gate_inp_shexp"},
        {8192, 260,  3, GGML_TYPE_BF16, "3 tokens (stock path)"},
        {1000, 777,  1, GGML_TYPE_BF16, "odd: 1000 x 777"},
        {4128, 301,  1, GGML_TYPE_BF16, "odd: 4128 x 301"},
        {520,  999,  1, GGML_TYPE_F32,  "odd f32 520 x 999"},
        {200,  515,  1, GGML_TYPE_BF16, "odd short rows 200 x 515"},
        {96,   333,  1, GGML_TYPE_F32,  "odd short rows f32 96 x 333"},
    };
    const int K = 16;
    for (const Case & c : cases) {
        ggml_init_params ip = { (3*K + 8) * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.ncols, c.ntok);
        std::vector<ggml_tensor *> ws, outs;
        ggml_cgraph * g = ggml_new_graph(ctx);
        for (int k = 0; k < K; ++k) {
            ggml_tensor * w = ggml_new_tensor_2d(ctx, c.t, c.ncols, c.nrows);
            ggml_tensor * o = ggml_mul_mat(ctx, w, x);
            ws.push_back(w); outs.push_back(o);
            ggml_build_forward_expand(g, o);
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        for (ggml_tensor * w : ws) {
            std::vector<float> wf((size_t) c.ncols * c.nrows);
            for (auto & v : wf) v = frand();
            if (c.t == GGML_TYPE_BF16) {
                std::vector<ggml_bf16_t> wb(wf.size());
                ggml_fp32_to_bf16_row(wf.data(), wb.data(), (int64_t) wf.size());
                ggml_backend_tensor_set(w, wb.data(), 0, wb.size() * 2);
            } else {
                ggml_backend_tensor_set(w, wf.data(), 0, wf.size() * 4);
            }
        }
        std::vector<float> xv((size_t) c.ncols * c.ntok);
        for (auto & v : xv) v = frand();
        ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * 4);
        ggml_backend_graph_compute(be, g);
        ggml_backend_synchronize(be);
        uint64_t h = 1469598103934665603ull;
        std::vector<float> o((size_t) c.nrows * c.ntok);
        for (ggml_tensor * t : outs) {
            ggml_backend_tensor_get(t, o.data(), 0, o.size() * 4);
            h = fnv(o.data(), o.size() * 4, h);
        }
        const int reps = getenv("REPS") ? atoi(getenv("REPS")) : 100;  // B5: REPS env (adapted)
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) ggml_backend_graph_compute(be, g);
        ggml_backend_synchronize(be);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps / K;
        const double gbs = (double) c.ncols * c.nrows * ggml_type_size(c.t) / (us * 1e3);
        printf("%-5s %5d x %5d t=%d hash=%016llx us/op=%7.2f GB/s=%6.1f  # %s\n", ggml_type_name(c.t), c.ncols, c.nrows, c.ntok,
               (unsigned long long) h, us, gbs, c.what);
        fflush(stdout);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    return 0;
}
