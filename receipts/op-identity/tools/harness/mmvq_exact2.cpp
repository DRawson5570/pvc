// Bit-exactness + timing for CUDA Q8_0 one-token matvecs (the mmvq decode path), v4.
// Covers every dense Q8_0 shape of Qwen4-35B-A3B, MUL_MAT_ID 8-of-256 experts, the fused gate/up+SWIGLU
// (dense and MUL_MAT_ID, as build_ffn / build_moe_ffn emit them), and shapes that must fall back.
// Run with a switch off and on (e.g. GGML_CUDA_MMVQ_STAGE_X=0/1, with and without GGML_CUDA_MMVQ_SMALLK_ITERS=2):
// every output hash must match. Every case also re-runs after a memset and compares (rerun=ok).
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

static uint64_t fnv(const void * p, size_t n) {
    const uint8_t * b = (const uint8_t *) p; uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
static uint64_t rng = 0x9E3779B97F4A7C15ull;
static float frand() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (float)((int64_t)(rng >> 11) % 2000001 - 1000000) / 1e6f; }

static void fill_q8(ggml_tensor * a, int ncols) {
    std::vector<uint8_t> qa(ggml_nbytes(a));
    std::vector<float> row(ncols);
    const size_t rowbytes = ggml_row_size(GGML_TYPE_Q8_0, ncols);
    const size_t nrow_total = ggml_nbytes(a) / rowbytes;
    for (size_t r = 0; r < nrow_total; ++r) {
        for (auto & v : row) v = frand();
        ggml_quantize_chunk(GGML_TYPE_Q8_0, row.data(), qa.data() + r * rowbytes, 0, 1, ncols, nullptr);
    }
    ggml_backend_tensor_set(a, qa.data(), 0, qa.size());
}

int main(int argc, char ** argv) {
    ggml_backend_t be = ggml_backend_cuda_init(0);
    struct Case { int ncols, nrows, nexp, nused; bool glu; const char * what; };
    std::vector<Case> cases = {
        {2048,   8192,   0, 0, false, "attn_qkv / attn_q"},
        {2048,   4096,   0, 0, false, "attn_gate (z)"},
        {4096,   2048,   0, 0, false, "ssm_out / attn_output"},
        {2048,    512,   0, 0, false, "attn_k / attn_v"},
        {2048,    512,   0, 0, true,  "shexp gate+up+swiglu (fused)"},
        { 512,   2048,   0, 0, false, "shexp down"},
        {2048, 248320,   0, 0, false, "output head"},
        {2048,  12288,   0, 0, false, "qkv_gate whole"},
        {2048,    512, 256, 8, false, "exp up (id)"},
        {2048,    512, 256, 8, true,  "exp gate+up+swiglu (id, fused)"},
        { 512,   2048, 256, 8, false, "exp down (id)"},
        {3072,   1000,   0, 0, false, "staged, odd rows"},
        {2048,   2050,   0, 0, false, "staged, rows%4!=0"},
        {8192,   1024,   0, 0, false, "staged, 8 trips"},
        {1024,   4100,   0, 0, false, "staged, 1 trip"},
        { 256,   1000,   0, 0, false, "staged, 1 run/row"},
        {2080,    100,   0, 0, false, "fallback: 65 blocks"},
        {4128,    300,   0, 0, false, "fallback: 129 blocks"},
        { 800,    700, 16, 4,  false, "fallback: id, 25 blocks"},
        {4096,   1024, 64, 4,  false, "id 64/4"},
    };
    double total_ms = 0;
    for (const Case & c : cases) {
        ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        const int ne2 = c.nexp ? c.nexp : 1;
        ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, c.ncols, c.nrows, ne2);
        ggml_tensor * g = c.glu ? ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, c.ncols, c.nrows, ne2) : nullptr;
        ggml_tensor * b = c.nexp ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.ncols, 1, 1) : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.ncols, 1);
        ggml_tensor * ids = c.nexp ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.nused, 1) : nullptr;
        ggml_tensor * d = c.nexp ? ggml_mul_mat_id(ctx, a, b, ids) : ggml_mul_mat(ctx, a, b);
        if (c.glu) {   // up first, then gate, then swiglu(gate, up): the order build_ffn/build_moe_ffn emit
            ggml_tensor * gg = c.nexp ? ggml_mul_mat_id(ctx, g, b, ids) : ggml_mul_mat(ctx, g, b);
            d = ggml_swiglu_split(ctx, gg, d);
        }
        ggml_cgraph * gr = ggml_new_graph(ctx);
        ggml_build_forward_expand(gr, d);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        fill_q8(a, c.ncols);
        if (g) fill_q8(g, c.ncols);
        std::vector<float> fb(ggml_nelements(b));
        for (auto & v : fb) v = frand();
        ggml_backend_tensor_set(b, fb.data(), 0, fb.size() * 4);
        if (ids) {
            std::vector<int32_t> iv(c.nused);
            for (int k = 0; k < c.nused; ++k) iv[k] = (k * 37 + 11) % c.nexp;
            ggml_backend_tensor_set(ids, iv.data(), 0, iv.size() * 4);
        }
        ggml_backend_graph_compute(be, gr);
        std::vector<float> out(ggml_nelements(d));
        ggml_backend_tensor_get(d, out.data(), 0, out.size() * 4);
        const int reps = getenv("REPS") ? atoi(getenv("REPS")) : 300;  // B5: REPS env (adapted)
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) ggml_backend_graph_compute(be, gr);
        ggml_backend_synchronize(be);
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
        ggml_backend_tensor_memset(d, 0, 0, ggml_nbytes(d));
        ggml_backend_graph_compute(be, gr);
        std::vector<float> out2(out.size());
        ggml_backend_tensor_get(d, out2.data(), 0, out2.size() * 4);
        const bool rerun_ok = memcmp(out.data(), out2.data(), out.size() * 4) == 0;
        const double bytes = (double) ggml_row_size(GGML_TYPE_Q8_0, c.ncols) * c.nrows * (c.nexp ? c.nused : 1) * (c.glu ? 2 : 1);
        total_ms += us / 1000;
        printf("q8_0 ncols=%d nrows=%d ch=%d/%d glu=%d hash=%016llx us=%.1f weightGBs=%.0f rerun=%s  # %s\n", c.ncols, c.nrows,
               c.nexp, c.nused, c.glu ? 1 : 0, (unsigned long long) fnv(out.data(), out.size() * 4), us, bytes / (us * 1e3),
               rerun_ok ? "ok" : "BAD", c.what);
        fflush(stdout);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    printf("total %.2f ms\n", total_ms);
    return 0;
}
