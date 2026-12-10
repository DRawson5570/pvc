// Bit-exactness + timing for CUDA Q8_0 MUL_MAT / MUL_MAT_ID with one token (the mmvq decode path).
// Run twice: GGML_CUDA_MMVF_SHORT_ROWS=0 (stock kernel) and =1; every output hash must match.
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

int main(int argc, char ** argv) {
    ggml_backend_t be = ggml_backend_cuda_init(0);
    struct Case { int ncols, nrows, nexp, nused; };   // nexp 0: dense MUL_MAT
    std::vector<Case> cases = {
        {2048, 12288, 0, 0}, {4096, 2048, 0, 0}, {2048, 8192, 0, 0}, {2048, 512, 0, 0}, {512, 2048, 0, 0},
        {2048, 248320, 0, 0}, {3072, 1000, 0, 0}, {8192, 1024, 0, 0}, {1024, 4100, 0, 0}, {2048, 2050, 0, 0},
        {2048, 512, 256, 8}, {512, 2048, 256, 8}, {4096, 1024, 64, 4},
    };
    double total_ms = 0;
    for (const Case & c : cases) {
        ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        const int ne2 = c.nexp ? c.nexp : 1;
        ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, c.ncols, c.nrows, ne2);
        ggml_tensor * b = c.nexp ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.ncols, 1, 1) : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.ncols, 1);
        ggml_tensor * ids = c.nexp ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.nused, 1) : nullptr;
        ggml_tensor * d = c.nexp ? ggml_mul_mat_id(ctx, a, b, ids) : ggml_mul_mat(ctx, a, b);
        ggml_cgraph * g = ggml_new_graph(ctx);
        ggml_build_forward_expand(g, d);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        const size_t nrow_total = (size_t) c.nrows * ne2;
        std::vector<uint8_t> qa(ggml_nbytes(a));
        std::vector<float> row(c.ncols);
        const size_t rowbytes = ggml_row_size(GGML_TYPE_Q8_0, c.ncols);
        for (size_t r = 0; r < nrow_total; ++r) {
            for (auto & v : row) v = frand();
            ggml_quantize_chunk(GGML_TYPE_Q8_0, row.data(), qa.data() + r * rowbytes, 0, 1, c.ncols, nullptr);
        }
        ggml_backend_tensor_set(a, qa.data(), 0, qa.size());
        std::vector<float> fb(ggml_nelements(b));
        for (auto & v : fb) v = frand();
        ggml_backend_tensor_set(b, fb.data(), 0, fb.size() * 4);
        if (ids) {
            std::vector<int32_t> iv(c.nused);
            for (int k = 0; k < c.nused; ++k) iv[k] = (k * 37 + 11) % c.nexp;
            ggml_backend_tensor_set(ids, iv.data(), 0, iv.size() * 4);
        }
        ggml_backend_graph_compute(be, g);
        std::vector<float> out(ggml_nelements(d));
        ggml_backend_tensor_get(d, out.data(), 0, out.size() * 4);
        const int reps = getenv("REPS") ? atoi(getenv("REPS")) : 300;  // B5: REPS env (adapted)
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) ggml_backend_graph_compute(be, g);
        ggml_backend_synchronize(be);
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
        ggml_backend_tensor_memset(d, 0, 0, ggml_nbytes(d));
        ggml_backend_graph_compute(be, g);
        std::vector<float> out2(out.size());
        ggml_backend_tensor_get(d, out2.data(), 0, out2.size() * 4);
        const bool rerun_ok = memcmp(out.data(), out2.data(), out.size() * 4) == 0;
        const double bytes = (double) rowbytes * c.nrows * (c.nexp ? c.nused : 1);
        total_ms += us / 1000;
        printf("q8_0 ncols=%d nrows=%d ch=%d/%d s=1 hash=%016llx us=%.1f weightGBs=%.0f rerun=%s\n", c.ncols, c.nrows, c.nexp, c.nused,
               (unsigned long long) fnv(out.data(), out.size() * 4), us, bytes / (us * 1e3), rerun_ok ? "ok" : "BAD");
        fflush(stdout);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    printf("total %.2f ms\n", total_ms);
    return 0;
}
