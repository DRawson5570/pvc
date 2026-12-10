// Bit-exactness + timing for CUDA MUL_MAT with a single src1 column (the mmvf decode path).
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
    struct Case { ggml_type t; int ncols, nrows, nch_x, nch_y, nsamp; };
    std::vector<Case> cases;
    for (ggml_type t : {GGML_TYPE_BF16, GGML_TYPE_F32})
        for (int ncols : {66, 128, 130, 192, 254, 256, 260, 320, 384, 448, 510, 512})
            for (int nrows : {1, 7, 64, 260, 1023, 8192})
                cases.push_back({t, ncols, nrows, 1, 1, 1});
    cases.push_back({GGML_TYPE_BF16, 256, 515, 2, 4, 1});
    cases.push_back({GGML_TYPE_BF16, 256, 515, 3, 3, 2});
    cases.push_back({GGML_TYPE_F32, 192, 77, 2, 6, 2});
    cases.push_back({GGML_TYPE_BF16, 2048, 512, 1, 1, 1});   // long rows: must stay on the stock kernel
    cases.push_back({GGML_TYPE_BF16, 8192, 260, 1, 1, 1});
    double total_ms = 0;
    for (const Case & c : cases) {
        ggml_init_params ip = { 8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * a = ggml_new_tensor_4d(ctx, c.t, c.ncols, c.nrows, c.nch_x, c.nsamp);
        ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.ncols, 1, c.nch_y, c.nsamp);
        ggml_tensor * d = ggml_mul_mat(ctx, a, b);
        ggml_cgraph * g = ggml_new_graph(ctx);
        ggml_build_forward_expand(g, d);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        size_t na = ggml_nelements(a), nb = ggml_nelements(b);
        std::vector<float> fa(na), fb(nb);
        for (auto & v : fa) v = frand();
        for (auto & v : fb) v = frand();
        if (c.t == GGML_TYPE_F32) ggml_backend_tensor_set(a, fa.data(), 0, na * 4);
        else { std::vector<ggml_bf16_t> ha(na); ggml_fp32_to_bf16_row(fa.data(), ha.data(), na); ggml_backend_tensor_set(a, ha.data(), 0, na * 2); }
        ggml_backend_tensor_set(b, fb.data(), 0, nb * 4);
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
        const double gbs = (double) ggml_nbytes(a) / (us * 1e3);
        total_ms += us / 1000;
        printf("%s ncols=%d nrows=%d ch=%d/%d s=%d hash=%016llx us=%.1f weightGBs=%.0f rerun=%s\n", ggml_type_name(c.t), c.ncols, c.nrows,
               c.nch_x, c.nch_y, c.nsamp, (unsigned long long) fnv(out.data(), out.size() * 4), us, gbs, rerun_ok ? "ok" : "BAD");
        fflush(stdout);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    printf("total %.2f ms\n", total_ms);
    return 0;
}
