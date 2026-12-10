// Op-level proof for the fused split matvecs (LLAMA_QWEN4_FUSE_SPLIT): for a BF16 weight W of R1+R2 rows and one
// token x, the bytes of mul_mat(W, x) rows [0,R1) and [R1,R1+R2) must equal mul_mat(W[0:R1], x) and
// mul_mat(W[R1:], x) computed as separate ops (row views of the same data, which is what the split tensors are).
// Prints one line per case with both hashes and MATCH/DIFF; also times the fused and the split form.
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

static double time_graph(ggml_backend_t be, ggml_cgraph * g, int reps) {
    ggml_backend_graph_compute(be, g);
    ggml_backend_synchronize(be);
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) ggml_backend_graph_compute(be, g);
    ggml_backend_synchronize(be);
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
}

int main() {
    ggml_backend_t be = ggml_backend_cuda_init(0);
    struct Case { int ncols, r1, r2; ggml_type t; const char * what; };
    std::vector<Case> cases = {
        {8192, 256, 4,  GGML_TYPE_BF16, "hc_{attn,ffn}_down | inject"},
        {2048, 32,  32, GGML_TYPE_BF16, "ssm_beta | ssm_alpha"},
        {8192, 256, 4,  GGML_TYPE_F32,  "f32 control"},
        {2048, 100, 7,  GGML_TYPE_BF16, "odd rows"},
        {512,  64,  3,  GGML_TYPE_BF16, "short rows path"},
    };
    bool all = true;
    for (const Case & c : cases) {
        ggml_init_params ip = { 32 * ggml_tensor_overhead() + 2 * ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        const int R = c.r1 + c.r2;
        ggml_tensor * w = ggml_new_tensor_2d(ctx, c.t, c.ncols, R);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.ncols, 1);
        ggml_tensor * fused = ggml_mul_mat(ctx, w, x);
        ggml_tensor * w1 = ggml_view_2d(ctx, w, c.ncols, c.r1, w->nb[1], 0);
        ggml_tensor * w2 = ggml_view_2d(ctx, w, c.ncols, c.r2, w->nb[1], (size_t) c.r1 * w->nb[1]);
        ggml_tensor * s1 = ggml_mul_mat(ctx, w1, x);
        ggml_tensor * s2 = ggml_mul_mat(ctx, w2, x);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, fused);
        ggml_cgraph * gs = ggml_new_graph(ctx);
        ggml_build_forward_expand(gs, s1);
        ggml_build_forward_expand(gs, s2);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        std::vector<float> wf((size_t) c.ncols * R);
        for (auto & v : wf) v = frand();
        if (c.t == GGML_TYPE_BF16) {
            std::vector<ggml_bf16_t> wb(wf.size());
            ggml_fp32_to_bf16_row(wf.data(), wb.data(), (int64_t) wf.size());
            ggml_backend_tensor_set(w, wb.data(), 0, wb.size() * 2);
        } else {
            ggml_backend_tensor_set(w, wf.data(), 0, wf.size() * 4);
        }
        std::vector<float> xv(c.ncols);
        for (auto & v : xv) v = frand();
        ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * 4);
        ggml_backend_graph_compute(be, gf);
        ggml_backend_graph_compute(be, gs);
        std::vector<float> of(R), o1(c.r1), o2(c.r2);
        ggml_backend_tensor_get(fused, of.data(), 0, R * 4);
        ggml_backend_tensor_get(s1, o1.data(), 0, c.r1 * 4);
        ggml_backend_tensor_get(s2, o2.data(), 0, c.r2 * 4);
        const uint64_t hf = fnv(of.data(), R * 4);
        const uint64_t hs = fnv(o2.data(), c.r2 * 4, fnv(o1.data(), c.r1 * 4));
        const bool ok = memcmp(of.data(), o1.data(), c.r1 * 4) == 0 && memcmp(of.data() + c.r1, o2.data(), c.r2 * 4) == 0;
        all &= ok;
        const double tf = time_graph(be, gf, getenv("REPS") ? atoi(getenv("REPS")) : 500), ts = time_graph(be, gs, getenv("REPS") ? atoi(getenv("REPS")) : 500)  /* B5: REPS env */;
        printf("%s ncols=%d rows=%d+%d fused=%016llx split=%016llx %s  us fused=%.1f split=%.1f  # %s\n",
               ggml_type_name(c.t), c.ncols, c.r1, c.r2, (unsigned long long) hf, (unsigned long long) hs, ok ? "MATCH" : "DIFF",
               tf, ts, c.what);
        fflush(stdout);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    printf(all ? "ALL MATCH\n" : "MISMATCH\n");
    return all ? 0 : 1;
}
