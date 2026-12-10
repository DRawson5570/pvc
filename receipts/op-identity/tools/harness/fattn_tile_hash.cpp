// B5 / patch 0010: byte hashes of GGML_OP_FLASH_ATTN_EXT outputs on the CUDA tile kernel (sm_52),
// single query, head size 256, F16 K/V, F16 mask with fully masked 64-cell tiles.
// Run against the 18-patch build and the build with only 0010 reverted: every hash must match.
// Each case: out hash, rerun hash check, NaN count, us/op, visible cells, fully masked 64-tiles.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static uint64_t fnv(const void * p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t * b = (const uint8_t *) p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
static uint64_t rng;
static uint64_t next() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
static float frand() { return (float)((int64_t)(next() >> 11) % 2000001 - 1000000) / 1e6f; }

static const uint16_t NEG_INF = 0xfc00, ZERO = 0x0000;

// mask patterns (1 query row)
static void make_mask(std::vector<uint16_t> & m, int kv, const std::string & pat) {
    m.assign(kv, NEG_INF);
    if (pat == "all-visible") { for (auto & x : m) x = ZERO; }
    else if (pat == "prefix-25pct") { for (int i = 0; i < kv / 4; ++i) m[i] = ZERO; }               // causal-like: trailing masked
    else if (pat == "suffix-50pct") { for (int i = kv / 2; i < kv; ++i) m[i] = ZERO; }              // leading masked
    else if (pat == "qsa-blocks") {                                                                // QSA: 2051 visible 4-cell blocks + last 256
        const int nb = kv / 4;
        for (int s = 0; s < 2051 && s < nb; ++s) { int b = (int)(next() % nb); for (int j = 0; j < 4; ++j) m[b * 4 + j] = ZERO; }
        for (int i = kv - 256; i < kv; ++i) m[i] = ZERO;
    }
    else if (pat == "scatter-1pct") { for (int i = 0; i < kv; ++i) if (next() % 100 == 0) m[i] = ZERO; }
    else if (pat == "single-mid") { m[kv / 2 + 17] = ZERO; }
    else if (pat == "padded-tail") { for (int i = 0; i < kv - 1000; ++i) m[i] = ZERO; for (int i = 5000; i < 9000; ++i) m[i] = NEG_INF; }
    else if (pat == "bias-blocks") {                                                               // visible cells carry nonzero f16 biases
        for (int i = 0; i < kv; ++i) if ((i / 64) % 7 == 3) m[i] = ggml_fp32_to_fp16(frand() * 2.0f);
    }
    else if (pat == "all-masked") { /* every cell -inf */ }
    else { fprintf(stderr, "bad pattern\n"); exit(1); }
}

int main(int argc, char ** argv) {
    const int reps = getenv("REPS") ? atoi(getenv("REPS")) : 20;
    ggml_backend_t be = ggml_backend_cuda_init(0);
    struct Case { int kv, nh, nkv; const char * pat; const char * note; };
    std::vector<Case> cases;
    const char * pats[] = {"all-visible", "prefix-25pct", "suffix-50pct", "qsa-blocks", "scatter-1pct", "single-mid",
                           "padded-tail", "bias-blocks", "all-masked"};
    for (int kv : {32768, 65536, 131072, 306432})
        for (const char * p : pats) cases.push_back({kv, 16, 2, p, "gqa8, skip path eligible"});
    for (const char * p : {"qsa-blocks", "suffix-50pct", "scatter-1pct"}) cases.push_back({65536, 32, 4, p, "gqa8 32/4 heads"});
    for (const char * p : {"qsa-blocks", "suffix-50pct"}) cases.push_back({65536, 16, 1, p, "gqa16 (ncols2 8, two head groups)"});
    for (const char * p : {"qsa-blocks", "suffix-50pct"}) cases.push_back({32512, 16, 2, p, "control: kv < 32768, skip not eligible"});
    for (const char * p : {"qsa-blocks", "suffix-50pct"}) cases.push_back({65536, 16, 4, p, "control: gqa4 (ncols2 4), skip not eligible"});

    const int D = 256;
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const Case & c = cases[ci];
        rng = 0x9E3779B97F4A7C15ull ^ (uint64_t)(ci * 0x100000001b3ull + 1);
        ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, 1, c.nh, 1);
        ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, c.kv, c.nkv, 1);
        ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, c.kv, c.nkv, 1);
        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.kv, 1, 1, 1);
        ggml_tensor * o = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f / sqrtf((float) D), 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(o, GGML_PREC_DEFAULT);
        ggml_cgraph * g = ggml_new_graph(ctx);
        ggml_build_forward_expand(g, o);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        if (!buf) { fprintf(stderr, "alloc failed\n"); return 1; }
        {
            std::vector<float> qv(ggml_nelements(q)); for (auto & x : qv) x = frand();
            ggml_backend_tensor_set(q, qv.data(), 0, qv.size() * 4);
            std::vector<uint16_t> kh(ggml_nelements(k));
            for (auto & x : kh) x = ggml_fp32_to_fp16(frand());
            ggml_backend_tensor_set(k, kh.data(), 0, kh.size() * 2);
            for (auto & x : kh) x = ggml_fp32_to_fp16(frand());
            ggml_backend_tensor_set(v, kh.data(), 0, kh.size() * 2);
        }
        std::vector<uint16_t> mh;
        make_mask(mh, c.kv, c.pat);
        ggml_backend_tensor_set(m, mh.data(), 0, mh.size() * 2);
        int visible = 0, full_tiles = 0;
        for (int i = 0; i < c.kv; ++i) visible += mh[i] != NEG_INF;
        for (int t = 0; t < c.kv / 64; ++t) { bool all = true; for (int j = 0; j < 64; ++j) all &= mh[t * 64 + j] == NEG_INF; full_tiles += all; }

        ggml_backend_graph_compute(be, g);
        std::vector<float> out(ggml_nelements(o));
        ggml_backend_tensor_get(o, out.data(), 0, out.size() * 4);
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) ggml_backend_graph_compute(be, g);
        ggml_backend_synchronize(be);
        const double us = reps ? std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps : 0.0;
        ggml_backend_tensor_memset(o, 0, 0, ggml_nbytes(o));
        ggml_backend_graph_compute(be, g);
        std::vector<float> out2(out.size());
        ggml_backend_tensor_get(o, out2.data(), 0, out2.size() * 4);
        int nan = 0; for (float f : out) nan += f != f;
        printf("case=%02zu kv=%d heads=%d/%d mask=%-13s hash=%016llx rerun=%s nan=%d visible=%d masked_tiles=%d/%d us=%.1f  # %s\n",
               ci, c.kv, c.nh, c.nkv, c.pat, (unsigned long long) fnv(out.data(), out.size() * 4),
               memcmp(out.data(), out2.data(), out.size() * 4) == 0 ? "ok" : "BAD", nan, visible, full_tiles, c.kv / 64, us, c.note);
        fflush(stdout);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    return 0;
}
