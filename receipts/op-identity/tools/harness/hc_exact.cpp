// Op-level proof for the hyper-connection fusions (GGML_CUDA_FUSE_HC). Builds two Qwen4 layers' worth of the exact
// ggml op sequence of build_hc_mix / build_hc_combine (qwen4exp.cpp), with BF16 down/up/inject weights and an F32
// stand-in for the block, for T tokens, and hashes every output. Run with the switch off and on: hashes must match.
// Optional argv[1] = 1: use the whole [down|inject] weight sliced (LLAMA_QWEN4_FUSE_SPLIT form) instead of two.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static uint64_t fnv(const void * p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t * b = (const uint8_t *) p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
static uint64_t rng = 0x9E3779B97F4A7C15ull;
static float frand() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (float)((int64_t)(rng >> 11) % 2000001 - 1000000) / 1e6f; }

static const int n_embd = 2048, hc = 4, hc_lr = 256, hc_dim = n_embd * hc;

struct W { ggml_tensor * norm, * down, * up, * inject, * whole, * blk; };

static ggml_tensor * hc_mix(ggml_context * ctx, ggml_tensor * x, const W & w, ggml_tensor ** inject, bool whole, int nt) {
    ggml_tensor * xn = ggml_rms_norm(ctx, x, 1e-6f);
    xn = ggml_reshape_2d(ctx, xn, hc_dim, nt);
    xn = ggml_mul(ctx, xn, w.norm);
    ggml_tensor * lo, * both = nullptr;
    if (whole && nt == 1) {
        both = ggml_mul_mat(ctx, w.whole, xn);
        lo = ggml_view_2d(ctx, both, hc_lr, nt, both->nb[1], 0);
    } else if (whole) {
        lo = ggml_mul_mat(ctx, ggml_view_2d(ctx, w.whole, hc_dim, hc_lr, w.whole->nb[1], 0), xn);
    } else {
        lo = ggml_mul_mat(ctx, w.down, xn);
    }
    lo = ggml_silu(ctx, ggml_scale(ctx, lo, 1.0f / (float) hc));
    ggml_tensor * gate = ggml_sigmoid(ctx, ggml_mul_mat(ctx, w.up, lo));
    ggml_tensor * gated = ggml_mul(ctx, xn, gate);
    gated = ggml_reshape_3d(ctx, gated, n_embd, hc, nt);
    ggml_tensor * mixed = ggml_view_2d(ctx, gated, n_embd, nt, ggml_row_size(gated->type, n_embd) * hc, 0);
    mixed = ggml_cont(ctx, mixed);
    for (int c = 1; c < hc; ++c) {
        ggml_tensor * s = ggml_view_2d(ctx, gated, n_embd, nt, ggml_row_size(gated->type, n_embd) * hc,
                                       ggml_row_size(gated->type, n_embd) * c);
        mixed = ggml_add(ctx, mixed, s);
    }
    mixed = ggml_scale(ctx, mixed, 1.0f / (float) hc);
    if (inject) {
        if (both) {
            *inject = ggml_view_2d(ctx, both, hc, nt, both->nb[1], hc_lr * ggml_element_size(both));
        } else if (whole) {
            *inject = ggml_mul_mat(ctx, ggml_view_2d(ctx, w.whole, hc_dim, hc, w.whole->nb[1], hc_lr * w.whole->nb[1]), xn);
        } else {
            *inject = ggml_mul_mat(ctx, w.inject, xn);
        }
    }
    return mixed;
}

static ggml_tensor * hc_combine(ggml_context * ctx, ggml_tensor * residual, ggml_tensor * block_out, ggml_tensor * inject, int nt) {
    ggml_tensor * w = ggml_sigmoid(ctx, ggml_scale(ctx, inject, 1.0f / (float) hc));
    w = ggml_scale(ctx, w, 2.0f);
    w = ggml_reshape_3d(ctx, w, 1, hc, nt);
    ggml_tensor * b = ggml_reshape_3d(ctx, block_out, n_embd, 1, nt);
    b = ggml_repeat_4d(ctx, b, n_embd, hc, nt, 1);
    return ggml_add(ctx, residual, ggml_mul(ctx, b, w));
}

static void set_rand(ggml_tensor * t, float amp) {
    std::vector<float> f(ggml_nelements(t));
    for (auto & v : f) v = amp * frand();
    if (t->type == GGML_TYPE_BF16) {
        std::vector<ggml_bf16_t> b(f.size());
        ggml_fp32_to_bf16_row(f.data(), b.data(), (int64_t) f.size());
        ggml_backend_tensor_set(t, b.data(), 0, b.size() * 2);
    } else {
        ggml_backend_tensor_set(t, f.data(), 0, f.size() * 4);
    }
}

int main(int argc, char ** argv) {
    const bool whole = argc > 1 && atoi(argv[1]) != 0;
    ggml_backend_t be = ggml_backend_cuda_init(0);
    for (int nt : {1, 3}) {
        ggml_init_params ip = { 512 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        const int nl = 2;
        std::vector<W> ws(nl * 2);
        for (auto & w : ws) {
            w.norm   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hc_dim);
            w.down   = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, hc_dim, hc_lr);
            w.up     = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, hc_lr, hc_dim);
            w.inject = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, hc_dim, hc);
            w.whole  = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, hc_dim, hc_lr + hc);
            w.blk    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_embd);
        }
        ggml_tensor * x0 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, nt);
        ggml_set_input(x0);
        ggml_tensor * res = x0;
        for (int l = 0; l < nl * 2; ++l) {
            ggml_tensor * inject = nullptr;
            ggml_tensor * cur = hc_mix(ctx, res, ws[l], &inject, whole, nt);
            cur = ggml_mul_mat(ctx, ws[l].blk, cur);
            res = hc_combine(ctx, res, cur, inject, nt);
        }
        ggml_tensor * head = hc_mix(ctx, res, ws[0], nullptr, false, nt);  // the final mixer (no inject)
        ggml_set_output(res);
        ggml_set_output(head);
        ggml_cgraph * g = ggml_new_graph(ctx);
        ggml_build_forward_expand(g, res);
        ggml_build_forward_expand(g, head);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        for (auto & w : ws) {
            set_rand(w.norm, 1.0f); set_rand(w.down, 0.05f); set_rand(w.up, 0.2f); set_rand(w.inject, 0.05f);
            set_rand(w.whole, 0.05f); set_rand(w.blk, 0.03f);
        }
        if (whole) {   // the whole weight carries the same rows as down|inject
            for (auto & w : ws) {
                std::vector<uint8_t> d(ggml_nbytes(w.down)), j(ggml_nbytes(w.inject));
                ggml_backend_tensor_get(w.down, d.data(), 0, d.size());
                ggml_backend_tensor_get(w.inject, j.data(), 0, j.size());
                ggml_backend_tensor_set(w.whole, d.data(), 0, d.size());
                ggml_backend_tensor_set(w.whole, j.data(), d.size(), j.size());
            }
        }
        set_rand(x0, 2.0f);
        ggml_backend_graph_compute(be, g);
        std::vector<float> o1(ggml_nelements(res)), o2(ggml_nelements(head));
        ggml_backend_tensor_get(res, o1.data(), 0, o1.size() * 4);
        ggml_backend_tensor_get(head, o2.data(), 0, o2.size() * 4);
        const int reps = getenv("REPS") ? atoi(getenv("REPS")) : 200;  // B5: REPS env (adapted)
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) ggml_backend_graph_compute(be, g);
        ggml_backend_synchronize(be);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
        std::vector<float> r1(o1.size());
        ggml_backend_tensor_get(res, r1.data(), 0, r1.size() * 4);
        int n_nan = 0;
        for (float v : o1) n_nan += std::isnan(v);
        printf("hc T=%d whole=%d nodes=%d residual=%016llx head=%016llx rerun=%s nan=%d us/graph=%.1f\n", nt, whole ? 1 : 0,
               ggml_graph_n_nodes(g), (unsigned long long) fnv(o1.data(), o1.size() * 4), (unsigned long long) fnv(o2.data(), o2.size() * 4),
               memcmp(o1.data(), r1.data(), o1.size() * 4) == 0 ? "ok" : "BAD", n_nan, us);
        fflush(stdout);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    return 0;
}
