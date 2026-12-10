// Op-level proof for the GGML_CUDA_FUSE_HC small fusions, built in the model's node order:
//   (5) shared-expert gate tail  SIGMOID(g) -> MUL(shexp, sig) -> ADD(moe, gated)
//   (6) GDN gates  ADD(alpha, dt) -> SOFTPLUS -> MUL(ssm_a) [-> views -> SIGMOID(beta)], split (one 64-row matvec,
//       sliced) and unsplit (two matvecs) forms
//   (7) the q/k L2_NORM pair (views of one conv output)
// for T = 1 and T = 3. Prints one hash over every output byte; run with GGML_CUDA_FUSE_HC=0 and =1: equal hashes.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static uint64_t fnv(const void * p, size_t n, uint64_t h) {
    const uint8_t * b = (const uint8_t *) p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
static uint64_t rng = 0x9E3779B97F4A7C15ull;
static float frand() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (float)((int64_t)(rng >> 11) % 2000001 - 1000000) / 1e6f; }

static void fill(ggml_tensor * t, float scale) {
    std::vector<float> v(ggml_nelements(t));
    for (auto & x : v) x = frand() * scale;
    if (t->type == GGML_TYPE_BF16) {
        std::vector<ggml_bf16_t> b(v.size());
        ggml_fp32_to_bf16_row(v.data(), b.data(), (int64_t) v.size());
        ggml_backend_tensor_set(t, b.data(), 0, b.size() * 2);
    } else {
        ggml_backend_tensor_set(t, v.data(), 0, v.size() * 4);
    }
}

int main() {
    ggml_backend_t be = ggml_backend_cuda_init(0);
    const int n_embd = 2048, nh = 32, dk = 128, nkh = 16;
    for (int split = 0; split <= 1; ++split) {
        for (int T : {1, 3}) {
            if (split && T != 1) continue;   // the model slices one matvec only in decode
            ggml_init_params ip = { 256 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, T);
            ggml_tensor * w_g   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, 1);
            ggml_tensor * shexp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, T);
            ggml_tensor * moe   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, T);
            ggml_tensor * w_ba  = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, n_embd, 2*nh);
            ggml_tensor * dt    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nh);
            ggml_tensor * a     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nh);
            ggml_tensor * conv  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2*nkh*dk + nh*dk, T);
            // shared-expert gate tail
            ggml_tensor * g   = ggml_sigmoid(ctx, ggml_mul_mat(ctx, w_g, x));
            ggml_tensor * out = ggml_add(ctx, moe, ggml_mul(ctx, shexp, g));
            // q/k l2 norms of views of one tensor
            ggml_tensor * q = ggml_view_3d(ctx, conv, dk, nkh, T, dk*4, conv->nb[1], 0);
            ggml_tensor * k = ggml_view_3d(ctx, conv, dk, nkh, T, dk*4, conv->nb[1], nkh*dk*4);
            ggml_tensor * qn = ggml_l2_norm(ctx, q, 1e-6f);
            ggml_tensor * kn = ggml_l2_norm(ctx, k, 1e-6f);
            // GDN gates
            ggml_tensor * beta, * alpha;
            if (split) {
                ggml_tensor * ba = ggml_mul_mat(ctx, w_ba, x);
                beta  = ggml_view_2d(ctx, ba, nh, 1, ba->nb[1], 0);
                alpha = ggml_view_2d(ctx, ba, nh, 1, ba->nb[1], nh * 4);
            } else {
                beta  = ggml_mul_mat(ctx, ggml_view_2d(ctx, w_ba, n_embd, nh, w_ba->nb[1], 0), x);
                alpha = ggml_mul_mat(ctx, ggml_view_2d(ctx, w_ba, n_embd, nh, w_ba->nb[1], nh * w_ba->nb[1]), x);
            }
            beta = ggml_sigmoid(ctx, ggml_reshape_4d(ctx, beta, 1, nh, T, 1));
            alpha = ggml_reshape_3d(ctx, alpha, nh, T, 1);
            ggml_tensor * gate = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, dt)), a);
            gate = ggml_reshape_4d(ctx, gate, 1, nh, T, 1);

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, qn);
            ggml_build_forward_expand(gf, kn);
            ggml_build_forward_expand(gf, gate);   // gated_delta_net reads gate before beta
            ggml_build_forward_expand(gf, beta);
            ggml_build_forward_expand(gf, out);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            fill(x, 1.0f); fill(w_g, 0.05f); fill(shexp, 1.0f); fill(moe, 1.0f); fill(w_ba, 0.05f);
            fill(dt, 3.0f); fill(a, 1.0f); fill(conv, 1.0f);
            {   // a few softplus inputs past the x > 20 branch
                std::vector<float> d(nh);
                ggml_backend_tensor_get(dt, d.data(), 0, nh * 4);
                d[0] = 25.0f; d[5] = 21.5f; d[9] = -30.0f;
                ggml_backend_tensor_set(dt, d.data(), 0, nh * 4);
            }
            ggml_backend_graph_compute(be, gf);
            ggml_backend_synchronize(be);
            uint64_t h = 1469598103934665603ull;
            bool nan = false;
            for (ggml_tensor * t : {out, qn, kn, gate, beta}) {
                std::vector<float> v(ggml_nelements(t));
                ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4);
                for (float f : v) nan |= f != f;
                h = fnv(v.data(), v.size() * 4, h);
            }
            ggml_backend_graph_compute(be, gf);   // rerun: same bytes
            uint64_t h2 = 1469598103934665603ull;
            for (ggml_tensor * t : {out, qn, kn, gate, beta}) {
                std::vector<float> v(ggml_nelements(t));
                ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4);
                h2 = fnv(v.data(), v.size() * 4, h2);
            }
            printf("gdn/shexp split=%d T=%d nodes=%d hash=%016llx rerun=%s nan=%d\n", split, T, ggml_graph_n_nodes(gf),
                   (unsigned long long) h, h == h2 ? "ok" : "DIFF", (int) nan);
            fflush(stdout);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
    }
    return 0;
}
