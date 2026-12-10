// B5 / patch 0003: numerical difference of GGML_CUDA_MMVDQ=1 (float-dequant mat-vec) vs the stock
// quantized mat-vec (mmvq), batch 1, on Q3_K / Q4_K / Q6_K / IQ1_S weights.
//   mmvdq_diff gpu <dir>   run every case on CUDA and write the raw f32 outputs to <dir>/case-NN.bin
//   mmvdq_diff ref <dir>   host reference: dequantize the same weights to f32 and accumulate in double
//   mmvdq_diff cmp <stock-dir> <mmvdq-dir> <ref-dir>   per-case relative differences
// The switch is read once per process, so the two GPU arms are two processes.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <algorithm>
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
static float frand() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (float)((int64_t)(rng >> 11) % 2000001 - 1000000) / 1e6f; }

struct Case { ggml_type t; int ncols, nrows, nexp, nused; };
static std::vector<Case> cases() {
    std::vector<Case> v;
    for (ggml_type t : {GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ1_S}) {
        v.push_back({t, 2048, 512, 0, 0});
        v.push_back({t, 2048, 4096, 0, 0});
        v.push_back({t, 2304, 1024, 0, 0});
        v.push_back({t, 4096, 2048, 0, 0});
        v.push_back({t, 5120, 1024, 0, 0});
        v.push_back({t, 14336, 4096, 0, 0});
        v.push_back({t, 2048, 768, 64, 8});     // MUL_MAT_ID, 8 of 64 experts
    }
    return v;
}

static void make_inputs(size_t ci, const Case & c, std::vector<uint8_t> & wq, std::vector<float> & x, std::vector<int32_t> & ids) {
    rng = 0x9E3779B97F4A7C15ull ^ (ci * 0x9E37ull + 7);
    const int ne2 = c.nexp ? c.nexp : 1;
    const size_t rowbytes = ggml_row_size(c.t, c.ncols);
    wq.assign(rowbytes * c.nrows * ne2, 0);
    std::vector<float> rowf((size_t) c.ncols * 64), imat(c.ncols, 1.0f);
    // the weights are a pure function of the case index; WCACHE keeps the quantized bytes between the three runs
    std::string cache;
    if (getenv("WCACHE")) { char b[512]; snprintf(b, sizeof b, "%s/w-%02zu.bin", getenv("WCACHE"), ci); cache = b; }
    FILE * cf = cache.empty() ? nullptr : fopen(cache.c_str(), "rb");
    for (size_t r0 = 0; r0 < (size_t) c.nrows * ne2; r0 += 64) {
        const size_t n = std::min<size_t>(64, (size_t) c.nrows * ne2 - r0);
        for (size_t i = 0; i < n * c.ncols; ++i) rowf[i] = frand();
        if (!cf) ggml_quantize_chunk(c.t, rowf.data(), wq.data() + r0 * rowbytes, 0, n, c.ncols, imat.data());
    }
    if (cf) { if (fread(wq.data(), 1, wq.size(), cf) != wq.size()) { fprintf(stderr, "short cache\n"); exit(1); } fclose(cf); }
    else if (!cache.empty()) { cf = fopen(cache.c_str(), "wb"); fwrite(wq.data(), 1, wq.size(), cf); fclose(cf); }
    x.resize((size_t) c.ncols);
    for (auto & f : x) f = frand();
    ids.clear();
    for (int k = 0; k < c.nused; ++k) ids.push_back((k * 37 + 11) % c.nexp);
}

static std::string fname(const char * dir, size_t ci) { char b[512]; snprintf(b, sizeof b, "%s/case-%02zu.bin", dir, ci); return b; }

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage\n"); return 1; }
    const std::string mode = argv[1];
    const auto cs = cases();
    if (mode == "cmp") {
        printf("%-6s %6s %6s %-7s | %-12s %-12s %-12s %-12s | %-12s %-12s\n", "type", "ncols", "nrows", "id", "rel_l2", "max|d|/max|s|",
               "mean|d|/mean|s|", "max_elem_rel", "stock_vs_ref", "mmvdq_vs_ref");
        double worst_l2 = 0, worst_max = 0, sum_l2 = 0;
        for (size_t ci = 0; ci < cs.size(); ++ci) {
            const Case & c = cs[ci];
            const size_t n = (size_t) c.nrows * (c.nexp ? c.nused : 1);
            std::vector<float> a(n), b(n); std::vector<double> r(n);
            FILE * f = fopen(fname(argv[2], ci).c_str(), "rb"); fread(a.data(), 4, n, f); fclose(f);
            f = fopen(fname(argv[3], ci).c_str(), "rb"); fread(b.data(), 4, n, f); fclose(f);
            f = fopen(fname(argv[4], ci).c_str(), "rb"); fread(r.data(), 8, n, f); fclose(f);
            double d2 = 0, s2 = 0, dmax = 0, smax = 0, dsum = 0, ssum = 0, erel = 0, ea2 = 0, eb2 = 0, r2 = 0;
            for (size_t i = 0; i < n; ++i) {
                const double d = (double) b[i] - (double) a[i];
                d2 += d * d; s2 += (double) a[i] * a[i];
                dmax = std::max(dmax, fabs(d)); smax = std::max(smax, fabs((double) a[i]));
                dsum += fabs(d); ssum += fabs((double) a[i]);
                if (fabs(a[i]) > 1e-3 * 1) erel = std::max(erel, fabs(d) / fabs((double) a[i]));
                ea2 += ((double) a[i] - r[i]) * ((double) a[i] - r[i]); eb2 += ((double) b[i] - r[i]) * ((double) b[i] - r[i]); r2 += r[i] * r[i];
            }
            const double l2 = sqrt(d2 / s2);
            worst_l2 = std::max(worst_l2, l2); worst_max = std::max(worst_max, dmax / smax); sum_l2 += l2;
            printf("%-6s %6d %6d %-7s | %-12.3e %-12.3e %-12.3e %-12.3e | %-12.3e %-12.3e\n", ggml_type_name(c.t), c.ncols, c.nrows,
                   c.nexp ? (std::to_string(c.nused) + "/" + std::to_string(c.nexp)).c_str() : "-", l2, dmax / smax, dsum / ssum, erel,
                   sqrt(ea2 / r2), sqrt(eb2 / r2));
        }
        printf("over %zu cases: max rel_l2 %.3e, mean rel_l2 %.3e, max of max|d|/max|s| %.3e\n", cs.size(), worst_l2, sum_l2 / cs.size(), worst_max);
        printf("(d = mmvdq - stock, s = stock output; max_elem_rel over elements with |s| > 1e-3; *_vs_ref = rel_l2 against the f64 host reference)\n");
        return 0;
    }
    ggml_backend_t be = mode == "gpu" ? ggml_backend_cuda_init(0) : nullptr;
    for (size_t ci = 0; ci < cs.size(); ++ci) {
        const Case & c = cs[ci];
        std::vector<uint8_t> wq; std::vector<float> x; std::vector<int32_t> ids;
        make_inputs(ci, c, wq, x, ids);
        const int ne2 = c.nexp ? c.nexp : 1;
        const size_t n = (size_t) c.nrows * (c.nexp ? c.nused : 1);
        if (mode == "ref") {
            std::vector<double> out(n);
            std::vector<float> row(c.ncols);
            const size_t rowbytes = ggml_row_size(c.t, c.ncols);
            const auto * tr = ggml_get_type_traits(c.t);
            for (int u = 0; u < (c.nexp ? c.nused : 1); ++u) {
                const int e = c.nexp ? ids[u] : 0;
                for (int r = 0; r < c.nrows; ++r) {
                    tr->to_float(wq.data() + ((size_t) e * c.nrows + r) * rowbytes, row.data(), c.ncols);
                    double acc = 0; for (int i = 0; i < c.ncols; ++i) acc += (double) row[i] * x[i];
                    out[(size_t) u * c.nrows + r] = acc;
                }
            }
            FILE * f = fopen(fname(argv[2], ci).c_str(), "wb"); fwrite(out.data(), 8, n, f); fclose(f);
            printf("ref case=%02zu %s %dx%d done\n", ci, ggml_type_name(c.t), c.ncols, c.nrows);
            continue;
        }
        ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * a = ggml_new_tensor_3d(ctx, c.t, c.ncols, c.nrows, ne2);
        ggml_tensor * b = c.nexp ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.ncols, 1, 1) : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.ncols, 1);
        ggml_tensor * idt = c.nexp ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.nused, 1) : nullptr;
        ggml_tensor * d = c.nexp ? ggml_mul_mat_id(ctx, a, b, idt) : ggml_mul_mat(ctx, a, b);
        ggml_cgraph * g = ggml_new_graph(ctx);
        ggml_build_forward_expand(g, d);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        ggml_backend_tensor_set(a, wq.data(), 0, wq.size());
        ggml_backend_tensor_set(b, x.data(), 0, x.size() * 4);
        if (idt) ggml_backend_tensor_set(idt, ids.data(), 0, ids.size() * 4);
        ggml_backend_graph_compute(be, g);
        std::vector<float> out(n);
        ggml_backend_tensor_get(d, out.data(), 0, n * 4);
        FILE * f = fopen(fname(argv[2], ci).c_str(), "wb"); fwrite(out.data(), 4, n, f); fclose(f);
        printf("gpu case=%02zu %s ncols=%d nrows=%d id=%d/%d hash=%016llx\n", ci, ggml_type_name(c.t), c.ncols, c.nrows, c.nused, c.nexp,
               (unsigned long long) fnv(out.data(), n * 4));
        fflush(stdout);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    return 0;
}
