// B5 / patch 0009: byte hashes of GGML_OP_GET_ROWS on CUDA for single-column f32 tables (the new
// one-thread-per-row path) and for shapes that must keep the generic path. Each case also checks every
// returned 32-bit word against the indexed source word on the host (ref=ok).
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static uint64_t fnv(const void * p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t * b = (const uint8_t *) p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

int main() {
    ggml_backend_t be = ggml_backend_cuda_init(0);
    struct Case { int count, width, src_stride, ids_rows; ggml_type t; const char * note; };
    std::vector<Case> cases;
    for (int count : {1, 31, 255, 256, 257, 4097, 76599, 306432, 306433})
        cases.push_back({count, 1, 1, 1, GGML_TYPE_F32, "eligible: f32 1-col contiguous, 1-D ids"});
    cases.push_back({306433, 1, 3, 1, GGML_TYPE_F32, "generic: strided source column"});
    cases.push_back({306433, 2, 2, 1, GGML_TYPE_F32, "generic: 2 columns"});
    cases.push_back({4096,   1, 1, 2, GGML_TYPE_F32, "generic: 2-D ids (ne11=2)"});
    cases.push_back({4096,   1, 1, 1, GGML_TYPE_F16, "generic: f16 source"});
    const int rows = 76599;
    bool all_ref = true;
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const Case & c = cases[ci];
        std::mt19937 gen(42 + (unsigned) ci);
        ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * tab = ggml_new_tensor_3d(ctx, c.t, c.src_stride, rows, c.ids_rows); // [stride, rows, planes]
        ggml_tensor * src = c.src_stride == c.width ? tab : ggml_view_3d(ctx, tab, c.width, rows, c.ids_rows, tab->nb[1], tab->nb[2], 0);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.count, c.ids_rows);
        ggml_tensor * out = ggml_get_rows(ctx, src, ids);
        if (out->type != GGML_TYPE_F32) out = ggml_cast(ctx, out, GGML_TYPE_F32);
        ggml_cgraph * g = ggml_new_graph(ctx);
        ggml_build_forward_expand(g, out);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        const size_t esz = ggml_type_size(c.t);
        std::vector<uint8_t> table(ggml_nbytes(tab));
        if (esz == 4) {
            uint32_t * w = (uint32_t *) table.data();
            for (size_t i = 0; i < table.size() / 4; ++i) w[i] = gen();
            const uint32_t special[] = {0u, 0x80000000u, 0x7f800000u, 0xff800000u, 1u, 0x7fc0abcdu};
            for (int i = 0; i < 6; ++i) w[i * c.src_stride] = special[i];
        } else {
            uint16_t * w = (uint16_t *) table.data();
            for (size_t i = 0; i < table.size() / 2; ++i) w[i] = ggml_fp32_to_fp16((float)((int)(gen() % 20001) - 10000) / 100.0f);
        }
        ggml_backend_tensor_set(tab, table.data(), 0, table.size());
        std::vector<int32_t> iv((size_t) c.count * c.ids_rows);
        for (size_t i = 0; i < iv.size(); ++i) iv[i] = i % 19 < 6 ? (int32_t)(i % 19) : (int32_t)(gen() % rows);   // duplicates, unsorted
        ggml_backend_tensor_set(ids, iv.data(), 0, iv.size() * 4);
        ggml_backend_graph_compute(be, g);
        std::vector<uint32_t> o(ggml_nelements(out));
        ggml_backend_tensor_get(out, o.data(), 0, o.size() * 4);
        bool ref = true;
        if (esz == 4) {
            const uint32_t * w = (const uint32_t *) table.data();
            for (size_t r = 0; r < iv.size() && ref; ++r)
                for (int j = 0; j < c.width; ++j)
                    if (o[r * c.width + j] != w[((r / c.count) * (size_t) rows + iv[r]) * c.src_stride + j]) { ref = false; break; }
        } else {
            const uint16_t * w = (const uint16_t *) table.data();
            for (size_t r = 0; r < iv.size() && ref; ++r) { float f = ggml_fp16_to_fp32(w[(r / c.count) * (size_t) rows + iv[r]]); uint32_t u; memcpy(&u, &f, 4); ref = o[r] == u; }
        }
        all_ref &= ref;
        printf("case=%02zu type=%s count=%d width=%d src_stride=%d ids_rows=%d hash=%016llx ref=%s  # %s\n", ci, ggml_type_name(c.t),
               c.count, c.width, c.src_stride, c.ids_rows, (unsigned long long) fnv(o.data(), o.size() * 4), ref ? "ok" : "BAD", c.note);
        fflush(stdout);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    printf(all_ref ? "ALL REF OK\n" : "REF MISMATCH\n");
    return 0;
}
