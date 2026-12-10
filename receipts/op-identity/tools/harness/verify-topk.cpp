#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

static uint32_t radix_key(uint32_t bits) {
    if ((bits << 1) == 0) bits = 0;
    return bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
}

int main() {
    auto backend = ggml_backend_cuda_init(0);
    if (!backend) return 1;
    constexpr int k = 2051;
    for (int width : {131072, 306432, 306433}) {
        auto ctx = ggml_init({ggml_graph_overhead() + 8*ggml_tensor_overhead(), nullptr, true});
        auto input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
        auto top = ggml_top_k(ctx, input, k);
        auto graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, top);
        auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buffer) return 2;
        std::vector<uint32_t> scores(width);
        std::vector<int> indices(width), actual(k);
        std::mt19937 rng(17);
        for (int pattern = 0; pattern < 5; ++pattern) {
            for (int i = 0; i < width; ++i) {
                switch (pattern) {
                    case 0: scores[i] = rng(); break;  // arbitrary float bits and NaN payloads
                    case 1: scores[i] = (i & 1) ? 0x80000000u : 0; break;
                    case 2: scores[i] = 0xff800000u; break;
                    case 3: scores[i] = (i%17) ? 0xff800000u : 0x3f800000u; break;
                    case 4: scores[i] = 0x40000000u + ((i/4)%1001); break;
                }
            }
            ggml_backend_tensor_set(input, scores.data(), 0, scores.size() * sizeof(scores[0]));
            if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return 3;
            ggml_backend_tensor_get(top, actual.data(), 0, k*sizeof(int));
            std::iota(indices.begin(), indices.end(), 0);
            std::partial_sort(indices.begin(), indices.begin()+k, indices.end(), [&](int l, int r) {
                const auto a = radix_key(scores[l]), b = radix_key(scores[r]);
                return a != b ? a > b : l < r;
            });
            const auto first = std::mismatch(actual.begin(), actual.end(), indices.begin());
            if (first.first != actual.end()) {
                std::fprintf(stderr, "width=%d pattern=%d rank=%zu actual=%d expected=%d\n", width, pattern,
                             size_t(first.first-actual.begin()), *first.first, *first.second);
                return 4;
            }
            std::printf("width=%d pattern=%d: all %d ranked IDs match\n", width, pattern, k);
        }
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
    ggml_backend_free(backend);
}
