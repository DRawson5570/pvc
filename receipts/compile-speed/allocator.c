// CPU regression test for patch 0021. Build instructions in README.md.
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

static void check(const char * setting, size_t bytes, size_t expected) {
    if (setting) {
        assert(setenv("GGML_GALLOC_HEADROOM", setting, 1) == 0);
    } else {
        assert(unsetenv("GGML_GALLOC_HEADROOM") == 0);
    }
    // A single-buffer allocator would automatically replan, hiding failures.
    ggml_backend_buffer_type_t cpu = ggml_backend_cpu_buffer_type();
    ggml_backend_buffer_type_t bufts[] = {cpu, cpu};
    ggml_gallocr_t alloc = ggml_gallocr_new_n(bufts, 2);
    const size_t sizes[] = {bytes, expected, expected + 4};
    for (int i = 0; i < 3; ++i) {
        struct ggml_init_params params = {1024 * 1024, NULL, true};
        struct ggml_context * ctx = ggml_init(params);
        struct ggml_cgraph * graph = ggml_new_graph(ctx);
        struct ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, sizes[i] / 4);
        ggml_build_forward_expand(graph, ggml_scale(ctx, x, 2.0f));
        if (i == 0) {
            assert(ggml_gallocr_reserve(alloc, graph));
        }
        assert(ggml_gallocr_alloc_graph(alloc, graph) == (i < 2));
        ggml_free(ctx);
    }
    ggml_gallocr_free(alloc);
    printf("headroom=%s bytes=%zu max=%zu OK\n", setting ? setting : "unset", bytes, expected);
}

int main(void) {
    const size_t mib = 1u << 20;
    check(NULL, 1024, 1024);
    check("1", 16 * mib, 16 * mib);
    check("2", 64, 512);
    check("2", 1028, 4096);
    check("2", mib - 4, 2 * mib);
    check("2", mib, 2 * mib);
    check("2", 8 * mib, 16 * mib);
    check("2", 32 * mib, 40 * mib);
    return 0;
}
