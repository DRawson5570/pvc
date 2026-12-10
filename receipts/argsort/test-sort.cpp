#include "ggml.h"
#include "ggml-cuda.h"
#include "ggml-alloc.h"
#include <vector>
#include <algorithm>
#include <numeric>
#include <cstdio>
int main() {
    for (int device = 0; device < ggml_backend_cuda_get_device_count(); ++device) {
        auto backend = ggml_backend_cuda_init(device);
        for (int width : {4096,196864}) for (int rows : {1,3}) {
            auto ctx = ggml_init({ggml_graph_overhead() + 8*ggml_tensor_overhead(), nullptr, true});
            auto scores = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows);
            auto top = ggml_top_k(ctx, scores, 2051);
            auto graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, top);
            auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
            if (!buffer) return 2;
            std::vector<float> values(width*rows);
            std::vector<int> ids(top->ne[0]*rows), expected(width);
            for (int i=0;i<width*rows;++i) values[i]=float(((int64_t)i*1009+i/width*37)%width);
            ggml_backend_tensor_set(scores,values.data(),0,values.size()*sizeof(float));
            if(ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS) return 3;
            ggml_backend_tensor_get(top,ids.data(),0,ids.size()*sizeof(int));
            for (int r=0;r<rows;++r) {
                std::iota(expected.begin(),expected.end(),0);
                auto base=values.begin()+r*width;
                std::partial_sort(expected.begin(),expected.begin()+2051,expected.end(),[&](int a,int b){return base[a]>base[b];});
                if (!std::equal(expected.begin(),expected.begin()+2051,ids.begin()+r*2051)) return 4;
            }
            std::printf("verified gpu=%d width=%d rows=%d selected=2051\n",device,width,rows);
            ggml_backend_buffer_free(buffer);
            ggml_free(ctx);
        }
        ggml_backend_free(backend);
    }
}
