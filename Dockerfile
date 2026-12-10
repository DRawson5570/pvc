FROM nvidia/cuda:12.0.1-devel-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates git python3-pip libssl-dev \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m pip install --no-cache-dir cmake==3.31.6
ENV LIBRARY_PATH=/usr/local/cuda/lib64/stubs
RUN ln -s /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1
WORKDIR /opt/pvc
COPY pins pins
COPY patches patches
COPY tools/materialize.sh tools/materialize.sh
ARG PVC_BUILD_JOBS=4
ARG CUDA_ARCHITECTURES="52;86"
RUN git config --global user.email "build@example.invalid" && git config --global user.name "build" \
    && bash tools/materialize.sh src/llama.cpp \
    && cmake -S src/llama.cpp -B build -DCMAKE_BUILD_TYPE=Release \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
        -DGGML_NATIVE=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_BMI2=OFF \
        -DGGML_CUDA=ON -DGGML_CUDA_FA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHITECTURES" \
        -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,/usr/local/cuda/lib64/stubs" \
    && cmake --build build --parallel "$PVC_BUILD_JOBS" --target llama-server \
    && nm -D build/bin/libllama.so | grep ' T llama_pvc_capture_chunk$'
ENTRYPOINT ["/opt/pvc/build/bin/llama-server"]
