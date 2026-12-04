# syntax=docker/dockerfile:1.7

# qwen4-llama: Mainline llama.cpp CUDA server for Qwen4-35B-A3B on GPU 1 (sm_86, RTX 3090).
# Upstream: https://github.com/ggml-org/llama.cpp (PR #33626 qwen4_moe support + FA all quants).

ARG LLAMA_REPO_URL=https://github.com/ggml-org/llama.cpp.git
ARG LLAMA_SHA=59b716523f1ba73be12a9f0f51eb4c072b7fa523
ARG CUDA_ARCHITECTURES=86

FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS build

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        cmake \
        git \
        ninja-build \
        pkg-config \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src/llama.cpp

ARG LLAMA_REPO_URL
ARG LLAMA_SHA
ARG CUDA_ARCHITECTURES

RUN git init . \
    && git remote add origin "${LLAMA_REPO_URL}" \
    && git fetch --depth 1 origin "${LLAMA_SHA}" \
    && git checkout --detach "${LLAMA_SHA}" \
    && test "$(git rev-parse HEAD)" = "${LLAMA_SHA}"

RUN cmake -S . -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=OFF \
        -DGGML_CUDA=ON \
        -DGGML_CUDA_FA=ON \
        -DGGML_NATIVE=OFF \
        -DGGML_AVX2=ON \
        -DGGML_FMA=ON \
        -DGGML_F16C=ON \
        -DGGML_BMI2=ON \
        -DGGML_BUILD_EXAMPLES=OFF \
        -DGGML_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_SERVER=ON \
        -DLLAMA_BUILD_TOOLS=ON \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_CURL=OFF \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES}" \
        -DCMAKE_EXE_LINKER_FLAGS="-L/usr/local/cuda/lib64/stubs -Wl,--allow-shlib-undefined" \
    && cmake --build build -j"$(nproc)" --target llama-server

FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=build /src/llama.cpp/build/bin/llama-server /app/bin/llama-server

# Verify runtime shared libraries resolve cleanly (exclude libcuda.so.1 injected by nvidia runtime).
RUN ldd /app/bin/llama-server | tee /dev/stderr \
    | grep "not found" | grep -v "libcuda.so" && exit 1 || true

COPY entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh

EXPOSE 18001

ENTRYPOINT ["/app/entrypoint.sh"]
