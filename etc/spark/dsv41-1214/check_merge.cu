// Replay TensorFold's longpf.merge across the actual CUDA copy and top-k kernels.
// Build against the patched deepseek_v41 kernel directory. No weights needed.
#include "kvsplit.cu"
#include "prefill_glue.cu"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

static void check(cudaError_t rc) {
    if (rc != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(rc));
        std::exit(2);
    }
}

template<class T> static T* upload(const std::vector<T>& data) {
    T* gpu = nullptr;
    check(cudaMalloc(&gpu, data.size() * sizeof(T)));
    check(cudaMemcpy(gpu, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
    return gpu;
}

static bool replay(int tokens) {
    // Each 16K-key split emits [512 candidates, 512 scratch words] per query.
    constexpr int k = 512, rows = 4, width = 16384, low = 0x7fffffff;
    const int splits = (tokens / 2 + width - 1) / width;
    const int n = rows * splits;
    std::vector<unsigned> even(n);
    std::vector<long long> buffer(n * 2 * k, -1), packed(n * k);
    std::vector<int> expected(rows * k), actual(rows * k, -1);
    for (int row = 0; row < rows; ++row) {
        auto first = packed.begin() + row * splits * k;
        for (int s = 0; s < splits; ++s) {
            const int r = row * splits + s;
            even[r] = 2 * r;
            for (int j = 0; j < k; ++j) {
                // Tie, cross-split winner, near-end winner, partial last split.
                const int p = s * width + j;
                const long long score = row == 0 ? 0 : (j * 17 + s * 13 + row) % 31;
                const long long key = p < (tokens - row) / 2
                    ? (score << 32) + (low - p) : dsv41_pfglue::KEY_NONE;
                buffer[2 * r * k + j] = packed[r * k + j] = key;
            }
        }
        std::vector<long long> keys(first, first + splits * k);
        std::partial_sort(keys.begin(), keys.begin() + k, keys.end(), std::greater<long long>());
        for (int j = 0; j < k; ++j) expected[row * k + j] = low - int(keys[j] & 0xffffffffLL);
        std::sort(expected.begin() + row * k, expected.begin() + (row + 1) * k);
    }
    auto* source = upload(buffer);
    auto* index = upload(even);
    auto* out = upload(actual);
    std::vector<long long> got(packed.size());
    auto* copy = upload(got);
    dsv41_kvsplit::gather_kernel<<<2 * n, 256>>>(
        reinterpret_cast<const uint8_t*>(source), k * sizeof(long long), index, n,
        reinterpret_cast<uint8_t*>(copy));
    check(cudaGetLastError());
    dsv41_pfglue::top_positions_kernel<<<rows, 1024>>>(copy, splits * k, splits * k, k, out);
    check(cudaGetLastError());
    check(cudaMemcpy(got.data(), copy, got.size() * sizeof(long long), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(actual.data(), out, actual.size() * sizeof(int), cudaMemcpyDeviceToHost));
    check(cudaFree(copy));
    check(cudaFree(out));
    check(cudaFree(index));
    check(cudaFree(source));
    int wrong = 0, invalid = 0;
    for (int i = 0; i < rows * k; ++i) {
        wrong += actual[i] != expected[i];
        invalid += actual[i] < 0 || actual[i] >= (tokens - i / k) / 2;
    }
    std::printf("%d tokens, %d splits, raw keys %s, %d wrong positions, %d out of range\n",
                tokens, splits, got == packed ? "exact" : "corrupt", wrong, invalid);
    return got == packed && wrong == 0 && invalid == 0;
}

int main() {
    bool ok = true;
    for (int tokens : {32770, 267035, 306176, 307200, 397952, 400000})
        if (!replay(tokens)) ok = false;
    return ok ? 0 : 1;
}
