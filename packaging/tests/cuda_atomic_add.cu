// With CUDA 12, compile both compute_52 PTX (CAS fallback) and sm_61
// (native double atomicAdd), then run each on an SM61-or-newer CUDA GPU:
// nvcc -std=c++17 -arch=compute_52 -code=compute_52 -Isrc/jztree_cuda \
//     packaging/tests/cuda_atomic_add.cu -o /tmp/atomic52
// timeout 20 /tmp/atomic52
#include "common/atomic.cuh"
#include <cstdio>
#include <cmath>

#define CHECK(call) do { \
    cudaError_t error = (call); \
    if (error != cudaSuccess) { \
        fprintf(stderr, "%s\n", cudaGetErrorString(error)); \
        return 1; \
    } \
} while (0)

__global__ void sum(double* d, float* f) {
    jztree::atomic_add(d, 1.0);
    jztree::atomic_add(f, 1.0f);
}

__global__ void special(double* d) {
    d[1] = jztree::atomic_add(d, 2.0);
    jztree::atomic_add(d + 2, 1.0);
}

int main() {
    double* d;
    float* f;
    CHECK(cudaMallocManaged(&d, 3 * sizeof(double)));
    CHECK(cudaMallocManaged(&f, sizeof(float)));
    d[0] = 0;
    *f = 0;
    sum<<<32, 128>>>(d, f);
    CHECK(cudaDeviceSynchronize());
    if (d[0] != 4096 || *f != 4096) return 2;
    d[0] = 3;
    d[2] = NAN;
    special<<<1, 1>>>(d);
    CHECK(cudaDeviceSynchronize());
    if (d[0] != 5 || d[1] != 3 || !std::isnan(d[2])) return 3;
    puts("atomic sums, return value and NaN: PASS");
    CHECK(cudaFree(d));
    CHECK(cudaFree(f));
}
