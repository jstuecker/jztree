#ifndef JZTREE_COMMON_ATOMIC_CUH
#define JZTREE_COMMON_ATOMIC_CUH
#include <cuda_runtime.h>

namespace jztree {
// CUDA 12 still builds pre-SM60 targets, without native double atomicAdd.
template<typename T>
__device__ inline T atomic_add(T* address, T value) {
    return atomicAdd(address, value);
}

template<>
__device__ inline double atomic_add(double* address, double value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 600
    auto* bits = reinterpret_cast<unsigned long long*>(address);
    unsigned long long old = *bits, assumed;
    do {
        assumed = old;
        old = atomicCAS(bits, assumed,
                        __double_as_longlong(value + __longlong_as_double(assumed)));
        // Integer comparison also terminates when the stored value is NaN.
    } while (old != assumed);
    return __longlong_as_double(old);
#else
    return atomicAdd(address, value);
#endif
}
} // namespace jztree
#endif
