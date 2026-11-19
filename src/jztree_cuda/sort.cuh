#ifndef SEGMENT_SORT_CUH
#define SEGMENT_SORT_CUH

#include <cub/cub.cuh>
#include <stdexcept>
#include <string>
#if !defined(CUB_VERSION) || CUB_MAJOR_VERSION < 2
#error "CUB version 2.0.0 or higher required"
#endif

#include "common/data.cuh"
#include "common/math.cuh"

#define INFTY  INFINITY //__int_as_float(0x7f800000)

/* ---------------------------------------------------------------------------------------------- */
/*                                           Zorder Sort                                          */
/* ---------------------------------------------------------------------------------------------- */

template <int dim, typename tvec>
struct PosLess {
    __device__ __forceinline__
    bool operator()(const Vec<dim,tvec> &a, const Vec<dim,tvec> &b) {
        return z_pos_less<dim,tvec>(a, b);
    }
};

template <int dim=3, typename tvec>
__global__ void PosKeyIdArangeKernel(
    const Vec<dim, tvec>* pos_in,
    Vec<dim, tvec>* pos_out,
    same_width_int<tvec>* id_out,
    size_t n
) {
    same_width_int<tvec> idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        pos_out[idx] = pos_in[idx];
        id_out[idx] = idx;
    }
}

template<int dim, typename tvec>
std::string PosZorderSort(
    cudaStream_t stream,
    const Vec<dim, tvec>* pos_in,
    Vec<dim, tvec>* pos_out,
    same_width_int<tvec>* id_out,
    int* tmp_buffer,
    size_t size,
    size_t tmp_bytes,
    size_t block_size
) {
    PosKeyIdArangeKernel<dim, tvec><<< div_ceil(size, block_size), block_size, 0, stream>>>(
        pos_in, pos_out, id_out, size
    );

    size_t required_storage_bytes = 0;
    cub::DeviceMergeSort::SortPairs<Vec<dim, tvec>*, same_width_int<tvec>*, int64_t, PosLess<dim, tvec>>(
        nullptr, required_storage_bytes, pos_out, id_out, size, PosLess<dim, tvec>()
    );

    // Since jax doesn't allow us to allocate dynamically, we have to check whether the
    // our guess for the buffer allocation was sufficiently large:

    if (tmp_bytes < required_storage_bytes) {
        return std::string(
            "The buffer in ZorderSort is too small. Please contact me if this check fails.") +
            std::string(" Have: ") + std::to_string(tmp_bytes) +
            std::string(". Required: ") + std::to_string(required_storage_bytes) +
            std::string(". Diff: ") + std::to_string((long long)required_storage_bytes - (long long)tmp_bytes);
    }

    cub::DeviceMergeSort::SortPairs<Vec<dim, tvec>*, same_width_int<tvec>*, int64_t, PosLess<dim, tvec>>(
        tmp_buffer, required_storage_bytes, pos_out, id_out, size, PosLess<dim, tvec>(), stream
    );

    return std::string();
}

// Scratch bytes of PosZorderSort for `size` positions of dimension `dim` and dtype `dtype`
// ("float32", "float64", "int32" or "int64"), or -1 if no CUDA device is available.
//
// XLA allocates the scratch buffer before the program runs and the sort may run inside a CUDA
// graph, where it must not fail, so Python asks CUB for the exact size at trace time (exported by
// the ffi_sort module). The query runs host code only, but CUB needs a device to select its tuning
// policy. These are templates, so that only modules that use them instantiate CUB's merge sort.
template <int dim, typename tvec>
int64_t PosZorderSortScratchBytesT(int64_t size) {
    size_t bytes = 0;
    cudaError_t err = cub::DeviceMergeSort::SortPairs<
        Vec<dim, tvec>*, same_width_int<tvec>*, int64_t, PosLess<dim, tvec>>(
        nullptr, bytes, nullptr, nullptr, size, PosLess<dim, tvec>()
    );
    if (err != cudaSuccess) {
        cudaGetLastError(); // clear the error state
        return -1;
    }
    return static_cast<int64_t>(bytes);
}

template <typename tvec>
int64_t PosZorderSortScratchBytesDim(int dim, int64_t size) {
    switch (dim) {
        case 2: return PosZorderSortScratchBytesT<2, tvec>(size);
        case 3: return PosZorderSortScratchBytesT<3, tvec>(size);
        case 4: return PosZorderSortScratchBytesT<4, tvec>(size);
        case 5: return PosZorderSortScratchBytesT<5, tvec>(size);
        case 6: return PosZorderSortScratchBytesT<6, tvec>(size);
        case 7: return PosZorderSortScratchBytesT<7, tvec>(size);
        case 8: return PosZorderSortScratchBytesT<8, tvec>(size);
        case 9: return PosZorderSortScratchBytesT<9, tvec>(size);
        case 10: return PosZorderSortScratchBytesT<10, tvec>(size);
    }
    throw std::invalid_argument("Unsupported dimension");
}

template <int unused = 0>
int64_t PosZorderSortScratchBytes(int64_t size, int dim, const std::string& dtype) {
    if (dtype == "float32") return PosZorderSortScratchBytesDim<float>(dim, size);
    if (dtype == "float64") return PosZorderSortScratchBytesDim<double>(dim, size);
    if (dtype == "int32") return PosZorderSortScratchBytesDim<int32_t>(dim, size);
    if (dtype == "int64") return PosZorderSortScratchBytesDim<int64_t>(dim, size);
    throw std::invalid_argument("Unsupported dtype");
}

/* ---------------------------------------------------------------------------------------------- */
/*                                          SearchSortedZ                                         */
/* ---------------------------------------------------------------------------------------------- */

template<int dim, typename tvec>
__global__ void SearchSortedZ(
    const Vec<dim,tvec>* posz_have,
    const Vec<dim,tvec>* posz_query,
    int32_t* indices,
    size_t n_have,
    size_t n_query,
    bool leaf_search
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_query)
        return;

    Vec<dim,tvec> xquery = posz_query[idx];

    // Binary search for the indices between which xquery would need to be inserted to 
    // maintain order
    int imin = 0, imax = n_have;
    while (imin+1 < imax) {
        int itest = (imin + imax) >> 1;
        if (z_pos_less<dim,tvec>(posz_have[itest], xquery)) {
            imin = itest;
        } else {
            imax = itest;
        }
    }

    int iout;
    if(leaf_search) {
        // In this scenario, we need to learn whether the particle belongs to the left or right leaf
        // it always belongs to the one with the smaller difference level
        int lv1 = msb_diff_level<dim,tvec>(posz_have[imin], xquery);
        int lv2 = (imax < n_have) ? msb_diff_level<dim,tvec>(posz_have[imax], xquery) : 2000;
        if(lv1 <= lv2)
            iout = imin;
        else
            iout = imax;
    }
    else {
        // If we are doing a normal binary search, the index is in general imin + 1
        // and we only need to take care of the boundary cases
        if(imin == 0)
            iout = z_pos_less<dim,tvec>(posz_have[0], xquery) ? 1 : 0;
        else if(imin == n_have - 1)
            iout = z_pos_less<dim,tvec>(posz_have[n_have - 1], xquery) ? n_have : n_have - 1;
        else
            iout = imin + 1;
    }

    indices[idx] = iout;
}

/* ---------------------------------------------------------------------------------------------- */
/*                                          Segment Sort                                          */
/* ---------------------------------------------------------------------------------------------- */

// Utility: next power-of-two >= n (cap at MAX_THREADS)
// Smallest power of two >= x (32-bit)
__device__ __forceinline__ unsigned int next_pow2_u32(unsigned int x) {
    if (x == 0) return 1u;                 // define as 1 for x=0
    if (x > 0x80000000u) return 0u;        // overflow (no 33rd bit in u32)
    return 1u << (32 - __clz(x - 1));      // __clz: count leading zeros
}

__device__ __forceinline__ 
void compare_and_swap(float *val, int32_t *idx, int i, int j, int len) {
    if(i < j && j < len && val[i] > val[j]) {
        float t = val[i];
        val[i] = val[j];
        val[j] = t;

        int32_t ti = idx[i];
        idx[i] = idx[j];
        idx[j] = ti;
    }
}

// Bitonic sort network -- works in-place and can use non-power-of-two lengths
__device__ void bitonic_sort(float* skeys, int32_t* svals, int len) {
    // see https://stackoverflow.com/questions/73147204
    int nPow2 = next_pow2_u32(len);

    for (int k = 2; k <= nPow2; k <<= 1) {
        __syncthreads();
        for (int i = threadIdx.x; i < len; i += blockDim.x) {
            compare_and_swap(skeys, svals, i, i ^ (k - 1), len);
        }
        for (int j = k >> 1; j > 0; j >>= 1) {
            __syncthreads();
            for (int i = threadIdx.x; i < len; i += blockDim.x) {
                compare_and_swap(skeys, svals, i, i ^ j, len);
            }
        }
    }
    __syncthreads();
}

// -------- Kernel: segmented sort (keys + values) --------
__global__ void segmented_bitonic_sort_kv(
    float* __restrict__ keys,
    int32_t* __restrict__ values,
    const int32_t* __restrict__ offsets,
    int32_t num_segments,
    int32_t smem_size // the maximum segment length where we do the sort in shared memory
)
{
    int seg = blockIdx.x;
    if (seg >= num_segments) return;

    int32_t start = offsets[seg];
    int32_t end   = offsets[seg + 1];
    int32_t len   = max(end - start, 0);
    if (len <= 1) return;

    if(len <= smem_size) { // We can do the sort in shared memory
        extern __shared__ unsigned char smem[];
        float*   skeys = reinterpret_cast<float*>(smem);
        int32_t* svals = reinterpret_cast<int32_t*>(skeys + smem_size);

        // Load to shared memory
        for (int i = threadIdx.x; i < len; i += blockDim.x) {
            skeys[i] = keys[start + i];
            svals[i] = values[start + i];
        }
        __syncthreads();

        // Sort in shared memory
        bitonic_sort(skeys, svals, len);

        // Store back
        for (int i = threadIdx.x; i < len; i += blockDim.x) {
            keys[start + i]   = skeys[i];
            values[start + i] = svals[i];
        }
    }
    else { // Fall back to global memory sort (inefficient, but rare)
        bitonic_sort(&keys[start], &values[start], len);
    }
}

#endif