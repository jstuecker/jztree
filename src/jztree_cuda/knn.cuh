#ifndef KNN_H
#define KNN_H

#include <cub/cub.cuh>
#include <math_constants.h>
#include <type_traits>

#include "common/data.cuh"
#include "common/math.cuh"
#include "common/iterators.cuh"
#include "sort.cuh"
#include "neighbour_reductions.cuh"

#if !defined(CUB_VERSION) || CUB_MAJOR_VERSION < 2
#error "CUB version 2.0.0 or higher required"
#endif

struct PosR {
    float3 pos;
    float r;
};

struct ConstInteractionList {
    const int32_t* spl;
    const int32_t* isrc;
    const float* rad2 = nullptr;
};

struct InteractionList {
    int32_t* spl;
    int32_t* isrc;
    float* rad2 = nullptr;
};

/* ---------------------------------------------------------------------------------------------- */
/*                                         Nearest K Heap                                         */
/* ---------------------------------------------------------------------------------------------- */

template<int K, typename trad>
struct SortedNearestK {
    // Keeps track of the nearest K neighbors that we have seen so far in ascending order of r2.
    // Offers efficient insertion of new candidates

    trad r2s[K];
    int   ids[K];

    __device__ __forceinline__ SortedNearestK(trad r2=INFINITY, int idx=-1){
        #pragma unroll
        for (int i=0;i<K;++i){ 
            r2s[i]=r2;
            ids[i]=idx;
        }
    }

    __device__ __forceinline__ trad max_r2() const {
        return r2s[K-1];
    }

    __device__ __forceinline__ trad r2_at(int k) const {
        // Access with dynamic indexing that can stay in registers
        trad val = static_cast<trad>(0);
        #pragma unroll
        for(int i=0; i<K; i++) {
            val = i==k ? r2s[i] : val;
        }
        return val;
    }

    __device__ __forceinline__ int count_equal_up_to(int imax, trad r2) const {
        // Access with dynamic indexing that can stay in registers
        int count = 0;
        #pragma unroll
        for(int i=0; i<K; i++) {
            count += (r2s[i] == r2) && (i<=imax) ? 1 : 0;
        }
        return count;
    }

    // Insert (r2,id) into ascending r2s[], evicting the largest.
    // I have tried many different variants of this function and this turned out to be the fastest.
    // Important aspects:
    // * no dynamic indexing
    // * no breaks/returns in the loop (stops the compiler from unrolling)
    // * It seems the pattern with the mask helps the compiler to skip unnecessary work
    //   -- effectively achieving an early exit (still not totally sure how it works though...)
    __device__ __forceinline__ void consider(trad r2, int id) {
        // Keep the first encountered candidates at the cutoff. Later passes
        // skip that many equal-radius candidates in the same traversal order.
        if (r2 >= r2s[K-1]) return;

        bool  active   = true;  // true until we've placed the item

        #pragma unroll
        for (int i = K-2; i >= 0; --i) {
            bool take = active && (r2 < r2s[i]);

            r2s[i+1] = active ? (take ? r2s[i] : r2) : r2s[i+1];
            ids[i+1] = active ? (take ? ids[i]  : id) : ids[i+1];

            active = take;
        }

        // If we never placed, item belongs at slot 0
        r2s[0] = active ? r2 : r2s[0];
        ids[0] = active ? id : ids[0];
    }
};


template<int kbins>
struct SortedNearestKWithCounts {
    // Keeps track of the nearest K neighbor radii in ascending order of r2.
    // Allows to insert multiple entries with the same radius

    float r2s[kbins];
    int cts[kbins];
    int total_count, target_count;

    __device__ __forceinline__ SortedNearestKWithCounts(int _target_count, float r2=INFINITY){
        #pragma unroll
        for (int i=0; i<kbins; i++){ 
            r2s[i] = r2;
            cts[i] = 0;
        }
        total_count = 0;
        target_count = _target_count;
    }

    __device__ __forceinline__ float max_r2(int count) const {
        bool active = true;
        int sum = 0;
        float r2 = INFINITY;
        #pragma unroll
        for(int i=0; i<kbins; i++) {
            sum += cts[i];
            r2 = (active && (sum >= count)) ? r2s[i] : r2;
            active = sum < count;
        }
        return r2;
    }

    __device__ __forceinline__ void insert_add(float r2, int num) {
        // Insertion by adding count to the smallest bin that is >= ours
        total_count += num;

        bool active = true;  // true until we've placed the item

        #pragma unroll
        for (int i = 0; i < kbins; i++) {
            bool add = active && (r2s[i] >= r2);

            cts[i] = add ? (cts[i] + num) : cts[i];

            active = active && !add;
        }
    }

    __device__ __forceinline__ void insert_shift(float r2, int num) {
        // Insertion by shifting and discarding the last element
        total_count = total_count + num - cts[kbins-1];

        bool active = true;  // true until we've placed the item

        #pragma unroll
        for (int i = kbins-2; i >= 0; i--) {
            bool take = active && (r2 < r2s[i]);

            r2s[i+1] = active ? (take ? r2s[i] : r2) : r2s[i+1];
            cts[i+1] = active ? (take ? cts[i] : num) : cts[i+1];

            active = take;
        }

        // If we never placed, item belongs at slot 0
        r2s[0] = active ? r2 : r2s[0];
        cts[0] = active ? num : cts[0];
    }

    __device__ __forceinline__ void consider_num(float r2, int num) {
        if (r2 > r2s[kbins-1]) return;

        // We have to insert in such a way that we have in total >= target_count at all times
        // after an initial filling phase.
        // We prefer to shift, but if it doesn't guarantee this constraint, we add instead 
        // (loosing a bit of accuracy)

        bool need_add = (cts[kbins-1] > 0) && (total_count + num - cts[kbins-1] < target_count);
        need_add |= r2 == r2s[kbins-1];

        if(need_add)
            insert_add(r2, num);
        else
            insert_shift(r2, num);
    }
};

/* ---------------------------------------------------------------------------------------------- */
/*                                          Leaf2Leaf KNN                                         */
/* ---------------------------------------------------------------------------------------------- */

template <typename tvec>
struct RminInfo {
    tvec rmin2;
    int nskip_equals;
};

// MultiPass: compile the skip logic for continuing a previous pass (rmin_info) only where it
// is needed. Keeping it as a runtime branch in the inner loop slows the single pass
// (k <= 32) by ~1.3-1.5x on a GTX 1070.
template <int kmax, int dim, typename tvec, bool MultiPass>
__global__ void KnnLeaf2LeafKernel(
    ConstInteractionList ilist,
    const int* splT,            // leaf-ranges in A
    const Vec<dim,tvec>* xT,    // input positions
    const int* splQ,            // leaf-ranges in B
    const Vec<dim,tvec>* xQ,    // query positions
    tvec* knn_rad,             // output knn radii
    int* knn_id,                // output knn ids
    RminInfo<tvec>* rmin_info,  // Optional I/O, allows to skip nodes that are <= a given radius
    int koffset,                // point where we start filling the output
    bool kth_only,              // write only the kth neighbour
    int ksize,                  // total k we want to fill in (possibly) multiple passes
    float boxsize,              // if > 0, use for periodic wrapping
    bool sorted_ilist,          // interactions sorted by distance: stop at the first far one
    tvec* boundary_r2,          // optional: squared kth distance per query (final pass)
    int* boundary_nequal        // optional: neighbours at exactly that distance, in search order
) {
    int ileafQ = blockIdx.x;
    int iqstart = splQ[ileafQ], iqend = splQ[ileafQ + 1];
    int max_part_smem = blockDim.x;

    constexpr bool use_rmin = MultiPass;
    RminInfo<tvec> rinfo;

    for(int qoff=iqstart; qoff < iqend; qoff+=blockDim.x) {
        int ipartQ = min(qoff + threadIdx.x, iqend - 1);

        if(use_rmin)
            rinfo = rmin_info[ipartQ];
        // Preserve the cumulative tie count for the next pass.
        int remaining_equals = use_rmin ? rinfo.nskip_equals : 0;

        Vec<dim,tvec> posQ = xQ[ipartQ];

        SortedNearestK<kmax,tvec> nearestK(INFINITY, -1);

        extern __shared__ char shared_mem[];
        PosId<dim, tvec>* particles = reinterpret_cast<PosId<dim, tvec>*>(shared_mem);

        PrefetchList2<int,float> pf_ilist(
            ilist.isrc, ilist.rad2, ilist.spl[ileafQ], ilist.spl[ileafQ + 1]
        );

        // The traversal is instantiated for sorted and unsorted interaction lists inside this
        // kernel (no extra kernel templates); the sorted path has no additional branch.
        auto traverse = [&](auto sorted_tag) {
            constexpr bool Sorted = decltype(sorted_tag)::value;
            while(!pf_ilist.finished()) {
                Pair<int,float> interaction = pf_ilist.next();
                int ileafT = interaction.first;
                float r2T = interaction.second;

                // r2T are the lower leaf-leaf distances and the interactions are sorted by these rmax2
                // Once we encounter an interaction that is farther away than any of the current nearest 
                // neighbors, we can skip all subsequent interactions. Since the interaction lists are 
                // build on worst case assumptions, this saves a lot of time in practice!
                bool any_accept = syncthreads_or(r2T <= nearestK.max_r2() * (1.0f + 1e-6f));
                if(!any_accept) {
                    if constexpr(Sorted) break;
                    else continue; // unsorted: later interactions may still be closer
                }

                /* Now load the leaf */
                int ipartTstart = splT[ileafT];
                int ipartTend = splT[ileafT + 1];
                for(int ioff = ipartTstart; ioff < ipartTend; ioff += max_part_smem) {
                    int nload = min(max_part_smem, ipartTend - ioff);
                    for(int i = threadIdx.x; i < nload; i += blockDim.x)
                        particles[i] = {xT[ioff + i], ioff + i};
                    __syncthreads();

                    // Now search for the nearest neighbors in A
                    for (int j = 0; j < nload; j++) {
                        PosId<dim,tvec> p = particles[j];
                        tvec r2 = distance_squared<dim,tvec>(p.pos, posQ, boxsize);

                        if(!use_rmin || (r2 > rinfo.rmin2)) {
                            nearestK.consider(r2, p.id);
                        }
                        else if(r2 == rinfo.rmin2) {
                            if(remaining_equals > 0)
                                remaining_equals -= 1;
                            else
                                nearestK.consider(r2, p.id);
                        }
                    }

                    __syncthreads();
                }
            }
        };
        if(sorted_ilist) traverse(std::true_type{});
        else traverse(std::false_type{});

        if(qoff + threadIdx.x < iqend) {
            #pragma unroll
            for(size_t dk = 0; dk < kmax; dk++) {
                if(dk >= ksize-koffset) continue;
                if(kth_only && koffset + dk != ksize - 1) continue;
                size_t iout = kth_only ? (size_t)ipartQ
                    : (size_t)ipartQ * (size_t)ksize + (size_t)koffset + dk;
                if(knn_rad) knn_rad[iout] = sqrt(nearestK.r2s[dk]);
                if(knn_id) knn_id[iout] = nearestK.ids[dk];
            }

            if(use_rmin) {
                // Also write out information of up to which radius we need to skip in next pass
                // Additionally we need to keep track of the number of neighbours that are 
                // exactly equal to rmin2 so that we can skip them in the next pass
                int dk = min(kmax-1, ksize-koffset-1);
                tvec rmax2 = nearestK.r2_at(dk);
                RminInfo<tvec> new_info = {rmax2, nearestK.count_equal_up_to(dk, rmax2)};
                new_info.nskip_equals += rmax2 == rinfo.rmin2 ? rinfo.nskip_equals : 0;

                rmin_info[ipartQ] = new_info;
            }

            if(boundary_r2 && koffset + kmax >= ksize) {
                // The selection boundary for neighbour reductions: a search in the same order
                // includes everything closer than rmax2 and the first nequal at rmax2.
                int dk = ksize - koffset - 1;
                tvec rmax2 = nearestK.r2_at(dk);
                int nequal = nearestK.count_equal_up_to(dk, rmax2);
                if(use_rmin && rmax2 == rinfo.rmin2) nequal += rinfo.nskip_equals;
                boundary_r2[ipartQ] = rmax2;
                boundary_nequal[ipartQ] = nequal;
            }
        }
        __syncthreads();
    }
}


// template<int dim, typename tvec>
template <int dim, typename tvec>
std::string KnnLeaf2Leaf(
    cudaStream_t stream,
    const int* ilist_spl,       // leaf-ranges in ilist
    const int* ilist_isrc,           // interaction list
    const float* ilist_r2,      // (lower) interaction rmax2
    const int* splT,            // leaf-ranges in A
    const Vec<dim,tvec>* xT,    // input positions
    const int* splQ,            // leaf-ranges in B
    const Vec<dim,tvec>* xQ,    // query positions
    tvec* knn_rad,             // output knn radii
    int* knn_id,                // output knn ids
    void* rinfo_buf,            // Optional temporary buffer to keep track of inter-pass-information
    int k,                      // Actual k, has to be <= kmax
    float boxsize,              // if > 0, use for periodic wrapping
    size_t size_leaves_query,
    size_t size_part_query,
    size_t size_rad,
    size_t size_id,
    bool kth_only,
    bool sort_ilist,            // interaction list was sorted by KnnNode2NodeInsert
    tvec* boundary_r2,          // optional outputs for neighbour reductions (see kernel)
    int* boundary_nequal,
    size_t size_boundary
) {
    int block_size = 32;
    int smem_size = block_size*sizeof(PosId<dim, tvec>);
    if(size_rad == 0) knn_rad = nullptr;
    if(size_id == 0) knn_id = nullptr;
    if(size_boundary == 0) { boundary_r2 = nullptr; boundary_nequal = nullptr; }
    ConstInteractionList ilist = {ilist_spl, ilist_isrc, ilist_r2};

    constexpr int kmax = 32;

    RminInfo<tvec>* rmin_info = nullptr;
    if(k > kmax) { // if multiple passes are needed, we need some additional temporary buffer
        rmin_info = reinterpret_cast<RminInfo<tvec>*>(rinfo_buf);
        cudaMemsetAsync(rmin_info, 0, size_part_query * sizeof(RminInfo<tvec>), stream);
    }

    auto launch = [&](auto kernel, int koffset) {
        kernel<<<size_leaves_query, block_size, smem_size, stream>>>(
            ilist, splT, xT, splQ, xQ, knn_rad, knn_id, rmin_info, koffset, kth_only, k, boxsize,
            sort_ilist, boundary_r2, boundary_nequal
        );
    };
    if(k <= 8)
        launch(KnnLeaf2LeafKernel<8,dim,tvec,false>, 0);
    else if(k <= 16)
        launch(KnnLeaf2LeafKernel<16,dim,tvec,false>, 0);
    else if(k <= kmax)
        launch(KnnLeaf2LeafKernel<kmax,dim,tvec,false>, 0);
    else {
        for(int koffset=0; koffset < k; koffset += kmax) {
            int knext = min(k-koffset, kmax);
            if(knext <= 8)
                launch(KnnLeaf2LeafKernel<8,dim,tvec,true>, koffset);
            else if(knext <= 16)
                launch(KnnLeaf2LeafKernel<16,dim,tvec,true>, koffset);
            else
                launch(KnnLeaf2LeafKernel<kmax,dim,tvec,true>, koffset);
        }
    }
    
    return std::string();
}

/* ---------------------------------------------------------------------------------------------- */
/*                                       Neighbour traversal                                      */
/* ---------------------------------------------------------------------------------------------- */

// Calls visit(source, r2) for all source particles of the query leaf's interactions, in the same
// order as the kNN search. If distances are stored, interactions beyond prune_r2 (for every
// thread of the block) are skipped, and with a sorted list the traversal stops there. Source ids
// default to the particle index. Must be called by all threads of the block.
template<int dim, typename tvec, typename Visit>
__device__ __forceinline__ void for_each_source(
    ConstInteractionList ilist, int leaf, const int* splT, const Vec<dim,tvec>* xT, const int* ids,
    PosId<dim,tvec>* tile, Vec<dim,tvec> posQ, float boxsize, tvec prune_r2, bool sorted, Visit&& visit
) {
    PrefetchList2<int,float> list(ilist.isrc, ilist.rad2, ilist.spl[leaf], ilist.spl[leaf+1]);
    while (!list.finished()) {
        auto entry = list.next();
        if (ilist.rad2 && !syncthreads_or(entry.second <= prune_r2 * (1.0f + 1e-6f))) {
            if (sorted) break;
            continue;
        }
        int last = splT[entry.first+1];
        for (int first = splT[entry.first]; first < last; first += blockDim.x) {
            int n = min((int)blockDim.x, last-first);
            if (threadIdx.x < n) {
                int i = first + threadIdx.x;
                tile[threadIdx.x] = {xT[i], ids ? ids[i] : i};
            }
            __syncthreads();
            for (int j=0; j<n; ++j) visit(tile[j], distance_squared<dim,tvec>(tile[j].pos, posQ, boxsize));
            __syncthreads();
        }
    }
}

// Selection rule shared with KnnLeaf2Leaf: everything closer than the boundary and the first
// nequal sources at exactly the boundary distance (in search order).
template<typename tvec>
__device__ __forceinline__ bool within_boundary(tvec r2, tvec r2max, int& remaining_equal) {
    bool accept = r2 < r2max;
    if (r2 == r2max && remaining_equal > 0) {
        --remaining_equal;
        accept = true;
    }
    return accept && isfinite(r2);
}

template<int dim, typename tvec>
__device__ __forceinline__ Vec<dim,tvec> wrapped_dx(const Vec<dim,tvec>& x, const Vec<dim,tvec>& xQ, float boxsize) {
    Vec<dim,tvec> dx;
    #pragma unroll
    for (int d=0; d<dim; ++d) dx[d] = wrap_dx<tvec>(x[d]-xQ[d], boxsize);
    return dx;
}

/* ---------------------------------------------------------------------------------------------- */
/*                                       Neighbour reductions                                     */
/* ---------------------------------------------------------------------------------------------- */

// Reduction over each query's neighbours, given by the boundary (bound_r2, bound_nequal). The
// reduction writes to the query (gather) or to the sources with atomics (output_to_source).
template<typename Reduction, int dim, typename tvec>
__global__ void NeighbourReduceKernel(
    ConstInteractionList ilist, const int* splT, const Vec<dim,tvec>* xT,
    const int* splQ, const Vec<dim,tvec>* xQ, const tvec* bound_r2, const int* bound_nequal,
    const tvec* fields, const tvec* query_fields, const tvec* params, const Vec<2,int>* source_identity, const Vec<2,int>* query_identity, tvec* output,
    float boxsize, size_t query_width, size_t output_width, bool output_to_source, bool sorted_ilist
) {
    int start = splQ[blockIdx.x], end = splQ[blockIdx.x+1];
    extern __shared__ char shared_mem[];
    auto tile = reinterpret_cast<PosId<dim,tvec>*>(shared_mem);
    for (int off = start; off < end; off += blockDim.x) {
        int iq = min(off + int(threadIdx.x), end-1);
        bool active = off + threadIdx.x < end;
        tvec r2max = bound_r2[iq];
        int remaining_equal = bound_nequal[iq];
        Vec<dim,tvec> pos = xQ[iq];
        const tvec* query = query_width ? query_fields + (size_t)iq * query_width : nullptr;
        tvec* out = output_to_source ? output : output + (size_t)iq * output_width;
        Reduction reduction(params, fields, query, out, sqrt(r2max));
        for_each_source(ilist, blockIdx.x, splT, xT, (const int*)nullptr, tile, pos, boxsize, r2max,
                        sorted_ilist, [&](const PosId<dim,tvec>& p, tvec r2) {
            if (within_boundary(r2, r2max, remaining_equal) && active &&
                !(source_identity && source_identity[p.id][0] == query_identity[iq][0] &&
                  source_identity[p.id][1] == query_identity[iq][1]))
                reduction.accumulate(wrapped_dx(p.pos, pos, boxsize), r2, p.id);
        });
        if (active) {
            reduction.finalize();
            // Missing kth neighbours must not masquerade as a complete reduction.
            if (!output_to_source && !isfinite(r2max))
                for (size_t d=0; d<output_width; ++d) out[d] = NAN;
        }
        __syncthreads();
    }
}

template<typename Reduction, int dim, typename tvec>
std::string NeighbourReduce(
    cudaStream_t stream,
    const int* ilist_spl, const int* ilist_isrc, const float* ilist_r2,
    const int* splT, const Vec<dim,tvec>* xT,
    const int* splQ, const Vec<dim,tvec>* xQ, const tvec* bound_r2, const int* bound_nequal,
    const tvec* fields, const tvec* query_fields, const tvec* params, const Vec<2,int>* source_identity, const Vec<2,int>* query_identity,
    tvec* output, float boxsize,
    size_t size_leaves_query, size_t size_output,
    size_t query_width, size_t output_width, bool output_to_source, bool sorted_ilist, size_t size_distances, size_t size_identity
) {
    if (!size_distances) ilist_r2 = nullptr;
    if (!size_identity) source_identity = query_identity = nullptr;
    cudaMemsetAsync(output, 0, size_output * output_width * sizeof(tvec), stream);
    NeighbourReduceKernel<Reduction,dim,tvec><<<size_leaves_query, 32, 32*sizeof(PosId<dim,tvec>), stream>>>(
        {ilist_spl, ilist_isrc, ilist_r2}, splT, xT, splQ, xQ, bound_r2, bound_nequal, fields,
        query_fields, params, source_identity, query_identity, output, boxsize, query_width, output_width, output_to_source, sorted_ilist);
    return std::string();
}

// Reverse mode: position gradients of every pair, and either the radius gradient (radius
// queries) or its contribution through the kth neighbour's position (kNN).
template<typename Reduction, int dim, typename tvec>
__global__ void NeighbourReduceVJPKernel(
    ConstInteractionList ilist, const int* splT, const Vec<dim,tvec>* xT,
    const int* splQ, const Vec<dim,tvec>* xQ, const tvec* bound_r2, const int* bound_nequal,
    const tvec* fields, const tvec* query_fields, const tvec* params, const Vec<2,int>* source_identity, const Vec<2,int>* query_identity,
    const tvec* cotangent, Vec<dim,tvec>* grad_source_pos, Vec<dim,tvec>* grad_query_pos,
    tvec* grad_fields, tvec* grad_query_fields, tvec* grad_radius, bool radius_gradient,
    float boxsize, size_t query_width, size_t output_width, bool output_to_source, bool sorted_ilist
) {
    int start = splQ[blockIdx.x], end = splQ[blockIdx.x+1];
    extern __shared__ char shared_mem[];
    auto tile = reinterpret_cast<PosId<dim,tvec>*>(shared_mem);
    for (int off = start; off < end; off += blockDim.x) {
        int iq = min(off + int(threadIdx.x), end-1);
        bool active = off + threadIdx.x < end;
        tvec r2max = bound_r2[iq];
        int remaining_equal = bound_nequal[iq];
        Vec<dim,tvec> pos = xQ[iq];
        const tvec* query = query_width ? query_fields + (size_t)iq * query_width : nullptr;
        const tvec* cot = output_to_source ? cotangent : cotangent + (size_t)iq*output_width;
        tvec* gquery = query_width ? grad_query_fields + (size_t)iq*query_width : nullptr;
        Reduction reduction(params, fields, query, cot, grad_fields, gquery, sqrt(r2max));
        Vec<dim,tvec> gpos, kth_dx;
        for (int d=0; d<dim; ++d) { gpos[d] = 0; kth_dx[d] = 0; }
        int kth_id = -1;
        for_each_source(ilist, blockIdx.x, splT, xT, (const int*)nullptr, tile, pos, boxsize, r2max,
                        sorted_ilist, [&](const PosId<dim,tvec>& p, tvec r2) {
            if (!within_boundary(r2, r2max, remaining_equal) || !active) return;
            Vec<dim,tvec> dx = wrapped_dx(p.pos, pos, boxsize);
            // Selection (including the kth neighbour) is unchanged by self exclusion.
            if (r2 == r2max && remaining_equal == 0) { kth_id = p.id; kth_dx = dx; }
            if (source_identity && source_identity[p.id][0] == query_identity[iq][0] &&
                source_identity[p.id][1] == query_identity[iq][1]) return;
            auto pair_grad = reduction.accumulate(dx, r2, p.id);
            for (int d=0; d<dim; ++d) {
                jztree::atomic_add(&grad_source_pos[p.id][d], pair_grad[d]);
                gpos[d] -= pair_grad[d];
            }
        });
        if (active) {
            tvec radius = sqrt(r2max);
            tvec gradius = reduction.finalize();
            if (radius_gradient) grad_radius[iq] = gradius;
            else if (kth_id >= 0 && radius > 0 && isfinite(radius)) {
                for (int d=0; d<dim; ++d) {
                    tvec value = gradius*kth_dx[d]/radius;
                    jztree::atomic_add(&grad_source_pos[kth_id][d], value);
                    gpos[d] -= value;
                }
            }
            grad_query_pos[iq] = gpos;
        }
        __syncthreads();
    }
}

template<typename Reduction, int dim, typename tvec>
std::string NeighbourReduceVJP(
    cudaStream_t stream,
    const int* ilist_spl, const int* ilist_isrc, const float* ilist_r2,
    const int* splT, const Vec<dim,tvec>* xT,
    const int* splQ, const Vec<dim,tvec>* xQ, const tvec* bound_r2, const int* bound_nequal,
    const tvec* fields, const tvec* query_fields, const tvec* params, const Vec<2,int>* source_identity, const Vec<2,int>* query_identity, const tvec* cotangent,
    Vec<dim,tvec>* grad_source_pos, Vec<dim,tvec>* grad_query_pos,
    tvec* grad_fields, tvec* grad_query_fields, tvec* grad_radius, bool radius_gradient, float boxsize,
    size_t size_leaves_query, size_t size_source, size_t size_query,
    size_t source_width, size_t query_width, size_t output_width, bool output_to_source, bool sorted_ilist,
    size_t size_distances, size_t size_identity
) {
    if (!size_distances) ilist_r2 = nullptr;
    if (!size_identity) source_identity = query_identity = nullptr;
    cudaMemsetAsync(grad_source_pos, 0, size_source*sizeof(Vec<dim,tvec>), stream);
    cudaMemsetAsync(grad_query_pos, 0, size_query*sizeof(Vec<dim,tvec>), stream);
    if (radius_gradient) cudaMemsetAsync(grad_radius, 0, size_query*sizeof(tvec), stream);
    cudaMemsetAsync(grad_fields, 0, size_source*source_width*sizeof(tvec), stream);
    cudaMemsetAsync(grad_query_fields, 0, size_query*query_width*sizeof(tvec), stream);
    NeighbourReduceVJPKernel<Reduction,dim,tvec><<<size_leaves_query,32,32*sizeof(PosId<dim,tvec>),stream>>>(
        {ilist_spl, ilist_isrc, ilist_r2}, splT, xT, splQ, xQ, bound_r2, bound_nequal, fields,
        query_fields, params, source_identity, query_identity, cotangent, grad_source_pos, grad_query_pos, grad_fields, grad_query_fields,
        grad_radius, radius_gradient, boxsize, query_width, output_width, output_to_source, sorted_ilist);
    return std::string();
}

/* ---------------------------------------------------------------------------------------------- */
/*                                          Radius queries                                        */
/* ---------------------------------------------------------------------------------------------- */

// Maximum query radius of each node, one warp per contiguous particle/child range.
template<typename tvec>
__global__ void BallNodeRadius(const tvec* radius, const int* splits, tvec* node_radius, int size_nodes) {
    int node = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (node >= size_nodes) return;
    int lane = threadIdx.x % 32;
    tvec r = -1;
    for (int i=splits[node]+lane; i<splits[node+1]; i+=32) r = max(r, radius[i]);
    for (int offset=16; offset; offset/=2) r = max(r, __shfl_down_sync(0xffffffff, r, offset));
    if (lane == 0) node_radius[node] = r;
}

// Counts (fill=false) or writes (fill=true) all sources within each query's radius. Both passes
// use the same predicate. Query iq writes source_ids of its neighbours to indices[offsets[iq]...];
// offsets >= capacity disable writing for that query.
template<int dim, typename tvec>
__global__ void QueryBallKernel(
    ConstInteractionList ilist, const int* splT, const Vec<dim,tvec>* xT, const int* source_ids,
    const int* splQ, const Vec<dim,tvec>* xQ, const tvec* radius,
    const int* offsets, int* counts, int* indices, int capacity, bool fill, float boxsize
) {
    int end = splQ[blockIdx.x+1];
    extern __shared__ char ball_smem[];
    auto tile = reinterpret_cast<PosId<dim,tvec>*>(ball_smem);
    for (int off=splQ[blockIdx.x]; off<end; off+=blockDim.x) {
        int iq = min(off+int(threadIdx.x), end-1);
        bool active = off+threadIdx.x < end;
        tvec r2max = radius[iq]*radius[iq];
        int64_t start = fill ? offsets[iq] : 0;
        int count = 0;
        for_each_source(ilist, blockIdx.x, splT, xT, source_ids, tile, xQ[iq], boxsize, r2max, false,
            [&](const PosId<dim,tvec>& p, tvec r2) {
                if (!active || !isfinite(r2) || r2 > r2max) return;
                if (fill && start+count < capacity) indices[start+count] = p.id;
                ++count;
            });
        if (active && !fill) counts[iq] = count;
    }
}

template<int dim, typename tvec>
std::string QueryBall(
    cudaStream_t stream, const int* ilist_spl, const int* ilist_isrc,
    const int* splT, const Vec<dim,tvec>* xT, const int* source_ids,
    const int* splQ, const Vec<dim,tvec>* xQ, const tvec* radius,
    const int* offsets, int* counts, int* indices,
    int size_query, int size_leaves_query, int capacity, bool fill, float boxsize
) {
    if (!fill) cudaMemsetAsync(counts, 0, size_query*sizeof(int), stream);
    if (fill) cudaMemsetAsync(indices, 0xff, size_t(capacity)*sizeof(int), stream);
    QueryBallKernel<dim,tvec><<<size_leaves_query,32,32*sizeof(PosId<dim,tvec>),stream>>>(
        {ilist_spl, ilist_isrc, nullptr}, splT, xT, source_ids, splQ, xQ, radius, offsets, counts,
        indices, capacity, fill, boxsize);
    return std::string();
}

/* ---------------------------------------------------------------------------------------------- */
/*                                    Histogram Data Structures                                   */
/* ---------------------------------------------------------------------------------------------- */

/* A histogram that can live in registers. As usual with complex data structures in registers,
   we have to do some extra work when updating, so that we can work with static indices only.
*/
template<int BINS>
struct CumHist {
    int c[BINS];
    __device__ __forceinline__ CumHist() {
        #pragma unroll
        for (int i=0; i<BINS; i++) 
            c[i] = 0;
    }
    __device__ __forceinline__ void insert(int b, int num=1) {
        #pragma unroll
        for (int i=0; i<BINS; i++) {
            c[i] += num*(i >= b);
        }
    }

    __device__ __forceinline__  int find(int b) const {
        // Find the smallest bin that is >= b
        int ibin = BINS;
        #pragma unroll
        for(int i = BINS-1; i >= 0; i--) {
            ibin = (c[i] >= b) ? i : ibin;
        }
        return ibin;
    }

    __device__ __forceinline__  int get(int b) const {
        // get the value, using static indexing only
        int val = 0;
        #pragma unroll
        for(int i = BINS-1; i >= 0; i--) {
            val = (i == b) ? c[i] : val;
        }
        return val;
    }
};

template <int BINS>
struct LogBinMap {
    float logrbase2;
    float bins_per_log2;
    #define OFFSET 0.99f
    // We use the OFFSET to make the first bin almost exclusively contain the rbase2 case
    // This helps to not include unnecessary leaves when the immediate neighboord is sufficient

    __device__ __forceinline__ LogBinMap(float rbase2, float bins_per_log2) {
        this->logrbase2 = __log2f(rbase2);
        this->bins_per_log2 = bins_per_log2;
    }

    __device__ __forceinline__ int r2_to_bin(float r2)
    {
        if(isnan(r2) || (r2 >= INFTY)) return BINS; // overflow bin

        float logr2 = __log2f(r2);
        return __float2int_rd((logr2 - logrbase2) * 0.5f * bins_per_log2 + OFFSET);
    }

    __device__ __forceinline__ float bin_end(int ibin)
    {
        if(ibin < BINS)
            return __powf(2.0f, logrbase2 + float(ibin+1.0f-OFFSET)*(2.0f/bins_per_log2));
        else
            return INFTY;
    }
};

/* ---------------------------------------------------------------------------------------------- */
/*                                    Interaction list Building                                   */
/* ---------------------------------------------------------------------------------------------- */

template <int kbins, int dim, typename tvec>
__global__ void KnnNode2NodeFindRmax(
    ConstInteractionList par_ilist,
    const int* parent_spl,
    const Bounds<dim,tvec>* nodes,
    const int* nodes_npart,
    float* rmax_out,
    int k,
    float boxsize,
    bool sorted_ilist
) {
    // Finds the minimal radius at which we are guaranteed to have at least k neighbors for any
    // point inside of each node
    // This is done by going through all interactions and keep track of the maximal needed 
    // radius for each k
    extern __shared__ unsigned char smem[];

    int parentQ = blockIdx.x;
    int inodeQ_start = parent_spl[parentQ], inodeQ_end = parent_spl[parentQ + 1];
    for(int iqoff = inodeQ_start; iqoff < inodeQ_end; iqoff += blockDim.x) {
        // we set overhead threads to the last node to avoid adding many conditionals
        int inodeQ = min(iqoff + threadIdx.x, inodeQ_end - 1); 
        Bounds<dim,tvec> nodeQ = nodes[inodeQ];
        Vec<dim,tvec> lowerQ = nodeQ.lower;
        Vec<dim,tvec> upperQ = nodeQ.upper;

        SortedNearestKWithCounts<kbins> nearestK(k, INFINITY);

        PrefetchList2<int,float> pf_ilist(
            par_ilist.isrc, par_ilist.rad2, par_ilist.spl[parentQ], par_ilist.spl[parentQ + 1]
        );

        float rmax2 = INFINITY;

        while(!pf_ilist.finished()) {
            Pair<int,float> interaction = pf_ilist.next();
            int parentT = interaction.first;
            float r2T = interaction.second;

            bool any_accept = syncthreads_or(r2T <= rmax2);
            if(!any_accept) {
                if(sorted_ilist) break;
                continue;
            }

            int inodeT_start = parent_spl[parentT], inodeT_end = parent_spl[parentT + 1];

            Vec<dim,tvec>* lowerT = reinterpret_cast<Vec<dim,tvec>*>(smem);
            Vec<dim,tvec>* upperT = reinterpret_cast<Vec<dim,tvec>*>(lowerT + blockDim.x);
            int* npartT = reinterpret_cast<int*>(upperT + blockDim.x);

            for(int itoff=inodeT_start; itoff < inodeT_end; itoff += blockDim.x) {
                int ilT = itoff + threadIdx.x;
                if(ilT < inodeT_end) {
                    Bounds<dim,tvec> nodeT = nodes[ilT];
                    lowerT[threadIdx.x] = nodeT.lower;
                    upperT[threadIdx.x] = nodeT.upper;
                    npartT[threadIdx.x] = nodes_npart[ilT];
                }
                __syncthreads();
                
                for(int j = 0; j < min(inodeT_end - itoff, blockDim.x); j++) {
                    float r2 = (float)bounds_maxdist2<dim,tvec>({lowerT[j], upperT[j]}, {lowerQ, upperQ}, boxsize);

                    nearestK.consider_num(r2, npartT[j]);
                }
                __syncthreads();
            }

            // Add
            rmax2 = nearestK.max_r2(k) * (1.f + 1e-6f);
        }

        // Output our results:
        if(iqoff + threadIdx.x < inodeQ_end) {
            rmax_out[inodeQ] = rmax2;
        }
    }
}

template <int pass, int dim, typename tvec>
__global__ void NodePairCountInsert(
    ConstInteractionList par_ilist,
    const int* parent_spl,
    const Bounds<dim,tvec>* nodes,
    const float* node_rmax2,
    int* node_icount,
    InteractionList node_ilist,
    int nmax,
    float boxsize,
    bool sorted_ilist
) {
    // pass 0: Count node-node interactions that intersect node_rmax2
    //   in-between: calculate offsets
    // pass 1: Insert the interactions into the interaction list

    extern __shared__ unsigned char smem[];

    int parentQ = blockIdx.x;

    int inodeQ_start = parent_spl[parentQ], inodeQ_end = parent_spl[parentQ + 1];
    for(int iqoff = inodeQ_start; iqoff < inodeQ_end; iqoff += blockDim.x) {
        int inodeQ = min(iqoff + threadIdx.x, inodeQ_end - 1);
        Bounds<dim,tvec> nodeQ = nodes[inodeQ];
        Vec<dim,tvec> lowerQ = nodeQ.lower;
        Vec<dim,tvec> upperQ = nodeQ.upper;
        float rmaxQ2 = node_rmax2[inodeQ];
        int out_offset = node_ilist.spl[inodeQ];

        int ncount = 0;

        PrefetchList2<int,float> pf_ilist(
            par_ilist.isrc, par_ilist.rad2, par_ilist.spl[parentQ], par_ilist.spl[parentQ + 1]
        );
        
        while(!pf_ilist.finished()) {
            Pair<int,float> interaction = pf_ilist.next();
            int parentT = interaction.first;
            float r2T = interaction.second;

            // Without stored distances (radius queries) every parent pair is examined.
            bool any_accept = !par_ilist.rad2 || syncthreads_or(r2T <= rmaxQ2);
            if(!any_accept) {
                if(sorted_ilist) break;
                continue;
            }

            int inodeT_start = parent_spl[parentT], inodeT_end = parent_spl[parentT + 1];

            Vec<dim,tvec>* lowerT = reinterpret_cast<Vec<dim,tvec>*>(smem);
            Vec<dim,tvec>* upperT = reinterpret_cast<Vec<dim,tvec>*>(lowerT + blockDim.x);

            for(int itoff=inodeT_start; itoff < inodeT_end; itoff += blockDim.x) {
                int ilT = itoff + threadIdx.x;
                if(ilT < inodeT_end) {
                    Bounds<dim,tvec> nodeT = nodes[ilT];
                    lowerT[threadIdx.x] = nodeT.lower;
                    upperT[threadIdx.x] = nodeT.upper;
                }
                __syncthreads();
                for(int j = 0; j < min(inodeT_end - itoff, blockDim.x); j++) {
                    float r2 = (float)bounds_mindist2<dim,tvec>({lowerT[j], upperT[j]}, {lowerQ, upperQ}, boxsize);

                    if((iqoff + threadIdx.x < inodeQ_end) && (r2 <= rmaxQ2)){
                        if(pass == 1) {
                            int offset = out_offset + ncount;

                            if(offset >= nmax)
                                break; // We have run out of space, just return

                            if(r2 == 0.f && sorted_ilist) {
                                // Zero-bound interactions get a sorting key in [-1, 0), increasing with their
                                // upper distance, so that the sort puts the closest ones first. Because the keys
                                // are never positive they always pass the pruning comparisons against the
                                // (non-negative) search radii, i.e. the ordering heuristic cannot prune them.
                                // (Very small upper distances may give tied keys, which is fine.)
                                const tvec upper_r2 = bounds_maxdist2<dim,tvec>({lowerT[j], upperT[j]}, {lowerQ, upperQ}, boxsize);
                                r2 = static_cast<float>(-tvec(1) / (tvec(1) + upper_r2));
                            }

                            if(node_ilist.rad2) node_ilist.rad2[offset] = r2;
                            node_ilist.isrc[offset] = itoff + j;
                        }
                        ncount += 1;
                    }
                }
                __syncthreads();
            }
        }

        if((pass == 0) && (iqoff + threadIdx.x < inodeQ_end)) {
            node_icount[inodeQ] = ncount;
        }
    }
}

/* ---------------------------------------------------------------------------------------------- */
/*                                          Host function                                         */
/* ---------------------------------------------------------------------------------------------- */

// The node-node interactions are found in two steps, so that no scratch space is needed and no
// kernel can run out of space: KnnNode2NodeCount counts the interactions per node, the caller
// computes node_ilist_spl = cumsum(node_ilist_count) in JAX and checks the allocation, and
// KnnNode2NodeInsert inserts them. (Kernels may run inside CUDA graphs, where they must not fail.)

template <int dim, typename tvec>
std::string KnnNode2NodeCount(
    cudaStream_t stream,
    const int32_t* parent_ilist_spl,
    const int32_t* parent_ilist_ioth,
    const float* parent_ilist_r2,
    const int32_t* parent_spl,
    const Bounds<dim,tvec>* nodes,
    const int32_t* nodes_npart,
    // outputs
    float* node_rmax2,
    int32_t* node_ilist_count,  // size_nodes + 1; [0] = 0, [i+1] = interactions of node i
    // parameters
    const int k,
    const size_t blocksize_fill,
    float boxsize,
    bool sort_ilist,
    // parameters that can be infered inside ffi:
    const int size_parents,
    const int size_nodes
) {
    ConstInteractionList par_ilist = {parent_ilist_spl, parent_ilist_ioth, parent_ilist_r2};
    // Pass 0 only reads offsets that it does not use, the counts serve as placeholder
    InteractionList node_ilist = {node_ilist_count, nullptr, nullptr};

    cudaMemsetAsync(node_ilist_count, 0, sizeof(int32_t)*(size_nodes+1), stream);

    size_t smem_alloc_size = blocksize_fill * (2*sizeof(Vec<dim,tvec>) + sizeof(int));

    if(k <= 16) {
        KnnNode2NodeFindRmax<8,dim,tvec><<<size_parents, blocksize_fill, smem_alloc_size, stream>>>(
            par_ilist, parent_spl, nodes, nodes_npart, node_rmax2, k, boxsize, sort_ilist
        );
    }
    else if(k <= 32) {
        KnnNode2NodeFindRmax<16,dim,tvec><<<size_parents, blocksize_fill, smem_alloc_size, stream>>>(
            par_ilist, parent_spl, nodes, nodes_npart, node_rmax2, k, boxsize, sort_ilist
        );
    }
    else {
        KnnNode2NodeFindRmax<32,dim,tvec><<<size_parents, blocksize_fill, smem_alloc_size, stream>>>(
            par_ilist, parent_spl, nodes, nodes_npart, node_rmax2, k, boxsize, sort_ilist
        );
    }

    smem_alloc_size = blocksize_fill * 2*sizeof(Vec<dim,tvec>);
    NodePairCountInsert<0,dim,tvec><<< size_parents, blocksize_fill, smem_alloc_size, stream>>>(
        par_ilist, parent_spl, nodes, node_rmax2,
        node_ilist_count + 1, node_ilist, // output
        0, boxsize, sort_ilist
    );
    return std::string();
}

template <int dim, typename tvec>
std::string KnnNode2NodeInsert(
    cudaStream_t stream,
    const int32_t* parent_ilist_spl,
    const int32_t* parent_ilist_ioth,
    const float* parent_ilist_r2,
    const int32_t* parent_spl,
    const Bounds<dim,tvec>* nodes,
    const float* node_rmax2,
    const int32_t* node_ilist_spl,
    // outputs
    int32_t* node_ilist_ioth,
    float* node_ilist_r2,
    // parameters
    const size_t blocksize_fill,
    const size_t blocksize_sort,
    float boxsize,
    bool sort_ilist,
    // parameters that can be infered inside ffi:
    const int size_parents,
    const int size_nodes,
    const size_t node_ilist_size
) {
    ConstInteractionList par_ilist = {parent_ilist_spl, parent_ilist_ioth, parent_ilist_r2};
    InteractionList node_ilist = {const_cast<int32_t*>(node_ilist_spl), node_ilist_ioth, node_ilist_r2};

    size_t smem_alloc_size = blocksize_fill * 2*sizeof(Vec<dim,tvec>);
    NodePairCountInsert<1,dim,tvec><<< size_parents, blocksize_fill, smem_alloc_size, stream>>>(
        par_ilist, parent_spl, nodes, node_rmax2,
        nullptr, node_ilist, // output
        node_ilist_size, boxsize, sort_ilist
    );

    if(sort_ilist) {
        int smem_size = 512;
        size_t smem_bytes = smem_size * (sizeof(float) + sizeof(int32_t));
        segmented_bitonic_sort_kv<<<size_nodes, blocksize_sort, smem_bytes, stream>>>(
            node_ilist_r2, node_ilist_ioth, node_ilist.spl, size_nodes, smem_size
        );
    }
    return std::string();
}

// Radius queries: node pairs whose minimal distance is within the query node's largest radius.
// No pair distances are stored or sorted. Count, then (after an allocation check) insert.
template <int dim, typename tvec>
std::string QueryBallNode2NodeCount(
    cudaStream_t stream,
    const int32_t* parent_ilist_spl, const int32_t* parent_ilist_ioth, const int32_t* parent_spl,
    const Bounds<dim,tvec>* nodes, const float* node_radius2,
    int32_t* node_ilist_count,  // size_nodes + 1; [0] = 0, [i+1] = interactions of node i
    float boxsize, const int size_parents, const int size_nodes
) {
    cudaMemsetAsync(node_ilist_count, 0, sizeof(int32_t)*(size_nodes+1), stream);
    size_t smem_alloc_size = 32 * 2*sizeof(Vec<dim,tvec>);
    NodePairCountInsert<0,dim,tvec><<<size_parents, 32, smem_alloc_size, stream>>>(
        {parent_ilist_spl, parent_ilist_ioth, nullptr}, parent_spl, nodes, node_radius2,
        node_ilist_count + 1, {node_ilist_count, nullptr, nullptr}, 0, boxsize, false
    );
    return std::string();
}

template <int dim, typename tvec>
std::string QueryBallNode2NodeInsert(
    cudaStream_t stream,
    const int32_t* parent_ilist_spl, const int32_t* parent_ilist_ioth, const int32_t* parent_spl,
    const Bounds<dim,tvec>* nodes, const float* node_radius2, const int32_t* node_ilist_spl,
    int32_t* node_ilist_ioth,
    float boxsize, const int size_parents, const int size_nodes, const size_t node_ilist_size
) {
    size_t smem_alloc_size = 32 * 2*sizeof(Vec<dim,tvec>);
    NodePairCountInsert<1,dim,tvec><<<size_parents, 32, smem_alloc_size, stream>>>(
        {parent_ilist_spl, parent_ilist_ioth, nullptr}, parent_spl, nodes, node_radius2,
        nullptr, {const_cast<int32_t*>(node_ilist_spl), node_ilist_ioth, nullptr},
        node_ilist_size, boxsize, false
    );
    return std::string();
}

/* ---------------------------------------------------------------------------------------------- */
/*                                           SegmentSort                                          */
/* ---------------------------------------------------------------------------------------------- */

std::string SegmentSort(
    cudaStream_t stream,
    const int32_t* spl,
    const float* key,
    const int32_t* val,
    float* key_out,
    int32_t* val_out,
    const int32_t size_segs,
    const int32_t size_keys,
    const size_t smem_size
) {
    int blocksize = 64;
    size_t smem_bytes = smem_size * (sizeof(float) + sizeof(int32_t));

    cudaMemcpyAsync(key_out, key, size_keys*sizeof(float), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(val_out, val, size_keys*sizeof(int32_t), cudaMemcpyDeviceToDevice, stream);

    segmented_bitonic_sort_kv<<< size_segs, blocksize, smem_bytes, stream>>>(
        key_out, val_out, spl, size_segs, smem_size
    );

    return std::string();
}

#endif // KNN_H
