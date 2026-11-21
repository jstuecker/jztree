// This file was automatically generated
// You can modify it, but I recommend automatically regenerating this code whenever you adapt
// one of the kernels. The FFI Bindings are very tedious in jax and they involve a lot of
// boilerplate code that is easy to mess up.

#include <map>
#include <tuple>
#include "nanobind/nanobind.h"
#include "xla/ffi/api/ffi.h"

// A wrapper to encapsulate an FFI call
template <typename T>
nanobind::capsule EncapsulateFfiCall(T *fn) {
    static_assert(
        std::is_invocable_r_v<XLA_FFI_Error *, T, XLA_FFI_CallFrame *>,
        "Encapsulated function must be and XLA FFI handler"
    );
    return nanobind::capsule(reinterpret_cast<void *>(fn));
}
#include "../common/math.cuh"
#include "../knn.cuh"

namespace nb = nanobind;
namespace ffi = xla::ffi;

using DT = ffi::DataType;

/* ---------------------------------------------------------------------------------------------- */
/*                             FFI call to CUDA kernel: KnnLeaf2Leaf                              */
/* ---------------------------------------------------------------------------------------------- */


using KnnLeaf2LeafDispatchFn = std::string (*)(
    cudaStream_t stream,
    const void *ilist_spl,
    const void *ilist_isrc,
    const void *ilist_r2,
    const void *splT,
    const void *xT,
    const void *splQ,
    const void *xQ,
    void *knn_rad,
    void *knn_id,
    void *rinfo_buf,
    int k,
    float boxsize,
    size_t size_leaves_query,
    size_t size_part_query,
    size_t size_rad,
    size_t size_id,
    bool kth_only,
    bool sort_ilist,
    void *boundary_r2,
    void *boundary_nequal,
    size_t size_boundary
);
template <int dim, typename tvec>
static std::string KnnLeaf2LeafDispatchWrapper(
    cudaStream_t stream,
    const void *ilist_spl,
    const void *ilist_isrc,
    const void *ilist_r2,
    const void *splT,
    const void *xT,
    const void *splQ,
    const void *xQ,
    void *knn_rad,
    void *knn_id,
    void *rinfo_buf,
    int k,
    float boxsize,
    size_t size_leaves_query,
    size_t size_part_query,
    size_t size_rad,
    size_t size_id,
    bool kth_only,
    bool sort_ilist,
    void *boundary_r2,
    void *boundary_nequal,
    size_t size_boundary
) {
    return KnnLeaf2Leaf<dim, tvec>(
        stream,
        reinterpret_cast<const int *>(ilist_spl),
        reinterpret_cast<const int *>(ilist_isrc),
        reinterpret_cast<const float *>(ilist_r2),
        reinterpret_cast<const int *>(splT),
        reinterpret_cast<const Vec<dim,tvec> *>(xT),
        reinterpret_cast<const int *>(splQ),
        reinterpret_cast<const Vec<dim,tvec> *>(xQ),
        reinterpret_cast<tvec *>(knn_rad),
        reinterpret_cast<int *>(knn_id),
        reinterpret_cast<void *>(rinfo_buf),
        k,
        boxsize,
        size_leaves_query,
        size_part_query,
        size_rad,
        size_id,
        kth_only,
        sort_ilist,
        reinterpret_cast<tvec *>(boundary_r2),
        reinterpret_cast<int *>(boundary_nequal),
        size_boundary
    );
}

ffi::Error KnnLeaf2LeafFFIHost(
    cudaStream_t stream,
    ffi::AnyBuffer ilist_spl,
    ffi::AnyBuffer ilist_isrc,
    ffi::AnyBuffer ilist_r2,
    ffi::AnyBuffer splT,
    ffi::AnyBuffer xT,
    ffi::AnyBuffer splQ,
    ffi::AnyBuffer xQ,
    ffi::Result<ffi::AnyBuffer> knn_rad,
    ffi::Result<ffi::AnyBuffer> knn_id,
    ffi::Result<ffi::AnyBuffer> rinfo_buf,
    int k,
    float boxsize,
    bool kth_only,
    bool sort_ilist,
    ffi::Result<ffi::AnyBuffer> boundary_r2,
    ffi::Result<ffi::AnyBuffer> boundary_nequal
) {
    size_t size_leaves_query = splQ.element_count() - 1;
    size_t size_part_query = xQ.dimensions()[0];
    size_t size_rad = knn_rad->element_count();
    size_t size_id = knn_id->element_count();
    size_t size_boundary = boundary_r2->element_count();

    int dim = xT.dimensions()[1];
    DT tvec = xT.element_type();

    // We have template parameters, so we need to instantiate all valid templates.
    // We select a function pointer through a map with a stable, type-erased signature.
    using TTuple = std::tuple<int, DT>;
    using TFunc = KnnLeaf2LeafDispatchFn;

    static const std::map<TTuple, TFunc> instance_map = {
        {{2, DT::F32},
            &KnnLeaf2LeafDispatchWrapper<2, float>},
        {{2, DT::F64},
            &KnnLeaf2LeafDispatchWrapper<2, double>},
        {{3, DT::F32},
            &KnnLeaf2LeafDispatchWrapper<3, float>},
        {{3, DT::F64},
            &KnnLeaf2LeafDispatchWrapper<3, double>},
        {{4, DT::F32},
            &KnnLeaf2LeafDispatchWrapper<4, float>},
        {{4, DT::F64},
            &KnnLeaf2LeafDispatchWrapper<4, double>},
        {{5, DT::F32},
            &KnnLeaf2LeafDispatchWrapper<5, float>},
        {{5, DT::F64},
            &KnnLeaf2LeafDispatchWrapper<5, double>},
        {{6, DT::F32},
            &KnnLeaf2LeafDispatchWrapper<6, float>},
        {{6, DT::F64},
            &KnnLeaf2LeafDispatchWrapper<6, double>},
        {{7, DT::F32},
            &KnnLeaf2LeafDispatchWrapper<7, float>},
        {{7, DT::F64},
            &KnnLeaf2LeafDispatchWrapper<7, double>},
        {{8, DT::F32},
            &KnnLeaf2LeafDispatchWrapper<8, float>},
        {{8, DT::F64},
            &KnnLeaf2LeafDispatchWrapper<8, double>},
        {{9, DT::F32},
            &KnnLeaf2LeafDispatchWrapper<9, float>},
        {{9, DT::F64},
            &KnnLeaf2LeafDispatchWrapper<9, double>},
        {{10, DT::F32},
            &KnnLeaf2LeafDispatchWrapper<10, float>},
        {{10, DT::F64},
            &KnnLeaf2LeafDispatchWrapper<10, double>}
    };

    const TTuple key = TTuple(dim, tvec);

    const auto it = instance_map.find(key);
    if (it == instance_map.end()) {
        return ffi::Error::Internal(
            "\nUnsupported template parameter combination for (dim, tvec)"
            " in KnnLeaf2LeafFFIHost -- Only supporting:\n"
            "(2, float), "
            "(2, double), "
            "(3, float), "
            "(3, double), "
            "(4, float), "
            "(4, double), "
            "(5, float), "
            "(5, double), "
            "(6, float), "
            "(6, double), "
            "(7, float), "
            "(7, double), "
            "(8, float), "
            "(8, double), "
            "(9, float), "
            "(9, double), "
            "(10, float), "
            "(10, double)"
        );
    }
    KnnLeaf2LeafDispatchFn instance = it->second;

    // Now call our function
    std::string result = instance(
        stream,
        ilist_spl.untyped_data(),
        ilist_isrc.untyped_data(),
        ilist_r2.untyped_data(),
        splT.untyped_data(),
        xT.untyped_data(),
        splQ.untyped_data(),
        xQ.untyped_data(),
        knn_rad->untyped_data(),
        knn_id->untyped_data(),
        rinfo_buf->untyped_data(),
        k,
        boxsize,
        size_leaves_query,
        size_part_query,
        size_rad,
        size_id,
        kth_only,
        sort_ilist,
        boundary_r2->untyped_data(),
        boundary_nequal->untyped_data(),
        size_boundary
    );

    // Check if the function returned an error string
    if (!result.empty()) {
        return ffi::Error::Internal(result);
    }

    cudaError_t last_error = cudaGetLastError();
    if (last_error != cudaSuccess) {
        return ffi::Error::Internal(std::string("CUDA error: ") + cudaGetErrorString(last_error));
    }

    return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KnnLeaf2LeafFFI,
    KnnLeaf2LeafFFIHost,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::AnyBuffer>() /* ilist_spl */
        .Arg<ffi::AnyBuffer>() /* ilist_isrc */
        .Arg<ffi::AnyBuffer>() /* ilist_r2 */
        .Arg<ffi::AnyBuffer>() /* splT */
        .Arg<ffi::AnyBuffer>() /* xT */
        .Arg<ffi::AnyBuffer>() /* splQ */
        .Arg<ffi::AnyBuffer>() /* xQ */
        .Ret<ffi::AnyBuffer>() /* knn_rad */
        .Ret<ffi::AnyBuffer>() /* knn_id */
        .Ret<ffi::AnyBuffer>() /* rinfo_buf */
        .Attr<int>("k")
        .Attr<float>("boxsize")
        .Attr<bool>("kth_only")
        .Attr<bool>("sort_ilist")
        .Ret<ffi::AnyBuffer>() /* boundary_r2 */
        .Ret<ffi::AnyBuffer>() /* boundary_nequal */,
    {xla::ffi::Traits::kCmdBufferCompatible}
);

/* ---------------------------------------------------------------------------------------------- */
/*                             FFI call to CUDA kernel: NeighbourReduce                           */
/* ---------------------------------------------------------------------------------------------- */


using NeighbourReduceDispatchFn = std::string (*)(
    cudaStream_t stream,
    const void *ilist_spl,
    const void *ilist_isrc,
    const void *ilist_r2,
    const void *splT,
    const void *xT,
    const void *splQ,
    const void *xQ,
    const void *bound_r2,
    const void *bound_nequal,
    const void *fields,
    const void *query_fields,
    const void *params,
    const void *source_identity,
    const void *query_identity,
    void *output,
    float boxsize,
    size_t size_leaves_query,
    size_t size_output,
    size_t query_width,
    size_t output_width,
    bool output_to_source,
    bool sorted_ilist,
    size_t size_distances,
    size_t size_identity
);
template <typename Reduction, int dim, typename tvec>
static std::string NeighbourReduceDispatchWrapper(
    cudaStream_t stream,
    const void *ilist_spl,
    const void *ilist_isrc,
    const void *ilist_r2,
    const void *splT,
    const void *xT,
    const void *splQ,
    const void *xQ,
    const void *bound_r2,
    const void *bound_nequal,
    const void *fields,
    const void *query_fields,
    const void *params,
    const void *source_identity,
    const void *query_identity,
    void *output,
    float boxsize,
    size_t size_leaves_query,
    size_t size_output,
    size_t query_width,
    size_t output_width,
    bool output_to_source,
    bool sorted_ilist,
    size_t size_distances,
    size_t size_identity
) {
    return NeighbourReduce<Reduction, dim, tvec>(
        stream,
        reinterpret_cast<const int *>(ilist_spl),
        reinterpret_cast<const int *>(ilist_isrc),
        reinterpret_cast<const float *>(ilist_r2),
        reinterpret_cast<const int *>(splT),
        reinterpret_cast<const Vec<dim,tvec> *>(xT),
        reinterpret_cast<const int *>(splQ),
        reinterpret_cast<const Vec<dim,tvec> *>(xQ),
        reinterpret_cast<const tvec *>(bound_r2),
        reinterpret_cast<const int *>(bound_nequal),
        reinterpret_cast<const tvec *>(fields),
        reinterpret_cast<const tvec *>(query_fields),
        reinterpret_cast<const tvec *>(params),
        reinterpret_cast<const Vec<2,int> *>(source_identity),
        reinterpret_cast<const Vec<2,int> *>(query_identity),
        reinterpret_cast<tvec *>(output),
        boxsize,
        size_leaves_query,
        size_output,
        query_width,
        output_width,
        output_to_source,
        sorted_ilist,
        size_distances,
        size_identity
    );
}

ffi::Error NeighbourReduceFFIHost(
    cudaStream_t stream,
    ffi::AnyBuffer ilist_spl,
    ffi::AnyBuffer ilist_isrc,
    ffi::AnyBuffer ilist_r2,
    ffi::AnyBuffer splT,
    ffi::AnyBuffer xT,
    ffi::AnyBuffer splQ,
    ffi::AnyBuffer xQ,
    ffi::AnyBuffer bound_r2,
    ffi::AnyBuffer bound_nequal,
    ffi::AnyBuffer fields,
    ffi::AnyBuffer query_fields,
    ffi::AnyBuffer params,
    ffi::AnyBuffer source_identity,
    ffi::AnyBuffer query_identity,
    ffi::Result<ffi::AnyBuffer> output,
    float boxsize,
    bool output_to_source,
    bool sorted_ilist,
    int Reduction
) {
    size_t size_leaves_query = splQ.element_count() - 1;
    size_t size_output = output->dimensions()[0];
    size_t query_width = query_fields.dimensions()[1];
    size_t output_width = output->dimensions()[1];
    size_t size_distances = ilist_r2.element_count();
    size_t size_identity = source_identity.element_count();

    int dim = xT.dimensions()[1];
    DT tvec = xT.element_type();

    // We have template parameters, so we need to instantiate all valid templates.
    // We select a function pointer through a map with a stable, type-erased signature.
    using TTuple = std::tuple<int, int, DT>;
    using TFunc = NeighbourReduceDispatchFn;

    static const std::map<TTuple, TFunc> instance_map = {
        {{0, 2, DT::F32},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<2, float, 0>, 2, float>},
        {{0, 2, DT::F64},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<2, double, 0>, 2, double>},
        {{0, 3, DT::F32},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<3, float, 0>, 3, float>},
        {{0, 3, DT::F64},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<3, double, 0>, 3, double>},
        {{1, 2, DT::F32},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<2, float, 1>, 2, float>},
        {{1, 2, DT::F64},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<2, double, 1>, 2, double>},
        {{1, 3, DT::F32},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<3, float, 1>, 3, float>},
        {{1, 3, DT::F64},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<3, double, 1>, 3, double>},
        {{2, 2, DT::F32},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<2, float, 2>, 2, float>},
        {{2, 2, DT::F64},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<2, double, 2>, 2, double>},
        {{2, 3, DT::F32},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<3, float, 2>, 3, float>},
        {{2, 3, DT::F64},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<3, double, 2>, 3, double>},
        {{3, 2, DT::F32},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<2, float, 3>, 2, float>},
        {{3, 2, DT::F64},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<2, double, 3>, 2, double>},
        {{3, 3, DT::F32},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<3, float, 3>, 3, float>},
        {{3, 3, DT::F64},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<3, double, 3>, 3, double>},
        {{4, 2, DT::F32},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<2, float, 4>, 2, float>},
        {{4, 2, DT::F64},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<2, double, 4>, 2, double>},
        {{4, 3, DT::F32},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<3, float, 4>, 3, float>},
        {{4, 3, DT::F64},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<3, double, 4>, 3, double>},
        {{5, 2, DT::F32},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<2, float, 5>, 2, float>},
        {{5, 2, DT::F64},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<2, double, 5>, 2, double>},
        {{5, 3, DT::F32},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<3, float, 5>, 3, float>},
        {{5, 3, DT::F64},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<3, double, 5>, 3, double>},
        {{6, 2, DT::F32},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<2, float, 6>, 2, float>},
        {{6, 2, DT::F64},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<2, double, 6>, 2, double>},
        {{6, 3, DT::F32},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<3, float, 6>, 3, float>},
        {{6, 3, DT::F64},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<3, double, 6>, 3, double>},
        {{7, 2, DT::F32},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<2, float, 7>, 2, float>},
        {{7, 2, DT::F64},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<2, double, 7>, 2, double>},
        {{7, 3, DT::F32},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<3, float, 7>, 3, float>},
        {{7, 3, DT::F64},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<3, double, 7>, 3, double>},
        {{8, 2, DT::F32},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<2, float, 8>, 2, float>},
        {{8, 2, DT::F64},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<2, double, 8>, 2, double>},
        {{8, 3, DT::F32},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<3, float, 8>, 3, float>},
        {{8, 3, DT::F64},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<3, double, 8>, 3, double>},
        {{9, 2, DT::F32},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<2, float, 9>, 2, float>},
        {{9, 2, DT::F64},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<2, double, 9>, 2, double>},
        {{9, 3, DT::F32},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<3, float, 9>, 3, float>},
        {{9, 3, DT::F64},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<3, double, 9>, 3, double>},
        {{10, 2, DT::F32},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<2, float, 10>, 2, float>},
        {{10, 2, DT::F64},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<2, double, 10>, 2, double>},
        {{10, 3, DT::F32},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<3, float, 10>, 3, float>},
        {{10, 3, DT::F64},
            &NeighbourReduceDispatchWrapper<PolynomialKDE<3, double, 10>, 3, double>},
        {{11, 2, DT::F32},
            &NeighbourReduceDispatchWrapper<GaussianKDE<2, float, 0>, 2, float>},
        {{11, 2, DT::F64},
            &NeighbourReduceDispatchWrapper<GaussianKDE<2, double, 0>, 2, double>},
        {{11, 3, DT::F32},
            &NeighbourReduceDispatchWrapper<GaussianKDE<3, float, 0>, 3, float>},
        {{11, 3, DT::F64},
            &NeighbourReduceDispatchWrapper<GaussianKDE<3, double, 0>, 3, double>},
        {{12, 2, DT::F32},
            &NeighbourReduceDispatchWrapper<GaussianKDE<2, float, 1>, 2, float>},
        {{12, 2, DT::F64},
            &NeighbourReduceDispatchWrapper<GaussianKDE<2, double, 1>, 2, double>},
        {{12, 3, DT::F32},
            &NeighbourReduceDispatchWrapper<GaussianKDE<3, float, 1>, 3, float>},
        {{12, 3, DT::F64},
            &NeighbourReduceDispatchWrapper<GaussianKDE<3, double, 1>, 3, double>},
        {{13, 2, DT::F32},
            &NeighbourReduceDispatchWrapper<GaussianKDE<2, float, 2>, 2, float>},
        {{13, 2, DT::F64},
            &NeighbourReduceDispatchWrapper<GaussianKDE<2, double, 2>, 2, double>},
        {{13, 3, DT::F32},
            &NeighbourReduceDispatchWrapper<GaussianKDE<3, float, 2>, 3, float>},
        {{13, 3, DT::F64},
            &NeighbourReduceDispatchWrapper<GaussianKDE<3, double, 2>, 3, double>},
        {{14, 2, DT::F32},
            &NeighbourReduceDispatchWrapper<GaussianKDE<2, float, 3>, 2, float>},
        {{14, 2, DT::F64},
            &NeighbourReduceDispatchWrapper<GaussianKDE<2, double, 3>, 2, double>},
        {{14, 3, DT::F32},
            &NeighbourReduceDispatchWrapper<GaussianKDE<3, float, 3>, 3, float>},
        {{14, 3, DT::F64},
            &NeighbourReduceDispatchWrapper<GaussianKDE<3, double, 3>, 3, double>},
        {{15, 2, DT::F32},
            &NeighbourReduceDispatchWrapper<GaussianKDE<2, float, 4>, 2, float>},
        {{15, 2, DT::F64},
            &NeighbourReduceDispatchWrapper<GaussianKDE<2, double, 4>, 2, double>},
        {{15, 3, DT::F32},
            &NeighbourReduceDispatchWrapper<GaussianKDE<3, float, 4>, 3, float>},
        {{15, 3, DT::F64},
            &NeighbourReduceDispatchWrapper<GaussianKDE<3, double, 4>, 3, double>},
        {{16, 2, DT::F32},
            &NeighbourReduceDispatchWrapper<GaussianKDE<2, float, 5>, 2, float>},
        {{16, 2, DT::F64},
            &NeighbourReduceDispatchWrapper<GaussianKDE<2, double, 5>, 2, double>},
        {{16, 3, DT::F32},
            &NeighbourReduceDispatchWrapper<GaussianKDE<3, float, 5>, 3, float>},
        {{16, 3, DT::F64},
            &NeighbourReduceDispatchWrapper<GaussianKDE<3, double, 5>, 3, double>},
        {{17, 2, DT::F32},
            &NeighbourReduceDispatchWrapper<GaussianKDE<2, float, 6>, 2, float>},
        {{17, 2, DT::F64},
            &NeighbourReduceDispatchWrapper<GaussianKDE<2, double, 6>, 2, double>},
        {{17, 3, DT::F32},
            &NeighbourReduceDispatchWrapper<GaussianKDE<3, float, 6>, 3, float>},
        {{17, 3, DT::F64},
            &NeighbourReduceDispatchWrapper<GaussianKDE<3, double, 6>, 3, double>},
        {{18, 2, DT::F32},
            &NeighbourReduceDispatchWrapper<GaussianKDE<2, float, 7>, 2, float>},
        {{18, 2, DT::F64},
            &NeighbourReduceDispatchWrapper<GaussianKDE<2, double, 7>, 2, double>},
        {{18, 3, DT::F32},
            &NeighbourReduceDispatchWrapper<GaussianKDE<3, float, 7>, 3, float>},
        {{18, 3, DT::F64},
            &NeighbourReduceDispatchWrapper<GaussianKDE<3, double, 7>, 3, double>},
        {{19, 2, DT::F32},
            &NeighbourReduceDispatchWrapper<GaussianKDE<2, float, 8>, 2, float>},
        {{19, 2, DT::F64},
            &NeighbourReduceDispatchWrapper<GaussianKDE<2, double, 8>, 2, double>},
        {{19, 3, DT::F32},
            &NeighbourReduceDispatchWrapper<GaussianKDE<3, float, 8>, 3, float>},
        {{19, 3, DT::F64},
            &NeighbourReduceDispatchWrapper<GaussianKDE<3, double, 8>, 3, double>},
        {{20, 2, DT::F32},
            &NeighbourReduceDispatchWrapper<GaussianKDE<2, float, 9>, 2, float>},
        {{20, 2, DT::F64},
            &NeighbourReduceDispatchWrapper<GaussianKDE<2, double, 9>, 2, double>},
        {{20, 3, DT::F32},
            &NeighbourReduceDispatchWrapper<GaussianKDE<3, float, 9>, 3, float>},
        {{20, 3, DT::F64},
            &NeighbourReduceDispatchWrapper<GaussianKDE<3, double, 9>, 3, double>},
        {{21, 2, DT::F32},
            &NeighbourReduceDispatchWrapper<GaussianKDE<2, float, 10>, 2, float>},
        {{21, 2, DT::F64},
            &NeighbourReduceDispatchWrapper<GaussianKDE<2, double, 10>, 2, double>},
        {{21, 3, DT::F32},
            &NeighbourReduceDispatchWrapper<GaussianKDE<3, float, 10>, 3, float>},
        {{21, 3, DT::F64},
            &NeighbourReduceDispatchWrapper<GaussianKDE<3, double, 10>, 3, double>}
    };

    const TTuple key = TTuple(Reduction, dim, tvec);

    const auto it = instance_map.find(key);
    if (it == instance_map.end()) {
        return ffi::Error::Internal(
            "\nUnsupported template parameter combination for (Reduction, dim, tvec)"
            " in NeighbourReduceFFIHost -- Only supporting:\n"
            "(PolynomialKDE<2, float, 0>, 2, float), "
            "(PolynomialKDE<2, double, 0>, 2, double), "
            "(PolynomialKDE<3, float, 0>, 3, float), "
            "(PolynomialKDE<3, double, 0>, 3, double), "
            "(PolynomialKDE<2, float, 1>, 2, float), "
            "(PolynomialKDE<2, double, 1>, 2, double), "
            "(PolynomialKDE<3, float, 1>, 3, float), "
            "(PolynomialKDE<3, double, 1>, 3, double), "
            "(PolynomialKDE<2, float, 2>, 2, float), "
            "(PolynomialKDE<2, double, 2>, 2, double), "
            "(PolynomialKDE<3, float, 2>, 3, float), "
            "(PolynomialKDE<3, double, 2>, 3, double), "
            "(PolynomialKDE<2, float, 3>, 2, float), "
            "(PolynomialKDE<2, double, 3>, 2, double), "
            "(PolynomialKDE<3, float, 3>, 3, float), "
            "(PolynomialKDE<3, double, 3>, 3, double), "
            "(PolynomialKDE<2, float, 4>, 2, float), "
            "(PolynomialKDE<2, double, 4>, 2, double), "
            "(PolynomialKDE<3, float, 4>, 3, float), "
            "(PolynomialKDE<3, double, 4>, 3, double), "
            "(PolynomialKDE<2, float, 5>, 2, float), "
            "(PolynomialKDE<2, double, 5>, 2, double), "
            "(PolynomialKDE<3, float, 5>, 3, float), "
            "(PolynomialKDE<3, double, 5>, 3, double), "
            "(PolynomialKDE<2, float, 6>, 2, float), "
            "(PolynomialKDE<2, double, 6>, 2, double), "
            "(PolynomialKDE<3, float, 6>, 3, float), "
            "(PolynomialKDE<3, double, 6>, 3, double), "
            "(PolynomialKDE<2, float, 7>, 2, float), "
            "(PolynomialKDE<2, double, 7>, 2, double), "
            "(PolynomialKDE<3, float, 7>, 3, float), "
            "(PolynomialKDE<3, double, 7>, 3, double), "
            "(PolynomialKDE<2, float, 8>, 2, float), "
            "(PolynomialKDE<2, double, 8>, 2, double), "
            "(PolynomialKDE<3, float, 8>, 3, float), "
            "(PolynomialKDE<3, double, 8>, 3, double), "
            "(PolynomialKDE<2, float, 9>, 2, float), "
            "(PolynomialKDE<2, double, 9>, 2, double), "
            "(PolynomialKDE<3, float, 9>, 3, float), "
            "(PolynomialKDE<3, double, 9>, 3, double), "
            "(PolynomialKDE<2, float, 10>, 2, float), "
            "(PolynomialKDE<2, double, 10>, 2, double), "
            "(PolynomialKDE<3, float, 10>, 3, float), "
            "(PolynomialKDE<3, double, 10>, 3, double), "
            "(GaussianKDE<2, float, 0>, 2, float), "
            "(GaussianKDE<2, double, 0>, 2, double), "
            "(GaussianKDE<3, float, 0>, 3, float), "
            "(GaussianKDE<3, double, 0>, 3, double), "
            "(GaussianKDE<2, float, 1>, 2, float), "
            "(GaussianKDE<2, double, 1>, 2, double), "
            "(GaussianKDE<3, float, 1>, 3, float), "
            "(GaussianKDE<3, double, 1>, 3, double), "
            "(GaussianKDE<2, float, 2>, 2, float), "
            "(GaussianKDE<2, double, 2>, 2, double), "
            "(GaussianKDE<3, float, 2>, 3, float), "
            "(GaussianKDE<3, double, 2>, 3, double), "
            "(GaussianKDE<2, float, 3>, 2, float), "
            "(GaussianKDE<2, double, 3>, 2, double), "
            "(GaussianKDE<3, float, 3>, 3, float), "
            "(GaussianKDE<3, double, 3>, 3, double), "
            "(GaussianKDE<2, float, 4>, 2, float), "
            "(GaussianKDE<2, double, 4>, 2, double), "
            "(GaussianKDE<3, float, 4>, 3, float), "
            "(GaussianKDE<3, double, 4>, 3, double), "
            "(GaussianKDE<2, float, 5>, 2, float), "
            "(GaussianKDE<2, double, 5>, 2, double), "
            "(GaussianKDE<3, float, 5>, 3, float), "
            "(GaussianKDE<3, double, 5>, 3, double), "
            "(GaussianKDE<2, float, 6>, 2, float), "
            "(GaussianKDE<2, double, 6>, 2, double), "
            "(GaussianKDE<3, float, 6>, 3, float), "
            "(GaussianKDE<3, double, 6>, 3, double), "
            "(GaussianKDE<2, float, 7>, 2, float), "
            "(GaussianKDE<2, double, 7>, 2, double), "
            "(GaussianKDE<3, float, 7>, 3, float), "
            "(GaussianKDE<3, double, 7>, 3, double), "
            "(GaussianKDE<2, float, 8>, 2, float), "
            "(GaussianKDE<2, double, 8>, 2, double), "
            "(GaussianKDE<3, float, 8>, 3, float), "
            "(GaussianKDE<3, double, 8>, 3, double), "
            "(GaussianKDE<2, float, 9>, 2, float), "
            "(GaussianKDE<2, double, 9>, 2, double), "
            "(GaussianKDE<3, float, 9>, 3, float), "
            "(GaussianKDE<3, double, 9>, 3, double), "
            "(GaussianKDE<2, float, 10>, 2, float), "
            "(GaussianKDE<2, double, 10>, 2, double), "
            "(GaussianKDE<3, float, 10>, 3, float), "
            "(GaussianKDE<3, double, 10>, 3, double)"
        );
    }
    NeighbourReduceDispatchFn instance = it->second;

    // Now call our function
    std::string result = instance(
        stream,
        ilist_spl.untyped_data(),
        ilist_isrc.untyped_data(),
        ilist_r2.untyped_data(),
        splT.untyped_data(),
        xT.untyped_data(),
        splQ.untyped_data(),
        xQ.untyped_data(),
        bound_r2.untyped_data(),
        bound_nequal.untyped_data(),
        fields.untyped_data(),
        query_fields.untyped_data(),
        params.untyped_data(),
        source_identity.untyped_data(),
        query_identity.untyped_data(),
        output->untyped_data(),
        boxsize,
        size_leaves_query,
        size_output,
        query_width,
        output_width,
        output_to_source,
        sorted_ilist,
        size_distances,
        size_identity
    );

    // Check if the function returned an error string
    if (!result.empty()) {
        return ffi::Error::Internal(result);
    }

    cudaError_t last_error = cudaGetLastError();
    if (last_error != cudaSuccess) {
        return ffi::Error::Internal(std::string("CUDA error: ") + cudaGetErrorString(last_error));
    }

    return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    NeighbourReduceFFI,
    NeighbourReduceFFIHost,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::AnyBuffer>() /* ilist_spl */
        .Arg<ffi::AnyBuffer>() /* ilist_isrc */
        .Arg<ffi::AnyBuffer>() /* ilist_r2 */
        .Arg<ffi::AnyBuffer>() /* splT */
        .Arg<ffi::AnyBuffer>() /* xT */
        .Arg<ffi::AnyBuffer>() /* splQ */
        .Arg<ffi::AnyBuffer>() /* xQ */
        .Arg<ffi::AnyBuffer>() /* bound_r2 */
        .Arg<ffi::AnyBuffer>() /* bound_nequal */
        .Arg<ffi::AnyBuffer>() /* fields */
        .Arg<ffi::AnyBuffer>() /* query_fields */
        .Arg<ffi::AnyBuffer>() /* params */
        .Arg<ffi::AnyBuffer>() /* source_identity */
        .Arg<ffi::AnyBuffer>() /* query_identity */
        .Ret<ffi::AnyBuffer>() /* output */
        .Attr<float>("boxsize")
        .Attr<bool>("output_to_source")
        .Attr<bool>("sorted_ilist")
        .Attr<int>("specialization"),
    {xla::ffi::Traits::kCmdBufferCompatible}
);

/* ---------------------------------------------------------------------------------------------- */
/*                             FFI call to CUDA kernel: NeighbourReduceVJP                        */
/* ---------------------------------------------------------------------------------------------- */


using NeighbourReduceVJPDispatchFn = std::string (*)(
    cudaStream_t stream,
    const void *ilist_spl,
    const void *ilist_isrc,
    const void *ilist_r2,
    const void *splT,
    const void *xT,
    const void *splQ,
    const void *xQ,
    const void *bound_r2,
    const void *bound_nequal,
    const void *fields,
    const void *query_fields,
    const void *params,
    const void *source_identity,
    const void *query_identity,
    const void *cotangent,
    void *grad_source_pos,
    void *grad_query_pos,
    void *grad_fields,
    void *grad_query_fields,
    void *grad_radius,
    bool radius_gradient,
    float boxsize,
    size_t size_leaves_query,
    size_t size_source,
    size_t size_query,
    size_t source_width,
    size_t query_width,
    size_t output_width,
    bool output_to_source,
    bool sorted_ilist,
    size_t size_distances,
    size_t size_identity
);
template <typename Reduction, int dim, typename tvec>
static std::string NeighbourReduceVJPDispatchWrapper(
    cudaStream_t stream,
    const void *ilist_spl,
    const void *ilist_isrc,
    const void *ilist_r2,
    const void *splT,
    const void *xT,
    const void *splQ,
    const void *xQ,
    const void *bound_r2,
    const void *bound_nequal,
    const void *fields,
    const void *query_fields,
    const void *params,
    const void *source_identity,
    const void *query_identity,
    const void *cotangent,
    void *grad_source_pos,
    void *grad_query_pos,
    void *grad_fields,
    void *grad_query_fields,
    void *grad_radius,
    bool radius_gradient,
    float boxsize,
    size_t size_leaves_query,
    size_t size_source,
    size_t size_query,
    size_t source_width,
    size_t query_width,
    size_t output_width,
    bool output_to_source,
    bool sorted_ilist,
    size_t size_distances,
    size_t size_identity
) {
    return NeighbourReduceVJP<Reduction, dim, tvec>(
        stream,
        reinterpret_cast<const int *>(ilist_spl),
        reinterpret_cast<const int *>(ilist_isrc),
        reinterpret_cast<const float *>(ilist_r2),
        reinterpret_cast<const int *>(splT),
        reinterpret_cast<const Vec<dim,tvec> *>(xT),
        reinterpret_cast<const int *>(splQ),
        reinterpret_cast<const Vec<dim,tvec> *>(xQ),
        reinterpret_cast<const tvec *>(bound_r2),
        reinterpret_cast<const int *>(bound_nequal),
        reinterpret_cast<const tvec *>(fields),
        reinterpret_cast<const tvec *>(query_fields),
        reinterpret_cast<const tvec *>(params),
        reinterpret_cast<const Vec<2,int> *>(source_identity),
        reinterpret_cast<const Vec<2,int> *>(query_identity),
        reinterpret_cast<const tvec *>(cotangent),
        reinterpret_cast<Vec<dim,tvec> *>(grad_source_pos),
        reinterpret_cast<Vec<dim,tvec> *>(grad_query_pos),
        reinterpret_cast<tvec *>(grad_fields),
        reinterpret_cast<tvec *>(grad_query_fields),
        reinterpret_cast<tvec *>(grad_radius),
        radius_gradient,
        boxsize,
        size_leaves_query,
        size_source,
        size_query,
        source_width,
        query_width,
        output_width,
        output_to_source,
        sorted_ilist,
        size_distances,
        size_identity
    );
}

ffi::Error NeighbourReduceVJPFFIHost(
    cudaStream_t stream,
    ffi::AnyBuffer ilist_spl,
    ffi::AnyBuffer ilist_isrc,
    ffi::AnyBuffer ilist_r2,
    ffi::AnyBuffer splT,
    ffi::AnyBuffer xT,
    ffi::AnyBuffer splQ,
    ffi::AnyBuffer xQ,
    ffi::AnyBuffer bound_r2,
    ffi::AnyBuffer bound_nequal,
    ffi::AnyBuffer fields,
    ffi::AnyBuffer query_fields,
    ffi::AnyBuffer params,
    ffi::AnyBuffer source_identity,
    ffi::AnyBuffer query_identity,
    ffi::AnyBuffer cotangent,
    ffi::Result<ffi::AnyBuffer> grad_source_pos,
    ffi::Result<ffi::AnyBuffer> grad_query_pos,
    ffi::Result<ffi::AnyBuffer> grad_fields,
    ffi::Result<ffi::AnyBuffer> grad_query_fields,
    ffi::Result<ffi::AnyBuffer> grad_radius,
    bool radius_gradient,
    float boxsize,
    bool output_to_source,
    bool sorted_ilist,
    int Reduction
) {
    size_t size_leaves_query = splQ.element_count() - 1;
    size_t size_source = xT.dimensions()[0];
    size_t size_query = xQ.dimensions()[0];
    size_t source_width = fields.dimensions()[1];
    size_t query_width = query_fields.dimensions()[1];
    size_t output_width = cotangent.dimensions()[1];
    size_t size_distances = ilist_r2.element_count();
    size_t size_identity = source_identity.element_count();

    int dim = xT.dimensions()[1];
    DT tvec = xT.element_type();

    // We have template parameters, so we need to instantiate all valid templates.
    // We select a function pointer through a map with a stable, type-erased signature.
    using TTuple = std::tuple<int, int, DT>;
    using TFunc = NeighbourReduceVJPDispatchFn;

    static const std::map<TTuple, TFunc> instance_map = {
        {{0, 2, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<2, float, 0>, 2, float>},
        {{0, 2, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<2, double, 0>, 2, double>},
        {{0, 3, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<3, float, 0>, 3, float>},
        {{0, 3, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<3, double, 0>, 3, double>},
        {{1, 2, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<2, float, 1>, 2, float>},
        {{1, 2, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<2, double, 1>, 2, double>},
        {{1, 3, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<3, float, 1>, 3, float>},
        {{1, 3, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<3, double, 1>, 3, double>},
        {{2, 2, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<2, float, 2>, 2, float>},
        {{2, 2, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<2, double, 2>, 2, double>},
        {{2, 3, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<3, float, 2>, 3, float>},
        {{2, 3, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<3, double, 2>, 3, double>},
        {{3, 2, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<2, float, 3>, 2, float>},
        {{3, 2, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<2, double, 3>, 2, double>},
        {{3, 3, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<3, float, 3>, 3, float>},
        {{3, 3, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<3, double, 3>, 3, double>},
        {{4, 2, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<2, float, 4>, 2, float>},
        {{4, 2, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<2, double, 4>, 2, double>},
        {{4, 3, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<3, float, 4>, 3, float>},
        {{4, 3, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<3, double, 4>, 3, double>},
        {{5, 2, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<2, float, 5>, 2, float>},
        {{5, 2, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<2, double, 5>, 2, double>},
        {{5, 3, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<3, float, 5>, 3, float>},
        {{5, 3, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<3, double, 5>, 3, double>},
        {{6, 2, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<2, float, 6>, 2, float>},
        {{6, 2, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<2, double, 6>, 2, double>},
        {{6, 3, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<3, float, 6>, 3, float>},
        {{6, 3, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<3, double, 6>, 3, double>},
        {{7, 2, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<2, float, 7>, 2, float>},
        {{7, 2, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<2, double, 7>, 2, double>},
        {{7, 3, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<3, float, 7>, 3, float>},
        {{7, 3, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<3, double, 7>, 3, double>},
        {{8, 2, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<2, float, 8>, 2, float>},
        {{8, 2, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<2, double, 8>, 2, double>},
        {{8, 3, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<3, float, 8>, 3, float>},
        {{8, 3, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<3, double, 8>, 3, double>},
        {{9, 2, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<2, float, 9>, 2, float>},
        {{9, 2, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<2, double, 9>, 2, double>},
        {{9, 3, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<3, float, 9>, 3, float>},
        {{9, 3, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<3, double, 9>, 3, double>},
        {{10, 2, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<2, float, 10>, 2, float>},
        {{10, 2, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<2, double, 10>, 2, double>},
        {{10, 3, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<3, float, 10>, 3, float>},
        {{10, 3, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<PolynomialKDEVJP<3, double, 10>, 3, double>},
        {{11, 2, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<2, float, 0>, 2, float>},
        {{11, 2, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<2, double, 0>, 2, double>},
        {{11, 3, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<3, float, 0>, 3, float>},
        {{11, 3, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<3, double, 0>, 3, double>},
        {{12, 2, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<2, float, 1>, 2, float>},
        {{12, 2, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<2, double, 1>, 2, double>},
        {{12, 3, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<3, float, 1>, 3, float>},
        {{12, 3, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<3, double, 1>, 3, double>},
        {{13, 2, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<2, float, 2>, 2, float>},
        {{13, 2, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<2, double, 2>, 2, double>},
        {{13, 3, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<3, float, 2>, 3, float>},
        {{13, 3, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<3, double, 2>, 3, double>},
        {{14, 2, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<2, float, 3>, 2, float>},
        {{14, 2, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<2, double, 3>, 2, double>},
        {{14, 3, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<3, float, 3>, 3, float>},
        {{14, 3, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<3, double, 3>, 3, double>},
        {{15, 2, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<2, float, 4>, 2, float>},
        {{15, 2, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<2, double, 4>, 2, double>},
        {{15, 3, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<3, float, 4>, 3, float>},
        {{15, 3, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<3, double, 4>, 3, double>},
        {{16, 2, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<2, float, 5>, 2, float>},
        {{16, 2, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<2, double, 5>, 2, double>},
        {{16, 3, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<3, float, 5>, 3, float>},
        {{16, 3, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<3, double, 5>, 3, double>},
        {{17, 2, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<2, float, 6>, 2, float>},
        {{17, 2, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<2, double, 6>, 2, double>},
        {{17, 3, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<3, float, 6>, 3, float>},
        {{17, 3, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<3, double, 6>, 3, double>},
        {{18, 2, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<2, float, 7>, 2, float>},
        {{18, 2, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<2, double, 7>, 2, double>},
        {{18, 3, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<3, float, 7>, 3, float>},
        {{18, 3, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<3, double, 7>, 3, double>},
        {{19, 2, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<2, float, 8>, 2, float>},
        {{19, 2, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<2, double, 8>, 2, double>},
        {{19, 3, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<3, float, 8>, 3, float>},
        {{19, 3, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<3, double, 8>, 3, double>},
        {{20, 2, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<2, float, 9>, 2, float>},
        {{20, 2, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<2, double, 9>, 2, double>},
        {{20, 3, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<3, float, 9>, 3, float>},
        {{20, 3, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<3, double, 9>, 3, double>},
        {{21, 2, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<2, float, 10>, 2, float>},
        {{21, 2, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<2, double, 10>, 2, double>},
        {{21, 3, DT::F32},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<3, float, 10>, 3, float>},
        {{21, 3, DT::F64},
            &NeighbourReduceVJPDispatchWrapper<GaussianKDEVJP<3, double, 10>, 3, double>}
    };

    const TTuple key = TTuple(Reduction, dim, tvec);

    const auto it = instance_map.find(key);
    if (it == instance_map.end()) {
        return ffi::Error::Internal(
            "\nUnsupported template parameter combination for (Reduction, dim, tvec)"
            " in NeighbourReduceVJPFFIHost -- Only supporting:\n"
            "(PolynomialKDEVJP<2, float, 0>, 2, float), "
            "(PolynomialKDEVJP<2, double, 0>, 2, double), "
            "(PolynomialKDEVJP<3, float, 0>, 3, float), "
            "(PolynomialKDEVJP<3, double, 0>, 3, double), "
            "(PolynomialKDEVJP<2, float, 1>, 2, float), "
            "(PolynomialKDEVJP<2, double, 1>, 2, double), "
            "(PolynomialKDEVJP<3, float, 1>, 3, float), "
            "(PolynomialKDEVJP<3, double, 1>, 3, double), "
            "(PolynomialKDEVJP<2, float, 2>, 2, float), "
            "(PolynomialKDEVJP<2, double, 2>, 2, double), "
            "(PolynomialKDEVJP<3, float, 2>, 3, float), "
            "(PolynomialKDEVJP<3, double, 2>, 3, double), "
            "(PolynomialKDEVJP<2, float, 3>, 2, float), "
            "(PolynomialKDEVJP<2, double, 3>, 2, double), "
            "(PolynomialKDEVJP<3, float, 3>, 3, float), "
            "(PolynomialKDEVJP<3, double, 3>, 3, double), "
            "(PolynomialKDEVJP<2, float, 4>, 2, float), "
            "(PolynomialKDEVJP<2, double, 4>, 2, double), "
            "(PolynomialKDEVJP<3, float, 4>, 3, float), "
            "(PolynomialKDEVJP<3, double, 4>, 3, double), "
            "(PolynomialKDEVJP<2, float, 5>, 2, float), "
            "(PolynomialKDEVJP<2, double, 5>, 2, double), "
            "(PolynomialKDEVJP<3, float, 5>, 3, float), "
            "(PolynomialKDEVJP<3, double, 5>, 3, double), "
            "(PolynomialKDEVJP<2, float, 6>, 2, float), "
            "(PolynomialKDEVJP<2, double, 6>, 2, double), "
            "(PolynomialKDEVJP<3, float, 6>, 3, float), "
            "(PolynomialKDEVJP<3, double, 6>, 3, double), "
            "(PolynomialKDEVJP<2, float, 7>, 2, float), "
            "(PolynomialKDEVJP<2, double, 7>, 2, double), "
            "(PolynomialKDEVJP<3, float, 7>, 3, float), "
            "(PolynomialKDEVJP<3, double, 7>, 3, double), "
            "(PolynomialKDEVJP<2, float, 8>, 2, float), "
            "(PolynomialKDEVJP<2, double, 8>, 2, double), "
            "(PolynomialKDEVJP<3, float, 8>, 3, float), "
            "(PolynomialKDEVJP<3, double, 8>, 3, double), "
            "(PolynomialKDEVJP<2, float, 9>, 2, float), "
            "(PolynomialKDEVJP<2, double, 9>, 2, double), "
            "(PolynomialKDEVJP<3, float, 9>, 3, float), "
            "(PolynomialKDEVJP<3, double, 9>, 3, double), "
            "(PolynomialKDEVJP<2, float, 10>, 2, float), "
            "(PolynomialKDEVJP<2, double, 10>, 2, double), "
            "(PolynomialKDEVJP<3, float, 10>, 3, float), "
            "(PolynomialKDEVJP<3, double, 10>, 3, double), "
            "(GaussianKDEVJP<2, float, 0>, 2, float), "
            "(GaussianKDEVJP<2, double, 0>, 2, double), "
            "(GaussianKDEVJP<3, float, 0>, 3, float), "
            "(GaussianKDEVJP<3, double, 0>, 3, double), "
            "(GaussianKDEVJP<2, float, 1>, 2, float), "
            "(GaussianKDEVJP<2, double, 1>, 2, double), "
            "(GaussianKDEVJP<3, float, 1>, 3, float), "
            "(GaussianKDEVJP<3, double, 1>, 3, double), "
            "(GaussianKDEVJP<2, float, 2>, 2, float), "
            "(GaussianKDEVJP<2, double, 2>, 2, double), "
            "(GaussianKDEVJP<3, float, 2>, 3, float), "
            "(GaussianKDEVJP<3, double, 2>, 3, double), "
            "(GaussianKDEVJP<2, float, 3>, 2, float), "
            "(GaussianKDEVJP<2, double, 3>, 2, double), "
            "(GaussianKDEVJP<3, float, 3>, 3, float), "
            "(GaussianKDEVJP<3, double, 3>, 3, double), "
            "(GaussianKDEVJP<2, float, 4>, 2, float), "
            "(GaussianKDEVJP<2, double, 4>, 2, double), "
            "(GaussianKDEVJP<3, float, 4>, 3, float), "
            "(GaussianKDEVJP<3, double, 4>, 3, double), "
            "(GaussianKDEVJP<2, float, 5>, 2, float), "
            "(GaussianKDEVJP<2, double, 5>, 2, double), "
            "(GaussianKDEVJP<3, float, 5>, 3, float), "
            "(GaussianKDEVJP<3, double, 5>, 3, double), "
            "(GaussianKDEVJP<2, float, 6>, 2, float), "
            "(GaussianKDEVJP<2, double, 6>, 2, double), "
            "(GaussianKDEVJP<3, float, 6>, 3, float), "
            "(GaussianKDEVJP<3, double, 6>, 3, double), "
            "(GaussianKDEVJP<2, float, 7>, 2, float), "
            "(GaussianKDEVJP<2, double, 7>, 2, double), "
            "(GaussianKDEVJP<3, float, 7>, 3, float), "
            "(GaussianKDEVJP<3, double, 7>, 3, double), "
            "(GaussianKDEVJP<2, float, 8>, 2, float), "
            "(GaussianKDEVJP<2, double, 8>, 2, double), "
            "(GaussianKDEVJP<3, float, 8>, 3, float), "
            "(GaussianKDEVJP<3, double, 8>, 3, double), "
            "(GaussianKDEVJP<2, float, 9>, 2, float), "
            "(GaussianKDEVJP<2, double, 9>, 2, double), "
            "(GaussianKDEVJP<3, float, 9>, 3, float), "
            "(GaussianKDEVJP<3, double, 9>, 3, double), "
            "(GaussianKDEVJP<2, float, 10>, 2, float), "
            "(GaussianKDEVJP<2, double, 10>, 2, double), "
            "(GaussianKDEVJP<3, float, 10>, 3, float), "
            "(GaussianKDEVJP<3, double, 10>, 3, double)"
        );
    }
    NeighbourReduceVJPDispatchFn instance = it->second;

    // Now call our function
    std::string result = instance(
        stream,
        ilist_spl.untyped_data(),
        ilist_isrc.untyped_data(),
        ilist_r2.untyped_data(),
        splT.untyped_data(),
        xT.untyped_data(),
        splQ.untyped_data(),
        xQ.untyped_data(),
        bound_r2.untyped_data(),
        bound_nequal.untyped_data(),
        fields.untyped_data(),
        query_fields.untyped_data(),
        params.untyped_data(),
        source_identity.untyped_data(),
        query_identity.untyped_data(),
        cotangent.untyped_data(),
        grad_source_pos->untyped_data(),
        grad_query_pos->untyped_data(),
        grad_fields->untyped_data(),
        grad_query_fields->untyped_data(),
        grad_radius->untyped_data(),
        radius_gradient,
        boxsize,
        size_leaves_query,
        size_source,
        size_query,
        source_width,
        query_width,
        output_width,
        output_to_source,
        sorted_ilist,
        size_distances,
        size_identity
    );

    // Check if the function returned an error string
    if (!result.empty()) {
        return ffi::Error::Internal(result);
    }

    cudaError_t last_error = cudaGetLastError();
    if (last_error != cudaSuccess) {
        return ffi::Error::Internal(std::string("CUDA error: ") + cudaGetErrorString(last_error));
    }

    return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    NeighbourReduceVJPFFI,
    NeighbourReduceVJPFFIHost,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::AnyBuffer>() /* ilist_spl */
        .Arg<ffi::AnyBuffer>() /* ilist_isrc */
        .Arg<ffi::AnyBuffer>() /* ilist_r2 */
        .Arg<ffi::AnyBuffer>() /* splT */
        .Arg<ffi::AnyBuffer>() /* xT */
        .Arg<ffi::AnyBuffer>() /* splQ */
        .Arg<ffi::AnyBuffer>() /* xQ */
        .Arg<ffi::AnyBuffer>() /* bound_r2 */
        .Arg<ffi::AnyBuffer>() /* bound_nequal */
        .Arg<ffi::AnyBuffer>() /* fields */
        .Arg<ffi::AnyBuffer>() /* query_fields */
        .Arg<ffi::AnyBuffer>() /* params */
        .Arg<ffi::AnyBuffer>() /* source_identity */
        .Arg<ffi::AnyBuffer>() /* query_identity */
        .Arg<ffi::AnyBuffer>() /* cotangent */
        .Ret<ffi::AnyBuffer>() /* grad_source_pos */
        .Ret<ffi::AnyBuffer>() /* grad_query_pos */
        .Ret<ffi::AnyBuffer>() /* grad_fields */
        .Ret<ffi::AnyBuffer>() /* grad_query_fields */
        .Ret<ffi::AnyBuffer>() /* grad_radius */
        .Attr<bool>("radius_gradient")
        .Attr<float>("boxsize")
        .Attr<bool>("output_to_source")
        .Attr<bool>("sorted_ilist")
        .Attr<int>("specialization"),
    {xla::ffi::Traits::kCmdBufferCompatible}
);

/* ---------------------------------------------------------------------------------------------- */
/*                             FFI call to CUDA kernel: BallNodeRadius                            */
/* ---------------------------------------------------------------------------------------------- */



ffi::Error BallNodeRadiusFFIHost(
    cudaStream_t stream,
    ffi::AnyBuffer radius,
    ffi::AnyBuffer splits,
    ffi::Result<ffi::AnyBuffer> node_radius,
    size_t block_size
) {
    int size_nodes = node_radius->element_count();

    DT tvec = radius.element_type();
    dim3 blockDim(block_size);
    dim3 gridDim(div_ceil(size_nodes, block_size / 32));
    size_t smem = 0;

    // Build a bundled argument list for cudaLaunchKernel
    void* radius_arg = radius.untyped_data();
    void* splits_arg = splits.untyped_data();
    void* node_radius_arg = node_radius->untyped_data();
    void* args[] = {
        &radius_arg,
        &splits_arg,
        &node_radius_arg,
        &size_nodes
    };

    // We have template parameters, so we need to instantiate all valid templates.
    // We select a function pointer through a map with a stable, type-erased signature.
    using TTuple = std::tuple<DT>;
    using TFunc = const void*;

    static const std::map<TTuple, TFunc> instance_map = {
        {{DT::F32},
            reinterpret_cast<TFunc>(&BallNodeRadius<float>)},
        {{DT::F64},
            reinterpret_cast<TFunc>(&BallNodeRadius<double>)}
    };

    const TTuple key = TTuple(tvec);

    const auto it = instance_map.find(key);
    if (it == instance_map.end()) {
        return ffi::Error::Internal(
            "\nUnsupported template parameter combination for (tvec)"
            " in BallNodeRadiusFFIHost -- Only supporting:\n"
            "(float), "
            "(double)"
        );
    }
    const void* instance = it->second;

    cudaLaunchKernel(
        instance,
        gridDim,
        blockDim,
        args,
        smem,
        stream
    );

    cudaError_t last_error = cudaGetLastError();
    if (last_error != cudaSuccess) {
        return ffi::Error::Internal(std::string("CUDA error: ") + cudaGetErrorString(last_error));
    }

    return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    BallNodeRadiusFFI,
    BallNodeRadiusFFIHost,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::AnyBuffer>() /* radius */
        .Arg<ffi::AnyBuffer>() /* splits */
        .Ret<ffi::AnyBuffer>() /* node_radius */
        .Attr<size_t>("block_size"),
    {xla::ffi::Traits::kCmdBufferCompatible}
);

/* ---------------------------------------------------------------------------------------------- */
/*                             FFI call to CUDA kernel: QueryBall                                 */
/* ---------------------------------------------------------------------------------------------- */


using QueryBallDispatchFn = std::string (*)(
    cudaStream_t stream,
    const void *ilist_spl,
    const void *ilist_isrc,
    const void *splT,
    const void *xT,
    const void *source_ids,
    const void *splQ,
    const void *xQ,
    const void *radius,
    const void *offsets,
    void *counts,
    void *indices,
    int size_query,
    int size_leaves_query,
    int capacity,
    bool fill,
    float boxsize
);
template <int dim, typename tvec>
static std::string QueryBallDispatchWrapper(
    cudaStream_t stream,
    const void *ilist_spl,
    const void *ilist_isrc,
    const void *splT,
    const void *xT,
    const void *source_ids,
    const void *splQ,
    const void *xQ,
    const void *radius,
    const void *offsets,
    void *counts,
    void *indices,
    int size_query,
    int size_leaves_query,
    int capacity,
    bool fill,
    float boxsize
) {
    return QueryBall<dim, tvec>(
        stream,
        reinterpret_cast<const int *>(ilist_spl),
        reinterpret_cast<const int *>(ilist_isrc),
        reinterpret_cast<const int *>(splT),
        reinterpret_cast<const Vec<dim,tvec> *>(xT),
        reinterpret_cast<const int *>(source_ids),
        reinterpret_cast<const int *>(splQ),
        reinterpret_cast<const Vec<dim,tvec> *>(xQ),
        reinterpret_cast<const tvec *>(radius),
        reinterpret_cast<const int *>(offsets),
        reinterpret_cast<int *>(counts),
        reinterpret_cast<int *>(indices),
        size_query,
        size_leaves_query,
        capacity,
        fill,
        boxsize
    );
}

ffi::Error QueryBallFFIHost(
    cudaStream_t stream,
    ffi::AnyBuffer ilist_spl,
    ffi::AnyBuffer ilist_isrc,
    ffi::AnyBuffer splT,
    ffi::AnyBuffer xT,
    ffi::AnyBuffer source_ids,
    ffi::AnyBuffer splQ,
    ffi::AnyBuffer xQ,
    ffi::AnyBuffer radius,
    ffi::AnyBuffer offsets,
    ffi::Result<ffi::AnyBuffer> counts,
    ffi::Result<ffi::AnyBuffer> indices,
    bool fill,
    float boxsize
) {
    int size_query = xQ.dimensions()[0];
    int size_leaves_query = splQ.element_count() - 1;
    int capacity = indices->element_count();

    int dim = xT.dimensions()[1];
    DT tvec = xT.element_type();

    // We have template parameters, so we need to instantiate all valid templates.
    // We select a function pointer through a map with a stable, type-erased signature.
    using TTuple = std::tuple<int, DT>;
    using TFunc = QueryBallDispatchFn;

    static const std::map<TTuple, TFunc> instance_map = {
        {{2, DT::F32},
            &QueryBallDispatchWrapper<2, float>},
        {{2, DT::F64},
            &QueryBallDispatchWrapper<2, double>},
        {{3, DT::F32},
            &QueryBallDispatchWrapper<3, float>},
        {{3, DT::F64},
            &QueryBallDispatchWrapper<3, double>},
        {{4, DT::F32},
            &QueryBallDispatchWrapper<4, float>},
        {{4, DT::F64},
            &QueryBallDispatchWrapper<4, double>},
        {{5, DT::F32},
            &QueryBallDispatchWrapper<5, float>},
        {{5, DT::F64},
            &QueryBallDispatchWrapper<5, double>},
        {{6, DT::F32},
            &QueryBallDispatchWrapper<6, float>},
        {{6, DT::F64},
            &QueryBallDispatchWrapper<6, double>},
        {{7, DT::F32},
            &QueryBallDispatchWrapper<7, float>},
        {{7, DT::F64},
            &QueryBallDispatchWrapper<7, double>},
        {{8, DT::F32},
            &QueryBallDispatchWrapper<8, float>},
        {{8, DT::F64},
            &QueryBallDispatchWrapper<8, double>},
        {{9, DT::F32},
            &QueryBallDispatchWrapper<9, float>},
        {{9, DT::F64},
            &QueryBallDispatchWrapper<9, double>},
        {{10, DT::F32},
            &QueryBallDispatchWrapper<10, float>},
        {{10, DT::F64},
            &QueryBallDispatchWrapper<10, double>}
    };

    const TTuple key = TTuple(dim, tvec);

    const auto it = instance_map.find(key);
    if (it == instance_map.end()) {
        return ffi::Error::Internal(
            "\nUnsupported template parameter combination for (dim, tvec)"
            " in QueryBallFFIHost -- Only supporting:\n"
            "(2, float), "
            "(2, double), "
            "(3, float), "
            "(3, double), "
            "(4, float), "
            "(4, double), "
            "(5, float), "
            "(5, double), "
            "(6, float), "
            "(6, double), "
            "(7, float), "
            "(7, double), "
            "(8, float), "
            "(8, double), "
            "(9, float), "
            "(9, double), "
            "(10, float), "
            "(10, double)"
        );
    }
    QueryBallDispatchFn instance = it->second;

    // Now call our function
    std::string result = instance(
        stream,
        ilist_spl.untyped_data(),
        ilist_isrc.untyped_data(),
        splT.untyped_data(),
        xT.untyped_data(),
        source_ids.untyped_data(),
        splQ.untyped_data(),
        xQ.untyped_data(),
        radius.untyped_data(),
        offsets.untyped_data(),
        counts->untyped_data(),
        indices->untyped_data(),
        size_query,
        size_leaves_query,
        capacity,
        fill,
        boxsize
    );

    // Check if the function returned an error string
    if (!result.empty()) {
        return ffi::Error::Internal(result);
    }

    cudaError_t last_error = cudaGetLastError();
    if (last_error != cudaSuccess) {
        return ffi::Error::Internal(std::string("CUDA error: ") + cudaGetErrorString(last_error));
    }

    return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    QueryBallFFI,
    QueryBallFFIHost,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::AnyBuffer>() /* ilist_spl */
        .Arg<ffi::AnyBuffer>() /* ilist_isrc */
        .Arg<ffi::AnyBuffer>() /* splT */
        .Arg<ffi::AnyBuffer>() /* xT */
        .Arg<ffi::AnyBuffer>() /* source_ids */
        .Arg<ffi::AnyBuffer>() /* splQ */
        .Arg<ffi::AnyBuffer>() /* xQ */
        .Arg<ffi::AnyBuffer>() /* radius */
        .Arg<ffi::AnyBuffer>() /* offsets */
        .Ret<ffi::AnyBuffer>() /* counts */
        .Ret<ffi::AnyBuffer>() /* indices */
        .Attr<bool>("fill")
        .Attr<float>("boxsize"),
    {xla::ffi::Traits::kCmdBufferCompatible}
);

/* ---------------------------------------------------------------------------------------------- */
/*                             FFI call to CUDA kernel: KnnNode2NodeCount                         */
/* ---------------------------------------------------------------------------------------------- */


using KnnNode2NodeCountDispatchFn = std::string (*)(
    cudaStream_t stream,
    const void *parent_ilist_spl,
    const void *parent_ilist_ioth,
    const void *parent_ilist_r2,
    const void *parent_spl,
    const void *nodes,
    const void *nodes_npart,
    void *node_rmax2,
    void *node_ilist_count,
    int k,
    size_t blocksize_fill,
    float boxsize,
    bool sort_ilist,
    int size_parents,
    int size_nodes
);
template <int dim, typename tvec>
static std::string KnnNode2NodeCountDispatchWrapper(
    cudaStream_t stream,
    const void *parent_ilist_spl,
    const void *parent_ilist_ioth,
    const void *parent_ilist_r2,
    const void *parent_spl,
    const void *nodes,
    const void *nodes_npart,
    void *node_rmax2,
    void *node_ilist_count,
    int k,
    size_t blocksize_fill,
    float boxsize,
    bool sort_ilist,
    int size_parents,
    int size_nodes
) {
    return KnnNode2NodeCount<dim, tvec>(
        stream,
        reinterpret_cast<const int32_t *>(parent_ilist_spl),
        reinterpret_cast<const int32_t *>(parent_ilist_ioth),
        reinterpret_cast<const float *>(parent_ilist_r2),
        reinterpret_cast<const int32_t *>(parent_spl),
        reinterpret_cast<const Bounds<dim,tvec> *>(nodes),
        reinterpret_cast<const int32_t *>(nodes_npart),
        reinterpret_cast<float *>(node_rmax2),
        reinterpret_cast<int32_t *>(node_ilist_count),
        k,
        blocksize_fill,
        boxsize,
        sort_ilist,
        size_parents,
        size_nodes
    );
}

ffi::Error KnnNode2NodeCountFFIHost(
    cudaStream_t stream,
    ffi::AnyBuffer parent_ilist_spl,
    ffi::AnyBuffer parent_ilist_ioth,
    ffi::AnyBuffer parent_ilist_r2,
    ffi::AnyBuffer parent_spl,
    ffi::AnyBuffer nodes,
    ffi::AnyBuffer nodes_npart,
    ffi::Result<ffi::AnyBuffer> node_rmax2,
    ffi::Result<ffi::AnyBuffer> node_ilist_count,
    int k,
    size_t blocksize_fill,
    float boxsize,
    bool sort_ilist,
    int dim
) {
    int size_parents = parent_spl.element_count() - 1;
    int size_nodes = nodes_npart.element_count();

    DT tvec = nodes.element_type();

    // We have template parameters, so we need to instantiate all valid templates.
    // We select a function pointer through a map with a stable, type-erased signature.
    using TTuple = std::tuple<int, DT>;
    using TFunc = KnnNode2NodeCountDispatchFn;

    static const std::map<TTuple, TFunc> instance_map = {
        {{2, DT::F32},
            &KnnNode2NodeCountDispatchWrapper<2, float>},
        {{2, DT::F64},
            &KnnNode2NodeCountDispatchWrapper<2, double>},
        {{3, DT::F32},
            &KnnNode2NodeCountDispatchWrapper<3, float>},
        {{3, DT::F64},
            &KnnNode2NodeCountDispatchWrapper<3, double>},
        {{4, DT::F32},
            &KnnNode2NodeCountDispatchWrapper<4, float>},
        {{4, DT::F64},
            &KnnNode2NodeCountDispatchWrapper<4, double>},
        {{5, DT::F32},
            &KnnNode2NodeCountDispatchWrapper<5, float>},
        {{5, DT::F64},
            &KnnNode2NodeCountDispatchWrapper<5, double>},
        {{6, DT::F32},
            &KnnNode2NodeCountDispatchWrapper<6, float>},
        {{6, DT::F64},
            &KnnNode2NodeCountDispatchWrapper<6, double>},
        {{7, DT::F32},
            &KnnNode2NodeCountDispatchWrapper<7, float>},
        {{7, DT::F64},
            &KnnNode2NodeCountDispatchWrapper<7, double>},
        {{8, DT::F32},
            &KnnNode2NodeCountDispatchWrapper<8, float>},
        {{8, DT::F64},
            &KnnNode2NodeCountDispatchWrapper<8, double>},
        {{9, DT::F32},
            &KnnNode2NodeCountDispatchWrapper<9, float>},
        {{9, DT::F64},
            &KnnNode2NodeCountDispatchWrapper<9, double>},
        {{10, DT::F32},
            &KnnNode2NodeCountDispatchWrapper<10, float>},
        {{10, DT::F64},
            &KnnNode2NodeCountDispatchWrapper<10, double>}
    };

    const TTuple key = TTuple(dim, tvec);

    const auto it = instance_map.find(key);
    if (it == instance_map.end()) {
        return ffi::Error::Internal(
            "\nUnsupported template parameter combination for (dim, tvec)"
            " in KnnNode2NodeCountFFIHost -- Only supporting:\n"
            "(2, float), "
            "(2, double), "
            "(3, float), "
            "(3, double), "
            "(4, float), "
            "(4, double), "
            "(5, float), "
            "(5, double), "
            "(6, float), "
            "(6, double), "
            "(7, float), "
            "(7, double), "
            "(8, float), "
            "(8, double), "
            "(9, float), "
            "(9, double), "
            "(10, float), "
            "(10, double)"
        );
    }
    KnnNode2NodeCountDispatchFn instance = it->second;

    // Now call our function
    std::string result = instance(
        stream,
        parent_ilist_spl.untyped_data(),
        parent_ilist_ioth.untyped_data(),
        parent_ilist_r2.untyped_data(),
        parent_spl.untyped_data(),
        nodes.untyped_data(),
        nodes_npart.untyped_data(),
        node_rmax2->untyped_data(),
        node_ilist_count->untyped_data(),
        k,
        blocksize_fill,
        boxsize,
        sort_ilist,
        size_parents,
        size_nodes
    );

    // Check if the function returned an error string
    if (!result.empty()) {
        return ffi::Error::Internal(result);
    }

    cudaError_t last_error = cudaGetLastError();
    if (last_error != cudaSuccess) {
        return ffi::Error::Internal(std::string("CUDA error: ") + cudaGetErrorString(last_error));
    }

    return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KnnNode2NodeCountFFI,
    KnnNode2NodeCountFFIHost,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::AnyBuffer>() /* parent_ilist_spl */
        .Arg<ffi::AnyBuffer>() /* parent_ilist_ioth */
        .Arg<ffi::AnyBuffer>() /* parent_ilist_r2 */
        .Arg<ffi::AnyBuffer>() /* parent_spl */
        .Arg<ffi::AnyBuffer>() /* nodes */
        .Arg<ffi::AnyBuffer>() /* nodes_npart */
        .Ret<ffi::AnyBuffer>() /* node_rmax2 */
        .Ret<ffi::AnyBuffer>() /* node_ilist_count */
        .Attr<int>("k")
        .Attr<size_t>("blocksize_fill")
        .Attr<float>("boxsize")
        .Attr<bool>("sort_ilist")
        .Attr<int>("dim"),
    {xla::ffi::Traits::kCmdBufferCompatible}
);

/* ---------------------------------------------------------------------------------------------- */
/*                             FFI call to CUDA kernel: KnnNode2NodeInsert                        */
/* ---------------------------------------------------------------------------------------------- */


using KnnNode2NodeInsertDispatchFn = std::string (*)(
    cudaStream_t stream,
    const void *parent_ilist_spl,
    const void *parent_ilist_ioth,
    const void *parent_ilist_r2,
    const void *parent_spl,
    const void *nodes,
    const void *node_rmax2,
    const void *node_ilist_spl,
    void *node_ilist_ioth,
    void *node_ilist_r2,
    size_t blocksize_fill,
    size_t blocksize_sort,
    float boxsize,
    bool sort_ilist,
    int size_parents,
    int size_nodes,
    size_t node_ilist_size
);
template <int dim, typename tvec>
static std::string KnnNode2NodeInsertDispatchWrapper(
    cudaStream_t stream,
    const void *parent_ilist_spl,
    const void *parent_ilist_ioth,
    const void *parent_ilist_r2,
    const void *parent_spl,
    const void *nodes,
    const void *node_rmax2,
    const void *node_ilist_spl,
    void *node_ilist_ioth,
    void *node_ilist_r2,
    size_t blocksize_fill,
    size_t blocksize_sort,
    float boxsize,
    bool sort_ilist,
    int size_parents,
    int size_nodes,
    size_t node_ilist_size
) {
    return KnnNode2NodeInsert<dim, tvec>(
        stream,
        reinterpret_cast<const int32_t *>(parent_ilist_spl),
        reinterpret_cast<const int32_t *>(parent_ilist_ioth),
        reinterpret_cast<const float *>(parent_ilist_r2),
        reinterpret_cast<const int32_t *>(parent_spl),
        reinterpret_cast<const Bounds<dim,tvec> *>(nodes),
        reinterpret_cast<const float *>(node_rmax2),
        reinterpret_cast<const int32_t *>(node_ilist_spl),
        reinterpret_cast<int32_t *>(node_ilist_ioth),
        reinterpret_cast<float *>(node_ilist_r2),
        blocksize_fill,
        blocksize_sort,
        boxsize,
        sort_ilist,
        size_parents,
        size_nodes,
        node_ilist_size
    );
}

ffi::Error KnnNode2NodeInsertFFIHost(
    cudaStream_t stream,
    ffi::AnyBuffer parent_ilist_spl,
    ffi::AnyBuffer parent_ilist_ioth,
    ffi::AnyBuffer parent_ilist_r2,
    ffi::AnyBuffer parent_spl,
    ffi::AnyBuffer nodes,
    ffi::AnyBuffer node_rmax2,
    ffi::AnyBuffer node_ilist_spl,
    ffi::Result<ffi::AnyBuffer> node_ilist_ioth,
    ffi::Result<ffi::AnyBuffer> node_ilist_r2,
    size_t blocksize_fill,
    size_t blocksize_sort,
    float boxsize,
    bool sort_ilist,
    int dim
) {
    int size_parents = parent_spl.element_count() - 1;
    int size_nodes = node_rmax2.element_count();
    size_t node_ilist_size = node_ilist_ioth->element_count();

    DT tvec = nodes.element_type();

    // We have template parameters, so we need to instantiate all valid templates.
    // We select a function pointer through a map with a stable, type-erased signature.
    using TTuple = std::tuple<int, DT>;
    using TFunc = KnnNode2NodeInsertDispatchFn;

    static const std::map<TTuple, TFunc> instance_map = {
        {{2, DT::F32},
            &KnnNode2NodeInsertDispatchWrapper<2, float>},
        {{2, DT::F64},
            &KnnNode2NodeInsertDispatchWrapper<2, double>},
        {{3, DT::F32},
            &KnnNode2NodeInsertDispatchWrapper<3, float>},
        {{3, DT::F64},
            &KnnNode2NodeInsertDispatchWrapper<3, double>},
        {{4, DT::F32},
            &KnnNode2NodeInsertDispatchWrapper<4, float>},
        {{4, DT::F64},
            &KnnNode2NodeInsertDispatchWrapper<4, double>},
        {{5, DT::F32},
            &KnnNode2NodeInsertDispatchWrapper<5, float>},
        {{5, DT::F64},
            &KnnNode2NodeInsertDispatchWrapper<5, double>},
        {{6, DT::F32},
            &KnnNode2NodeInsertDispatchWrapper<6, float>},
        {{6, DT::F64},
            &KnnNode2NodeInsertDispatchWrapper<6, double>},
        {{7, DT::F32},
            &KnnNode2NodeInsertDispatchWrapper<7, float>},
        {{7, DT::F64},
            &KnnNode2NodeInsertDispatchWrapper<7, double>},
        {{8, DT::F32},
            &KnnNode2NodeInsertDispatchWrapper<8, float>},
        {{8, DT::F64},
            &KnnNode2NodeInsertDispatchWrapper<8, double>},
        {{9, DT::F32},
            &KnnNode2NodeInsertDispatchWrapper<9, float>},
        {{9, DT::F64},
            &KnnNode2NodeInsertDispatchWrapper<9, double>},
        {{10, DT::F32},
            &KnnNode2NodeInsertDispatchWrapper<10, float>},
        {{10, DT::F64},
            &KnnNode2NodeInsertDispatchWrapper<10, double>}
    };

    const TTuple key = TTuple(dim, tvec);

    const auto it = instance_map.find(key);
    if (it == instance_map.end()) {
        return ffi::Error::Internal(
            "\nUnsupported template parameter combination for (dim, tvec)"
            " in KnnNode2NodeInsertFFIHost -- Only supporting:\n"
            "(2, float), "
            "(2, double), "
            "(3, float), "
            "(3, double), "
            "(4, float), "
            "(4, double), "
            "(5, float), "
            "(5, double), "
            "(6, float), "
            "(6, double), "
            "(7, float), "
            "(7, double), "
            "(8, float), "
            "(8, double), "
            "(9, float), "
            "(9, double), "
            "(10, float), "
            "(10, double)"
        );
    }
    KnnNode2NodeInsertDispatchFn instance = it->second;

    // Now call our function
    std::string result = instance(
        stream,
        parent_ilist_spl.untyped_data(),
        parent_ilist_ioth.untyped_data(),
        parent_ilist_r2.untyped_data(),
        parent_spl.untyped_data(),
        nodes.untyped_data(),
        node_rmax2.untyped_data(),
        node_ilist_spl.untyped_data(),
        node_ilist_ioth->untyped_data(),
        node_ilist_r2->untyped_data(),
        blocksize_fill,
        blocksize_sort,
        boxsize,
        sort_ilist,
        size_parents,
        size_nodes,
        node_ilist_size
    );

    // Check if the function returned an error string
    if (!result.empty()) {
        return ffi::Error::Internal(result);
    }

    cudaError_t last_error = cudaGetLastError();
    if (last_error != cudaSuccess) {
        return ffi::Error::Internal(std::string("CUDA error: ") + cudaGetErrorString(last_error));
    }

    return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    KnnNode2NodeInsertFFI,
    KnnNode2NodeInsertFFIHost,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::AnyBuffer>() /* parent_ilist_spl */
        .Arg<ffi::AnyBuffer>() /* parent_ilist_ioth */
        .Arg<ffi::AnyBuffer>() /* parent_ilist_r2 */
        .Arg<ffi::AnyBuffer>() /* parent_spl */
        .Arg<ffi::AnyBuffer>() /* nodes */
        .Arg<ffi::AnyBuffer>() /* node_rmax2 */
        .Arg<ffi::AnyBuffer>() /* node_ilist_spl */
        .Ret<ffi::AnyBuffer>() /* node_ilist_ioth */
        .Ret<ffi::AnyBuffer>() /* node_ilist_r2 */
        .Attr<size_t>("blocksize_fill")
        .Attr<size_t>("blocksize_sort")
        .Attr<float>("boxsize")
        .Attr<bool>("sort_ilist")
        .Attr<int>("dim"),
    {xla::ffi::Traits::kCmdBufferCompatible}
);

/* ---------------------------------------------------------------------------------------------- */
/*                             FFI call to CUDA kernel: QueryBallNode2NodeCount                   */
/* ---------------------------------------------------------------------------------------------- */


using QueryBallNode2NodeCountDispatchFn = std::string (*)(
    cudaStream_t stream,
    const void *parent_ilist_spl,
    const void *parent_ilist_ioth,
    const void *parent_spl,
    const void *nodes,
    const void *node_radius2,
    void *node_ilist_count,
    float boxsize,
    int size_parents,
    int size_nodes
);
template <int dim, typename tvec>
static std::string QueryBallNode2NodeCountDispatchWrapper(
    cudaStream_t stream,
    const void *parent_ilist_spl,
    const void *parent_ilist_ioth,
    const void *parent_spl,
    const void *nodes,
    const void *node_radius2,
    void *node_ilist_count,
    float boxsize,
    int size_parents,
    int size_nodes
) {
    return QueryBallNode2NodeCount<dim, tvec>(
        stream,
        reinterpret_cast<const int32_t *>(parent_ilist_spl),
        reinterpret_cast<const int32_t *>(parent_ilist_ioth),
        reinterpret_cast<const int32_t *>(parent_spl),
        reinterpret_cast<const Bounds<dim,tvec> *>(nodes),
        reinterpret_cast<const float *>(node_radius2),
        reinterpret_cast<int32_t *>(node_ilist_count),
        boxsize,
        size_parents,
        size_nodes
    );
}

ffi::Error QueryBallNode2NodeCountFFIHost(
    cudaStream_t stream,
    ffi::AnyBuffer parent_ilist_spl,
    ffi::AnyBuffer parent_ilist_ioth,
    ffi::AnyBuffer parent_spl,
    ffi::AnyBuffer nodes,
    ffi::AnyBuffer node_radius2,
    ffi::Result<ffi::AnyBuffer> node_ilist_count,
    float boxsize,
    int dim
) {
    int size_parents = parent_spl.element_count() - 1;
    int size_nodes = node_radius2.element_count();

    DT tvec = nodes.element_type();

    // We have template parameters, so we need to instantiate all valid templates.
    // We select a function pointer through a map with a stable, type-erased signature.
    using TTuple = std::tuple<int, DT>;
    using TFunc = QueryBallNode2NodeCountDispatchFn;

    static const std::map<TTuple, TFunc> instance_map = {
        {{2, DT::F32},
            &QueryBallNode2NodeCountDispatchWrapper<2, float>},
        {{2, DT::F64},
            &QueryBallNode2NodeCountDispatchWrapper<2, double>},
        {{3, DT::F32},
            &QueryBallNode2NodeCountDispatchWrapper<3, float>},
        {{3, DT::F64},
            &QueryBallNode2NodeCountDispatchWrapper<3, double>},
        {{4, DT::F32},
            &QueryBallNode2NodeCountDispatchWrapper<4, float>},
        {{4, DT::F64},
            &QueryBallNode2NodeCountDispatchWrapper<4, double>},
        {{5, DT::F32},
            &QueryBallNode2NodeCountDispatchWrapper<5, float>},
        {{5, DT::F64},
            &QueryBallNode2NodeCountDispatchWrapper<5, double>},
        {{6, DT::F32},
            &QueryBallNode2NodeCountDispatchWrapper<6, float>},
        {{6, DT::F64},
            &QueryBallNode2NodeCountDispatchWrapper<6, double>},
        {{7, DT::F32},
            &QueryBallNode2NodeCountDispatchWrapper<7, float>},
        {{7, DT::F64},
            &QueryBallNode2NodeCountDispatchWrapper<7, double>},
        {{8, DT::F32},
            &QueryBallNode2NodeCountDispatchWrapper<8, float>},
        {{8, DT::F64},
            &QueryBallNode2NodeCountDispatchWrapper<8, double>},
        {{9, DT::F32},
            &QueryBallNode2NodeCountDispatchWrapper<9, float>},
        {{9, DT::F64},
            &QueryBallNode2NodeCountDispatchWrapper<9, double>},
        {{10, DT::F32},
            &QueryBallNode2NodeCountDispatchWrapper<10, float>},
        {{10, DT::F64},
            &QueryBallNode2NodeCountDispatchWrapper<10, double>}
    };

    const TTuple key = TTuple(dim, tvec);

    const auto it = instance_map.find(key);
    if (it == instance_map.end()) {
        return ffi::Error::Internal(
            "\nUnsupported template parameter combination for (dim, tvec)"
            " in QueryBallNode2NodeCountFFIHost -- Only supporting:\n"
            "(2, float), "
            "(2, double), "
            "(3, float), "
            "(3, double), "
            "(4, float), "
            "(4, double), "
            "(5, float), "
            "(5, double), "
            "(6, float), "
            "(6, double), "
            "(7, float), "
            "(7, double), "
            "(8, float), "
            "(8, double), "
            "(9, float), "
            "(9, double), "
            "(10, float), "
            "(10, double)"
        );
    }
    QueryBallNode2NodeCountDispatchFn instance = it->second;

    // Now call our function
    std::string result = instance(
        stream,
        parent_ilist_spl.untyped_data(),
        parent_ilist_ioth.untyped_data(),
        parent_spl.untyped_data(),
        nodes.untyped_data(),
        node_radius2.untyped_data(),
        node_ilist_count->untyped_data(),
        boxsize,
        size_parents,
        size_nodes
    );

    // Check if the function returned an error string
    if (!result.empty()) {
        return ffi::Error::Internal(result);
    }

    cudaError_t last_error = cudaGetLastError();
    if (last_error != cudaSuccess) {
        return ffi::Error::Internal(std::string("CUDA error: ") + cudaGetErrorString(last_error));
    }

    return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    QueryBallNode2NodeCountFFI,
    QueryBallNode2NodeCountFFIHost,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::AnyBuffer>() /* parent_ilist_spl */
        .Arg<ffi::AnyBuffer>() /* parent_ilist_ioth */
        .Arg<ffi::AnyBuffer>() /* parent_spl */
        .Arg<ffi::AnyBuffer>() /* nodes */
        .Arg<ffi::AnyBuffer>() /* node_radius2 */
        .Ret<ffi::AnyBuffer>() /* node_ilist_count */
        .Attr<float>("boxsize")
        .Attr<int>("dim"),
    {xla::ffi::Traits::kCmdBufferCompatible}
);

/* ---------------------------------------------------------------------------------------------- */
/*                             FFI call to CUDA kernel: QueryBallNode2NodeInsert                  */
/* ---------------------------------------------------------------------------------------------- */


using QueryBallNode2NodeInsertDispatchFn = std::string (*)(
    cudaStream_t stream,
    const void *parent_ilist_spl,
    const void *parent_ilist_ioth,
    const void *parent_spl,
    const void *nodes,
    const void *node_radius2,
    const void *node_ilist_spl,
    void *node_ilist_ioth,
    float boxsize,
    int size_parents,
    int size_nodes,
    size_t node_ilist_size
);
template <int dim, typename tvec>
static std::string QueryBallNode2NodeInsertDispatchWrapper(
    cudaStream_t stream,
    const void *parent_ilist_spl,
    const void *parent_ilist_ioth,
    const void *parent_spl,
    const void *nodes,
    const void *node_radius2,
    const void *node_ilist_spl,
    void *node_ilist_ioth,
    float boxsize,
    int size_parents,
    int size_nodes,
    size_t node_ilist_size
) {
    return QueryBallNode2NodeInsert<dim, tvec>(
        stream,
        reinterpret_cast<const int32_t *>(parent_ilist_spl),
        reinterpret_cast<const int32_t *>(parent_ilist_ioth),
        reinterpret_cast<const int32_t *>(parent_spl),
        reinterpret_cast<const Bounds<dim,tvec> *>(nodes),
        reinterpret_cast<const float *>(node_radius2),
        reinterpret_cast<const int32_t *>(node_ilist_spl),
        reinterpret_cast<int32_t *>(node_ilist_ioth),
        boxsize,
        size_parents,
        size_nodes,
        node_ilist_size
    );
}

ffi::Error QueryBallNode2NodeInsertFFIHost(
    cudaStream_t stream,
    ffi::AnyBuffer parent_ilist_spl,
    ffi::AnyBuffer parent_ilist_ioth,
    ffi::AnyBuffer parent_spl,
    ffi::AnyBuffer nodes,
    ffi::AnyBuffer node_radius2,
    ffi::AnyBuffer node_ilist_spl,
    ffi::Result<ffi::AnyBuffer> node_ilist_ioth,
    float boxsize,
    int dim
) {
    int size_parents = parent_spl.element_count() - 1;
    int size_nodes = node_radius2.element_count();
    size_t node_ilist_size = node_ilist_ioth->element_count();

    DT tvec = nodes.element_type();

    // We have template parameters, so we need to instantiate all valid templates.
    // We select a function pointer through a map with a stable, type-erased signature.
    using TTuple = std::tuple<int, DT>;
    using TFunc = QueryBallNode2NodeInsertDispatchFn;

    static const std::map<TTuple, TFunc> instance_map = {
        {{2, DT::F32},
            &QueryBallNode2NodeInsertDispatchWrapper<2, float>},
        {{2, DT::F64},
            &QueryBallNode2NodeInsertDispatchWrapper<2, double>},
        {{3, DT::F32},
            &QueryBallNode2NodeInsertDispatchWrapper<3, float>},
        {{3, DT::F64},
            &QueryBallNode2NodeInsertDispatchWrapper<3, double>},
        {{4, DT::F32},
            &QueryBallNode2NodeInsertDispatchWrapper<4, float>},
        {{4, DT::F64},
            &QueryBallNode2NodeInsertDispatchWrapper<4, double>},
        {{5, DT::F32},
            &QueryBallNode2NodeInsertDispatchWrapper<5, float>},
        {{5, DT::F64},
            &QueryBallNode2NodeInsertDispatchWrapper<5, double>},
        {{6, DT::F32},
            &QueryBallNode2NodeInsertDispatchWrapper<6, float>},
        {{6, DT::F64},
            &QueryBallNode2NodeInsertDispatchWrapper<6, double>},
        {{7, DT::F32},
            &QueryBallNode2NodeInsertDispatchWrapper<7, float>},
        {{7, DT::F64},
            &QueryBallNode2NodeInsertDispatchWrapper<7, double>},
        {{8, DT::F32},
            &QueryBallNode2NodeInsertDispatchWrapper<8, float>},
        {{8, DT::F64},
            &QueryBallNode2NodeInsertDispatchWrapper<8, double>},
        {{9, DT::F32},
            &QueryBallNode2NodeInsertDispatchWrapper<9, float>},
        {{9, DT::F64},
            &QueryBallNode2NodeInsertDispatchWrapper<9, double>},
        {{10, DT::F32},
            &QueryBallNode2NodeInsertDispatchWrapper<10, float>},
        {{10, DT::F64},
            &QueryBallNode2NodeInsertDispatchWrapper<10, double>}
    };

    const TTuple key = TTuple(dim, tvec);

    const auto it = instance_map.find(key);
    if (it == instance_map.end()) {
        return ffi::Error::Internal(
            "\nUnsupported template parameter combination for (dim, tvec)"
            " in QueryBallNode2NodeInsertFFIHost -- Only supporting:\n"
            "(2, float), "
            "(2, double), "
            "(3, float), "
            "(3, double), "
            "(4, float), "
            "(4, double), "
            "(5, float), "
            "(5, double), "
            "(6, float), "
            "(6, double), "
            "(7, float), "
            "(7, double), "
            "(8, float), "
            "(8, double), "
            "(9, float), "
            "(9, double), "
            "(10, float), "
            "(10, double)"
        );
    }
    QueryBallNode2NodeInsertDispatchFn instance = it->second;

    // Now call our function
    std::string result = instance(
        stream,
        parent_ilist_spl.untyped_data(),
        parent_ilist_ioth.untyped_data(),
        parent_spl.untyped_data(),
        nodes.untyped_data(),
        node_radius2.untyped_data(),
        node_ilist_spl.untyped_data(),
        node_ilist_ioth->untyped_data(),
        boxsize,
        size_parents,
        size_nodes,
        node_ilist_size
    );

    // Check if the function returned an error string
    if (!result.empty()) {
        return ffi::Error::Internal(result);
    }

    cudaError_t last_error = cudaGetLastError();
    if (last_error != cudaSuccess) {
        return ffi::Error::Internal(std::string("CUDA error: ") + cudaGetErrorString(last_error));
    }

    return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    QueryBallNode2NodeInsertFFI,
    QueryBallNode2NodeInsertFFIHost,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::AnyBuffer>() /* parent_ilist_spl */
        .Arg<ffi::AnyBuffer>() /* parent_ilist_ioth */
        .Arg<ffi::AnyBuffer>() /* parent_spl */
        .Arg<ffi::AnyBuffer>() /* nodes */
        .Arg<ffi::AnyBuffer>() /* node_radius2 */
        .Arg<ffi::AnyBuffer>() /* node_ilist_spl */
        .Ret<ffi::AnyBuffer>() /* node_ilist_ioth */
        .Attr<float>("boxsize")
        .Attr<int>("dim"),
    {xla::ffi::Traits::kCmdBufferCompatible}
);

/* ---------------------------------------------------------------------------------------------- */
/*                             FFI call to CUDA kernel: SegmentSort                               */
/* ---------------------------------------------------------------------------------------------- */



ffi::Error SegmentSortFFIHost(
    cudaStream_t stream,
    ffi::AnyBuffer spl,
    ffi::AnyBuffer key,
    ffi::AnyBuffer val,
    ffi::Result<ffi::AnyBuffer> key_out,
    ffi::Result<ffi::AnyBuffer> val_out,
    size_t smem_size
) {
    int32_t size_segs = spl.element_count() - 1;
    int32_t size_keys = key.element_count();


    // Now call our function
    std::string result = SegmentSort(
        stream,
        reinterpret_cast<const int32_t *>(
            spl.untyped_data()
        ),
        reinterpret_cast<const float *>(
            key.untyped_data()
        ),
        reinterpret_cast<const int32_t *>(
            val.untyped_data()
        ),
        reinterpret_cast<float *>(
            key_out->untyped_data()
        ),
        reinterpret_cast<int32_t *>(
            val_out->untyped_data()
        ),
        size_segs,
        size_keys,
        smem_size
    );

    // Check if the function returned an error string
    if (!result.empty()) {
        return ffi::Error::Internal(result);
    }

    cudaError_t last_error = cudaGetLastError();
    if (last_error != cudaSuccess) {
        return ffi::Error::Internal(std::string("CUDA error: ") + cudaGetErrorString(last_error));
    }

    return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    SegmentSortFFI,
    SegmentSortFFIHost,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::AnyBuffer>() /* spl */
        .Arg<ffi::AnyBuffer>() /* key */
        .Arg<ffi::AnyBuffer>() /* val */
        .Ret<ffi::AnyBuffer>() /* key_out */
        .Ret<ffi::AnyBuffer>() /* val_out */
        .Attr<size_t>("smem_size"),
    {xla::ffi::Traits::kCmdBufferCompatible}
);

/* ---------------------------------------------------------------------------------------------- */
/*                               Module declaration through nanobind                              */
/* ---------------------------------------------------------------------------------------------- */

NB_MODULE(ffi_knn, m) {
    m.def("KnnLeaf2Leaf", []() { return EncapsulateFfiCall(&KnnLeaf2LeafFFI); });
    m.def("NeighbourReduce", []() { return EncapsulateFfiCall(&NeighbourReduceFFI); });
    m.def("NeighbourReduceVJP", []() { return EncapsulateFfiCall(&NeighbourReduceVJPFFI); });
    m.def("BallNodeRadius", []() { return EncapsulateFfiCall(&BallNodeRadiusFFI); });
    m.def("QueryBall", []() { return EncapsulateFfiCall(&QueryBallFFI); });
    m.def("KnnNode2NodeCount", []() { return EncapsulateFfiCall(&KnnNode2NodeCountFFI); });
    m.def("KnnNode2NodeInsert", []() { return EncapsulateFfiCall(&KnnNode2NodeInsertFFI); });
    m.def("QueryBallNode2NodeCount", []() { return EncapsulateFfiCall(&QueryBallNode2NodeCountFFI); });
    m.def("QueryBallNode2NodeInsert", []() { return EncapsulateFfiCall(&QueryBallNode2NodeInsertFFI); });
    m.def("SegmentSort", []() { return EncapsulateFfiCall(&SegmentSortFFI); });
}