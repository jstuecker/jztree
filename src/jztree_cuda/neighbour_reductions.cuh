#ifndef NEIGHBOUR_REDUCTIONS_H
#define NEIGHBOUR_REDUCTIONS_H
#include "common/math.cuh"

// One weighted sum per input field. h belongs to the query in both directions.
template<int dim, typename T, int nfields>
struct PolynomialKDE {
    const T* fields;
    const T* query;
    T* output;
    static constexpr int noutputs = nfields == 0 ? 1 : nfields;
    T h, norm, sums[noutputs];
    int kernel;
    bool scatter, valid;

    __device__ PolynomialKDE(const T* params, const T* source_fields,
                              const T* query_fields, T* result, T radius) {
        fields = source_fields;
        query = query_fields;
        output = result;
        scatter = static_cast<int>(params[2]) != 0;
        kernel = static_cast<int>(params[0]);
        h = radius * params[1];
        valid = h > 0 && isfinite(h);
        // Normalize the radial shape over the unit disk or sphere.
        T c = dim == 2
            ? (kernel == 0 ? T(1) : kernel == 1 ? T(3) : kernel == 2 ? T(6) : T(40)/T(7))
            : (kernel == 0 ? T(.75) : kernel == 1 ? T(3) : kernel == 2 ? T(7.5) : T(8));
        norm = c / (T(3.14159265358979323846) * h*h * (dim == 2 ? T(1) : h));
        #pragma unroll
        for (int d=0; d<noutputs; ++d) sums[d] = 0;
    }

    __device__ void accumulate(const Vec<dim,T>& dx, T r2, int source_index) {
        if (!valid) return;
        T q = sqrt(r2) / h;
        if (!(q < T(1))) return;
        T u = T(1)-q;
        T shape = kernel == 0 ? T(1) : kernel == 1 ? u : kernel == 2 ? u*u :
            (q < T(.5) ? T(1)-T(6)*q*q+T(6)*q*q*q : T(2)*u*u*u);
        T w = norm * shape;
        #pragma unroll
        for (int d=0; d<noutputs; ++d) {
            T value = T(1);
            if constexpr (nfields > 0)
                value = scatter ? query[d] : fields[(size_t)source_index*nfields+d];
            if (scatter) atomicAdd(output + (size_t)source_index*noutputs+d, w*value);
            else sums[d] += w*value;
        }
    }

    __device__ void finalize() const {
        if (!scatter) {
            #pragma unroll
            for (int d=0; d<noutputs; ++d) output[d] = valid ? sums[d] : T(NAN);
        }
    }
};

// Optional reverse-mode implementation. Pair displacements point query -> source.
template<int dim, typename T, int nfields>
struct PolynomialKDEVJP {
    const T *fields, *query, *cotangent;
    T *grad_fields, *grad_query;
    T h, norm, fraction, radius_grad;
    int kernel;
    bool scatter, valid;
    static constexpr int noutputs = nfields == 0 ? 1 : nfields;

    __device__ PolynomialKDEVJP(const T* params, const T* source_fields,
            const T* query_fields, const T* cot, T* source_gradient,
            T* query_gradient, T radius) {
        fields = source_fields;
        query = query_fields;
        cotangent = cot;
        grad_fields = source_gradient;
        grad_query = query_gradient;
        fraction = params[1];
        h = radius * fraction;
        valid = h > 0 && isfinite(h);
        kernel = static_cast<int>(params[0]);
        scatter = static_cast<int>(params[2]) != 0;
        T c = dim == 2
            ? (kernel == 0 ? T(1) : kernel == 1 ? T(3) : kernel == 2 ? T(6) : T(40)/T(7))
            : (kernel == 0 ? T(.75) : kernel == 1 ? T(3) : kernel == 2 ? T(7.5) : T(8));
        norm = c / (T(3.14159265358979323846) * h*h * (dim == 2 ? T(1) : h));
        radius_grad = 0;
    }

    __device__ Vec<dim,T> accumulate(const Vec<dim,T>& dx, T r2, int source_index) {
        Vec<dim,T> grad;
        for (int d=0; d<dim; ++d) grad[d] = 0;
        if (!valid) return grad;
        T r = sqrt(r2), q = r/h;
        if (!(q < T(1))) return grad;
        T u = T(1)-q;
        T shape = kernel == 0 ? T(1) : kernel == 1 ? u : kernel == 2 ? u*u :
            (q < T(.5) ? T(1)-T(6)*q*q+T(6)*q*q*q : T(2)*u*u*u);
        T deriv = kernel == 0 ? T(0) : kernel == 1 ? T(-1) : kernel == 2 ? -T(2)*u :
            (q < T(.5) ? -T(12)*q+T(18)*q*q : -T(6)*u*u);
        T weight_grad = 0;
        #pragma unroll
        for (int d=0; d<noutputs; ++d) {
            T cot = scatter ? cotangent[(size_t)source_index*noutputs+d] : cotangent[d];
            T value = T(1);
            if constexpr (nfields > 0) {
                value = scatter ? query[d] : fields[(size_t)source_index*nfields+d];
                if (scatter) grad_query[d] += norm*shape*cot;
                else atomicAdd(grad_fields+(size_t)source_index*nfields+d, norm*shape*cot);
            }
            weight_grad += cot*value;
        }
        radius_grad += weight_grad * norm/h * (-T(dim)*shape-q*deriv) * fraction;
        T scale = r > 0 ? weight_grad*norm*deriv/(h*r) : T(0);
        for (int d=0; d<dim; ++d) grad[d] = scale*dx[d];
        return grad;
    }

    __device__ T finalize() const { return radius_grad; }
};

// Scalar-weight Gaussian density used in the custom-reductions guide.
template<int dim, typename T, bool weighted>
struct GaussianKDE {
    const T *fields, *query;
    T* output;
    T radius, inv_sigma2, norm, sum;
    bool scatter, valid;

    __device__ GaussianKDE(const T* params, const T* source_fields,
                              const T* query_fields, T* result, T rmax) {
        fields = source_fields;
        query = query_fields;
        output = result;
        radius = rmax;
        valid = radius > 0 && isfinite(radius);
        inv_sigma2 = (params[0]/radius)*(params[0]/radius);
        norm = dim == 2 ? params[3]/(radius*radius) : params[1]/(radius*radius*radius);
        scatter = static_cast<int>(params[2]) != 0;
        sum = 0;
    }

    __device__ T weight(T r2) const {
        return norm * exp(-T(.5)*r2*inv_sigma2);
    }

    __device__ void accumulate(const Vec<dim,T>& dx, T r2, int source_index) {
        if (!valid) return;
        T value = T(1);
        if constexpr (weighted) value = scatter ? query[0] : fields[source_index];
        T w = weight(r2) * value;
        if (scatter) atomicAdd(output + source_index, w);
        else sum += w;
    }

    __device__ void finalize() const {
        if (!scatter) output[0] = valid ? sum : T(NAN);
    }
};

// Reuse the forward weight and differentiate scalar fields and positions.
template<int dim, typename T, bool weighted>
struct GaussianKDEVJP : GaussianKDE<dim,T,weighted> {
    const T* cotangent;
    T *grad_fields, *grad_query;
    T radius_grad;

    __device__ GaussianKDEVJP(const T* params, const T* source_fields,
            const T* query_fields, const T* cot, T* source_gradient,
            T* query_gradient, T rmax)
        : GaussianKDE<dim,T,weighted>(params, source_fields, query_fields, nullptr, rmax) {
        cotangent = cot;
        grad_fields = source_gradient;
        grad_query = query_gradient;
        radius_grad = 0;
    }

    __device__ Vec<dim,T> accumulate(const Vec<dim,T>& dx, T r2, int source_index) {
        Vec<dim,T> grad;
        for (int d=0; d<dim; ++d) grad[d] = 0;
        if (!this->valid) return grad;
        T cot = cotangent[this->scatter ? source_index : 0];
        T weighted_cot = cot * this->weight(r2);
        if constexpr (weighted) {
            if (this->scatter) grad_query[0] += weighted_cot;
            else atomicAdd(grad_fields + source_index, weighted_cot);
            weighted_cot *= this->scatter ? this->query[0] : this->fields[source_index];
        }
        radius_grad += weighted_cot * (r2*this->inv_sigma2-T(dim)) / this->radius;
        for (int d=0; d<dim; ++d) grad[d] = -weighted_cot*this->inv_sigma2*dx[d];
        return grad;
    }

    __device__ T finalize() const { return radius_grad; }
};

#endif
