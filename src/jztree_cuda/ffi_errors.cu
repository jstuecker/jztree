// Handwritten (not generated): FFI handler for catchable runtime checks.
//
// RuntimeCheck copies a device-side predicate (packed with the message values) to the host,
// synchronizes the stream and returns an ffi::Error if the predicate is set. XLA then stops executing the program before launching any
// operation that depends on the returned token, and Python receives a catchable JaxRuntimeError.
//
// The handler must NOT be marked kCmdBufferCompatible: it reads device data on the host, which is
// only valid if the host code runs on every execution (and not just once during graph capture).

#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>

#include <cuda_runtime.h>

#include "nanobind/nanobind.h"
#include "xla/ffi/api/ffi.h"

namespace nb = nanobind;
namespace ffi = xla::ffi;

using DT = ffi::DataType;

// Tag used by the Python side to recognize and translate the error
static constexpr const char* kCheckTag = "jztree-check";

// Message templates use the separator kSep to mark placeholders: SEP index SEP printf-spec SEP.
// An empty printf-spec selects the default formatting of the value's dtype.
static constexpr char kSep = '\x1f';

// Formatted with snprintf; iostreams are avoided on purpose (they crashed when the module's
// libstdc++ differed from the one loaded by the Python process).
static void AppendScalar(std::string& out, DT dtype, const unsigned char* bytes) {
    char buf[64];
    switch (dtype) {
        case DT::PRED: std::snprintf(buf, sizeof(buf), "%d", bytes[0] != 0); break;
        case DT::S32: { int32_t v; std::memcpy(&v, bytes, 4); std::snprintf(buf, sizeof(buf), "%d", v); break; }
        case DT::S64: { int64_t v; std::memcpy(&v, bytes, 8); std::snprintf(buf, sizeof(buf), "%lld", (long long)v); break; }
        case DT::U32: { uint32_t v; std::memcpy(&v, bytes, 4); std::snprintf(buf, sizeof(buf), "%u", v); break; }
        case DT::U64: { uint64_t v; std::memcpy(&v, bytes, 8); std::snprintf(buf, sizeof(buf), "%llu", (unsigned long long)v); break; }
        case DT::F32: { float v; std::memcpy(&v, bytes, 4); std::snprintf(buf, sizeof(buf), "%.9g", v); break; }
        case DT::F64: { double v; std::memcpy(&v, bytes, 8); std::snprintf(buf, sizeof(buf), "%.17g", v); break; }
        default: std::snprintf(buf, sizeof(buf), "?");
    }
    out += buf;
}

static double AsDouble(DT dtype, const unsigned char* bytes) {
    switch (dtype) {
        case DT::PRED: return bytes[0] != 0;
        case DT::S32: { int32_t v; std::memcpy(&v, bytes, 4); return v; }
        case DT::S64: { int64_t v; std::memcpy(&v, bytes, 8); return (double)v; }
        case DT::U32: { uint32_t v; std::memcpy(&v, bytes, 4); return v; }
        case DT::U64: { uint64_t v; std::memcpy(&v, bytes, 8); return (double)v; }
        case DT::F32: { float v; std::memcpy(&v, bytes, 4); return v; }
        case DT::F64: { double v; std::memcpy(&v, bytes, 8); return v; }
        default: return 0.;
    }
}

static long long AsInteger(DT dtype, const unsigned char* bytes) {
    switch (dtype) {
        case DT::S64: { int64_t v; std::memcpy(&v, bytes, 8); return v; }
        case DT::U64: { uint64_t v; std::memcpy(&v, bytes, 8); return (long long)v; }
        default: return (long long)AsDouble(dtype, bytes);
    }
}

// spec is a printf spec without length modifier (e.g. "%.3g"), built in checks.py
static void AppendFormatted(std::string& out, std::string_view spec, DT dtype,
                            const unsigned char* bytes) {
    char conv = spec.empty() ? 0 : spec.back();
    if (spec.size() < 2 || spec.size() > 16 || spec[0] != '%' || !std::strchr("dxXfFeEgG", conv)) {
        AppendScalar(out, dtype, bytes);
        return;
    }
    char buf[64];
    std::string fmt(spec);
    if (conv == 'd' || conv == 'x' || conv == 'X') {
        fmt.insert(fmt.size() - 1, "ll");
        std::snprintf(buf, sizeof(buf), fmt.c_str(), AsInteger(dtype, bytes));
    } else {
        std::snprintf(buf, sizeof(buf), fmt.c_str(), AsDouble(dtype, bytes));
    }
    out += buf;
}

// Replaces the placeholders of the message template by the values
static std::string FillTemplate(std::string_view tmpl, size_t nvals, const DT* types,
                                const unsigned char (*vals)[8]) {
    std::string out;
    size_t pos = 0;
    while (pos < tmpl.size()) {
        size_t a = tmpl.find(kSep, pos);
        size_t b = a == std::string_view::npos ? a : tmpl.find(kSep, a + 1);
        size_t c = b == std::string_view::npos ? b : tmpl.find(kSep, b + 1);
        if (c == std::string_view::npos) {
            out += tmpl.substr(pos);
            break;
        }
        out += tmpl.substr(pos, a - pos);
        size_t idx = std::strtoul(std::string(tmpl.substr(a + 1, b - a - 1)).c_str(), nullptr, 10);
        if (idx < nvals) AppendFormatted(out, tmpl.substr(b + 1, c - b - 1), types[idx], vals[idx]);
        else out += "?";
        pos = c + 1;
    }
    return out;
}

static constexpr size_t kMaxValues = 16;
static constexpr size_t kMaxBytes = 8 * kMaxValues;

// Readable message first, then the raw values for the Python-side translation
static ffi::Error CheckFailed(int64_t check_id, std::string_view msg, size_t nvals,
                              const DT* types, const unsigned char (*vals)[8]) {
    std::string text = FillTemplate(msg, nvals, types, vals);
    text += std::string("\n[") + kCheckTag + " " + std::to_string(check_id) + ":";
    for (size_t i = 0; i < nvals; i++) {
        text += i > 0 ? ", " : " ";
        AppendScalar(text, types[i], vals[i]);
    }
    text += "]";
    return ffi::Error(ffi::ErrorCode::kFailedPrecondition, std::move(text));
}

// The packed argument holds the raw bytes of [pred, value_0, value_1, ...] with the dtypes given
// by `types` (pred first), so that a single copy suffices. Returns an error if the check failed.
static ffi::Error EvaluatePacked(const unsigned char* packed, size_t nbytes,
                                 ffi::Span<const int64_t> types, int64_t check_id,
                                 std::string_view msg) {
    if (types.size() < 1 || types.size() > kMaxValues + 1) {
        return ffi::Error::InvalidArgument("RuntimeCheck: invalid number of values");
    }
    unsigned char vals[kMaxValues][8] = {{0}};
    DT val_types[kMaxValues];
    size_t offset = 0;
    bool failed = false;
    for (size_t i = 0; i < types.size(); i++) {
        DT dtype = static_cast<DT>(types[i]);
        size_t width = ffi::ByteWidth(dtype);
        if (width == 0 || width > 8 || offset + width > nbytes) {
            return ffi::Error::InvalidArgument("RuntimeCheck: inconsistent packed values");
        }
        if (i == 0) {
            for (size_t j = 0; j < width; j++) failed |= packed[offset + j] != 0;
        } else {
            std::memcpy(vals[i - 1], packed + offset, width);
            val_types[i - 1] = dtype;
        }
        offset += width;
    }
    if (failed) return CheckFailed(check_id, msg, types.size() - 1, val_types, vals);
    return ffi::Error::Success();
}

static ffi::Error RuntimeCheckHost(
    cudaStream_t stream,
    ffi::AnyBuffer packed,
    ffi::Result<ffi::AnyBuffer> token,
    int64_t check_id,
    ffi::Span<const int64_t> types,
    std::string_view msg
) {
    size_t nbytes = packed.size_bytes();
    if (nbytes > kMaxBytes) return ffi::Error::InvalidArgument("RuntimeCheck: too many values");

    // Pinned destination: a copy into pageable memory blocks inside the driver until the stream
    // reaches it, which deadlocked the first multi-node execution (NCCL's proxy thread could not
    // progress). Allocated once per thread (several devices may run handlers concurrently).
    thread_local unsigned char* host = nullptr;
    if (host == nullptr) {
        cudaError_t alloc_err = cudaMallocHost(reinterpret_cast<void**>(&host), kMaxBytes);
        if (alloc_err != cudaSuccess) {
            host = nullptr;
            return ffi::Error::Internal(std::string("RuntimeCheck: cudaMallocHost failed: ")
                                        + cudaGetErrorString(alloc_err));
        }
    }

    cudaMemcpyAsync(host, packed.untyped_data(), nbytes, cudaMemcpyDeviceToHost, stream);
    cudaError_t err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) {
        return ffi::Error::Internal(std::string("RuntimeCheck: CUDA error: ")
                                    + cudaGetErrorString(err));
    }

    ffi::Error result = EvaluatePacked(host, nbytes, types, check_id, msg);
    if (result.failure()) return result;

    cudaMemsetAsync(token->untyped_data(), 0, token->size_bytes(), stream);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        return ffi::Error::Internal(std::string("RuntimeCheck: CUDA error: ")
                                    + cudaGetErrorString(err));
    }
    return ffi::Error::Success();
}

// Deliberately without {xla::ffi::Traits::kCmdBufferCompatible}, see top of file
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    RuntimeCheckFFI, RuntimeCheckHost,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::AnyBuffer>() // packed bytes of pred and values
        .Ret<ffi::AnyBuffer>() // token, set to zero
        .Attr<int64_t>("check_id")
        .Attr<ffi::Span<const int64_t>>("types")
        .Attr<std::string_view>("msg")
);

// CPU variant: buffers are host memory, so the values can be read directly. Intended as a debug
// option; ordering relies on the same data dependency on the returned token.
static ffi::Error RuntimeCheckCpuHost(
    ffi::AnyBuffer packed,
    ffi::Result<ffi::AnyBuffer> token,
    int64_t check_id,
    ffi::Span<const int64_t> types,
    std::string_view msg
) {
    ffi::Error result = EvaluatePacked(static_cast<const unsigned char*>(packed.untyped_data()),
                                       packed.size_bytes(), types, check_id, msg);
    if (result.failure()) return result;
    std::memset(token->untyped_data(), 0, token->size_bytes());
    return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    RuntimeCheckCpuFFI, RuntimeCheckCpuHost,
    ffi::Ffi::Bind()
        .Arg<ffi::AnyBuffer>() // packed bytes of pred and values
        .Ret<ffi::AnyBuffer>() // token, set to zero
        .Attr<int64_t>("check_id")
        .Attr<ffi::Span<const int64_t>>("types")
        .Attr<std::string_view>("msg")
);

NB_MODULE(ffi_errors, m) {
    m.def("RuntimeCheck", []() { return nb::capsule(reinterpret_cast<void*>(&RuntimeCheckFFI)); });
    m.def("RuntimeCheckCpu", []() {
        return nb::capsule(reinterpret_cast<void*>(&RuntimeCheckCpuFFI));
    });
}
