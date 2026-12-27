#ifndef LEARNDEEP_CORE_OPS_KERNEL_DISPATCH_HPP
#define LEARNDEEP_CORE_OPS_KERNEL_DISPATCH_HPP

#include <api/ops_api.h>
#include <core/framework/NDynamicArray.h>
#include <core/framework/tensor_dtype.hpp>

#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

// Runtime kernel dispatch foundation (KAN-44 phase 5/6).
// Operation identity is independent of dtype names; kernels remain templated
// C++ code selected from validated runtime dtype descriptors.
namespace tf::dispatch {

enum class device { cpu, cuda };

inline std::string_view to_string(device dev) {
  switch (dev) {
  case device::cpu:
    return "cpu";
  case device::cuda:
    return "cuda";
  }
  return "unknown";
}

// Resolves the authoritative execution device from the global kernel setting.
// This is the single backend-selection point: op call sites pass this device and
// kernel specializations must not make conflicting global-vs-context decisions.
device selected_device();

struct kernel_key {
  std::string_view operation;
  std::vector<DataType> input_dtypes; // n-ary: 1 for unary, 2 for binary
  DataType output_dtype;
  device dev{device::cpu};
  std::string_view implementation;

  bool operator==(const kernel_key &) const = default;
};

// Shape/broadcast/device context shared by binary elementwise kernels.
// LearnDeep stores dim[0] as the fastest-changing axis.
struct binary_context {
  unsigned nDimA{0};
  const unsigned *dimA{nullptr};
  unsigned nDimB{0};
  const unsigned *dimB{nullptr};
  bool isBroadCast{false};
  device dev{device::cpu};
};

using add_context = binary_context;

namespace kernels {

// Operation tags: compile-time operation identity used to select the
// templated kernel body; runtime operation identity stays in kernel_key.
struct add_op {
  static constexpr std::string_view name = tf::ops::type::add;
  template <typename T> static T apply(T a, T b) { return a + b; }
};

struct sub_op {
  static constexpr std::string_view name = tf::ops::type::sub;
  template <typename T> static T apply(T a, T b) { return a - b; }
};

struct mul_op {
  static constexpr std::string_view name = tf::ops::type::mul;
  template <typename T> static T apply(T a, T b) { return a * b; }
};

struct div_op {
  static constexpr std::string_view name = tf::ops::type::div;
  template <typename T> static T apply(T a, T b) { return a / b; }
};

// Generic templated elementwise binary kernel (CPU, same-shape inputs).
// Fallback for supported built-ins without an optimized specialization.
template <typename Op, typename T> struct binary_kernel {
  static constexpr std::string_view implementation = "generic";
  static void run(T **ptr, const binary_context &ctx) {
    if (ctx.dev != device::cpu)
      throw std::runtime_error(std::string(Op::name) +
                               ": generic binary kernel supports only CPU device (requested " +
                               std::string(to_string(ctx.dev)) + ")");
    if (ctx.isBroadCast)
      throw std::runtime_error(
          std::string(Op::name) +
          ": generic binary kernel does not support broadcasting (float64 "
          "optimized specialization does)");
    unsigned nElem = 1;
    for (unsigned i = 0; i < ctx.nDimA; ++i)
      nElem *= ctx.dimA[i];
    for (unsigned i = 0; i < nElem; ++i)
      ptr[2][i] = Op::template apply<T>(ptr[0][i], ptr[1][i]);
  }
};

// Explicit float64 specializations: preserve existing optimized
// CPU/AVX2/CUDA backends including broadcast support.
template <> struct binary_kernel<add_op, std::float64_t> {
  static constexpr std::string_view implementation = "optimized_f64";
  static void run(std::float64_t **ptr, const binary_context &ctx);
};

template <> struct binary_kernel<sub_op, std::float64_t> {
  static constexpr std::string_view implementation = "optimized_f64";
  static void run(std::float64_t **ptr, const binary_context &ctx);
};

template <> struct binary_kernel<mul_op, std::float64_t> {
  static constexpr std::string_view implementation = "optimized_f64";
  static void run(std::float64_t **ptr, const binary_context &ctx);
};

template <> struct binary_kernel<div_op, std::float64_t> {
  static constexpr std::string_view implementation = "optimized_f64";
  static void run(std::float64_t **ptr, const binary_context &ctx);
};

template <typename T> using add_kernel = binary_kernel<add_op, T>;
template <typename T> using sub_kernel = binary_kernel<sub_op, T>;
template <typename T> using mul_kernel = binary_kernel<mul_op, T>;
template <typename T> using div_kernel = binary_kernel<div_op, T>;

} // namespace kernels

// Compile-time capability check for the binary kernel set.
template <typename T>
constexpr bool supports_binary = tf::dtype::SupportedDType<T> &&
                                (std::is_same_v<T, std::float64_t> ||
                                 std::is_same_v<T, std::float32_t> ||
                                 std::is_same_v<T, std::int32_t> ||
                                 std::is_same_v<T, std::int64_t>);

template <typename T>
constexpr bool supports_add = supports_binary<T>;

// Returns true if the operation is registered in the binary dispatch set.
bool supports_binary_op(std::string_view operation);

// Dtype capability metadata for operation dispatch and graph validation
// (KAN-44 phase 8). Built-in dtypes come from the fixed kernel set; registered
// custom dtypes are included per operation from the custom kernel registries.
// Operations outside the runtime dispatch sets (legacy ops) declare float64
// forward and gradient support conservatively.
tf::ops::dtype_contract dtype_constraints_for(std::string_view operation);

bool supports_dtype_for_op(std::string_view operation,
                           std::string_view dtype_name);

bool supports_gradient_dtype_for_op(std::string_view operation,
                                    std::string_view dtype_name);

// Human-readable diagnostics for dispatch failures (KAN-44 phase 9):
// reports operation, input/output dtypes, device, implementation, and the
// registered capabilities available for that operation.
std::string describe(const kernel_key &key);
std::string describe_available_implementations(std::string_view operation);

// Validates all three operand dtype descriptors and the requested device,
// then builds the resolved kernel key. Throws std::runtime_error on failure.
kernel_key resolve_binary_key(std::string_view operation,
                              const TensorBase *lhs, const TensorBase *rhs,
                              const TensorBase *out, device dev);

inline kernel_key resolve_add_key(const TensorBase *lhs, const TensorBase *rhs,
                                  const TensorBase *out, device dev,
                                  std::string_view operation = "add") {
  return resolve_binary_key(operation, lhs, rhs, out, dev);
}

// --- Custom dtype kernel capability registration (KAN-44 phase 7) ---
// Registering a dtype and registering the operations it supports are separate
// actions. Custom kernels receive type-erased TensorBase* operands and must
// validate rawData()/shape before reading typed storage.
using custom_binary_kernel_fn = void (*)(TensorBase *lhs, TensorBase *rhs,
                                        TensorBase *out,
                                        const binary_context &ctx);

bool register_custom_binary_kernel(std::string_view operation,
                                   std::string_view dtype_name,
                                   custom_binary_kernel_fn fn);

bool has_custom_binary_kernel(std::string_view operation,
                              std::string_view dtype_name);

// Convenience adapter: wraps the generic templated binary_kernel<Op, T> as a
// custom dtype kernel (CPU, same-shape inputs).
template <typename T, typename Op>
inline bool register_custom_binary_op(std::string_view operation) {
  return register_custom_binary_kernel(
      operation, tf::dtype::name_of<T>(),
      [](TensorBase *lhs, TensorBase *rhs, TensorBase *out,
         const binary_context &ctx) {
        if (!lhs->rawData() || !rhs->rawData() || !out->rawData())
          throw std::runtime_error("Custom binary kernel: null storage data");
        T *ptr[3] = {static_cast<T *>(lhs->rawData()),
                     static_cast<T *>(rhs->rawData()),
                     static_cast<T *>(out->rawData())};
        kernels::binary_kernel<Op, T>::run(ptr, ctx);
      });
}

// Resolves the kernel key and dispatches into the typed binary_kernel<Op, T>
// selected by runtime operation and dtype descriptors.
kernel_key run_binary(std::string_view operation, TensorBase *lhs,
                      TensorBase *rhs, TensorBase *out,
                      const binary_context &ctx);

inline kernel_key run_add(TensorBase *lhs, TensorBase *rhs, TensorBase *out,
                          const binary_context &ctx,
                          std::string_view operation = tf::ops::type::add) {
  return run_binary(operation, lhs, rhs, out, ctx);
}

inline kernel_key run_sub(TensorBase *lhs, TensorBase *rhs, TensorBase *out,
                          const binary_context &ctx,
                          std::string_view operation = tf::ops::type::sub) {
  return run_binary(operation, lhs, rhs, out, ctx);
}

inline kernel_key run_mul(TensorBase *lhs, TensorBase *rhs, TensorBase *out,
                          const binary_context &ctx,
                          std::string_view operation = tf::ops::type::mul) {
  return run_binary(operation, lhs, rhs, out, ctx);
}

inline kernel_key run_div(TensorBase *lhs, TensorBase *rhs, TensorBase *out,
                          const binary_context &ctx,
                          std::string_view operation = tf::ops::type::div) {
  return run_binary(operation, lhs, rhs, out, ctx);
}

// --- Unary elementwise dispatch (KAN-44 phase 6) ---
// Dimensions are raw dims (dim[0] fastest-changing); nElem is the validated
// element count shared by input and output storage.
struct unary_context {
  unsigned nDim{0};
  const unsigned *dims{nullptr};
  unsigned nElem{0};
  device dev{device::cpu};
};

namespace kernels {

struct relu_op {
  static constexpr std::string_view name = tf::ops::type::relu;
  template <typename T> static T apply(T a) { return a > T{} ? a : T{}; }
};

struct greater_than_zero_op {
  static constexpr std::string_view name = tf::ops::type::greater_than_zero;
  template <typename T> static T apply(T a) { return a > T{} ? T{1} : T{0}; }
};

// Generic templated unary kernel (CPU) for supported built-ins.
template <typename Op, typename T> struct unary_kernel {
  static constexpr std::string_view implementation = "generic";
  static void run(T **ptr, const unary_context &ctx) {
    if (ctx.dev != device::cpu)
      throw std::runtime_error(std::string(Op::name) +
                               ": generic unary kernel supports only CPU device (requested " +
                               std::string(to_string(ctx.dev)) + ")");
    for (unsigned i = 0; i < ctx.nElem; ++i)
      ptr[1][i] = Op::template apply<T>(ptr[0][i]);
  }
};

// Explicit float64 specializations preserve the existing optimized
// CPU/AVX2/CUDA backends.
template <> struct unary_kernel<relu_op, std::float64_t> {
  static constexpr std::string_view implementation = "optimized_f64";
  static void run(std::float64_t **ptr, const unary_context &ctx);
};

template <> struct unary_kernel<greater_than_zero_op, std::float64_t> {
  static constexpr std::string_view implementation = "optimized_f64";
  static void run(std::float64_t **ptr, const unary_context &ctx);
};

template <typename T> using relu_kernel = unary_kernel<relu_op, T>;
template <typename T> using greater_than_zero_kernel =
    unary_kernel<greater_than_zero_op, T>;

} // namespace kernels

bool supports_unary_op(std::string_view operation);

kernel_key resolve_unary_key(std::string_view operation,
                             const TensorBase *input, const TensorBase *out,
                             device dev);

kernel_key run_unary(std::string_view operation, TensorBase *input,
                     TensorBase *out, const unary_context &ctx);

inline kernel_key run_relu(TensorBase *input, TensorBase *out,
                           const unary_context &ctx) {
  return run_unary(tf::ops::type::relu, input, out, ctx);
}

inline kernel_key run_greater_than_zero(TensorBase *input, TensorBase *out,
                                        const unary_context &ctx) {
  return run_unary(tf::ops::type::greater_than_zero, input, out, ctx);
}

using custom_unary_kernel_fn = void (*)(TensorBase *input, TensorBase *out,
                                        const unary_context &ctx);

bool register_custom_unary_kernel(std::string_view operation,
                                  std::string_view dtype_name,
                                  custom_unary_kernel_fn fn);

bool has_custom_unary_kernel(std::string_view operation,
                             std::string_view dtype_name);

template <typename T, typename Op>
inline bool register_custom_unary_op(std::string_view operation) {
  return register_custom_unary_kernel(
      operation, tf::dtype::name_of<T>(),
      [](TensorBase *input, TensorBase *out, const unary_context &ctx) {
        if (!input->rawData() || !out->rawData())
          throw std::runtime_error("Custom unary kernel: null storage data");
        T *ptr[2] = {static_cast<T *>(input->rawData()),
                     static_cast<T *>(out->rawData())};
        kernels::unary_kernel<Op, T>::run(ptr, ctx);
      });
}

} // namespace tf::dispatch

#endif // LEARNDEEP_CORE_OPS_KERNEL_DISPATCH_HPP
