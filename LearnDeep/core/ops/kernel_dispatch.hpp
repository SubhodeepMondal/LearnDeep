#ifndef LEARNDEEP_CORE_OPS_KERNEL_DISPATCH_HPP
#define LEARNDEEP_CORE_OPS_KERNEL_DISPATCH_HPP

#include <core/framework/NDynamicArray.h>
#include <core/framework/tensor_dtype.hpp>

#include <array>
#include <stdexcept>
#include <string_view>
#include <type_traits>

// Runtime kernel dispatch foundation (KAN-44 phase 5).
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

struct kernel_key {
  std::string_view operation;
  std::array<DataType, 2> input_dtypes;
  DataType output_dtype;
  device dev{device::cpu};
  std::string_view implementation;

  bool operator==(const kernel_key &) const = default;
};

struct add_context {
  unsigned nDimA{0};
  const unsigned *dimA{nullptr};
  unsigned nDimB{0};
  const unsigned *dimB{nullptr};
  bool isBroadCast{false};
  device dev{device::cpu};
};

namespace kernels {

// Generic templated elementwise add kernel (CPU, same-shape inputs).
// Fallback for supported built-ins without an optimized specialization.
template <typename T> struct add_kernel {
  static constexpr std::string_view implementation = "generic";
  static void run(T *const *ptr, const add_context &ctx) {
    if (ctx.dev != device::cpu)
      throw std::runtime_error("Generic add kernel supports only CPU device");
    if (ctx.isBroadCast)
      throw std::runtime_error("Generic add kernel does not support broadcasting");
    unsigned nElem = 1;
    for (unsigned i = 0; i < ctx.nDimA; ++i)
      nElem *= ctx.dimA[i];
    for (unsigned i = 0; i < nElem; ++i)
      ptr[2][i] = ptr[0][i] + ptr[1][i];
  }
};

// Explicit specialization for float64: preserves existing optimized
// CPU/AVX2/CUDA backends including broadcast support.
template <> struct add_kernel<std::float64_t> {
  static constexpr std::string_view implementation = "optimized_f64";
  static void run(std::float64_t **ptr, const add_context &ctx);
};

} // namespace kernels

// Compile-time capability check for the elementwise add kernel set.
template <typename T>
constexpr bool supports_add = tf::dtype::SupportedDType<T> &&
                              (std::is_same_v<T, std::float64_t> ||
                               std::is_same_v<T, std::float32_t> ||
                               std::is_same_v<T, std::int32_t> ||
                               std::is_same_v<T, std::int64_t>);

// Validates all three operand dtype descriptors and the requested device,
// then builds the resolved kernel key. Throws std::runtime_error on failure.
kernel_key resolve_add_key(const TensorBase *lhs, const TensorBase *rhs,
                           const TensorBase *out, device dev,
                           std::string_view operation = "add");

// Resolves the kernel key and dispatches to add_kernel<T>::run after checking
// runtime dtype descriptors. Returns the key (including implementation tag).
kernel_key run_add(TensorBase *lhs, TensorBase *rhs, TensorBase *out,
                   const add_context &ctx, std::string_view operation = "add");

} // namespace tf::dispatch

#endif // LEARNDEEP_CORE_OPS_KERNEL_DISPATCH_HPP
