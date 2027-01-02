#ifndef LEARNDEEP_CORE_KERNELS_KERNEL_SIGNATURES_HPP
#define LEARNDEEP_CORE_KERNELS_KERNEL_SIGNATURES_HPP

#include <core/framework/type.h>
#include <core/kernels/gpu_kernel_signature.hpp>

#include <compare>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace tf::kernel {

// Device/backend identity shared by registration and execution requests.
enum class device { cpu, cuda };

inline constexpr std::string_view to_string(device dev) noexcept {
  switch (dev) {
  case device::cpu:
    return "cpu";
  case device::cuda:
    return "cuda";
  }
  return "unknown";
}

// Identity/capability metadata of a kernel implementation.
//
// Uniqueness policy: the full signature is the unique registration key.
// Multiple implementations for the same operation/dtype/device are represented
// by distinct `implementation` names, so several entries can coexist for one
// operation/dtype/device combination.
//
// `implementation` must be non-empty on registration. On a request, an empty
// `implementation` matches any registered implementation for the remaining
// signature fields; a non-empty value selects that implementation kind.
//
// This identity metadata is distinct from per-invocation arguments carried by
// kernel_arguments.
struct kernel_signature {
  std::string operation;
  std::vector<DataType> input_dtypes;
  DataType output_dtype{DataType::tf_bfloat16};
  device dev{device::cpu};
  std::string implementation;

  auto operator<=>(const kernel_signature &) const = default;
};

inline std::string to_string(const kernel_signature &signature) {
  std::string out = signature.operation + "(";
  for (std::size_t i = 0; i < signature.input_dtypes.size(); ++i) {
    if (i != 0)
      out += ", ";
    out += std::to_string(static_cast<int>(signature.input_dtypes[i]));
  }
  out += ") -> " + std::to_string(static_cast<int>(signature.output_dtype));
  out += " @" + std::string(to_string(signature.dev));
  out += " [" + signature.implementation + "]";
  return out;
}

// Request-level metadata used to identify compatible registered kernels.
// GPU-specific launch metadata is kept in gpu_kernel_signature.hpp and is not
// part of kernel_signature's backend-independent identity.
struct kernel_request {
  kernel_signature signature;
  std::optional<gpu_kernel_signature> gpu;

  auto operator<=>(const kernel_request &) const = default;
};

} // namespace tf::kernel

#endif // LEARNDEEP_CORE_KERNELS_KERNEL_SIGNATURES_HPP
