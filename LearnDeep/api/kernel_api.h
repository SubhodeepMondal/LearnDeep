#ifndef LEARNDEEP_API_KERNEL_API_H
#define LEARNDEEP_API_KERNEL_API_H

// Public boundary for requesting kernel execution from Ops and other permitted
// framework components. Manager, registration, and backend-specific kernel
// interfaces are intentionally not exposed here.

#include <core/kernels/kernel_signatures.hpp>

#include <any>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tf::kernel {

// Base class for kernel-subsystem failures (lookup, resolution, registration,
// invocation). Callers can catch this type without depending on internal
// management headers.
class kernel_error : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

// Per-invocation arguments, distinct from kernel_signature/kernel_request
// identity metadata. Arguments are type-erased in std::any; registration
// adapters validate types at the invocation boundary.
class kernel_arguments {
public:
  template <typename T> void push(T value) {
    values_.emplace_back(std::move(value));
  }

  std::size_t size() const noexcept { return values_.size(); }
  bool empty() const noexcept { return values_.empty(); }

  const std::any &raw(std::size_t index) const { return values_.at(index); }

private:
  std::vector<std::any> values_;
};

// Result of an invocation: empty for void-returning kernels, otherwise
// retrieved with std::any_cast<T>.
using kernel_result = std::any;

// Submit an execution request through the Dispatcher. Resolves a registered
// implementation and invokes its type-erased adapter.
// Throws kernel_error (or a derived error) on lookup, resolution, or invocation
// failure.
kernel_result execute_kernel(const kernel_request &request,
                             const kernel_arguments &arguments);

} // namespace tf::kernel

#endif // LEARNDEEP_API_KERNEL_API_H
