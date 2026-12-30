#ifndef LEARNDEEP_CORE_KERNELS_KERNEL_MANAGER_HPP
#define LEARNDEEP_CORE_KERNELS_KERNEL_MANAGER_HPP

#include <core/kernels/kernel_registration.hpp>
#include <core/kernels/kernel_signatures.hpp>

#include <cstddef>
#include <map>
#include <mutex>

namespace tf::kernel {

// One authoritative registered implementation record: identity/capability
// metadata paired with its type-erased invocation adapter.
struct kernel_record {
  kernel_signature signature;
  kernel_invoker invoker;
};

// Single source of truth for registered kernel capabilities and adapters.
// Owns inventory and registration consistency only; never executes a kernel or
// selects a winner among compatible candidates.
class KernelManager {
public:
  static KernelManager &instance();

  // Enforces the uniqueness policy defined in kernel_signatures.hpp: the full
  // kernel_signature is the unique key. Throws duplicate_registration_error on
  // collision.
  void register_kernel(const kernel_signature &signature, kernel_invoker invoker);

  bool contains(const kernel_signature &signature) const;
  std::size_t size() const;

  KernelManager(const KernelManager &) = delete;
  KernelManager &operator=(const KernelManager &) = delete;

private:
  KernelManager() = default;

  mutable std::mutex mutex_;
  std::map<kernel_signature, kernel_invoker> records_;
};

} // namespace tf::kernel

#endif // LEARNDEEP_CORE_KERNELS_KERNEL_MANAGER_HPP
