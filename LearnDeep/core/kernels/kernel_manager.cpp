#include "kernel_manager.hpp"

#include <utility>

namespace tf::kernel {

KernelManager &KernelManager::instance() {
  // Function-local static avoids static initialization order problems across
  // translation units that register on library load.
  static KernelManager manager;
  return manager;
}

void KernelManager::register_kernel(const kernel_signature &signature,
                                    kernel_invoker invoker) {
  std::lock_guard lock(mutex_);
  const auto [it, inserted] =
      records_.emplace(signature, std::move(invoker));
  if (!inserted) {
    throw duplicate_registration_error("duplicate kernel registration: " +
                                       to_string(signature));
  }
}

bool KernelManager::contains(const kernel_signature &signature) const {
  std::lock_guard lock(mutex_);
  return records_.contains(signature);
}

std::size_t KernelManager::size() const {
  std::lock_guard lock(mutex_);
  return records_.size();
}

} // namespace tf::kernel
