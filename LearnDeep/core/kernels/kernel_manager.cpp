#include "kernel_manager.hpp"

#include <utility>
#include <vector>

namespace tf::kernel {

namespace {

bool is_compatible(const kernel_signature &registered,
                   const kernel_signature &requested) {
  return registered.operation == requested.operation &&
         registered.input_dtypes == requested.input_dtypes &&
         registered.output_dtype == requested.output_dtype &&
         registered.dev == requested.dev &&
         (requested.implementation.empty() ||
          registered.implementation == requested.implementation);
}

} // namespace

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

std::vector<kernel_record>
KernelManager::find_candidates(const kernel_request &request) const {
  std::lock_guard lock(mutex_);
  std::vector<kernel_record> candidates;
  for (const auto &[signature, invoker] : records_) {
    if (is_compatible(signature, request.signature))
      candidates.push_back(kernel_record{signature, invoker});
  }
  return candidates;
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
