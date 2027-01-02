#include "kernel_registration.hpp"
#include "kernel_manager.hpp"

#include <utility>

namespace tf::kernel {

void register_kernel(const kernel_signature &signature, kernel_invoker invoker) {
  if (signature.operation.empty())
    throw registration_error("kernel registration requires an operation name");
  if (signature.implementation.empty())
    throw registration_error("kernel registration requires an implementation name");
  if (signature.input_dtypes.empty())
    throw registration_error("kernel registration requires at least one input dtype");
  if (!invoker)
    throw registration_error("kernel registration requires a valid invoker: " +
                             to_string(signature));

  KernelManager::instance().register_kernel(signature, std::move(invoker));
}

} // namespace tf::kernel
