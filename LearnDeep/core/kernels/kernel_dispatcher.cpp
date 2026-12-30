#include "kernel_dispatcher.hpp"
#include "kernel_manager.hpp"

#include <exception>
#include <string>
#include <vector>

namespace tf::kernel {

namespace {

void validate_request(const kernel_request &request) {
  if (request.signature.operation.empty())
    throw dispatch_error("kernel request requires an operation name");
  if (request.signature.input_dtypes.empty())
    throw dispatch_error("kernel request requires at least one input dtype: " +
                         to_string(request.signature));
  if (request.gpu.has_value() && request.signature.dev != device::cuda)
    throw dispatch_error("GPU execution metadata is only valid for cuda "
                         "requests: " +
                         to_string(request.signature));
}

} // namespace

kernel_result KernelDispatcher::dispatch(const kernel_request &request,
                                         const kernel_arguments &arguments) {
  validate_request(request);

  // Manager owns discovery and returns candidates in deterministic key order.
  // Initial selection policy: take the first compatible candidate, which is
  // the lexicographically smallest implementation name for the requested
  // operation/dtypes/device. A non-empty request implementation narrows
  // discovery to that specific implementation.
  const std::vector<kernel_record> candidates =
      KernelManager::instance().find_candidates(request);
  if (candidates.empty())
    throw dispatch_error("no registered kernel implementation for " +
                         to_string(request.signature));

  const kernel_record &chosen = candidates.front();
  try {
    return chosen.invoker(arguments);
  } catch (const kernel_error &) {
    throw;
  } catch (const std::exception &error) {
    throw kernel_invocation_error(
        "kernel invocation failed for " + to_string(chosen.signature) + ": " +
        error.what());
  } catch (...) {
    throw kernel_invocation_error("kernel invocation failed for " +
                                  to_string(chosen.signature) +
                                  ": unknown exception");
  }
}

kernel_result execute_kernel(const kernel_request &request,
                             const kernel_arguments &arguments) {
  return KernelDispatcher::dispatch(request, arguments);
}

} // namespace tf::kernel
