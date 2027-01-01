#include "kernel_dispatcher.hpp"
#include "kernel_manager.hpp"

#include <core/ops/kernelmanager.h>

#include <algorithm>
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

bool prefers_avx2() {
  const KernelType setting = get_global_kernel();
  switch (setting) {
  case KernelType::CPU_SCALAR:
    return false;
  case KernelType::AVX2:
  case KernelType::AUTO:
  case KernelType::GPU:
  case KernelType::AVX:
  case KernelType::AVX512:
  default:
    return true;
  }
}

const kernel_record &select_candidate(const kernel_request &request,
                                      const std::vector<kernel_record> &candidates) {
  // Explicit implementation request narrows discovery to that implementation.
  if (!request.signature.implementation.empty() || candidates.size() == 1)
    return candidates.front();

  if (request.signature.dev == device::cpu) {
    const bool want_avx2 = prefers_avx2() && __builtin_cpu_supports("avx2");
    const std::string preferred = want_avx2 ? "avx2" : "cpu_scalar";
    auto it = std::find_if(candidates.begin(), candidates.end(),
                           [&](const kernel_record &record) {
                             return record.signature.implementation == preferred;
                           });
    if (it != candidates.end())
      return *it;

    // Fallback: keep deterministic behavior for any other CPU implementation.
    return candidates.front();
  }

  // For CUDA (and any future device), prefer the lexicographically smallest
  // implementation name for deterministic behavior.
  return candidates.front();
}

} // namespace

kernel_result KernelDispatcher::dispatch(const kernel_request &request,
                                         const kernel_arguments &arguments) {
  validate_request(request);

  // Manager owns discovery and returns candidates in deterministic key order.
  // Selection is evaluated at dispatch time (not registration time) so runtime
  // backend preference changes are honored without re-registration. The
  // requested device is never changed by preference.
  const std::vector<kernel_record> candidates =
      KernelManager::instance().find_candidates(request);
  if (candidates.empty())
    throw dispatch_error("no registered kernel implementation for " +
                         to_string(request.signature));

  const kernel_record &chosen = select_candidate(request, candidates);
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
