#ifndef LEARNDEEP_CORE_KERNELS_KERNEL_DISPATCHER_HPP
#define LEARNDEEP_CORE_KERNELS_KERNEL_DISPATCHER_HPP

#include <api/kernel_api.h>

namespace tf::kernel {

class dispatch_error : public kernel_error {
public:
  using kernel_error::kernel_error;
};

// Resolves a request against Kernel Manager's registered candidates and
// invokes the selected type-erased adapter. Holds no registry or capability
// metadata of its own.
class KernelDispatcher {
public:
  static kernel_result dispatch(const kernel_request &request,
                                const kernel_arguments &arguments);
};

} // namespace tf::kernel

#endif // LEARNDEEP_CORE_KERNELS_KERNEL_DISPATCHER_HPP
