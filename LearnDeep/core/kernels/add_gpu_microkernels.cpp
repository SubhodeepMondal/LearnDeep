// Registration of the existing GPU add microkernel.
// No new kernel math is introduced here: the adapter forwards directly to the
// existing implementation in <core/LAS/gpu_interface.cuh> when CUDA is built.

#include <core/kernels/kernel_registration.hpp>

#ifdef ENABLE_CUDA
#include <core/LAS/gpu_interface.cuh>
#include <core/ops/kernel_dispatch.hpp>
#endif

#include <stdfloat>

namespace tf::kernel::add {

#ifdef ENABLE_CUDA

namespace {

void gpu_add_adapter(std::float64_t **ptr, const unsigned nDimA,
                     const unsigned *dimA, const unsigned nDimB,
                     const unsigned *dimB, const bool isBroadCast) {
  // The GPU interface uses double* (not std::float64_t/_Float64), matching the
  // reinterpretation already used by the legacy dispatch path.
  double *gpu_ptr[3] = {reinterpret_cast<double *>(ptr[0]),
                        reinterpret_cast<double *>(ptr[1]),
                        reinterpret_cast<double *>(ptr[2])};
  gpu::gpu_mat_add_broadcast_f64(gpu_ptr, nDimA, dimA, nDimB, dimB,
                                 isBroadCast);
}

// Register the GPU implementation only when the framework's selected device
// is CUDA; this keeps registration consistent with the existing backend policy.
const bool gpu_add_registration = [] {
  if (tf::dispatch::selected_device() != tf::dispatch::device::cuda)
    return false;
  static const kernel_registrar registrar{
      kernel_signature{"add",
                       {DataType::tf_float64, DataType::tf_float64},
                       DataType::tf_float64,
                       device::cuda,
                       "gpu"},
      &gpu_add_adapter};
  return true;
}();

} // namespace

#endif // ENABLE_CUDA

} // namespace tf::kernel::add
