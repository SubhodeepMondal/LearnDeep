// Registration of existing GPU binary microkernels (sub/mul/div).
// No new kernel math: adapters forward to existing LAS GPU implementations.

#include <core/kernels/kernel_registration.hpp>

#ifdef ENABLE_CUDA
#include <core/kernels/las/gpu_interface.cuh>
#endif

#include <stdfloat>

namespace tf::kernel::binary {

#ifdef ENABLE_CUDA

namespace {

void gpu_sub_adapter(std::float64_t **ptr, const unsigned nDimA,
                     const unsigned *dimA, const unsigned nDimB,
                     const unsigned *dimB, const bool isBroadCast) {
  double *gpu_ptr[3] = {reinterpret_cast<double *>(ptr[0]),
                        reinterpret_cast<double *>(ptr[1]),
                        reinterpret_cast<double *>(ptr[2])};
  gpu::gpu_mat_sub_broadcast_f64(gpu_ptr, nDimA, dimA, nDimB, dimB, isBroadCast);
}

void gpu_mul_adapter(std::float64_t **ptr, const unsigned nDimA,
                     const unsigned *dimA, const unsigned nDimB,
                     const unsigned *dimB, const bool isBroadCast) {
  double *gpu_ptr[3] = {reinterpret_cast<double *>(ptr[0]),
                        reinterpret_cast<double *>(ptr[1]),
                        reinterpret_cast<double *>(ptr[2])};
  gpu::gpu_mat_hadamard_mul_broadcast_f64(gpu_ptr, nDimA, dimA, nDimB, dimB,
                                          isBroadCast);
}

void gpu_div_adapter(std::float64_t **ptr, const unsigned nDimA,
                     const unsigned *dimA, const unsigned nDimB,
                     const unsigned *dimB, const bool isBroadCast) {
  double *gpu_ptr[3] = {reinterpret_cast<double *>(ptr[0]),
                        reinterpret_cast<double *>(ptr[1]),
                        reinterpret_cast<double *>(ptr[2])};
  gpu::gpu_div_broadcast_f64(gpu_ptr, nDimA, dimA, nDimB, dimB, isBroadCast);
}

const kernel_registrar reg_sub{
    kernel_signature{"sub",
                     {DataType::tf_float64, DataType::tf_float64},
                     DataType::tf_float64,
                     device::cuda,
                     "gpu"},
    &gpu_sub_adapter};

const kernel_registrar reg_mul{
    kernel_signature{"mul",
                     {DataType::tf_float64, DataType::tf_float64},
                     DataType::tf_float64,
                     device::cuda,
                     "gpu"},
    &gpu_mul_adapter};

const kernel_registrar reg_div{
    kernel_signature{"div",
                     {DataType::tf_float64, DataType::tf_float64},
                     DataType::tf_float64,
                     device::cuda,
                     "gpu"},
    &gpu_div_adapter};

} // namespace

#endif // ENABLE_CUDA

} // namespace tf::kernel::binary
