// Registration of existing GPU complex microkernels (matmul/reducesum/transpose/softmax).
// No new kernel math: adapters forward to existing LAS GPU implementations.

#include <core/kernels/kernel_registration.hpp>

#ifdef ENABLE_CUDA
#include <core/kernels/las/gpu_interface.cuh>
#endif

#include <stdfloat>

namespace tf::kernel::complex_gpu {

#ifdef ENABLE_CUDA

namespace {

void gpu_matmul_adapter(std::float64_t **ptr, unsigned *arr) {
  double *gpu_ptr[3] = {reinterpret_cast<double *>(ptr[0]),
                        reinterpret_cast<double *>(ptr[1]),
                        reinterpret_cast<double *>(ptr[2])};
  gpu::gpu_mat_mul_f64(gpu_ptr, arr);
}

void gpu_reducesum_adapter(std::float64_t **ptr, unsigned *arr) {
  double *gpu_ptr[2] = {reinterpret_cast<double *>(ptr[0]),
                        reinterpret_cast<double *>(ptr[1])};
  gpu::gpu_reduce_sum_f64(gpu_ptr, arr);
}

void gpu_transpose_adapter(std::float64_t **ptr, unsigned *arr) {
  double *gpu_ptr[2] = {reinterpret_cast<double *>(ptr[0]),
                        reinterpret_cast<double *>(ptr[1])};
  gpu::gpu_mat_transpose_f64(gpu_ptr, arr);
}

void gpu_softmax_adapter(std::float64_t **ptr, unsigned axis,
                         unsigned vector_length, unsigned inner_stride,
                         unsigned outer_stride) {
  double *gpu_ptr[2] = {reinterpret_cast<double *>(ptr[0]),
                        reinterpret_cast<double *>(ptr[1])};
  gpu::gpu_mat_softmax_f64(gpu_ptr, axis, vector_length, inner_stride,
                           outer_stride);
}

const kernel_registrar reg_matmul{
    kernel_signature{"matmul",
                     {DataType::tf_float64, DataType::tf_float64},
                     DataType::tf_float64, device::cuda, "gpu"},
    &gpu_matmul_adapter};
const kernel_registrar reg_reducesum{
    kernel_signature{"reducesum", {DataType::tf_float64}, DataType::tf_float64,
                     device::cuda, "gpu"},
    &gpu_reducesum_adapter};
const kernel_registrar reg_transpose{
    kernel_signature{"transpose", {DataType::tf_float64}, DataType::tf_float64,
                     device::cuda, "gpu"},
    &gpu_transpose_adapter};
const kernel_registrar reg_softmax{
    kernel_signature{"softmax", {DataType::tf_float64}, DataType::tf_float64,
                     device::cuda, "gpu"},
    &gpu_softmax_adapter};

} // namespace

#endif // ENABLE_CUDA

} // namespace tf::kernel::complex_gpu
