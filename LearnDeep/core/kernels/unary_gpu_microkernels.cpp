// Registration of existing GPU unary/elementwise microkernels.
// No new kernel math: adapters forward to existing LAS GPU implementations.

#include <core/kernels/kernel_registration.hpp>

#ifdef ENABLE_CUDA
#include <core/kernels/las/gpu_interface.cuh>
#endif

#include <stdfloat>

namespace tf::kernel::unary_gpu {

#ifdef ENABLE_CUDA

namespace {

void gpu_relu_adapter(std::float64_t **ptr, const unsigned nDim,
                      const unsigned *dims) {
  double *gpu_ptr[2] = {reinterpret_cast<double *>(ptr[0]),
                        reinterpret_cast<double *>(ptr[1])};
  gpu::gpu_mat_relu_f64(gpu_ptr, nDim, dims);
}

void gpu_sqrt_adapter(std::float64_t **ptr, unsigned *arr) {
  double *gpu_ptr[2] = {reinterpret_cast<double *>(ptr[0]),
                        reinterpret_cast<double *>(ptr[1])};
  gpu::gpu_mat_sqrt_f64(gpu_ptr, arr);
}

void gpu_sigmoid_adapter(std::float64_t **ptr, unsigned *arr) {
  double *gpu_ptr[2] = {reinterpret_cast<double *>(ptr[0]),
                        reinterpret_cast<double *>(ptr[1])};
  gpu::gpu_mat_sigmoid_f64(gpu_ptr, arr);
}

void gpu_log_adapter(std::float64_t **ptr, unsigned *arr) {
  double *gpu_ptr[3] = {reinterpret_cast<double *>(ptr[0]),
                        reinterpret_cast<double *>(ptr[1]), nullptr};
  gpu::gpu_log_f64(gpu_ptr, arr);
}

void gpu_scale_adapter(std::float64_t **ptr, unsigned *arr) {
  double *gpu_ptr[3] = {reinterpret_cast<double *>(ptr[0]),
                        reinterpret_cast<double *>(ptr[1]),
                        reinterpret_cast<double *>(ptr[2])};
  gpu::gpu_mat_scale_f64(gpu_ptr, arr);
}

const kernel_registrar reg_relu{
    kernel_signature{"relu", {DataType::tf_float64}, DataType::tf_float64,
                     device::cuda, "gpu"},
    &gpu_relu_adapter};
const kernel_registrar reg_sqrt{
    kernel_signature{"sqrt", {DataType::tf_float64}, DataType::tf_float64,
                     device::cuda, "gpu"},
    &gpu_sqrt_adapter};
const kernel_registrar reg_sigmoid{
    kernel_signature{"sigmoid", {DataType::tf_float64}, DataType::tf_float64,
                     device::cuda, "gpu"},
    &gpu_sigmoid_adapter};
const kernel_registrar reg_log{
    kernel_signature{"log", {DataType::tf_float64}, DataType::tf_float64,
                     device::cuda, "gpu"},
    &gpu_log_adapter};
const kernel_registrar reg_scale{
    kernel_signature{"scale", {DataType::tf_float64}, DataType::tf_float64,
                     device::cuda, "gpu"},
    &gpu_scale_adapter};

// Note: greater_than_zero has no GPU implementation in existing LAS.

} // namespace

#endif // ENABLE_CUDA

} // namespace tf::kernel::unary_gpu
