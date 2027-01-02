// Registration of existing AVX2 unary/elementwise microkernels.
// No new kernel math: adapters forward to existing LAS implementations.

#include <core/kernels/kernel_registration.hpp>

#include <core/kernels/las/avx2_micro_kernels.h>

#include <stdfloat>

namespace tf::kernel::unary_avx2 {

namespace {

void avx2_relu_adapter(std::float64_t **ptr, const unsigned nDim,
                       const unsigned *dims) {
  avx2::avx2_relu_f64(ptr, nDim, dims);
}

void avx2_gtz_adapter(std::float64_t **ptr, const unsigned nDim,
                      const unsigned *dims) {
  avx2::avx2_greater_than_zero_f64(ptr, const_cast<unsigned *>(dims), nDim);
}

void avx2_sqrt_adapter(std::float64_t **ptr, unsigned *arr) {
  avx2::avx2_sqrt_f64(ptr, arr);
}

void avx2_sigmoid_adapter(std::float64_t **ptr, unsigned *arr) {
  avx2::avx2_sigmoid_f64(ptr, arr);
}

void avx2_scale_adapter(std::float64_t **ptr, unsigned *arr) {
  avx2::avx2_scale_f64(ptr, arr);
}

const bool avx2_unary_registration = [] {
  if (!__builtin_cpu_supports("avx2"))
    return false;

  static const kernel_registrar reg_relu{
      kernel_signature{"relu", {DataType::tf_float64}, DataType::tf_float64,
                       device::cpu, "avx2"},
      &avx2_relu_adapter};
  static const kernel_registrar reg_gtz{
      kernel_signature{"greater_than_zero", {DataType::tf_float64},
                       DataType::tf_float64, device::cpu, "avx2"},
      &avx2_gtz_adapter};
  static const kernel_registrar reg_sqrt{
      kernel_signature{"sqrt", {DataType::tf_float64}, DataType::tf_float64,
                       device::cpu, "avx2"},
      &avx2_sqrt_adapter};
  static const kernel_registrar reg_sigmoid{
      kernel_signature{"sigmoid", {DataType::tf_float64}, DataType::tf_float64,
                       device::cpu, "avx2"},
      &avx2_sigmoid_adapter};
  static const kernel_registrar reg_scale{
      kernel_signature{"scale", {DataType::tf_float64}, DataType::tf_float64,
                       device::cpu, "avx2"},
      &avx2_scale_adapter};
  // Note: log has no AVX2 implementation in existing LAS; do not invent one.
  return true;
}();

} // namespace

} // namespace tf::kernel::unary_avx2
