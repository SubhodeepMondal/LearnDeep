// Registration of existing AVX2 complex microkernels (matmul/reducesum/softmax).
// No new kernel math: adapters forward to existing LAS implementations.

#include <core/kernels/kernel_registration.hpp>

#include <core/kernels/las/avx2_micro_kernels.h>

#include <stdfloat>

namespace tf::kernel::complex_avx2 {

namespace {

void avx2_matmul_adapter(std::float64_t **ptr, unsigned *arr) {
  avx2::avx2_matmul_f64(ptr, arr);
}

void avx2_reducesum_adapter(std::float64_t **ptr, unsigned *arr) {
  avx2::avx2_reduce_sum_f64(ptr, arr);
}

void avx2_softmax_adapter(std::float64_t **ptr, unsigned axis,
                          unsigned vector_length, unsigned inner_stride,
                          unsigned outer_stride) {
  avx2::avx2_softmax_f64(ptr, axis, vector_length, inner_stride, outer_stride);
}

const bool avx2_complex_registration = [] {
  if (!__builtin_cpu_supports("avx2"))
    return false;

  static const kernel_registrar reg_matmul{
      kernel_signature{"matmul",
                       {DataType::tf_float64, DataType::tf_float64},
                       DataType::tf_float64, device::cpu, "avx2"},
      &avx2_matmul_adapter};
  static const kernel_registrar reg_reducesum{
      kernel_signature{"reducesum", {DataType::tf_float64}, DataType::tf_float64,
                       device::cpu, "avx2"},
      &avx2_reducesum_adapter};
  static const kernel_registrar reg_softmax{
      kernel_signature{"softmax", {DataType::tf_float64}, DataType::tf_float64,
                       device::cpu, "avx2"},
      &avx2_softmax_adapter};
  // Note: transpose has no AVX2 implementation in existing LAS.
  return true;
}();

} // namespace

} // namespace tf::kernel::complex_avx2
