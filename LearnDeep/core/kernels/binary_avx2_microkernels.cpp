// Registration of existing AVX2 binary microkernels (sub/mul/div).
// No new kernel math: adapters forward to existing LAS implementations.

#include <core/kernels/kernel_registration.hpp>

#include <core/kernels/las/avx2_micro_kernels.h>

#include <stdfloat>

namespace tf::kernel::binary {

namespace {

using avx2_fn = void (*)(std::float64_t **, const unsigned, const unsigned *,
                         const unsigned, const unsigned *, const bool);

template <avx2_fn Fn>
void avx2_adapter(std::float64_t **ptr, const unsigned nDimA,
                  const unsigned *dimA, const unsigned nDimB,
                  const unsigned *dimB, const bool isBroadCast) {
  Fn(ptr, nDimA, dimA, nDimB, dimB, isBroadCast);
}

const bool avx2_binary_registration = [] {
  if (!__builtin_cpu_supports("avx2"))
    return false;

  static const kernel_registrar reg_sub{
      kernel_signature{"sub",
                       {DataType::tf_float64, DataType::tf_float64},
                       DataType::tf_float64,
                       device::cpu,
                       "avx2"},
      &avx2_adapter<&avx2::avx2_sub_broadcast_f64>};
  static const kernel_registrar reg_mul{
      kernel_signature{"mul",
                       {DataType::tf_float64, DataType::tf_float64},
                       DataType::tf_float64,
                       device::cpu,
                       "avx2"},
      &avx2_adapter<&avx2::avx2_mul_broadcast_f64>};
  static const kernel_registrar reg_div{
      kernel_signature{"div",
                       {DataType::tf_float64, DataType::tf_float64},
                       DataType::tf_float64,
                       device::cpu,
                       "avx2"},
      &avx2_adapter<&avx2::avx2_div_broadcast_f64>};
  return true;
}();

} // namespace

} // namespace tf::kernel::binary
