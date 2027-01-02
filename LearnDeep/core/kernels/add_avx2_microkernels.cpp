// Registration of the existing AVX2 add microkernel.
// No new kernel math is introduced here: the adapter forwards directly to
// avx2::avx2_add_broadcast_f64 in <core/kernels/las/avx2_micro_kernels.h>.

#include <core/kernels/kernel_registration.hpp>

#include <core/kernels/las/avx2_micro_kernels.h>
#include <core/ops/kernelmanager.h>

#include <stdfloat>

namespace tf::kernel::add {

namespace {

// Uniform typed adapter signature shared by all add backends.
void avx2_add_adapter(std::float64_t **ptr, const unsigned nDimA,
                      const unsigned *dimA, const unsigned nDimB,
                      const unsigned *dimB, const bool isBroadCast) {
  avx2::avx2_add_broadcast_f64(ptr, nDimA, dimA, nDimB, dimB, isBroadCast);
}

// Register the AVX2 implementation whenever this CPU supports AVX2. Runtime
// backend preference is evaluated at dispatch time (Phase 9), not during
// registration.
const bool avx2_add_registration = [] {
  if (!__builtin_cpu_supports("avx2"))
    return false;
  static const kernel_registrar registrar{
      kernel_signature{"add",
                       {DataType::tf_float64, DataType::tf_float64},
                       DataType::tf_float64,
                       device::cpu,
                       "avx2"},
      &avx2_add_adapter};
  return true;
}();

} // namespace

} // namespace tf::kernel::add
