// Registration of the existing AVX2 add microkernel.
// No new kernel math is introduced here: the adapter forwards directly to
// avx2::avx2_add_broadcast_f64 in <core/LAS/avx2_micro_kernels.h>.

#include <core/kernels/kernel_registration.hpp>

#include <core/LAS/avx2_micro_kernels.h>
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

// Register the AVX2 implementation when allowed by the framework's backend
// setting and supported at runtime by this CPU.
const bool avx2_add_registration = [] {
  const KernelType setting = get_global_kernel();
  const bool prefer_avx2 =
      setting == KernelType::AVX2 || setting == KernelType::AUTO ||
      setting == KernelType::GPU || setting == KernelType::AVX ||
      setting == KernelType::AVX512;
  if (!prefer_avx2 || !__builtin_cpu_supports("avx2"))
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
