// Registration of the existing scalar CPU add microkernel.
// No new kernel math is introduced here: the adapter forwards directly to
// cpu::__madd_broadcast in <core/LAS/CPULibrary.h>.

#include <core/kernels/kernel_registration.hpp>

#include <core/LAS/CPULibrary.h>
#include <core/ops/kernelmanager.h>

#include <stdfloat>

namespace tf::kernel::add {

namespace {

// Uniform typed adapter signature shared by all add backends.
void cpu_add_adapter(std::float64_t **ptr, const unsigned nDimA,
                     const unsigned *dimA, const unsigned nDimB,
                     const unsigned *dimB, const bool isBroadCast) {
  cpu::__madd_broadcast(ptr, nDimA, dimA, nDimB, dimB, isBroadCast);
}

// Register the scalar CPU implementation when selected by the framework's
// backend setting or when AVX2 is unavailable on this CPU.
const bool cpu_add_registration = [] {
  const KernelType setting = get_global_kernel();
  const bool avx2_available = __builtin_cpu_supports("avx2");
  const bool prefer_avx2 =
      setting == KernelType::AVX2 || setting == KernelType::AUTO ||
      setting == KernelType::GPU || setting == KernelType::AVX ||
      setting == KernelType::AVX512;
  if (prefer_avx2 && avx2_available)
    return false;

  static const kernel_registrar registrar{
      kernel_signature{"add",
                       {DataType::tf_float64, DataType::tf_float64},
                       DataType::tf_float64,
                       device::cpu,
                       "cpu_scalar"},
      &cpu_add_adapter};
  return true;
}();

} // namespace

} // namespace tf::kernel::add
