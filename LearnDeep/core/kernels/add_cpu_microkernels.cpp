// Registration of the existing scalar CPU add microkernel.
// No new kernel math is introduced here: the adapter forwards directly to
// cpu::__madd_broadcast in <core/kernels/las/CPULibrary.h>.

#include <core/kernels/kernel_registration.hpp>

#include <core/kernels/las/CPULibrary.h>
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

// Register the scalar CPU implementation whenever this translation unit is
// linked. Runtime backend preference is evaluated at dispatch time (Phase 9),
// not during registration.
const kernel_registrar cpu_add_registration{
    kernel_signature{"add",
                     {DataType::tf_float64, DataType::tf_float64},
                     DataType::tf_float64,
                     device::cpu,
                     "cpu_scalar"},
    &cpu_add_adapter};

} // namespace

} // namespace tf::kernel::add
