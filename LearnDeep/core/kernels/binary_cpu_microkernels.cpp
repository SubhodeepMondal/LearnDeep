// Registration of existing scalar CPU binary microkernels (sub/mul/div).
// No new kernel math: adapters forward to existing LAS implementations.

#include <core/kernels/kernel_registration.hpp>

#include <core/kernels/las/CPULibrary.h>

#include <stdfloat>
#include <string>

namespace tf::kernel::binary {

namespace {

using binary_fn = void (*)(std::float64_t *const *const, const unsigned,
                           const unsigned *, const unsigned, const unsigned *,
                           const bool);

struct binary_spec {
  const char *op;
  binary_fn fn;
};

void register_cpu_binary(const binary_spec &spec) {
  static_cast<void>(spec);
}

template <binary_fn Fn>
void cpu_adapter(std::float64_t **ptr, const unsigned nDimA,
                 const unsigned *dimA, const unsigned nDimB,
                 const unsigned *dimB, const bool isBroadCast) {
  // Existing scalar CPU signatures take std::float64_t*const*const.
  std::float64_t *const *const cptr = ptr;
  Fn(cptr, nDimA, dimA, nDimB, dimB, isBroadCast);
}

const kernel_registrar reg_sub{
    kernel_signature{"sub",
                     {DataType::tf_float64, DataType::tf_float64},
                     DataType::tf_float64,
                     device::cpu,
                     "cpu_scalar"},
    &cpu_adapter<&cpu::__msub_broadcast>};

const kernel_registrar reg_mul{
    kernel_signature{"mul",
                     {DataType::tf_float64, DataType::tf_float64},
                     DataType::tf_float64,
                     device::cpu,
                     "cpu_scalar"},
    &cpu_adapter<&cpu::__mmul_broadcast>};

const kernel_registrar reg_div{
    kernel_signature{"div",
                     {DataType::tf_float64, DataType::tf_float64},
                     DataType::tf_float64,
                     device::cpu,
                     "cpu_scalar"},
    &cpu_adapter<&cpu::__mdiv_broadcast>};

} // namespace

} // namespace tf::kernel::binary
