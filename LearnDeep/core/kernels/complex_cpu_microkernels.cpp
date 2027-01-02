// Registration of existing scalar CPU complex microkernels (matmul/reducesum/transpose/softmax).
// No new kernel math: adapters forward to existing LAS implementations.

#include <core/kernels/kernel_registration.hpp>

#include <core/kernels/las/CPULibrary.h>

#include <stdfloat>

namespace tf::kernel::complex_cpu {

namespace {

void cpu_matmul_adapter(std::float64_t **ptr, unsigned *arr) {
  cpu::__matmul(ptr, arr);
}

const kernel_registrar reg_matmul{
    kernel_signature{"matmul",
                     {DataType::tf_float64, DataType::tf_float64},
                     DataType::tf_float64, device::cpu, "cpu_scalar"},
    &cpu_matmul_adapter};

void cpu_reducesum_adapter(std::float64_t **ptr, unsigned *arr) {
  cpu::__mreducesum(ptr, arr);
}

const kernel_registrar reg_reducesum{
    kernel_signature{"reducesum", {DataType::tf_float64}, DataType::tf_float64,
                     device::cpu, "cpu_scalar"},
    &cpu_reducesum_adapter};

void cpu_transpose_adapter(std::float64_t **ptr, unsigned *arr) {
  // Existing optimized transpose used by Op.
  cpu::__mtiled_transpose(ptr, arr);
}

const kernel_registrar reg_transpose{
    kernel_signature{"transpose", {DataType::tf_float64}, DataType::tf_float64,
                     device::cpu, "cpu_scalar"},
    &cpu_transpose_adapter};

void cpu_softmax_adapter(std::float64_t **ptr, unsigned axis,
                         unsigned vector_length, unsigned inner_stride,
                         unsigned outer_stride) {
  cpu::__msoftmax(ptr, axis, vector_length, inner_stride, outer_stride);
}

const kernel_registrar reg_softmax{
    kernel_signature{"softmax", {DataType::tf_float64}, DataType::tf_float64,
                     device::cpu, "cpu_scalar"},
    &cpu_softmax_adapter};

} // namespace

} // namespace tf::kernel::complex_cpu
