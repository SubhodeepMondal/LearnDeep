// Registration of existing scalar CPU unary/elementwise microkernels.
// No new kernel math: adapters forward to existing LAS implementations.

#include <core/kernels/kernel_registration.hpp>

#include <core/kernels/las/CPULibrary.h>

#include <stdfloat>

namespace tf::kernel::unary_cpu {

namespace {

// relu: ptr[2] = {input, output}, nDim, dims
void cpu_relu_adapter(std::float64_t **ptr, const unsigned nDim,
                      const unsigned *dims) {
  cpu::__mrelu(ptr, nDim, dims);
}

const kernel_registrar reg_relu{
    kernel_signature{"relu", {DataType::tf_float64}, DataType::tf_float64,
                     device::cpu, "cpu_scalar"},
    &cpu_relu_adapter};

// greater_than_zero: ptr[2] = {input, output}, nDim, dims
void cpu_gtz_adapter(std::float64_t **ptr, const unsigned nDim,
                     const unsigned *dims) {
  cpu::__mgreaterthanzero(ptr, dims, nDim);
}

const kernel_registrar reg_gtz{
    kernel_signature{"greater_than_zero", {DataType::tf_float64},
                     DataType::tf_float64, device::cpu, "cpu_scalar"},
    &cpu_gtz_adapter};

// sqrt: ptr[2] = {input, output}, arr[2] = {x,y}
void cpu_sqrt_adapter(std::float64_t **ptr, unsigned *arr) {
  cpu::__msqrt(ptr, arr);
}

const kernel_registrar reg_sqrt{
    kernel_signature{"sqrt", {DataType::tf_float64}, DataType::tf_float64,
                     device::cpu, "cpu_scalar"},
    &cpu_sqrt_adapter};

// sigmoid: ptr[2] = {input, output}, arr[2] = {x,y}
void cpu_sigmoid_adapter(std::float64_t **ptr, unsigned *arr) {
  cpu::__msigmoid(ptr, arr);
}

const kernel_registrar reg_sigmoid{
    kernel_signature{"sigmoid", {DataType::tf_float64}, DataType::tf_float64,
                     device::cpu, "cpu_scalar"},
    &cpu_sigmoid_adapter};

// log: ptr[2] = {input, output}, arr = [nDim, dim0, ...]
void cpu_log_adapter(std::float64_t **ptr, unsigned *arr) {
  cpu::__mlog(ptr, arr);
}

const kernel_registrar reg_log{
    kernel_signature{"log", {DataType::tf_float64}, DataType::tf_float64,
                     device::cpu, "cpu_scalar"},
    &cpu_log_adapter};

// scale: ptr[3] = {input, scale_factor_ptr, output}, arr[2] = {x,y}
void cpu_scale_adapter(std::float64_t **ptr, unsigned *arr) {
  cpu::__mscalermul(ptr, arr);
}

const kernel_registrar reg_scale{
    kernel_signature{"scale", {DataType::tf_float64}, DataType::tf_float64,
                     device::cpu, "cpu_scalar"},
    &cpu_scale_adapter};

} // namespace

} // namespace tf::kernel::unary_cpu
