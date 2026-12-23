#ifdef ENABLE_CUDA
#include <api/ops_api.h>
#include <core/LAS/gpu_interface.cuh>
#endif

// Thirdparty header
#include <absl/log/log.h>

// Tensor headers

#include "kernelmanager.h"
#include <core/LAS/CPULibrary.h>
#include <core/LAS/avx2_micro_kernels.h>
#include <core/ops/opskernel.h>
#include <core/ops/kernel_dispatch.hpp>

REGISTER_OPS(tf::ops::type::greater_than_zero,
             [](const tf::ops::config &) -> tf::ops::behavior * {
               return new Opsgreaterthanzero{};
             });

void Opsgreaterthanzero::compute() {
  unsigned nElem = 1;
  for (unsigned i = 0; i < this->inputs[0]->getNoOfDimensions(); ++i)
    nElem *= this->inputs[0]->getDimensions()[i];
  const tf::dispatch::device dev =
      (this->inputs[0]->getDataType() == DataType::tf_float64)
          ? tf::dispatch::selected_device()
          : tf::dispatch::device::cpu;
  tf::dispatch::unary_context ctx{
      this->inputs[0]->getNoOfDimensions(),
      this->inputs[0]->getDimensions(),
      nElem,
      dev};
  tf::dispatch::run_greater_than_zero(this->inputs[0], this->output, ctx);
}
void Opsgreaterthanzero::initializeinputs(Tensor<std::float64_t> **inputs) {
  this->inputs.push_back(inputs[0]);
}

void Opsgreaterthanzero::initializeoutput(Tensor<std::float64_t> *output) {
  this->output = output;

  *(this->output) = *(inputs[0]);
}

void Opsgreaterthanzero::printinputs() {
  unsigned i;
  for (i = 0; i < 1; i++) {
    std::cout << "Input: " << i << "\n";
    inputs[i]->printData();
  }
}

void Opsgreaterthanzero::printoutput() {
  std::cout << "output:\n";
  output->printData();
  std::cout << "\n";
}

Tensor<std::float64_t> *Opsgreaterthanzero::getOutgoingGradientTensor(
    Tensor<std::float64_t> *gradient_input) {
  if (inputs[0] == gradient_input)
    return outgoing_gradient;
  else {
    LOG(FATAL) << "Requested gradint for the tensor doesn't exist.\n";
    return NULL;
  }
}

void Opsgreaterthanzero::kernel_dispatch(std::float64_t **ptr,
                                         const unsigned nDim,
                                         unsigned const *dims) {

  KernelType kernel = get_global_kernel();
#ifdef ENABLE_CUDA
  bool gpu_available = true;
#else
  bool gpu_available = false;
#endif

  switch (kernel) {

  case KernelType::GPU:
    if (!this->warning_handled) {
      std::cerr << "GPU kernel requested but greater_than_zero has no GPU "
                   "implementation, falling back to AVX2 kernel\n";
      this->warning_handled = true;
    }
  case KernelType::AVX2:
    if (__builtin_cpu_supports("avx2")) {
      avx2::avx2_greater_than_zero_f64(ptr, const_cast<unsigned *>(dims), nDim);
    } else {
      throw std::runtime_error("AVX2 not supported on this CPU");
    }
    break;

  case KernelType::CPU_SCALAR:
    cpu::__mgreaterthanzero(ptr, dims, nDim);
    break;
  case KernelType::AUTO:
  default:
    if (__builtin_cpu_supports("avx2")) {
      avx2::avx2_greater_than_zero_f64(ptr, const_cast<unsigned *>(dims), nDim);
    } else {
      cpu::__mgreaterthanzero(ptr, dims, nDim);
    }
    break;
  }
}
