#include <cstddef>
#include <string>

#include <api/ops_api.h>
// Thirdparty header
#include <absl/log/log.h>

// Tensor headers

#include "kernelmanager.h"
#include <core/ops/opskernel.h>
#include <api/kernel_api.h>

REGISTER_OPS(tf::ops::type::greater_than_zero,
             [](const tf::ops::config &) -> tf::ops::behavior * {
               return new Opsgreaterthanzero{};
             });

void Opsgreaterthanzero::compute() {
  std::float64_t *ptr[2] = {float64_data(inputs[0]), float64_data(output)};
  const unsigned nDim = this->inputs[0]->getNoOfDimensions();
  const unsigned *dims = this->inputs[0]->getDimensions();

  tf::kernel::device req_dev = tf::kernel::device::cpu;
  if (this->inputs[0]->getDataType() == DataType::tf_float64) {
    const KernelType kt = get_global_kernel();
    // Legacy behavior: GTZ had no GPU implementation; GPU/AUTO fell back to AVX2/CPU.
    // So we keep request on CPU (dispatcher picks avx2/cpu_scalar by preference).
    (void)kt;
    req_dev = tf::kernel::device::cpu;
  }

  tf::kernel::kernel_request request{
      tf::kernel::kernel_signature{std::string(tf::ops::type::greater_than_zero),
                                   {inputs[0]->getDataType()},
                                   output->getDataType(),
                                   req_dev,
                                   ""},
      std::nullopt};

  tf::kernel::kernel_arguments arguments;
  arguments.push(ptr);
  arguments.push(nDim);
  arguments.push(dims);
  (void)tf::kernel::execute_kernel(request, arguments);
}
void Opsgreaterthanzero::initializeinputs(TensorBase **inputs) {
  this->inputs.push_back(inputs[0]);
}

void Opsgreaterthanzero::initializeoutput(TensorBase *output) {
  this->output = output;

  this->output->copyFrom(inputs[0]);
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

TensorBase *Opsgreaterthanzero::getOutgoingGradientTensor(
    TensorBase *gradient_input) {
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
  (void)ptr; (void)nDim; (void)dims;
  // Legacy entry point retained for compatibility; execution is routed through
  // tf::kernel::execute_kernel in compute().
}
