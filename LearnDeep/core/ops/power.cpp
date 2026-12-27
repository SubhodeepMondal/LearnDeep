#ifdef ENABLE_CUDA
#include <api/ops_api.h>
#include <core/LAS/gpu_interface.cuh>
#endif

// Thirdparty header
#include <absl/log/log.h>
#include <cmath>

// Tensor headers

#include "kernelmanager.h"
#include <core/LAS/CPULibrary.h>
#include <core/LAS/avx2_micro_kernels.h>
#include <core/ops/opskernel.h>

REGISTER_OPS(tf::ops::type::pow,
             [](const tf::ops::config &) -> tf::ops::behavior * {
               return new Opspower{};
             });

Opspower::~Opspower() {}

void Opspower::compute() {
  const unsigned exponent = this->param_or<unsigned>(tf::ops::parameter::exponent, 0u);
  if (exponent == 0)
    output->initDataScalar(1);
  else {
    unsigned n_elements = 1;
    for (unsigned i = 0; i < inputs[0]->getNoOfDimensions(); i++) {
      n_elements *= inputs[0]->getDimensions()[i];
    }

    const std::float64_t *input_data = float64_data(inputs[0]);
    std::float64_t *output_data = float64_data(output);

#pragma omp parallel for
    for (unsigned i = 0; i < n_elements; i++) {
      output_data[i] = std::pow(input_data[i], exponent);
    }
  }
}

void Opspower::addGradGraph(Graph *gradient_graph) {
  // .......... reverse mode autodiff graph .........
  //
  //             [inputs[0]]
  //                 |
  //              [power]
  //                 |
  //        [temp_grad_tensor[0]]
  //                 |
  //              [scale]
  //                 |
  //        [temp_grad_tensor[1]]  *  [[incoming_gradients]...]
  //                           [[add]...]
  //                              |
  //                      [output_gradient]
  //
  // ........................ End .....................

  TensorBase *tensor_ptr[2];
  TensorBase **intermediate_gradients;
  std::vector<TensorBase *> incoming_gradients =
      gradient_graph->getGradient(this);

  // graph setup for accumulating incoming gradients y' = sum ( z' )
  if (incoming_gradients.size()) {

    // graph setup for  x' = sum ( z' * d/dx )
    TensorBase *intermediate_gradient_sum;
    intermediate_gradient_sum = make_float64_copy(this->output);
    intermediate_gradient_sum->initDataScalar(0.0);

    for (TensorBase *inc_grad_tensor : incoming_gradients) {

      // input initialization
      tensor_ptr[0] = intermediate_gradient_sum;
      tensor_ptr[1] = inc_grad_tensor;

      Ops *ops_add = new Opsadd();
      ops_add->initializeinputs(tensor_ptr);

      gradient_graph->addGradientNode(ops_add);
      gradient_graph->addGradientNode(tensor_ptr[0]);
      gradient_graph->addGradientNode(tensor_ptr[1]);
      gradient_graph->addGradientEdge(tensor_ptr[0], ops_add);
      gradient_graph->addGradientEdge(tensor_ptr[1], ops_add);

      // output initialization
      intermediate_gradient_sum = make_float64_copy(this->output);
      intermediate_gradient_sum->initDataScalar(0.0);

      ops_add->initializeoutput(intermediate_gradient_sum);
      gradient_graph->addGradientNode(intermediate_gradient_sum);
      gradient_graph->addGradientEdge(ops_add, intermediate_gradient_sum);
    }
    this->incoming_gradient = intermediate_gradient_sum;
  } else {
    this->incoming_gradient = make_float64_copy(this->output);
    this->incoming_gradient->initDataScalar(1.0);
  }

  TensorBase *temp_grad_tensors[2];

  // initializing temp variables for grad calculation
  temp_grad_tensors[0] = make_float64_copy(inputs[0]);
  temp_grad_tensors[1] = make_float64_copy(inputs[0]);
  temp_grad_tensors[1]->initDataScalar(1.0);

  // graph setup for calculating derivation temp_grad_tensorsf power
  // operations graph setup for x ^ (n-1)
  const unsigned exponent = this->param_or<unsigned>(tf::ops::parameter::exponent, 0u);
  tf::ops::config power_cfg;
  power_cfg.set(std::string(tf::ops::parameter::exponent),
                exponent > 0 ? exponent - 1 : 0u);
  Opspower *ops_power = new Opspower();
  ops_power->setConfig(power_cfg);
  ops_power->configure(ops_power->getConfig());
  ops_power->initializeinputs(this->inputs.data());
  ops_power->initializeoutput(temp_grad_tensors[0]);

  gradient_graph->addGradientNode(this->inputs[0]);
  gradient_graph->addGradientNode(temp_grad_tensors[0]);
  gradient_graph->addGradientNode(ops_power);

  gradient_graph->addGradientEdge(this->inputs[0], ops_power);
  gradient_graph->addGradientEdge(ops_power, temp_grad_tensors[0]);

  // graph setup for  n * x
  tf::ops::config scale_cfg;
  scale_cfg.set(std::string(tf::ops::parameter::scale),
                static_cast<std::float64_t>(exponent));
  Opsscale *ops_scale = new Opsscale();
  ops_scale->setConfig(scale_cfg);
  ops_scale->configure(ops_scale->getConfig());
  ops_scale->initializeinputs(&temp_grad_tensors[0]);
  ops_scale->initializeoutput(temp_grad_tensors[1]);

  gradient_graph->addGradientNode(temp_grad_tensors[0]);
  gradient_graph->addGradientNode(temp_grad_tensors[1]);
  gradient_graph->addGradientNode(ops_scale);

  gradient_graph->addGradientEdge(temp_grad_tensors[0], ops_scale);
  gradient_graph->addGradientEdge(ops_scale, temp_grad_tensors[1]);

  // graph setup for d/dx[i] * z'
  Ops *ops_mul = new Opsmul();
  tensor_ptr[0] = temp_grad_tensors[1];
  tensor_ptr[1] = this->incoming_gradient;

  // input initialization
  ops_mul->initializeinputs(tensor_ptr);
  gradient_graph->addGradientNode(ops_mul);
  gradient_graph->addGradientNode(tensor_ptr[0]);
  gradient_graph->addGradientNode(tensor_ptr[1]);
  gradient_graph->addGradientEdge(tensor_ptr[0], ops_mul);
  gradient_graph->addGradientEdge(tensor_ptr[1], ops_mul);

  // output initialization
  this->outgoing_gradients[0] = make_float64_copy(this->inputs[0]);
  ops_mul->initializeoutput(this->outgoing_gradients[0]);
  gradient_graph->addGradientNode(this->outgoing_gradients[0]);
  gradient_graph->addGradientEdge(ops_mul, this->outgoing_gradients[0]);
  // End of d/dx[i] * z'
}

void Opspower::initializeinputs(TensorBase **inputs) {
  this->inputs.push_back(inputs[0]);
}

void Opspower::initializeoutput(TensorBase *output) {
  this->output = output;

  this->output->copyFrom(inputs[0]);
}

void Opspower::printinputs() {
  unsigned i;
  for (i = 0; i < 1; i++) {
    std::cout << "Input: " << i << "\n";
    inputs[i]->printData();
  }
}

void Opspower::printoutput() {
  std::cout << "output:\n";
  output->printData();
  std::cout << "\n";
}

TensorBase *
Opspower::getOutgoingGradientTensor(TensorBase *gradient_input) {
  if (inputs[0] == gradient_input)
    return outgoing_gradients[0];
  else {
    LOG(FATAL) << "Requested gradint for the tensor doesn't exist.\n";
    return NULL;
  }
}

std::vector<TensorBase *>
Opspower::getAllOutgoingGradientTensors() {
  std::vector<TensorBase *> gradient_tensors;
  gradient_tensors.push_back(outgoing_gradients[0]);
  return gradient_tensors;
}

void Opspower::kernel_dispatch(std::float64_t **ptr, const unsigned *DimA,
                               const unsigned ndimA) {

  KernelType kernel = get_global_kernel();
#ifdef ENABLE_CUDA
  bool gpu_available = true;
#else
  bool gpu_available = false;
#endif

  switch (kernel) {

  case KernelType::GPU:
#ifdef ENABLE_CUDA
  {

    double *d_arr[3];
    d_arr[0] = reinterpret_cast<double *>(ptr[0]);
    d_arr[1] = reinterpret_cast<double *>(ptr[1]);
    d_arr[2] = reinterpret_cast<double *>(ptr[2]);

    gpu::gpu_mat_hadamard_mul_f64(d_arr, DimA, ndimA);
  }
#else
    throw std::runtime_error("GPU kernel requested but CUDA not enabled");
#endif
  break;

  case KernelType::AVX2:
    if (__builtin_cpu_supports("avx2")) {
      avx2::avx2_mul_f64(ptr, DimA);
    } else {
      throw std::runtime_error("AVX2 not supported on this CPU");
    }
    break;

  case KernelType::CPU_SCALAR:
    cpu::__melementwisemul(ptr, DimA);
    break;
  case KernelType::AUTO:
  default:
#ifdef ENABLE_CUDA
  {
    double *d_arr[3];
    d_arr[0] = reinterpret_cast<double *>(ptr[0]);
    d_arr[1] = reinterpret_cast<double *>(ptr[1]);
    d_arr[2] = reinterpret_cast<double *>(ptr[2]);

    gpu::gpu_mat_hadamard_mul_f64(d_arr, DimA, ndimA);
  }
#else
    if (__builtin_cpu_supports("avx2")) {
      avx2::avx2_mul_f64(ptr, DimA);
    } else {
      cpu::__melementwisemul(ptr, DimA);
    }
#endif
  break;
  }
}
