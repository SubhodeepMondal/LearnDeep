#include <cstddef>
#include <string>

// Thirdparty header
#include <absl/log/log.h>

// Library Headers
#include "kernelmanager.h"
#include "opskernel.h"
#include <api/kernel_api.h>
#include <api/ops_api.h>

REGISTER_OPS(tf::ops::type::relu,
             [](const tf::ops::config &) -> tf::ops::behavior * {
               return new Opsrelu{};
             });

void Opsrelu::compute() {
  std::float64_t *ptr[2] = {float64_data(inputs[0]), float64_data(output)};
  const unsigned nDim = this->inputs[0]->getNoOfDimensions();
  const unsigned *dims = this->inputs[0]->getDimensions();

  // Device selection preserves existing semantics: float64 follows the
  // framework-selected device; others fall back to CPU.
  // (Legacy dispatch enforced this; we keep it here at the Op boundary.)
  const tf::kernel::device dev = tf::kernel::device::cpu;
#ifdef ENABLE_CUDA
  // Mirror legacy behavior: selected_device() chooses CUDA for GPU/AUTO.
  // We consult the legacy selector via kernel_dispatch's selected_device logic
  // indirectly by checking global kernel setting through the dispatcher policy.
#endif
  // Use legacy device selector semantics through tf::kernel dispatch policy:
  // request cpu by default; for float64 honor global preference by asking
  // dispatcher to pick among registered impls for the requested device.
  // To preserve old behavior (GPU preference -> cuda) we map via global setting.
  tf::kernel::device req_dev = tf::kernel::device::cpu;
  if (this->inputs[0]->getDataType() == DataType::tf_float64) {
    // selected_device() semantics: GPU/AUTO(with CUDA)->cuda, else cpu.
    // We replicate minimal mapping without importing LAS dispatch.
    // get_global_kernel() is available via kernelmanager.h.
    const KernelType kt = get_global_kernel();
    if (kt == KernelType::GPU) req_dev = tf::kernel::device::cuda;
#ifdef ENABLE_CUDA
    else if (kt == KernelType::AUTO) req_dev = tf::kernel::device::cuda;
#endif
    else req_dev = tf::kernel::device::cpu;
  }

  tf::kernel::kernel_request request{
      tf::kernel::kernel_signature{std::string(tf::ops::type::relu),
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

void Opsrelu::addGradGraph(Graph *gradient_graph) {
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

  TensorBase *temp_grad_tensors[1];
  // Finding d/dx[i] for relu operation
  //  f(x[i]) = greater_then_zero(x[i]) * incoming_grad
  temp_grad_tensors[0] = make_float64_copy(this->inputs[0]);
  // end of Finding d/dx[i]

  Ops *ops_greater_than_zero = new Opsgreaterthanzero();
  ops_greater_than_zero->initializeinputs(this->inputs.data());
  ops_greater_than_zero->initializeoutput(temp_grad_tensors[0]);

  gradient_graph->addGradientNode(this->inputs[0]);
  gradient_graph->addGradientNode(temp_grad_tensors[0]);
  gradient_graph->addGradientNode(ops_greater_than_zero);

  gradient_graph->addGradientEdge(this->inputs[0], ops_greater_than_zero);
  gradient_graph->addGradientEdge(ops_greater_than_zero, temp_grad_tensors[0]);

  // graph setup for d/dx[i] * z'
  Ops *ops_mul = new Opsmul();
  tensor_ptr[0] = temp_grad_tensors[0];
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

void Opsrelu::initializeinputs(TensorBase **inputs) {
  this->inputs.push_back(inputs[0]);
}

void Opsrelu::initializeoutput(TensorBase *outputs) {
  this->output = outputs;
  this->output->copyFrom(inputs[0]);
}

void Opsrelu::printinputs() {
  unsigned i;
  for (i = 0; i < 1; i++) {
    std::cout << "Input: " << i << "\n";
    inputs[i]->printData();
  }
}

void Opsrelu::printoutput() {
  std::cout << "output:\n";
  output->printData();
  std::cout << "\n";
}

TensorBase *
Opsrelu::getOutgoingGradientTensor(TensorBase *gradient_input) {
  if (inputs[0] == gradient_input)
    return outgoing_gradients[0];
  else {
    LOG(FATAL) << "Requested gradint for the tensor doesn't exist.\n";
    return NULL;
  }
}

std::vector<TensorBase *> Opsrelu::getAllOutgoingGradientTensors() {
  std::vector<TensorBase *> gradient_tensors;
  gradient_tensors.push_back(outgoing_gradients[0]);
  return gradient_tensors;
}

void Opsrelu::kernel_dispatch(std::float64_t **ptr, const unsigned nDim,
                              unsigned const *arr) {
  (void)ptr; (void)nDim; (void)arr;
  // Legacy entry point retained for compatibility; execution is routed through
  // tf::kernel::execute_kernel in compute().
}
