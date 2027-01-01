#include <cstddef>
#include <string>

// Library Headers
#include "broadcast_validation.hpp"
#include "kernel_dispatch.hpp"
#include "kernelmanager.h"
#include "opskernel.h"
#include <api/kernel_api.h>

REGISTER_OPS(tf::ops::type::sub,
             [](const tf::ops::config &) -> tf::ops::behavior * {
               return new Opssub{};
             });

void Opssub::addGradGraph(Graph *gradient_graph) {
  // .......... reverse mode autodiff graph .........
  //
  //             [inputs[n]]
  //                 |
  //             [[add]...]
  //                 |
  //          [output_gradient]
  //
  // ........................ End .....................

  std::vector<TensorBase *> incoming_gradients =
      gradient_graph->getGradient(this);
  TensorBase *tensor_ptr[2];

  // graph setup for accumulating incoming gradients y' = sum ( z' )
  if (incoming_gradients.size()) {
    TensorBase *intermediate_gradient_sum;

    intermediate_gradient_sum = make_float64_copy(this->output);
    intermediate_gradient_sum->initDataScalar(0.0);
    int i = 0;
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

  if (!this->isBroadCast) {

    // for first input we can directly push the incoming gradient to previous
    // layer
    this->outgoing_gradients.push_back(this->incoming_gradient);

    // for second input we need to calculate broadcast dimentions and then do a
    // reduction sum then push the incoming gradient to previous layer.

    TensorBase *tensor_negative_ones =
        make_float64_copy(this->inputs[1]);
    tensor_negative_ones->initDataScalar(-1.0);

    TensorBase *negative_tensor_output =
        make_float64_copy(this->inputs[1]);

    tensor_ptr[0] = this->incoming_gradient;
    tensor_ptr[1] = tensor_negative_ones;

    Ops *ops_mul = new Opsmul();
    ops_mul->initializeinputs(tensor_ptr);
    ops_mul->initializeoutput(negative_tensor_output);

    gradient_graph->addGradientNode(ops_mul);
    gradient_graph->addGradientNode(this->incoming_gradient);
    gradient_graph->addGradientNode(tensor_negative_ones);
    gradient_graph->addGradientNode(negative_tensor_output);
    gradient_graph->addGradientEdge(this->incoming_gradient, ops_mul);
    gradient_graph->addGradientEdge(tensor_negative_ones, ops_mul);
    gradient_graph->addGradientEdge(ops_mul, negative_tensor_output);

    this->outgoing_gradients.push_back(negative_tensor_output);

  } else {
    // for first input we can directly push the incoming gradient to previous
    // layer
    this->outgoing_gradients.push_back(this->incoming_gradient);

    // for second input we need to calculate broadcast dimentions and then do a
    // reduction sum then push the incoming gradient to previous layer.
    TensorBase *reduction_result = make_float64_storage();
    tf::ops::config reduction_cfg;
    reduction_cfg.set(std::string(tf::ops::parameter::reduction_dims),
                      this->broadCastAxies);
    Opsreducesum *opsreducesum = new Opsreducesum();
    opsreducesum->setConfig(reduction_cfg);
    opsreducesum->configure(opsreducesum->getConfig());
    opsreducesum->initializeinputs(&this->incoming_gradient);
    opsreducesum->initializeoutput(reduction_result);

    TensorBase *tensor_negative_ones =
        make_float64_copy(opsreducesum->getoutput());
    tensor_negative_ones->initDataScalar(-1.0);
    TensorBase *tensor_multiple_result =
        make_float64_storage();

    Ops *opsmul = new Opsmul();

    tensor_ptr[0] = reduction_result;
    tensor_ptr[1] = tensor_negative_ones;
    opsmul->initializeinputs(tensor_ptr);
    opsmul->initializeoutput(tensor_multiple_result);

    gradient_graph->addGradientNode(opsreducesum);
    gradient_graph->addGradientNode(this->incoming_gradient);
    gradient_graph->addGradientNode(reduction_result);
    gradient_graph->addGradientEdge(this->incoming_gradient, opsreducesum);
    gradient_graph->addGradientEdge(opsreducesum, reduction_result);

    gradient_graph->addGradientNode(opsmul);
    gradient_graph->addGradientNode(tensor_negative_ones);
    gradient_graph->addGradientNode(tensor_multiple_result);
    gradient_graph->addGradientEdge(reduction_result, opsmul);
    gradient_graph->addGradientEdge(tensor_negative_ones, opsmul);
    gradient_graph->addGradientEdge(opsmul, tensor_multiple_result);

    this->outgoing_gradients.push_back(tensor_multiple_result);
  }
}

void Opssub::compute() {
  unsigned j = 0;
  if (!this->isPreInitializationDone) {
    for (unsigned i = 0; i < inputs[0]->getNoOfDimensions(); ++i) {
      if (j < inputs[1]->getNoOfDimensions()) {
        if (inputs[0]->getDimensions()[i] == inputs[1]->getDimensions()[j]) {
          this->broadCastDimensionSizes.push_back(
              inputs[1]->getDimensions()[j++]);
        } else if (inputs[0]->getDimensions()[i] !=
                       inputs[1]->getDimensions()[j] &&
                   inputs[1]->getDimensions()[j] == 1) {
          broadCastDimensionSizes.push_back(inputs[1]->getDimensions()[j++]);
          this->broadCastAxies.push_back(i);
          this->isBroadCast = true;
        } else {
          throw std::runtime_error(
              "Dimension of input a is not a match with input "
              "b. and also not broadcasting compatable");
        }
      } else {
        this->broadCastAxies.push_back(i);
        this->broadCastDimensionSizes.push_back(1);
        this->isBroadCast = true;
      }
    }
    this->isPreInitializationDone = true;
  }

  std::float64_t *ptr[3];
  ptr[0] = float64_data(inputs[0]);
  ptr[1] = float64_data(inputs[1]);
  ptr[2] = float64_data(output);

  /* kernel dispatch*/
  this->kernel_dispatch(ptr, inputs[0]->getNoOfDimensions(),
                        inputs[0]->getDimensions(),
                        broadCastDimensionSizes.size(),
                        broadCastDimensionSizes.data(), isBroadCast);
}

void Opssub::initializeinputs(TensorBase **inputs) {
  validate_elementwise_operands(inputs);
  this->inputs.push_back(inputs[0]);
  this->inputs.push_back(inputs[1]);
}

void Opssub::initializeoutput(TensorBase *output) {
  this->output = output;

  this->output->copyFrom(inputs[0]);
}

void Opssub::printinputs() {
  for (unsigned i = 0; i < 2; i++) {
    std::cout << "Input: " << i << "\n";
    inputs[i]->printData();
  }
}

void Opssub::printoutput() {
  std::cout << "output:\n";
  output->printData();
  std::cout << "\n";
}

TensorBase *
Opssub::getOutgoingGradientTensor(TensorBase *gradient_input) {
  auto it = std::find(inputs.begin(), inputs.end(), gradient_input);
  TensorBase *ptr = nullptr;
  if (inputs.end() != it) {
    int idx = std::distance(inputs.begin(), it);
    ptr = outgoing_gradients[idx];
  }
  return ptr;
}

TensorBase *
Opssub::getIncomingGradientTensor(TensorBase *tensor) {
  return incoming_gradient;
}

void Opssub::kernel_dispatch(std::float64_t **ptr, const unsigned nDimA,
                             const unsigned *dimA, const unsigned nDimB,
                             const unsigned *dimB, const bool isBroadCast) {
  const tf::dispatch::device legacy_dev =
      (inputs[0]->getDataType() == DataType::tf_float64)
          ? tf::dispatch::selected_device()
          : tf::dispatch::device::cpu;
  const tf::kernel::device dev = (legacy_dev == tf::dispatch::device::cuda)
                                     ? tf::kernel::device::cuda
                                     : tf::kernel::device::cpu;

  tf::kernel::kernel_request request{
      tf::kernel::kernel_signature{
          std::string(tf::ops::type::sub),
          {inputs[0]->getDataType(), inputs[1]->getDataType()},
          output->getDataType(),
          dev,
          ""},
      std::nullopt};

  tf::kernel::kernel_arguments arguments;
  arguments.push(ptr);
  arguments.push(nDimA);
  arguments.push(dimA);
  arguments.push(nDimB);
  arguments.push(dimB);
  arguments.push(isBroadCast);
  (void)tf::kernel::execute_kernel(request, arguments);
}
