#include <cstddef>
#include <string>

// Library Headers
#include "broadcast_validation.hpp"
#include "kernel_dispatch.hpp"
#include "kernelmanager.h"
#include "opskernel.h"
#include <api/kernel_api.h>

REGISTER_OPS(tf::ops::type::add,
             [](const tf::ops::config &) -> tf::ops::behavior * {
               return new Opsadd{};
             });

void Opsadd::addGradGraph(Graph *gradient_graph) {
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
    for (unsigned i = 0; i < 2; i++)
      this->outgoing_gradients.push_back(this->incoming_gradient);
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

    gradient_graph->addGradientNode(opsreducesum);
    gradient_graph->addGradientNode(this->incoming_gradient);
    gradient_graph->addGradientNode(reduction_result);
    gradient_graph->addGradientEdge(this->incoming_gradient, opsreducesum);
    gradient_graph->addGradientEdge(opsreducesum, reduction_result);

    this->outgoing_gradients.push_back(reduction_result);
  }
}

void Opsadd::compute() {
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
              "b. and also not broad casting compatable");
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

void Opsadd::initializeinputs(TensorBase **inputs) {
  validate_elementwise_operands(inputs);
  this->inputs.push_back(inputs[0]);
  this->inputs.push_back(inputs[1]);
}

void Opsadd::initializeoutput(TensorBase *output) {
  this->output = output;
  bool flag = false;
  if (this->inputs[0]->getNoOfDimensions() ==
      this->output->getNoOfDimensions()) {
    for (int i = 0; i < this->inputs[0]->getNoOfDimensions(); i++) {
      if (this->output->getDimensions()[i] !=
          this->inputs[0]->getDimensions()[i]) {
        flag = true;
        break;
      }
    }
  } else {
    flag = true;
  }

  if (flag)
    this->output->reshape(inputs[0]->getNoOfDimensions(),
                          inputs[0]->getDimensions());

  // this->output->copyFrom(inputs[0]);
}

void Opsadd::printinputs() {
  unsigned i;
  for (i = 0; i < 2; i++) {
    std::cout << "Input: " << i << "\n";
    inputs[i]->printData();
  }
}

void Opsadd::printoutput() {
  std::cout << "output:\n";
  output->printData();
  std::cout << "\n";
}

TensorBase *
Opsadd::getOutgoingGradientTensor(TensorBase *gradient_input) {
  auto it = std::find(inputs.begin(), inputs.end(), gradient_input);
  TensorBase *ptr = nullptr;
  if (inputs.end() != it) {
    int idx = std::distance(inputs.begin(), it);
    ptr = outgoing_gradients[idx];
  }
  return ptr;
}

TensorBase *
Opsadd::getIncomingGradientTensor(TensorBase *tensor) {
  return incoming_gradient;
}

void Opsadd::kernel_dispatch(std::float64_t **ptr, const unsigned nDimA,
                             const unsigned *dimA, const unsigned nDimB,
                             const unsigned *dimB, const bool isBroadCast) {
  // Operation semantics (shape, broadcasting, dtype) are validated by
  // initializeinputs() and compute(). This Op only formulates the execution
  // request; implementation resolution happens in the public kernel API.
  const tf::dispatch::device legacy_dev =
      (inputs[0]->getDataType() == DataType::tf_float64)
          ? tf::dispatch::selected_device()
          : tf::dispatch::device::cpu;
  const tf::kernel::device dev = (legacy_dev == tf::dispatch::device::cuda)
                                     ? tf::kernel::device::cuda
                                     : tf::kernel::device::cpu;

  tf::kernel::kernel_request request{
      tf::kernel::kernel_signature{
          std::string(tf::ops::type::add),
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
