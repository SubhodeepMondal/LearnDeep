#include <cstddef>
#include <iterator>
#include <string>

// Library Headers
#include "broadcast_validation.hpp"
#include "kernel_dispatch.hpp"
#include "kernelmanager.h"
#include "opskernel.h"
#include <api/kernel_api.h>

REGISTER_OPS(tf::ops::type::div,
             [](const tf::ops::config &) -> tf::ops::behavior * {
               return new Opsdiv{};
             });

void Opsdiv::compute() {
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

void Opsdiv::addGradGraph(Graph *gradient_graph) {
  // .......... reverse mode autodiff graph .........
  //
  //             [inputs[n]]
  //                 |
  //        [temp_grad_tensor[n]]  *  [[incoming_gradients]...]
  //                           [[add]...]
  //                              |
  //                      [output_gradient]
  //
  // ........................ End .....................

  TensorBase *tensor_ptr[2];
  std::vector<TensorBase *> incoming_gradients =
      gradient_graph->getGradient(this);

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

  for (unsigned i = 0; i < 2; i++) {
    // Finding d/dx[i] for division operation
    //  f(x[i]) = x[i] * x_b
    //  f'(x[i]) = x_b
    // end of Finding d/dx[i]

    // graph setup for d/dx[i] * z'
    Ops *ops_mul = new Opsdiv();
    tensor_ptr[0] = this->inputs[(2 - i - 1) % 2];
    tensor_ptr[1] = this->incoming_gradient;

    // input initialization
    ops_mul->initializeinputs(tensor_ptr);
    gradient_graph->addGradientNode(ops_mul);
    gradient_graph->addGradientNode(tensor_ptr[0]);
    gradient_graph->addGradientNode(tensor_ptr[1]);
    gradient_graph->addGradientEdge(tensor_ptr[0], ops_mul);
    gradient_graph->addGradientEdge(tensor_ptr[1], ops_mul);

    // output initialization
    this->outgoing_gradients[i] = make_float64_copy(this->inputs[i]);
    ops_mul->initializeoutput(this->outgoing_gradients[i]);
    gradient_graph->addGradientNode(this->outgoing_gradients[i]);
    gradient_graph->addGradientEdge(ops_mul, this->outgoing_gradients[i]);
    // End of d/dx[i] * z'
  }
}

void Opsdiv::initializeinputs(TensorBase **inputs) {
  validate_elementwise_operands(inputs);
  unsigned i;
  // this->inputs = new TensorBase *[this->no_of_inputs];

  for (i = 0; i < 2; i++) {
    this->inputs.push_back(inputs[i]);
  }
}

void Opsdiv::initializeoutput(TensorBase *output) {
  this->output = output;
  this->output->copyFrom(inputs[0]);
}

void Opsdiv::printinputs() {
  unsigned i;
  for (i = 0; i < 2; i++) {
    std::cout << "Input: " << i << "\n";
    inputs[i]->printData();
  }
}

void Opsdiv::printoutput() {
  std::cout << "output:\n";
  output->printData();
  std::cout << "\n";
}

TensorBase *
Opsdiv::getOutgoingGradientTensor(TensorBase *gradient_input) {
  int i, it;
  bool flag = false;
  for (i = 0; i < 2; i++)
    if (this->inputs[i] == gradient_input) {
      it = i;
      flag = true;
      break;
    }

  if (flag) {
    // LOG(INFO) << "Requested gradint for the tensor found.\n";
    return this->outgoing_gradients[it];
  } else {
    // LOG(FATAL) << "Requested gradint for the tensor doesn't exist.\n";
    return NULL;
  }
}

void Opsdiv::kernel_dispatch(std::float64_t **ptr, const unsigned nDimA,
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
          std::string(tf::ops::type::div),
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
