#include "opskernel.h"
#include <cstddef>
#include <string>

#include <api/kernel_api.h>
#include <api/ops_api.h>

// Library Headers
#include "kernelmanager.h"
#include <absl/log/log.h>

REGISTER_OPS(tf::ops::type::matmul,
             [](const tf::ops::config &) -> tf::ops::behavior * {
               return new Opsmatmul{};
             });

Opsmatmul::~Opsmatmul() {
  LOG(INFO) << "Destroying matmul ops" << std::endl;

  this->destory();
}

void Opsmatmul::recursive_iterator(unsigned index, unsigned *dimension_arr,
                                   std::string function_name, unsigned *ui_arr,
                                   std::float64_t *dl_arr,
                                   TensorBase *misc_arr) {
  if (index < 2) {
    unsigned i, inpA_x, inpA_y, inpB_x, inpB_y, out_x, out_y;
    unsigned a_plane_size, b_plane_size, c_plane_size, a_index, b_index,
        c_index;

    inpA_x = (inputs[0]->getNoOfDimensions() > 0)
                 ? inputs[0]->getDimensions()[0]
                 : 1;
    inpA_y = (inputs[0]->getNoOfDimensions() > 1)
                 ? inputs[0]->getDimensions()[1]
                 : 1;

    inpB_x = (inputs[1]->getNoOfDimensions() > 0)
                 ? inputs[1]->getDimensions()[0]
                 : 1;
    inpB_y = (inputs[1]->getNoOfDimensions() > 1)
                 ? inputs[1]->getDimensions()[1]
                 : 1;

    out_x = (output->getNoOfDimensions() > 0) ? output->getDimensions()[0] : 1;
    out_y = (output->getNoOfDimensions() > 1) ? output->getDimensions()[1] : 1;

    a_plane_size = inpA_x * inpA_y;
    b_plane_size = inpB_x * inpB_y;
    c_plane_size = out_x * out_y;

    a_index = b_index = c_index = 0;
    if (inputs[1]->getNoOfDimensions() > 2)
      for (i = 2; i < inputs[1]->getNoOfDimensions(); i++) {
        a_index += a_plane_size * dimension_arr[i];
        b_index += b_plane_size * dimension_arr[i];
        c_index += c_plane_size * dimension_arr[i];

        a_plane_size *= inputs[0]->getDimensions()[i];
        b_plane_size *= inputs[1]->getDimensions()[i];
        c_plane_size *= output->getDimensions()[i];
      }

    /* code */
    unsigned a[3];
    std::float64_t *ptr[3];

    a[0] = inpB_x;
    a[1] = inpB_y;
    a[2] = inpA_y;

    ptr[0] = float64_data(inputs[0]) + a_index;
    ptr[1] = float64_data(inputs[1]) + b_index;
    ptr[2] = float64_data(output) + c_index;

    // cpu::__mmul(ptr, a);
    kernel_dispatch(ptr, a);
  } else {
    for (unsigned i = 0; i < inputs[0]->getDimensions()[index]; i++) {
      dimension_arr[index] = i;
      recursive_iterator(index - 1, dimension_arr, function_name, NULL, NULL,
                         NULL);
    }
  }
}

void Opsmatmul::addGradGraph(Graph *gradient_graph) {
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

  if (incoming_gradients.size()) {
    TensorBase *intermediate_gradient_sum;

    intermediate_gradient_sum = make_float64_copy(this->output);
    intermediate_gradient_sum->initDataScalar(0.0);
    int i = 0;
    for (TensorBase *inc_grad_tensor : incoming_gradients) {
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
  TensorBase *temp_trans_tensor;
  for (unsigned i = 0; i < 2; i++) {
    temp_trans_tensor =
        make_float64_copy(this->inputs[(2 - i - 1) % 2]);
    Ops *ops_transpose = new Opstranspose();
    tensor_ptr[0] = this->inputs[(2 - i - 1) % 2];

    // X = X.T
    ops_transpose->initializeinputs(tensor_ptr);
    ops_transpose->initializeoutput(temp_trans_tensor);
    gradient_graph->addGradientNode(ops_transpose);
    gradient_graph->addGradientNode(tensor_ptr[0]);
    gradient_graph->addGradientNode(temp_trans_tensor);
    gradient_graph->addGradientEdge(tensor_ptr[0], ops_transpose);
    gradient_graph->addGradientEdge(ops_transpose, temp_trans_tensor);

    tensor_ptr[0] = nullptr;
    tensor_ptr[1] = nullptr;

    // d/dx = (G * B.T) & (A.T * G)

    Ops *ops_matmul = new Opsmatmul();
    if (i == 0) {
      tensor_ptr[0] = this->incoming_gradient;
      tensor_ptr[1] = temp_trans_tensor;
    } else {
      tensor_ptr[0] = temp_trans_tensor;
      tensor_ptr[1] = this->incoming_gradient;
    }

    ops_matmul->initializeinputs(tensor_ptr);
    gradient_graph->addGradientNode(ops_matmul);
    gradient_graph->addGradientNode(tensor_ptr[0]);
    gradient_graph->addGradientNode(tensor_ptr[1]);
    gradient_graph->addGradientEdge(tensor_ptr[0], ops_matmul);
    gradient_graph->addGradientEdge(tensor_ptr[1], ops_matmul);

    // output initilization
    this->outgoing_gradients[i] = make_float64_copy(this->inputs[i]);
    ops_matmul->initializeoutput(this->outgoing_gradients[i]);
    gradient_graph->addGradientNode(this->outgoing_gradients[i]);
    gradient_graph->addGradientEdge(ops_matmul, this->outgoing_gradients[i]);
  }
}

void Opsmatmul::compute() {
  unsigned dim_x, dim_y;
  dim_x = inputs[0]->getDimensions()[0];
  dim_y = inputs[1]->getDimensions()[1];

  unsigned *arr = new unsigned[inputs[0]->getNoOfDimensions()];

  Opsmatmul::recursive_iterator(inputs[0]->getNoOfDimensions() - 1, arr,
                                "matrix_multiplication", NULL, NULL, NULL);
  delete[] arr;
}

void Opsmatmul::initializeinputs(TensorBase **inputs) {
  unsigned i;
  this->no_of_inputs = 2;

  // this->inputs = new TensorBase *[this->no_of_inputs];

  for (i = 0; i < this->no_of_inputs; i++) {
    this->inputs.push_back(inputs[i]);
  }
}

void Opsmatmul::initializeoutput(TensorBase *output) {
  this->output = output;

  unsigned i, dim_x, dim_y, no_of_dimensions;
  unsigned *output_dim;

  no_of_dimensions = this->inputs[0]->getNoOfDimensions();

  dim_x = inputs[1]->getDimensions()[0];
  dim_y = inputs[0]->getDimensions()[1];

  output_dim = new unsigned[no_of_dimensions];

  output_dim[0] = dim_x;
  output_dim[1] = dim_y;

  for (i = 2; i < no_of_dimensions; i++)
    output_dim[i] = inputs[0]->getDimensions()[i];

  this->output->reshape(no_of_dimensions, output_dim);
  this->output->initRandData(-1, 5);
  delete[] output_dim;
}

void Opsmatmul::printinputs() {
  unsigned i;
  for (i = 0; i < this->no_of_inputs; i++) {
    std::cout << "Input: " << i << "\n";
    inputs[i]->printData();
  }
}

void Opsmatmul::printoutput() {
  std::cout << "output:\n";
  output->printData();
  std::cout << "\n";
}

TensorBase *
Opsmatmul::getOutgoingGradientTensor(TensorBase *gradient_input) {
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

void Opsmatmul::kernel_dispatch(std::float64_t **ptr, unsigned *arr) {
  tf::kernel::device req_dev = tf::kernel::device::cpu;
  const KernelType kt = get_global_kernel();
  if (kt == KernelType::GPU) req_dev = tf::kernel::device::cuda;
#ifdef ENABLE_CUDA
  else if (kt == KernelType::AUTO) req_dev = tf::kernel::device::cuda;
#endif
  else req_dev = tf::kernel::device::cpu;

  tf::kernel::kernel_request request{
      tf::kernel::kernel_signature{std::string(tf::ops::type::matmul),
                                   {inputs[0]->getDataType(), inputs[1]->getDataType()},
                                   output->getDataType(),
                                   req_dev,
                                   ""},
      std::nullopt};
  tf::kernel::kernel_arguments arguments;
  arguments.push(ptr);
  arguments.push(arr);
  (void)tf::kernel::execute_kernel(request, arguments);
}

void Opsmatmul::destory() {}
