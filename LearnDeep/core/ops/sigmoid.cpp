#include <cstddef>
#include <string>

// Library Headers
#include "kernelmanager.h"
#include "opskernel.h"
#include <api/kernel_api.h>
#include <api/ops_api.h>

REGISTER_OPS(tf::ops::type::sigmoid,
             [](const tf::ops::config &) -> tf::ops::behavior * {
               return new Opssigmoid{};
             });

void Opssigmoid::recursive_iterator(unsigned index, unsigned *dimension_arr,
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

    out_x = (output->getNoOfDimensions() > 0) ? output->getDimensions()[0] : 1;
    out_y = (output->getNoOfDimensions() > 1) ? output->getDimensions()[1] : 1;

    a_plane_size = inpA_x * inpA_y;
    c_plane_size = out_x * out_y;

    a_index = b_index = c_index = 0;
    if (inputs[0]->getNoOfDimensions() > 2)
      for (i = 2; i < inputs[0]->getNoOfDimensions(); i++) {
        a_index += a_plane_size * dimension_arr[i];
        c_index += c_plane_size * dimension_arr[i];

        a_plane_size *= inputs[0]->getDimensions()[i];
        c_plane_size *= output->getDimensions()[i];
      }
    unsigned a[2];
    std::float64_t *ptr[3];

    a[0] = inpA_x;
    a[1] = inpA_y;

    ptr[0] = float64_data(inputs[0]) + a_index;
    ptr[1] = float64_data(output) + c_index;

    kernel_dispatch(ptr, a);
  } else {
    for (unsigned i = 0; i < inputs[0]->getDimensions()[index]; i++) {
      dimension_arr[index] = i;
      recursive_iterator(index - 1, dimension_arr, function_name, ui_arr,
                         dl_arr, misc_arr);
    }
  }
};

void Opssigmoid::compute() {
  unsigned *arr;

  arr = new unsigned[inputs[0]->getNoOfDimensions()];

  recursive_iterator(inputs[0]->getNoOfDimensions() - 1, arr,
                     "matrix_scaler_multiplication", NULL, NULL, NULL);
  delete[] arr;
}

void Opssigmoid::initializeinputs(TensorBase **inputs) {
  this->inputs.push_back(inputs[0]);
}

void Opssigmoid::initializeoutput(TensorBase *outputs) {
  this->output = outputs;
  this->output->copyFrom(inputs[0]);
}

void Opssigmoid::printinputs() {
  unsigned i;
  for (i = 0; i < 1; i++) {
    std::cout << "Input: " << i << "\n";
    inputs[i]->printData();
  }
}

void Opssigmoid::printoutput() {
  std::cout << "output:\n";
  output->printData();
  std::cout << "\n";
}

void Opssigmoid::kernel_dispatch(std::float64_t **ptr, unsigned *arr) {
  tf::kernel::device req_dev = tf::kernel::device::cpu;
  const KernelType kt = get_global_kernel();
  if (kt == KernelType::GPU) req_dev = tf::kernel::device::cuda;
#ifdef ENABLE_CUDA
  else if (kt == KernelType::AUTO) req_dev = tf::kernel::device::cuda;
#endif
  else req_dev = tf::kernel::device::cpu;

  tf::kernel::kernel_request request{
      tf::kernel::kernel_signature{std::string(tf::ops::type::sigmoid),
                                   {inputs[0]->getDataType()},
                                   output->getDataType(),
                                   req_dev,
                                   ""},
      std::nullopt};
  tf::kernel::kernel_arguments arguments;
  arguments.push(ptr);
  arguments.push(arr);
  (void)tf::kernel::execute_kernel(request, arguments);
}
