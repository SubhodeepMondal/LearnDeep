#include "opskernel.h"
#include <string>
#include <api/ops_api.h>
#ifdef ENABLE_CUDA
#include <core/LAS/gpu_interface.cuh>
#endif

// Thirdparty Library
#include <absl/log/log.h>

// Library Headers
#include "kernelmanager.h"
#include <core/LAS/CPULibrary.h>
#include <core/LAS/avx2_micro_kernels.h>

// standard Libery
#include <algorithm>
#include <unordered_set>

REGISTER_OPS(tf::ops::type::reducesum,
             [](const tf::ops::config &config) -> tf::ops::behavior * {
               tf::ops::behavior *op = new Opsreducesum{};
               op->configure(config);
               return op;
             });

Opsreducesum::Opsreducesum(bool keep_dims) : keep_dims(keep_dims) {}

void Opsreducesum::configure(const tf::ops::config &config) {
  if (const bool *keep =
          config.getAs<bool>(std::string(tf::ops::parameter::keep_dims)))
    this->keep_dims = *keep;

  const std::vector<unsigned> *axes = config.getAs<std::vector<unsigned>>(
      std::string(tf::ops::parameter::reduction_dims));
  if (axes) {
    this->reduction_dims = *axes;
    std::sort(this->reduction_dims.begin(), this->reduction_dims.end());
    this->no_of_reduction_dim =
        static_cast<unsigned>(this->reduction_dims.size());
  }
}

Opsreducesum::~Opsreducesum() {
  if (this->arr)
    delete[] arr;
  if (this->temp_input)
    delete[] this->temp_input;
  if (this->temp_output)
    delete[] this->temp_output;
}

void Opsreducesum::addGradGraph(Graph *gradient_graph) {
  // .......... reverse mode autodiff graph .........
  //
  //             [inputs[n]]
  //                 |
  //             [[add]...]
  //                 |
  //          [output_gradient]
  //
  // ........................ End .....................

  std::vector<Tensor<std::float64_t> *> incoming_gradients =
      gradient_graph->getGradient(this);
  Tensor<std::float64_t> *tensor_ptr[2];

  // graph setup for accumulating incoming gradients y' = sum ( z' )
  if (incoming_gradients.size()) {
    Tensor<std::float64_t> *intermediate_gradient_sum;

    intermediate_gradient_sum = new Tensor<std::float64_t>(*this->output);
    intermediate_gradient_sum->initData(0.0);
    int i = 0;
    for (Tensor<std::float64_t> *inc_grad_tensor : incoming_gradients) {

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
      intermediate_gradient_sum = new Tensor<std::float64_t>(*this->output);
      intermediate_gradient_sum->initData(0.0);

      ops_add->initializeoutput(intermediate_gradient_sum);
      gradient_graph->addGradientNode(intermediate_gradient_sum);
      gradient_graph->addGradientEdge(ops_add, intermediate_gradient_sum);
    }
    this->incoming_gradient = intermediate_gradient_sum;
  } else {
    this->incoming_gradient = new Tensor<std::float64_t>(*this->output);
    this->incoming_gradient->initData(1.0);
  }

  // for second input we need to calculate broadcast dimentions and then do a
  // reduction sum then push the incoming gradient to previous layer.
  Tensor<std::float64_t> *broadcasting_parent =
      new Tensor<std::float64_t>(*inputs[0]);
  broadcasting_parent->initData(0.0);

  Ops *opsadd = new Opsadd();
  tensor_ptr[0] = broadcasting_parent;
  tensor_ptr[1] = this->incoming_gradient;
  opsadd->initializeinputs(tensor_ptr);

  gradient_graph->addGradientNode(opsadd);
  gradient_graph->addGradientNode(this->incoming_gradient);
  gradient_graph->addGradientNode(broadcasting_parent);
  gradient_graph->addGradientEdge(this->incoming_gradient, opsadd);
  gradient_graph->addGradientEdge(broadcasting_parent, opsadd);

  Tensor<std::float64_t> *broadcasting_result =
      new Tensor<std::float64_t>(*inputs[0]);

  opsadd->initializeoutput(broadcasting_result);
  gradient_graph->addGradientEdge(opsadd, broadcasting_result);
  this->outgoing_gradients.push_back(broadcasting_result);
}

void Opsreducesum::compute() {

  unsigned total_elem = this->inputs[0]->getNoOfElem();
  if (this->isFirstRun) {
    arr = new unsigned[this->inputs[0]->getNoOfDimensions() + 2];
    temp_input = new std::float64_t[total_elem];
    temp_output = new std::float64_t[total_elem];
    this->isFirstRun = false;
  }

  std::memcpy(temp_output, this->inputs[0]->getData(),
              this->inputs[0]->getNoOfElem() * sizeof(std::float64_t));
  unsigned no_of_temp_dims = this->inputs[0]->getNoOfDimensions();
  std::float64_t *ptr[2];
  ptr[0] = temp_input;
  ptr[1] = temp_output;

  arr[0] = no_of_temp_dims;
  for (unsigned i = 0; i < this->inputs[0]->getNoOfDimensions(); i++) {
    arr[i + 1] = this->inputs[0]->getDimensions()[i];
  }

  for (unsigned i = 0; i < no_of_reduction_dim; i++) {

    std::memcpy(temp_input, temp_output, total_elem * sizeof(std::float64_t));
    unsigned axis = reduction_dims[i] - i;
    arr[no_of_temp_dims + 1] = axis;

    kernel_dispatch(ptr, arr);

    unsigned k = 1;
    for (unsigned j = 1; j <= no_of_temp_dims; j++)
      if (axis != j - 1)
        arr[k++] = arr[j];
    total_elem /= this->inputs[0]->getDimensions()[reduction_dims[i]];

    no_of_temp_dims -= 1;
    arr[0] = no_of_temp_dims;
  }
  this->output->initData(temp_output);
}

void Opsreducesum::initializeinputs(Tensor<std::float64_t> **inputs) {
  if (inputs == nullptr || inputs[0] == nullptr)
    throw std::invalid_argument("reduction requires an input tensor");
  this->inputs.push_back(inputs[0]);

  if (!this->reduction_dims.empty()) {
    std::unordered_set<unsigned> seen_axes;
    const unsigned rank = inputs[0]->getNoOfDimensions();
    for (unsigned axis : this->reduction_dims) {
      if (axis >= rank)
        throw std::invalid_argument("reduction axis is out of range");
      if (!seen_axes.insert(axis).second)
        throw std::invalid_argument("reduction axes must be unique");
    }
  }
  this->no_of_reduction_dim =
      static_cast<unsigned>(this->reduction_dims.size());
}

void Opsreducesum::initializeReductionDims(const unsigned n,
                                           const unsigned *arr) {
  if (inputs.empty())
    throw std::logic_error("reduction input must be initialized first");
  if (n != 0 && arr == nullptr)
    throw std::invalid_argument("reduction axes cannot be null");

  reduction_dims.clear();
  this->no_of_reduction_dim = n;

  std::unordered_set<unsigned> seen_axes;
  const unsigned rank = inputs[0]->getNoOfDimensions();
  for (unsigned i = 0; i < n; i++) {
    if (arr[i] >= rank)
      throw std::invalid_argument("reduction axis is out of range");
    if (!seen_axes.insert(arr[i]).second)
      throw std::invalid_argument("reduction axes must be unique");
    this->reduction_dims.push_back(arr[i]);
  }

  std::sort(this->reduction_dims.begin(), this->reduction_dims.end());
}

void Opsreducesum::initializeoutput(Tensor<std::float64_t> *output) {
  if (output == nullptr)
    throw std::invalid_argument("reduction output tensor cannot be null");
  std::vector<unsigned> resultent_dims;
  this->output = output;

  unsigned j = 0;
  for (unsigned i = 0; i < inputs[0]->getNoOfDimensions(); i++) {
    // Once all reduced axes have been consumed, every remaining input axis
    // belongs in the result.  Checking j against the number of axes also
    // avoids reading past reduction_dims on the final input dimension.
    if (j >= this->reduction_dims.size() ||
        i != this->reduction_dims[j]) {
      resultent_dims.push_back(inputs[0]->getDimensions()[i]);
    } else if (this->keep_dims) {
      resultent_dims.push_back(1);
      j++;
    } else {
      j++;
    }
  }
  this->output->reshape(resultent_dims.size(), resultent_dims.data());
}

void Opsreducesum::printinputs() {
  unsigned i;
  for (i = 0; i < 1; i++) {
    LOG(INFO) << "Input: " << i << "\n";
    inputs[i]->printData();
  }
}

void Opsreducesum::printoutput() {
  LOG(INFO) << "output:\n";
  output->printData();
  LOG(INFO) << "\n";
}

Tensor<std::float64_t> *Opsreducesum::getOutgoingGradientTensor(
    Tensor<std::float64_t> *gradient_input) {
  auto it = std::find(inputs.begin(), inputs.end(), gradient_input);
  Tensor<std::float64_t> *ptr = nullptr;
  if (inputs.end() != it) {
    int idx = std::distance(inputs.begin(), it);
    ptr = outgoing_gradients[idx];
  }
  return ptr;
}

void Opsreducesum::kernel_dispatch(std::float64_t **ptr, unsigned *arr) {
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
    double *d_arr[2];
    d_arr[0] = reinterpret_cast<double *>(ptr[0]);
    d_arr[1] = reinterpret_cast<double *>(ptr[1]);
    gpu::gpu_reduce_sum_f64(d_arr, arr);
  }
#else
    throw std::runtime_error("GPU kernel requested but CUDA not enabled");
#endif
  break;

  case KernelType::AVX2:
    if (__builtin_cpu_supports("avx2")) {
      avx2::avx2_reduce_sum_f64(ptr, arr);
    } else {
      throw std::runtime_error("AVX2 not supported on this CPU");
    }
    break;

  case KernelType::CPU_SCALAR:
    cpu::__mreducesum(ptr, arr);
    break;

  case KernelType::AUTO:
  default:
#ifdef ENABLE_CUDA
  {
    double *d_arr[2];
    d_arr[0] = reinterpret_cast<double *>(ptr[0]);
    d_arr[1] = reinterpret_cast<double *>(ptr[1]);
    gpu::gpu_reduce_sum_f64(d_arr, arr);
  }
#else
    if (__builtin_cpu_supports("avx2")) {
      avx2::avx2_reduce_sum_f64(ptr, arr);
    } else {
      cpu::__mreducesum(ptr, arr);
    }
#endif
  break;
  }
}
