#include "opskernel.h"
#include <cstddef>
#include <string>
#include <api/kernel_api.h>
#include <api/ops_api.h>

// Thirdparty Library
#include <absl/log/log.h>

// Library Headers
#include "kernelmanager.h"

// standard Libery
#include <algorithm>
#include <unordered_set>

REGISTER_OPS(tf::ops::type::reducesum,
             [](const tf::ops::config &) -> tf::ops::behavior * {
               return new Opsreducesum{};
             });

Opsreducesum::Opsreducesum(bool keep_dims) {
  this->config_.set(std::string(tf::ops::parameter::keep_dims), keep_dims);
}

void Opsreducesum::configure(const tf::ops::config &config) {
  // Store for direct configure(cfg) callers; manager already stored via setConfig().
  if (&config != &this->config_)
    this->setConfig(config);

  // Normalize reduction axes in-place so all readers see a canonical order.
  if (auto *axes = this->config_.getAs<std::vector<unsigned>>(
          std::string(tf::ops::parameter::reduction_dims)))
    std::sort(axes->begin(), axes->end());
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

  // for second input we need to calculate broadcast dimentions and then do a
  // reduction sum then push the incoming gradient to previous layer.
  TensorBase *broadcasting_parent =
      make_float64_copy(inputs[0]);
  broadcasting_parent->initDataScalar(0.0);

  Ops *opsadd = new Opsadd();
  tensor_ptr[0] = broadcasting_parent;
  tensor_ptr[1] = this->incoming_gradient;
  opsadd->initializeinputs(tensor_ptr);

  gradient_graph->addGradientNode(opsadd);
  gradient_graph->addGradientNode(this->incoming_gradient);
  gradient_graph->addGradientNode(broadcasting_parent);
  gradient_graph->addGradientEdge(this->incoming_gradient, opsadd);
  gradient_graph->addGradientEdge(broadcasting_parent, opsadd);

  TensorBase *broadcasting_result =
      make_float64_copy(inputs[0]);

  opsadd->initializeoutput(broadcasting_result);
  gradient_graph->addGradientEdge(opsadd, broadcasting_result);
  this->outgoing_gradients.push_back(broadcasting_result);
}

void Opsreducesum::compute() {
  const std::vector<unsigned> *axes_ptr =
      this->param<std::vector<unsigned>>(tf::ops::parameter::reduction_dims);
  static const std::vector<unsigned> empty_axes;
  const std::vector<unsigned> &reduction_dims = axes_ptr ? *axes_ptr : empty_axes;
  const unsigned no_of_reduction_dim =
      static_cast<unsigned>(reduction_dims.size());

  unsigned total_elem = this->inputs[0]->getNoOfElem();
  if (this->isFirstRun) {
    arr = new unsigned[this->inputs[0]->getNoOfDimensions() + 2];
    temp_input = new std::float64_t[total_elem];
    temp_output = new std::float64_t[total_elem];
    this->isFirstRun = false;
  }

  std::memcpy(temp_output, float64_data(this->inputs[0]),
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
  this->output->initDataFromRaw(temp_output);
}

void Opsreducesum::initializeinputs(TensorBase **inputs) {
  if (inputs == nullptr || inputs[0] == nullptr)
    throw std::invalid_argument("reduction requires an input tensor");
  this->inputs.push_back(inputs[0]);

  const std::vector<unsigned> *axes_ptr =
      this->param<std::vector<unsigned>>(tf::ops::parameter::reduction_dims);
  if (axes_ptr && !axes_ptr->empty()) {
    std::unordered_set<unsigned> seen_axes;
    const unsigned rank = inputs[0]->getNoOfDimensions();
    for (unsigned axis : *axes_ptr) {
      if (axis >= rank)
        throw std::invalid_argument("reduction axis is out of range");
      if (!seen_axes.insert(axis).second)
        throw std::invalid_argument("reduction axes must be unique");
    }
  }
}

void Opsreducesum::initializeoutput(TensorBase *output) {
  if (output == nullptr)
    throw std::invalid_argument("reduction output tensor cannot be null");
  std::vector<unsigned> resultent_dims;
  this->output = output;

  const std::vector<unsigned> *axes_ptr =
      this->param<std::vector<unsigned>>(tf::ops::parameter::reduction_dims);
  static const std::vector<unsigned> empty_axes;
  const std::vector<unsigned> &reduction_dims = axes_ptr ? *axes_ptr : empty_axes;
  const bool keep_dims =
      this->param_or<bool>(tf::ops::parameter::keep_dims, false);

  unsigned j = 0;
  for (unsigned i = 0; i < inputs[0]->getNoOfDimensions(); i++) {
    // Once all reduced axes have been consumed, every remaining input axis
    // belongs in the result.  Checking j against the number of axes also
    // avoids reading past reduction_dims on the final input dimension.
    if (j >= reduction_dims.size() || i != reduction_dims[j]) {
      resultent_dims.push_back(inputs[0]->getDimensions()[i]);
    } else if (keep_dims) {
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

TensorBase *Opsreducesum::getOutgoingGradientTensor(
    TensorBase *gradient_input) {
  auto it = std::find(inputs.begin(), inputs.end(), gradient_input);
  TensorBase *ptr = nullptr;
  if (inputs.end() != it) {
    int idx = std::distance(inputs.begin(), it);
    ptr = outgoing_gradients[idx];
  }
  return ptr;
}

void Opsreducesum::kernel_dispatch(std::float64_t **ptr, unsigned *arr) {
  tf::kernel::device req_dev = tf::kernel::device::cpu;
  const KernelType kt = get_global_kernel();
  if (kt == KernelType::GPU) req_dev = tf::kernel::device::cuda;
#ifdef ENABLE_CUDA
  else if (kt == KernelType::AUTO) req_dev = tf::kernel::device::cuda;
#endif
  else req_dev = tf::kernel::device::cpu;

  tf::kernel::kernel_request request{
      tf::kernel::kernel_signature{std::string(tf::ops::type::reducesum),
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
