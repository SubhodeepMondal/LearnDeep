#include <api/ops_api.h>
#include <api/tensor.h>

#include <algorithm>
#include <memory>

#include <absl/log/log.h>
#include <core/framework/NDynamicArray.h>
#include <core/graph/graph_manager.hpp>
#include <core/ops/ops_manager.hpp>

#include <core/framework/tensor_dtype.hpp>
#include <core/ops/kernel_dispatch.hpp>

namespace tf {
namespace ops {

bool dtype_contract::supports_dtype(std::string_view dtype) const {
  return std::find(supported_dtypes.begin(), supported_dtypes.end(), dtype) !=
         supported_dtypes.end();
}

bool dtype_contract::supports_gradient_dtype(std::string_view dtype) const {
  return std::find(gradient_dtypes.begin(), gradient_dtypes.end(), dtype) !=
         gradient_dtypes.end();
}

dtype_contract behavior::dtype_constraints() const {
  return tf::dispatch::dtype_constraints_for(operation_name());
}

namespace {

using owned_behavior = std::unique_ptr<behavior>;
using owned_tensor = std::unique_ptr<Tensor<std::float64_t>>;

struct execution_request {
  std::string_view type_name;
  DataType dt_type;
  std::vector<Tensor<std::float64_t> *> inputs;
  bool graph_flag{false};
  const config *cfg{nullptr};
  const char *op_name{nullptr};
  const unsigned *out_dims{nullptr};
  unsigned out_n_dims{0};
};

static owned_tensor allocate_output_tensor(DataType dt_type, unsigned nDim,
                                           const unsigned *dims,
                                           const char *op_name) {
  const auto *desc = tf::dtype::descriptor_of(dt_type);
  if (!desc) {
    LOG(ERROR) << "Unknown dtype while allocating output for " << op_name;
    return nullptr;
  }
  switch (dt_type) {
  case DataType::tf_float64:
    return std::make_unique<Tensor<std::float64_t>>(nDim, dims, dt_type);
  default:
    LOG(ERROR) << "Unsupported output dtype '" << desc->name << "' for "
               << op_name << " (float64-only kernel path)";
    return nullptr;
  }
}

// Builds the public tensor wrapper before dropping the local owning pointer,
// so a throwing wrapper construction cannot leak an eager output tensor.
tf::tensor take_eager_output(DataType dt_type, owned_tensor &out) {
  tf::tensor result(dt_type, out.get());
  out.release();
  return result;
}

// Single place that creates, binds, executes, and hands off an op.
tf::tensor execute(execution_request &request) {
  if (request.inputs.empty() || !request.inputs.front()) {
    LOG(ERROR) << "Invalid tensor input for "
               << (request.op_name ? request.op_name : "operation");
    return {};
  }

  static const config empty_config;
  const config &cfg = request.cfg ? *request.cfg : empty_config;
  owned_behavior op =
      OpsManager::instance().createBehavior(request.type_name, cfg);
  if (!op)
    return {};

  Tensor<std::float64_t> *first_input = request.inputs.front();
  owned_tensor out = allocate_output_tensor(
      request.dt_type,
      request.out_n_dims ? request.out_n_dims : first_input->getNoOfDimensions(),
      request.out_dims ? request.out_dims : first_input->getDimensions(),
      request.op_name ? request.op_name : "operation");
  if (!out)
    return {};

  op->initializeinputs(request.inputs.data());
  op->initializeoutput(out.get());

  Graph *g = GraphManager::instance().getCurrentGraph();
  if (g && request.graph_flag) {
    for (Tensor<std::float64_t> *input : request.inputs)
      g->addNode(input);
    g->addNode(op.get());
    for (Tensor<std::float64_t> *input : request.inputs)
      g->addEdge(input, op.get());
    g->addNode(out.get());
    g->addEdge(op.get(), out.get());
    op.release();
    return tf::tensor(request.dt_type, out.release());
  }

  op->compute();
  return take_eager_output(request.dt_type, out);
}

} // namespace

bool registerBehavior(std::string_view name, behavior_factory factory) {
  return OpsManager::instance().registerBehavior(name, factory);
}

static bool same_dtype(const tf::tensor &a, const tf::tensor &b) {
  if (a.dt_type != b.dt_type) {
    LOG(ERROR) << "Tensor dtype mismatch in tf::ops operation.";
    return false;
  }
  return true;
}

static bool is_supported_dispatch_dtype(DataType dt_type, const char *op_name) {
  const auto *desc = tf::dtype::descriptor_of(dt_type);
  if (!desc) {
    LOG(ERROR) << "Unknown dtype for " << op_name;
    return false;
  }
  // KAN-44 phase 5 slice: dispatch boundary is dtype-aware, but built-in
  // kernels/ops are currently implemented for float64 only.
  if (dt_type != DataType::tf_float64) {
    LOG(ERROR) << "Unsupported dtype '" << desc->name << "' for " << op_name
               << " (float64-only kernel path)";
    return false;
  }
  return true;
}

static bool is_float64(const tf::tensor &t, const char *op_name) {
  if (!is_supported_dispatch_dtype(t.dt_type, op_name))
    return false;
  if (t.getPtr() == nullptr) {
    LOG(ERROR) << "Null tensor input for " << op_name;
    return false;
  }
  return true;
}

static tf::tensor run_binary(std::string_view type_name, const tf::tensor &a,
                             const tf::tensor &b, bool graph_flag,
                             const char *op_name,
                             const config &cfg = {}) {
  if (!same_dtype(a, b) || !is_float64(a, op_name))
    return {};

  execution_request request;
  request.type_name = type_name;
  request.dt_type = a.dt_type;
  request.inputs = {a.getPtr(), b.getPtr()};
  request.graph_flag = graph_flag;
  request.cfg = &cfg;
  request.op_name = op_name;
  return execute(request);
}

static tf::tensor run_unary(std::string_view type_name, const tf::tensor &input,
                            bool graph_flag, const char *op_name,
                            const config &cfg = {},
                            const unsigned *out_dims = nullptr,
                            unsigned out_n_dims = 0) {
  if (!is_float64(input, op_name))
    return {};

  execution_request request;
  request.type_name = type_name;
  request.dt_type = input.dt_type;
  request.inputs = {input.getPtr()};
  request.graph_flag = graph_flag;
  request.cfg = &cfg;
  request.op_name = op_name;
  request.out_dims = out_dims;
  request.out_n_dims = out_n_dims;
  return execute(request);
}

tf::tensor add(const tf::tensor &a, const tf::tensor &b, bool graph_flag) {
  return run_binary(type::add, a, b, graph_flag, "add");
}

tf::tensor sub(const tf::tensor &a, const tf::tensor &b, bool graph_flag) {
  return run_binary(type::sub, a, b, graph_flag, "sub");
}

tf::tensor mul(const tf::tensor &a, const tf::tensor &b, bool graph_flag) {
  return run_binary(type::mul, a, b, graph_flag, "mul");
}

tf::tensor div(const tf::tensor &a, const tf::tensor &b, bool graph_flag) {
  return run_binary(type::div, a, b, graph_flag, "div");
}

tf::tensor matmul(const tf::tensor &a, const tf::tensor &b, bool graph_flag) {
  if (!same_dtype(a, b) || !is_float64(a, "matmul"))
    return {};
  if (a.getPtr()->getNoOfDimensions() != b.getPtr()->getNoOfDimensions()) {
    LOG(ERROR) << "Dimension mismatch, First matrix doesn't have same no of "
                  "dimension of second matrix.";
    return {};
  }
  const unsigned nDim = a.getPtr()->getNoOfDimensions();
  std::vector<unsigned> out_dim(a.getPtr()->getDimensions(),
                                a.getPtr()->getDimensions() + nDim);
  out_dim[0] = b.getPtr()->getDimensions()[0];
  out_dim[1] = a.getPtr()->getDimensions()[1];
  if (a.getPtr()->getDimensions()[0] != b.getPtr()->getDimensions()[1]) {
    LOG(ERROR) << "Error! First matrix's row length does not match with "
                  "second matrix column length.";
    return {};
  }
  for (unsigned i = 2; i < nDim; i++) {
    if (a.getPtr()->getDimensions()[i] != b.getPtr()->getDimensions()[i]) {
      LOG(ERROR) << "Error! " << i
                 << "th Dimension does not match with second matrix.";
      return {};
    }
  }

  execution_request request;
  request.type_name = type::matmul;
  request.dt_type = a.dt_type;
  request.inputs = {a.getPtr(), b.getPtr()};
  request.graph_flag = graph_flag;
  request.op_name = "matmul";
  request.out_dims = out_dim.data();
  request.out_n_dims = nDim;
  return execute(request);
}

tf::tensor greater_than_zero(const tf::tensor &input, bool graph_flag) {
  return run_unary(type::greater_than_zero, input, graph_flag,
                   "greater_than_zero");
}

tf::tensor log(const tf::tensor &input, bool graph_flag) {
  return run_unary(type::log, input, graph_flag, "log");
}

tf::tensor relu(const tf::tensor &input, bool graph_flag) {
  return run_unary(type::relu, input, graph_flag, "relu");
}

tf::tensor sigmoid(const tf::tensor &input, bool graph_flag) {
  return run_unary(type::sigmoid, input, graph_flag, "sigmoid");
}

tf::tensor sqrt(const tf::tensor &input, bool graph_flag) {
  return run_unary(type::sqrt, input, graph_flag, "sqrt");
}

tf::tensor transpose(const tf::tensor &input, bool graph_flag) {
  if (!is_float64(input, "transpose"))
    return {};
  std::vector<unsigned> dims(input.getPtr()->getDimensions(),
                             input.getPtr()->getDimensions() +
                                 input.getPtr()->getNoOfDimensions());
  if (dims.size() >= 2) {
    unsigned t = dims[0];
    dims[0] = dims[1];
    dims[1] = t;
  }
  return run_unary(type::transpose, input, graph_flag, "transpose", {},
                   dims.data(), static_cast<unsigned>(dims.size()));
}

tf::tensor pow(const tf::tensor &input, unsigned exponent, bool graph_flag) {
  if (!is_float64(input, "pow"))
    return {};
  // Fast paths avoid constructing an op for trivial exponents.
  if (exponent == 0) {
    owned_tensor out = std::make_unique<Tensor<std::float64_t>>(
        input.getPtr()->getNoOfDimensions(), input.getPtr()->getDimensions(),
        input.dt_type);
    out->initData(static_cast<std::float64_t>(1));
    return take_eager_output(input.dt_type, out);
  }
  if (exponent == 1) {
    owned_tensor out = std::make_unique<Tensor<std::float64_t>>(
        input.getPtr()->getNoOfDimensions(), input.getPtr()->getDimensions(),
        input.dt_type);
    out->initData(input.getPtr()->getData());
    return take_eager_output(input.dt_type, out);
  }

  config cfg;
  cfg.set(std::string(parameter::exponent), exponent);

  execution_request request;
  request.type_name = type::pow;
  request.dt_type = input.dt_type;
  request.inputs = {input.getPtr()};
  request.graph_flag = graph_flag;
  request.cfg = &cfg;
  request.op_name = "pow";
  return execute(request);
}

tf::tensor scale(const tf::tensor &input, std::float64_t scaleFactor,
                  bool graph_flag) {
  if (!is_float64(input, "scale"))
    return {};

  config cfg;
  cfg.set(std::string(parameter::scale), scaleFactor);

  execution_request request;
  request.type_name = type::scale;
  request.dt_type = input.dt_type;
  request.inputs = {input.getPtr()};
  request.graph_flag = graph_flag;
  request.cfg = &cfg;
  request.op_name = "scale";
  return execute(request);
}

tf::tensor softmax(const tf::tensor &input, unsigned axis, bool graph_flag) {
  if (!is_float64(input, "softmax"))
    return {};

  config cfg;
  cfg.set(std::string(parameter::axis), axis);

  execution_request request;
  request.type_name = type::softmax;
  request.dt_type = input.dt_type;
  request.inputs = {input.getPtr()};
  request.graph_flag = graph_flag;
  request.cfg = &cfg;
  request.op_name = "softmax";
  return execute(request);
}

tf::tensor mean(const tf::tensor &input, unsigned dim, bool graph_flag) {
  if (!is_float64(input, "mean"))
    return {};

  config reduce_cfg;
  reduce_cfg.set(std::string(parameter::keep_dims), true);
  reduce_cfg.set(std::string(parameter::reduction_dims),
                 std::vector<unsigned>{dim});
  std::unique_ptr<behavior> opsreducesum =
      OpsManager::instance().createBehavior(type::reducesum, reduce_cfg);
  if (!opsreducesum)
    return {};

  Tensor<std::float64_t> *inputs[1] = {input.getPtr()};
  owned_tensor temp_reducesum;
  if (input.getPtr()->getNoOfDimensions() - 1 <= 0) {
    unsigned arr[1] = {1};
    temp_reducesum = std::make_unique<Tensor<std::float64_t>>(1, arr, input.dt_type);
  } else {
    temp_reducesum = std::make_unique<Tensor<std::float64_t>>(
        input.getPtr()->getNoOfDimensions() - 1,
        input.getPtr()->getDimensions(), input.dt_type);
  }

  opsreducesum->initializeinputs(inputs);
  opsreducesum->initializeoutput(temp_reducesum.get());

  owned_tensor out =
      std::make_unique<Tensor<std::float64_t>>(temp_reducesum->getNoOfDimensions(),
                                               temp_reducesum->getDimensions(),
                                               input.dt_type);
  const std::float64_t scale_factor =
      1.0 / static_cast<std::float64_t>(input.getPtr()->getDimensions()[dim]);
  config scale_cfg;
  scale_cfg.set(std::string(parameter::scale), scale_factor);
  std::unique_ptr<behavior> opsscale =
      OpsManager::instance().createBehavior(type::scale, scale_cfg);
  if (!opsscale)
    return {};

  Tensor<std::float64_t> *temp_inputs[1] = {temp_reducesum.get()};
  opsscale->initializeinputs(temp_inputs);
  opsscale->initializeoutput(out.get());

  Graph *g = GraphManager::instance().getCurrentGraph();
  if (g && graph_flag) {
    g->addNode(inputs[0]);
    g->addNode(opsreducesum.get());
    g->addEdge(inputs[0], opsreducesum.get());
    g->addNode(temp_reducesum.get());
    g->addEdge(opsreducesum.get(), temp_reducesum.get());

    g->addNode(temp_reducesum.get());
    g->addNode(opsscale.get());
    g->addEdge(temp_reducesum.get(), opsscale.get());
    g->addNode(out.get());
    g->addEdge(opsscale.get(), out.get());
    opsreducesum.release();
    opsscale.release();
    temp_reducesum.release();
    return tf::tensor(input.dt_type, out.release());
  }

  opsreducesum->compute();
  opsscale->compute();
  return take_eager_output(input.dt_type, out);
}

tf::tensor reducesum(const tf::tensor &input, std::vector<unsigned> axis,
                      bool keep_dims, bool graph_flag) {
  if (!is_float64(input, "reducesum"))
    return {};
  std::sort(axis.begin(), axis.end());
  for (unsigned a : axis) {
    if (a >= input.getPtr()->getNoOfDimensions()) {
      LOG(ERROR) << "Fatal error! reduction axis does not belong for the Tensor";
      return {};
    }
  }

  config cfg;
  cfg.set(std::string(parameter::keep_dims), keep_dims);
  cfg.set(std::string(parameter::reduction_dims), axis);
  const unsigned out_n = input.getPtr()->getNoOfDimensions() -
                         static_cast<unsigned>(axis.size());

  execution_request request;
  request.type_name = type::reducesum;
  request.dt_type = input.dt_type;
  request.inputs = {input.getPtr()};
  request.graph_flag = graph_flag;
  request.cfg = &cfg;
  request.op_name = "reducesum";
  request.out_dims = input.getPtr()->getDimensions();
  request.out_n_dims = out_n;
  return execute(request);
}

} // namespace ops
} // namespace tf
