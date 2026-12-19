#include <api/ops_api.h>
#include <api/tensor.h>

#include <algorithm>

#include <absl/log/log.h>
#include <core/framework/NDynamicArray.h>
#include <core/graph/graph_manager.hpp>
#include <core/ops/ops_manager.hpp>

namespace tf {
namespace ops {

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

static bool is_float64(const tf::tensor &t, const char *op_name) {
  if (t.dt_type != tf_float64) {
    LOG(ERROR) << "Invalid data type for " << op_name;
    return false;
  }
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
  tf::tensor output;
  if (!same_dtype(a, b))
    return output;
  if (!is_float64(a, op_name))
    return output;

  behavior *op = OpsManager::instance().createBehavior(type_name, cfg);
  if (!op)
    return output;

  Tensor<std::float64_t> *inputs[2] = {a.getPtr(), b.getPtr()};
  auto *out =
      new Tensor<std::float64_t>(a.getPtr()->getNoOfDimensions(),
                                 a.getPtr()->getDimensions(), a.dt_type);
  op->initializeinputs(inputs);
  op->initializeoutput(out);

  Graph *g = GraphManager::instance().getCurrentGraph();
  if (g && graph_flag) {
    g->addNode(inputs[0]);
    g->addNode(inputs[1]);
    g->addNode(op);
    g->addEdge(inputs[0], op);
    g->addEdge(inputs[1], op);
    g->addNode(out);
    g->addEdge(op, out);
  } else {
    op->compute();
    delete op;
  }

  output = tf::tensor(a.dt_type, out);
  return output;
}

static tf::tensor run_unary(std::string_view type_name, const tf::tensor &input,
                            bool graph_flag, const char *op_name,
                            const config &cfg = {},
                            const unsigned *out_dims = nullptr,
                            unsigned out_n_dims = 0) {
  tf::tensor output;
  if (!is_float64(input, op_name))
    return output;

  behavior *op = OpsManager::instance().createBehavior(type_name, cfg);
  if (!op)
    return output;

  Tensor<std::float64_t> *inputs[1] = {input.getPtr()};
  auto *out = new Tensor<std::float64_t>(
      out_n_dims ? out_n_dims : input.getPtr()->getNoOfDimensions(),
      out_dims ? out_dims : input.getPtr()->getDimensions(), input.dt_type);
  op->initializeinputs(inputs);
  op->initializeoutput(out);

  Graph *g = GraphManager::instance().getCurrentGraph();
  if (g && graph_flag) {
    g->addNode(inputs[0]);
    g->addNode(op);
    g->addEdge(inputs[0], op);
    g->addNode(out);
    g->addEdge(op, out);
  } else {
    op->compute();
    delete op;
  }

  output = tf::tensor(input.dt_type, out);
  return output;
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
  tf::tensor output;
  if (!same_dtype(a, b))
    return output;
  if (!is_float64(a, "matmul"))
    return output;
  if (a.getPtr()->getNoOfDimensions() != b.getPtr()->getNoOfDimensions()) {
    LOG(ERROR) << "Dimension mismatch, First matrix doesn't have same no of "
                  "dimension of second matrix.";
    return output;
  }
  const unsigned nDim = a.getPtr()->getNoOfDimensions();
  std::vector<unsigned> out_dim(a.getPtr()->getDimensions(),
                                a.getPtr()->getDimensions() + nDim);
  out_dim[0] = b.getPtr()->getDimensions()[0];
  out_dim[1] = a.getPtr()->getDimensions()[1];
  if (a.getPtr()->getDimensions()[0] != b.getPtr()->getDimensions()[1]) {
    LOG(ERROR) << "Error! First matrix's row length does not match with "
                  "second matrix column length.";
    return output;
  }
  for (unsigned i = 2; i < nDim; i++) {
    if (a.getPtr()->getDimensions()[i] != b.getPtr()->getDimensions()[i]) {
      LOG(ERROR) << "Error! " << i
                 << "th Dimension does not match with second matrix.";
      return output;
    }
  }

  behavior *op = OpsManager::instance().createBehavior(type::matmul);
  if (!op)
    return output;
  Tensor<std::float64_t> *inputs[2] = {a.getPtr(), b.getPtr()};
  auto *out = new Tensor<std::float64_t>(nDim, out_dim.data(), a.dt_type);
  op->initializeinputs(inputs);
  op->initializeoutput(out);

  Graph *g = GraphManager::instance().getCurrentGraph();
  if (g && graph_flag) {
    g->addNode(inputs[0]);
    g->addNode(inputs[1]);
    g->addNode(op);
    g->addEdge(inputs[0], op);
    g->addEdge(inputs[1], op);
    g->addNode(out);
    g->addEdge(op, out);
  } else {
    op->compute();
    delete op;
  }
  output = tf::tensor(a.dt_type, out);
  return output;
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
    auto *out = new Tensor<std::float64_t>(input.getPtr()->getNoOfDimensions(),
                                           input.getPtr()->getDimensions(),
                                           input.dt_type);
    out->initData(static_cast<std::float64_t>(1));
    return tf::tensor(input.dt_type, out);
  }
  if (exponent == 1) {
    auto *out = new Tensor<std::float64_t>(input.getPtr()->getNoOfDimensions(),
                                           input.getPtr()->getDimensions(),
                                           input.dt_type);
    out->initData(input.getPtr()->getData());
    return tf::tensor(input.dt_type, out);
  }

  behavior *op = OpsManager::instance().createBehavior(type::pow);
  if (!op)
    return {};
  Tensor<std::float64_t> *inputs[1] = {input.getPtr()};
  auto *out =
      new Tensor<std::float64_t>(input.getPtr()->getNoOfDimensions(),
                                 input.getPtr()->getDimensions(), input.dt_type);
  op->initializeinputs(inputs);
  op->initializeExpoent(exponent);
  op->initializeoutput(out);

  Graph *g = GraphManager::instance().getCurrentGraph();
  if (g && graph_flag) {
    g->addNode(inputs[0]);
    g->addNode(op);
    g->addEdge(inputs[0], op);
    g->addNode(out);
    g->addEdge(op, out);
  } else {
    op->compute();
    delete op;
  }
  return tf::tensor(input.dt_type, out);
}

tf::tensor scale(const tf::tensor &input, std::float64_t scaleFactor,
                 bool graph_flag) {
  if (!is_float64(input, "scale"))
    return {};
  behavior *op = OpsManager::instance().createBehavior(type::scale);
  if (!op)
    return {};
  Tensor<std::float64_t> *inputs[1] = {input.getPtr()};
  auto *out =
      new Tensor<std::float64_t>(input.getPtr()->getNoOfDimensions(),
                                 input.getPtr()->getDimensions(), input.dt_type);
  op->initializeinputs(inputs);
  op->initializeScale(scaleFactor);
  op->initializeoutput(out);

  Graph *g = GraphManager::instance().getCurrentGraph();
  if (g && graph_flag) {
    g->addNode(inputs[0]);
    g->addNode(op);
    g->addEdge(inputs[0], op);
    g->addNode(out);
    g->addEdge(op, out);
  } else {
    op->compute();
    delete op;
  }
  return tf::tensor(input.dt_type, out);
}

tf::tensor softmax(const tf::tensor &input, unsigned axis, bool graph_flag) {
  if (!is_float64(input, "softmax"))
    return {};
  behavior *op = OpsManager::instance().createBehavior(type::softmax);
  if (!op)
    return {};
  Tensor<std::float64_t> *inputs[1] = {input.getPtr()};
  auto *out =
      new Tensor<std::float64_t>(input.getPtr()->getNoOfDimensions(),
                                 input.getPtr()->getDimensions(), input.dt_type);
  op->initializeinputs(inputs);
  op->initializeAxis(axis);
  op->initializeoutput(out);

  Graph *g = GraphManager::instance().getCurrentGraph();
  if (g && graph_flag) {
    g->addNode(inputs[0]);
    g->addNode(op);
    g->addEdge(inputs[0], op);
    g->addNode(out);
    g->addEdge(op, out);
  } else {
    op->compute();
    delete op;
  }
  return tf::tensor(input.dt_type, out);
}

tf::tensor mean(const tf::tensor &input, unsigned dim, bool graph_flag) {
  if (!is_float64(input, "mean"))
    return {};

  config reduce_cfg;
  reduce_cfg.set(std::string(parameter::keep_dims), true);
  behavior *opsreducesum =
      OpsManager::instance().createBehavior(type::reducesum, reduce_cfg);
  behavior *opsscale = OpsManager::instance().createBehavior(type::scale);
  if (!opsreducesum || !opsscale) {
    delete opsreducesum;
    delete opsscale;
    return {};
  }

  Tensor<std::float64_t> *inputs[1] = {input.getPtr()};
  Tensor<std::float64_t> *temp_reducesum = nullptr;
  if (input.getPtr()->getNoOfDimensions() - 1 <= 0) {
    unsigned arr[1] = {1};
    temp_reducesum = new Tensor<std::float64_t>(1, arr, input.dt_type);
  } else {
    temp_reducesum = new Tensor<std::float64_t>(input.getPtr()->getNoOfDimensions() - 1,
                                                input.getPtr()->getDimensions(),
                                                input.dt_type);
  }

  unsigned dims[1] = {dim};
  opsreducesum->initializeinputs(inputs);
  opsreducesum->initializeReductionDims(1, dims);
  opsreducesum->initializeoutput(temp_reducesum);

  auto *out = new Tensor<std::float64_t>(temp_reducesum->getNoOfDimensions(),
                                          temp_reducesum->getDimensions(),
                                          input.dt_type);
  const std::float64_t scale_factor =
      1.0 / static_cast<std::float64_t>(input.getPtr()->getDimensions()[dim]);
  Tensor<std::float64_t> *temp_inputs[1] = {temp_reducesum};
  opsscale->initializeinputs(temp_inputs);
  opsscale->initializeScale(scale_factor);
  opsscale->initializeoutput(out);

  Graph *g = GraphManager::instance().getCurrentGraph();
  if (g && graph_flag) {
    g->addNode(inputs[0]);
    g->addNode(opsreducesum);
    g->addEdge(inputs[0], opsreducesum);
    g->addNode(temp_reducesum);
    g->addEdge(opsreducesum, temp_reducesum);

    g->addNode(temp_reducesum);
    g->addNode(opsscale);
    g->addEdge(temp_reducesum, opsscale);
    g->addNode(out);
    g->addEdge(opsscale, out);
  } else {
    opsreducesum->compute();
    opsscale->compute();
    delete temp_reducesum;
    delete opsreducesum;
    delete opsscale;
  }

  return tf::tensor(input.dt_type, out);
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
  behavior *op = OpsManager::instance().createBehavior(type::reducesum, cfg);
  if (!op)
    return {};

  Tensor<std::float64_t> *inputs[1] = {input.getPtr()};
  // Initialize with a placeholder; Opsreducesum::initializeoutput reshapes it
  // based on keep_dims and the reduction axes.
  const unsigned out_n = input.getPtr()->getNoOfDimensions() -
                         static_cast<unsigned>(axis.size());
  auto *out = new Tensor<std::float64_t>(out_n,
                                         input.getPtr()->getDimensions(),
                                         input.dt_type);
  op->initializeinputs(inputs);
  op->initializeReductionDims(static_cast<unsigned>(axis.size()), axis.data());
  op->initializeoutput(out);

  Graph *g = GraphManager::instance().getCurrentGraph();
  if (g && graph_flag) {
    g->addNode(inputs[0]);
    g->addNode(op);
    g->addEdge(inputs[0], op);
    g->addNode(out);
    g->addEdge(op, out);
  } else {
    op->compute();
    delete op;
  }
  return tf::tensor(input.dt_type, out);
}

} // namespace ops
} // namespace tf
