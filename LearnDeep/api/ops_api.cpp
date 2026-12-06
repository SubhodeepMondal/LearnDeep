#include <api/ops_api.h>

#include <absl/log/log.h>
#include <core/framework/MathLibrary.h>

namespace tf {
namespace ops {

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

tf::tensor add(const tf::tensor &a, const tf::tensor &b, bool graph_flag) {
  tf::tensor output;
  if (!same_dtype(a, b))
    return output;
  if (!is_float64(a, "add"))
    return output;
  output = tf::tensor(a.dt_type, TensorOperations<std::float64_t>::add(
                                     *a.getPtr(), *b.getPtr(), graph_flag));
  return output;
}

tf::tensor sub(const tf::tensor &a, const tf::tensor &b, bool graph_flag) {
  tf::tensor output;
  if (!same_dtype(a, b))
    return output;
  if (!is_float64(a, "sub"))
    return output;
  output = tf::tensor(a.dt_type, TensorOperations<std::float64_t>::sub(
                                     *a.getPtr(), *b.getPtr(), graph_flag));
  return output;
}

tf::tensor mul(const tf::tensor &a, const tf::tensor &b, bool graph_flag) {
  tf::tensor output;
  if (!same_dtype(a, b))
    return output;
  if (!is_float64(a, "mul"))
    return output;
  output = tf::tensor(a.dt_type, TensorOperations<std::float64_t>::mul(
                                     *a.getPtr(), *b.getPtr(), graph_flag));
  return output;
}

tf::tensor div(const tf::tensor &a, const tf::tensor &b, bool graph_flag) {
  tf::tensor output;
  if (!same_dtype(a, b))
    return output;
  if (!is_float64(a, "div"))
    return output;
  output = tf::tensor(a.dt_type, TensorOperations<std::float64_t>::div(
                                     *a.getPtr(), *b.getPtr(), graph_flag));
  return output;
}

tf::tensor matmul(const tf::tensor &a, const tf::tensor &b, bool graph_flag) {
  tf::tensor output;
  if (!same_dtype(a, b))
    return output;
  if (!is_float64(a, "matmul"))
    return output;
  output = tf::tensor(a.dt_type, TensorOperations<std::float64_t>::matmul(
                                     *a.getPtr(), *b.getPtr(), graph_flag));
  return output;
}

tf::tensor greater_than_zero(const tf::tensor &input, bool graph_flag) {
  tf::tensor output;
  if (!is_float64(input, "greater_than_zero"))
    return output;
  output = tf::tensor(input.dt_type,
                      TensorOperations<std::float64_t>::greaterThanZero(
                          *input.getPtr(), graph_flag));
  return output;
}

tf::tensor log(const tf::tensor &input, bool graph_flag) {
  tf::tensor output;
  if (!is_float64(input, "log"))
    return output;
  output = tf::tensor(input.dt_type, TensorOperations<std::float64_t>::log(
                                         *input.getPtr(), graph_flag));
  return output;
}

tf::tensor relu(const tf::tensor &input, bool graph_flag) {
  tf::tensor output;
  if (!is_float64(input, "relu"))
    return output;
  output = tf::tensor(input.dt_type, TensorOperations<std::float64_t>::relu(
                                         *input.getPtr(), graph_flag));
  return output;
}

tf::tensor sigmoid(const tf::tensor &input, bool graph_flag) {
  tf::tensor output;
  if (!is_float64(input, "sigmoid"))
    return output;
  output = tf::tensor(input.dt_type, TensorOperations<std::float64_t>::sigmoid(
                                         *input.getPtr(), graph_flag));
  return output;
}

tf::tensor sqrt(const tf::tensor &input, bool graph_flag) {
  tf::tensor output;
  if (!is_float64(input, "sqrt"))
    return output;
  output = tf::tensor(input.dt_type, TensorOperations<std::float64_t>::sqrt(
                                         *input.getPtr(), graph_flag));
  return output;
}

tf::tensor transpose(const tf::tensor &input, bool graph_flag) {
  tf::tensor output;
  if (!is_float64(input, "transpose"))
    return output;
  output = tf::tensor(
      input.dt_type,
      TensorOperations<std::float64_t>::transpose(*input.getPtr(), graph_flag));
  return output;
}

tf::tensor pow(const tf::tensor &input, unsigned exponent, bool graph_flag) {
  tf::tensor output;
  if (!is_float64(input, "pow"))
    return output;
  output =
      tf::tensor(input.dt_type, TensorOperations<std::float64_t>::pow(
                                    *input.getPtr(), exponent, graph_flag));
  return output;
}

tf::tensor scale(const tf::tensor &input, std::float64_t scaleFactor,
                 bool graph_flag) {
  tf::tensor output;
  if (!is_float64(input, "scale"))
    return output;
  output =
      tf::tensor(input.dt_type, TensorOperations<std::float64_t>::scale(
                                    *input.getPtr(), scaleFactor, graph_flag));
  return output;
}

tf::tensor softmax(const tf::tensor &input, unsigned axis, bool graph_flag) {
  tf::tensor output;
  if (!is_float64(input, "softmax"))
    return output;
  output = tf::tensor(input.dt_type, TensorOperations<std::float64_t>::softmax(
                                         *input.getPtr(), axis, graph_flag));
  return output;
}

tf::tensor mean(const tf::tensor &input, unsigned dim, bool graph_flag) {
  tf::tensor output;
  if (!is_float64(input, "mean"))
    return output;
  output = tf::tensor(input.dt_type, TensorOperations<std::float64_t>::mean(
                                         *input.getPtr(), dim, graph_flag));
  return output;
}

tf::tensor reducesum(const tf::tensor &input, std::vector<unsigned> axis,
                     bool keep_dims, bool graph_flag) {
  tf::tensor output;
  if (!is_float64(input, "reducesum"))
    return output;
  output = tf::tensor(input.dt_type,
                      TensorOperations<std::float64_t>::reducesum(
                          *input.getPtr(), axis, keep_dims, graph_flag));
  return output;
}

} // namespace ops
} // namespace tf
