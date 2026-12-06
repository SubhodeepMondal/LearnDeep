#ifndef TF_OPS_API_H
#define TF_OPS_API_H

#include <cstdint>
#include <stdfloat>
#include <vector>

#include <api/tensor.h>

namespace tf {
namespace ops {

tf::tensor add(const tf::tensor &a, const tf::tensor &b,
               bool graph_flag = true);
tf::tensor sub(const tf::tensor &a, const tf::tensor &b,
               bool graph_flag = true);
tf::tensor mul(const tf::tensor &a, const tf::tensor &b,
               bool graph_flag = true);
tf::tensor div(const tf::tensor &a, const tf::tensor &b,
               bool graph_flag = true);
tf::tensor matmul(const tf::tensor &a, const tf::tensor &b,
                  bool graph_flag = true);

tf::tensor greater_than_zero(const tf::tensor &input, bool graph_flag = true);
tf::tensor log(const tf::tensor &input, bool graph_flag = true);
tf::tensor relu(const tf::tensor &input, bool graph_flag = true);
tf::tensor sigmoid(const tf::tensor &input, bool graph_flag = true);
tf::tensor sqrt(const tf::tensor &input, bool graph_flag = true);
tf::tensor transpose(const tf::tensor &input, bool graph_flag = true);

tf::tensor pow(const tf::tensor &input, unsigned exponent,
               bool graph_flag = true);
tf::tensor scale(const tf::tensor &input, std::float64_t scaleFactor,
                 bool graph_flag = true);
tf::tensor softmax(const tf::tensor &input, unsigned axis = 0,
                   bool graph_flag = true);

tf::tensor mean(const tf::tensor &input, unsigned dim, bool graph_flag = true);
tf::tensor reducesum(const tf::tensor &input, std::vector<unsigned> axis,
                     bool keep_dims = false, bool graph_flag = true);

} // namespace ops
} // namespace tf

#endif // TF_OPS_API_H
