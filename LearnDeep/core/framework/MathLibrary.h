#ifndef MATH_LIBRARY
#define MATH_LIBRARY

// C++ Headers
#include <algorithm>
#include <iostream>
#include <span>
#include <vector>

// Library Headers
#include "NDynamicArray.h"
#include <core/ops/opskernel.h>

template <typename T> class TensorOperations {
public:
  static Tensor<T> add(const Tensor<T> &a, const Tensor<T> &b);

  static Tensor<T> sub(const Tensor<T> &a, const Tensor<T> &b);

  static Tensor<T> *multiply(Tensor<T> &a, Tensor<T> &b);

  static Tensor<T> *add(Tensor<T> &a, Tensor<T> &b, bool graph_flag = true);

  static Tensor<T> *div(Tensor<T> &a, Tensor<T> &b, bool graph_flag = true);

  static Tensor<T> *greaterThanZero(Tensor<T> &input, bool graph_flag = true);

  static Tensor<T> *log(Tensor<T> &input, bool graph_flag = true);

  static Tensor<T> *matmul(Tensor<T> &a, Tensor<T> &b, bool graph_flag = true);

  static Tensor<T> *mul(Tensor<T> &a, Tensor<T> &b, bool graph_flag = true);

  static Tensor<T> vectoradd(const Tensor<T> &a, const Tensor<T> &b);

  static Tensor<T> *reducesum(Tensor<T> &input, std::vector<unsigned> axis, bool keep_dims = true,
                              bool graph_flag = true);

  static Tensor<T> *scale(Tensor<T> &input, const std::float64_t scaleFactor, bool graph_flag = true);

  static Tensor<T> *sqrt(Tensor<T> &input, bool flag = true);

  static Tensor<T> *sub(Tensor<T> &a, Tensor<T> &b, bool graph_flag = true);

  static Tensor<T> *pow(Tensor<T> &input, unsigned exponent, bool graph_flag = true);

  static Tensor<T> *relu(Tensor<T> &input, bool flag = true);

  static Tensor<T> *sigmoid(Tensor<T> &input, bool flag = true);

  static Tensor<T> *softmax(Tensor<T> &input, const unsigned axis = 0, bool graph_flag = true);

  static Tensor<T> *mean(Tensor<T> &input, const unsigned dim, bool graph_flag = true);

  static Tensor<T> *transpose(Tensor<T> &input, bool flag = true);
};

// template class Tensor<std::float64_t>;
#endif // MATH_LIBRARY