#ifndef CORE_TENSOR_STORAGE_H
#define CORE_TENSOR_STORAGE_H

#include <array>
#include <cstdarg>
#include <cstring>
#include <iostream>
#include <random>

#include "type.h"

template <typename T> class Tensor {
  std::string obj_name;
  DataType tensor_type;
  unsigned nDim, nElem;
  unsigned *dimension, *arr_dim;
  unsigned dim_iterator;
  bool isDiminitialized = false;
  bool isinitialized = false;
  bool is_grad_required = false;
  T *data;
  void *data_ptr;

public:
  // ----------------- Rule of 5 -------------------
  Tensor();

  Tensor(unsigned, const unsigned *, DataType);

  Tensor(unsigned, const unsigned *, DataType, bool);

  // copy constructor.
  Tensor(const Tensor<T> &ndarray);

  // Copy assignment (deep copy).
  Tensor<T> &operator=(const Tensor<T> &ndarray);

  // Move constructor (steal resources).
  Tensor(Tensor<T> &&ndarray) noexcept;

  // Move assignment (steal resources).
  Tensor<T> &operator=(Tensor<T> &&ndarray) noexcept;

  ~Tensor();

  /// @brief returns pointer to the first address of the tensor
  /// @tparam None
  /// @return returns pointer to the first address of the tensor.
  T *getData() const;

  DataType getDataType();

  void gradientRequired(bool is_gradient_required) {
    this->is_grad_required = is_gradient_required;
  }

  /// @brief returns unsigned array of dimension vector
  /// @tparam None
  /// @return returns unsigned array of dimension vector.
  const unsigned *getDimensions() const;

  /// @brief returns rank of the tensor.
  /// @tparam None
  /// @return returns unsigned array of dimension vector.
  unsigned getNoOfDimensions() const;

  /// @brief returns number of element for existing tensor
  /// @tparam None
  /// @return returns unsigned array of dimension vector.
  const unsigned getNoOfElem() const;

  DataType getType();

  void initData(T data);

  void initData(T *data);

  void initData(Tensor<T> incData);

  /** @brief returns number of element for existing tensor */
  /// @tparam None
  /// @return returns unsigned array of dimension vector.
  void initPartialData(unsigned index, unsigned n, T *data_source);

  void initRandData(double lower_limit, double upper_limit);

  void initPreinitializedData(T *Data);

  bool isGradRequired();

  void copyData(T *);

  void destroy();

  void printDimensions() const;

  void printData();

  void printLinearData();

  void printNoOfElements();

  void reshape(unsigned n, const unsigned *arr);

  void resetDimensions(unsigned, unsigned *);

  /// @brief sets name for the tensor
  /// @param str std::string type, assign this name to for the tensor
  void setObjName(std::string str);

  T operator()(unsigned);

  Tensor<T> &operator[](unsigned);
};

// #include "NDynamicArray.tpp"

#endif // CORE_TENSOR_STORAGE_H