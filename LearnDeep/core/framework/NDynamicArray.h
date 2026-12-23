#ifndef CORE_TENSOR_STORAGE_H
#define CORE_TENSOR_STORAGE_H

#include <array>
#include <cstdarg>
#include <cstring>
#include <iostream>
#include <random>

#include "type.h"
#include "TensorBase.hpp"

template <typename T> class Tensor : public TensorBase {
  std::string obj_name;
  DataType tensor_type;
  unsigned nDim, nElem;
  unsigned *dimension, *arr_dim, *strides;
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
  Tensor(const Tensor<T> &other);

  // Copy assignment (deep copy).
  Tensor<T> &operator=(const Tensor<T> &other);

  // Move constructor (steal resources).
  Tensor(Tensor<T> &&other) noexcept;

  // Move assignment (steal resources).
  Tensor<T> &operator=(Tensor<T> &&other) noexcept;

  ~Tensor();

  /// @brief returns pointer to the first address of the tensor
  /// @tparam None
  /// @return returns pointer to the first address of the tensor.
  T *getData() const;

  DataType getDataType() const override;

  void gradientRequired(bool is_gradient_required) {
    this->is_grad_required = is_gradient_required;
  }

  /// @brief returns unsigned array of dimension vector
  /// @tparam None
  /// @return returns unsigned array of dimension vector.
  const unsigned *getDimensions() const override;
  const unsigned *getStrides() const override;
  storage_device getDevice() const override { return storage_device::cpu; }

  /// @brief returns rank of the tensor.
  /// @tparam None
  /// @return returns unsigned array of dimension vector.
  unsigned getNoOfDimensions() const override;

  /// @brief returns number of element for existing tensor
  /// @tparam None
  /// @return returns unsigned array of dimension vector.
  const unsigned getNoOfElem() const override;

  DataType getType() const;

  const tf::dtype::descriptor &dtypeDescriptor() const override;
  void *rawData() override { return static_cast<void *>(data); }
  const void *rawData() const override { return static_cast<const void *>(data); }

  template <typename U>
  U *dataAs() {
    if constexpr (tf::dtype::SupportedDType<U>) {
      if (this->dtypeDescriptor().name != tf::dtype::name_of<U>())
        return nullptr;
      return reinterpret_cast<U *>(this->data);
    } else {
      return nullptr;
    }
  }

  template <typename U>
  const U *dataAs() const {
    if constexpr (tf::dtype::SupportedDType<U>) {
      if (this->dtypeDescriptor().name != tf::dtype::name_of<U>())
        return nullptr;
      return reinterpret_cast<const U *>(this->data);
    } else {
      return nullptr;
    }
  }

  void initDataScalar(double value) override;
  void initDataFromRaw(const void *src) override;

  void initData(T data);

  void initData(T *data);

  void initData(Tensor<T> incData);

  /** @brief returns number of element for existing tensor */
  /// @tparam None
  /// @return returns unsigned array of dimension vector.
  void initPartialData(unsigned index, unsigned n, T *data_source);

  void initRandData(double lower_limit, double upper_limit) override;

  void initPreinitializedData(T *Data);

  bool isGradRequired();

  void copyData(T *);

  void destroy();

  void printDimensions() const;

  void printData() override;

  void printLinearData();

  void printNoOfElements();

  void reshape(unsigned n, const unsigned *arr) override;
  void copyFrom(const TensorBase *src) override;

  void resetDimensions(unsigned, unsigned *);

  /// @brief sets name for the tensor
  /// @param str std::string type, assign this name to for the tensor
  void setObjName(std::string str);

  T operator()(unsigned);

  Tensor<T> &operator[](unsigned);
};

// #include "NDynamicArray.tpp"

#include <memory>
#include <vector>

std::unique_ptr<TensorBase> make_tensor_storage(DataType dt_type, unsigned nDim,
                                                const unsigned *dims);

#include "NDynamicArray.tpp"

#endif // CORE_TENSOR_STORAGE_H