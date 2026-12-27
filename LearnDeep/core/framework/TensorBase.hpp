#ifndef LEARNDEEP_CORE_FRAMEWORK_TENSOR_BASE_HPP
#define LEARNDEEP_CORE_FRAMEWORK_TENSOR_BASE_HPP

#include <core/framework/tensor_dtype.hpp>

#include <cstddef>

// Non-templated tensor interface used for stable identity (graph/ownership
// maps) and runtime dtype inspection. Typed storage/compute remains in
// Tensor<T>.
class TensorBase {
public:
  enum class storage_device { cpu, cuda };

  virtual ~TensorBase() = default;

  virtual DataType getDataType() const = 0;
  virtual const tf::dtype::descriptor &dtypeDescriptor() const = 0;

  virtual const unsigned *getDimensions() const = 0;
  virtual const unsigned *getStrides() const = 0;
  virtual unsigned getNoOfDimensions() const = 0;
  virtual const unsigned getNoOfElem() const = 0;
  virtual storage_device getDevice() const = 0;

  virtual void *rawData() = 0;
  virtual const void *rawData() const = 0;

  // Checked typed data access from the type-erased interface. Returns nullptr
  // when the runtime descriptor name does not match U's registered dtype name.
  template <typename U> U *dataAs() {
    if constexpr (tf::dtype::SupportedDType<U>) {
      if (dtypeDescriptor().name != tf::dtype::name_of<U>())
        return nullptr;
      return static_cast<U *>(rawData());
    } else {
      return nullptr;
    }
  }

  template <typename U> const U *dataAs() const {
    if constexpr (tf::dtype::SupportedDType<U>) {
      if (dtypeDescriptor().name != tf::dtype::name_of<U>())
        return nullptr;
      return static_cast<const U *>(rawData());
    } else {
      return nullptr;
    }
  }

  // Type-erased initialization used by Ops/behavior implementations. Built-in
  // backward/legacy ops require arithmetic storage; custom scalar types throw
  // on scalar fill rather than being silently reinterpreted.
  virtual void initDataScalar(double value) = 0;
  virtual void initDataFromRaw(const void *src) = 0;
  virtual void initRandData(double lower_limit, double upper_limit) = 0;
  virtual void reshape(unsigned n, const unsigned *dims) = 0;
  virtual void copyFrom(const TensorBase *src) = 0;

  // Runtime-polymorphic data dump used by graph traversal so non-float64
  // data nodes print their own element type.
  virtual void printData() = 0;
};

#endif // LEARNDEEP_CORE_FRAMEWORK_TENSOR_BASE_HPP
