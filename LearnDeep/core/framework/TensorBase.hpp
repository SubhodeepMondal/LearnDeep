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

  // Runtime-polymorphic data dump used by graph traversal so non-float64
  // data nodes print their own element type.
  virtual void printData() = 0;
};

#endif // LEARNDEEP_CORE_FRAMEWORK_TENSOR_BASE_HPP
