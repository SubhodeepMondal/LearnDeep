// Thirdparty Library
#include <absl/log/log.h>

// Library Headers
#include "NDynamicArray.h"

// Curated explicit instantiations for runtime storage factory dtypes.
// Other DataType entries remain available as dtype descriptors/traits, but
// have no typed storage instantiation until kernels/ops support them.
template class Tensor<std::float32_t>;
template class Tensor<std::float64_t>;
template class Tensor<std::int32_t>;
template class Tensor<std::int64_t>;

std::unique_ptr<TensorBase> make_tensor_storage(DataType dt_type, unsigned nDim,
                                                const unsigned *dims) {
  switch (dt_type) {
  case DataType::tf_float32:
    return std::make_unique<Tensor<std::float32_t>>(nDim, dims, dt_type);
  case DataType::tf_float64:
    return std::make_unique<Tensor<std::float64_t>>(nDim, dims, dt_type);
  case DataType::tf_int32:
    return std::make_unique<Tensor<std::int32_t>>(nDim, dims, dt_type);
  case DataType::tf_int64:
    return std::make_unique<Tensor<std::int64_t>>(nDim, dims, dt_type);
  default:
    return nullptr;
  }
}
