#ifndef LEARNDEEP_CORE_FRAMEWORK_NDYNAMIC_ARRAY_TPP
#define LEARNDEEP_CORE_FRAMEWORK_NDYNAMIC_ARRAY_TPP

// Header-defined Tensor<T> implementation so user-defined dtypes registered
// via REGISTER_DTYPE can instantiate typed storage in their own translation
// units without modifying libcore's explicit instantiation list.

#include <absl/log/log.h>

#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <utility>

template <typename T> Tensor<T>::Tensor() {
  dim_iterator = 0;
  nDim = 0;
  nElem = 0;
  dimension = nullptr;
  arr_dim = nullptr;
  strides = nullptr;
  data = nullptr;
  data_ptr = nullptr;
  isDiminitialized = false;
  isinitialized = false;
  is_grad_required = false;
  if constexpr (tf::dtype::SupportedDType<T>) {
    if (tf::dtype::dtype_traits<T>::data_type == DataType::tf_custom &&
        !tf::dtype::is_registered_custom_dtype<T>())
      throw std::runtime_error(
          "Tensor<T> custom dtype is not registered for this C++ type");
  }
  tensor_type = tf::dtype::data_type_of<T>();
}

template <typename T> Tensor<T>::Tensor(const Tensor<T> &other) {
  if (isinitialized)
    destroy();
  isinitialized = true;
  isDiminitialized = true;
  this->tensor_type = other.tensor_type;
  this->is_grad_required = other.is_grad_required;
  this->nDim = other.getNoOfDimensions();

  dimension = new unsigned[nDim];
  arr_dim = new unsigned[nDim];
  strides = new unsigned[nDim];

  std::memcpy(dimension, other.getDimensions(), nDim * sizeof(unsigned));
  std::memset(arr_dim, 0, nDim * sizeof(unsigned));
  for (unsigned i = 0; i < nDim; ++i) {
    strides[i] = i == 0 ? 1 : strides[i - 1] * dimension[i - 1];
  }

  nElem = other.getNoOfElem();
  data = new T[nElem];
  if (other.isinitialized)
    this->initData(other.getData());
}

template <typename T>
Tensor<T>::Tensor(unsigned n, const unsigned *arr, DataType d_type) {
  if constexpr (tf::dtype::SupportedDType<T>) {
    const DataType expected = tf::dtype::data_type_of<T>();
    if (d_type != expected)
      throw std::invalid_argument(
          "Tensor<T> dtype mismatch: runtime dtype does not match C++ storage type");
    if (expected == DataType::tf_custom) {
      if (!tf::dtype::is_registered_custom_dtype<T>())
        throw std::runtime_error(
            "Tensor<T> custom dtype is not registered for this C++ type");
    }
  }

  this->nDim = n;
  this->nElem = 1;
  this->dimension = new unsigned[this->nDim];
  this->arr_dim = new unsigned[this->nDim];
  this->strides = new unsigned[this->nDim];
  this->isDiminitialized = true;
  this->tensor_type = d_type;

  for (int i = 0; i < this->nDim; i++) {
    this->dimension[i] = arr[i];
    nElem *= dimension[i];
  }
  for (unsigned i = 0; i < this->nDim; ++i)
    strides[i] = i == 0 ? 1 : strides[i - 1] * dimension[i - 1];

  data = new T[nElem]();
  this->isinitialized = true;
}

template <typename T>
Tensor<T>::Tensor(unsigned n, const unsigned *arr, DataType d_type,
                    bool is_grad_required) {
  if constexpr (tf::dtype::SupportedDType<T>) {
    const DataType expected = tf::dtype::data_type_of<T>();
    if (d_type != expected)
      throw std::invalid_argument(
          "Tensor<T> dtype mismatch: runtime dtype does not match C++ storage type");
    if (expected == DataType::tf_custom) {
      if (!tf::dtype::is_registered_custom_dtype<T>())
        throw std::runtime_error(
            "Tensor<T> custom dtype is not registered for this C++ type");
    }
  }

  this->nDim = n;
  this->nElem = 1;
  this->dimension = new unsigned[this->nDim];
  this->arr_dim = new unsigned[this->nDim];
  this->strides = new unsigned[this->nDim];
  this->isDiminitialized = true;
  this->tensor_type = d_type;

  for (int i = 0; i < this->nDim; i++) {
    this->dimension[i] = arr[i];
    nElem *= dimension[i];
  }
  for (unsigned i = 0; i < this->nDim; ++i)
    strides[i] = i == 0 ? 1 : strides[i - 1] * dimension[i - 1];

  data = new T[nElem]();
  this->isinitialized = true;

  this->is_grad_required = is_grad_required;
}

template <typename T>
Tensor<T> &Tensor<T>::operator=(const Tensor<T> &other) {
  if (this == &other)
    return *this;
  if (this->isinitialized)
    destroy();
  isinitialized = true;
  isDiminitialized = true;
  this->tensor_type = other.tensor_type;
  this->is_grad_required = other.is_grad_required;

  this->nDim = other.nDim;
  dimension = new unsigned[nDim];
  arr_dim = new unsigned[nDim];
  strides = new unsigned[nDim];

  std::memcpy(dimension, other.getDimensions(), nDim * sizeof(unsigned));
  std::memset(arr_dim, 0, nDim * sizeof(unsigned));
  for (unsigned i = 0; i < nDim; ++i)
    strides[i] = i == 0 ? 1 : strides[i - 1] * dimension[i - 1];
  nElem = other.nElem;

  data = new T[nElem];
  if (other.isinitialized)
    this->initData(other.getData());
  return *this;
}

template <typename T> Tensor<T>::Tensor(Tensor<T> &&other) noexcept {
  nDim = other.nDim;
  nElem = other.nElem;
  dimension = other.dimension;
  arr_dim = other.arr_dim;
  strides = other.strides;
  dim_iterator = other.dim_iterator;
  isDiminitialized = other.isDiminitialized;
  isinitialized = other.isinitialized;
  tensor_type = other.tensor_type;
  is_grad_required = other.is_grad_required;
  data = other.data;
  other.dimension = nullptr;
  other.arr_dim = nullptr;
  other.strides = nullptr;
  other.data = nullptr;
  other.isinitialized = false;
  other.isDiminitialized = false;
  other.tensor_type = tf::dtype::data_type_of<T>();
}

template <typename T>
Tensor<T> &Tensor<T>::operator=(Tensor<T> &&other) noexcept {
  if (this != &other) {
    if (isinitialized)
      destroy();
    nDim = other.nDim;
    nElem = other.nElem;
    dimension = other.dimension;
    arr_dim = other.arr_dim;
    strides = other.strides;
    dim_iterator = other.dim_iterator;
    isDiminitialized = other.isDiminitialized;
    isinitialized = other.isinitialized;
    tensor_type = other.tensor_type;
    is_grad_required = other.is_grad_required;
    data = other.data;
    other.dimension = nullptr;
    other.arr_dim = nullptr;
    other.strides = nullptr;
    other.data = nullptr;
    other.isinitialized = false;
    other.isDiminitialized = false;
    other.tensor_type = tf::dtype::data_type_of<T>();
  }
  return *this;
}

template <typename T> Tensor<T>::~Tensor() {
  // std::cout << "Destructor called for object: " << "\n";
  LOG(INFO) << "Destructor called for object: " << "\n";
  if (data) {
    delete[] data;
    data = nullptr;
  }
  if (dimension) {
    delete[] dimension;
    dimension = nullptr;
  }
  if (arr_dim) {
    delete[] arr_dim;
    arr_dim = nullptr;
  }
  if (strides) {
    delete[] strides;
    strides = nullptr;
  }
}

template <typename T> T *Tensor<T>::getData() const { return data; }

template <typename T> DataType Tensor<T>::getDataType() const { return tensor_type; }

template <typename T> DataType Tensor<T>::getType() const { return tensor_type; }

template <typename T>
const tf::dtype::descriptor &Tensor<T>::dtypeDescriptor() const {
  if constexpr (tf::dtype::SupportedDType<T>) {
    static constexpr tf::dtype::descriptor d = tf::dtype::descriptor_of<T>();
    (void)this->tensor_type;
    return d;
  } else {
    const auto *desc = tf::dtype::descriptor_of(this->tensor_type);
    if (desc)
      return *desc;
    static constexpr tf::dtype::descriptor fallback{
        tf::dtype::names::tf_float64, sizeof(std::float64_t),
        alignof(std::float64_t), DataType::tf_float64};
    return fallback;
  }
}

template <typename T> const unsigned *Tensor<T>::getDimensions() const {
  return dimension;
}

template <typename T> const unsigned *Tensor<T>::getStrides() const {
  return strides;
}

template <typename T> unsigned Tensor<T>::getNoOfDimensions() const {
  return nDim;
}

template <typename T> const unsigned Tensor<T>::getNoOfElem() const {
  return nElem;
}

template <typename T> void Tensor<T>::printDimensions() const {
  std::cout << "[ ";
  for (int i = nDim - 1; i >= 0; i--)
    std::cout << dimension[i] << ", ";
  std::cout << "]";
}

template <typename T> void Tensor<T>::printData() {
  int Elem;

  int *dim;
  dim = new int[this->nDim];
  for (int i = 0; i < this->nDim; i++)
    dim[i] = this->dimension[i];

  for (int i = 0; i < this->nElem; i++) {
    if (dim[0] == 1)
      std::cout << "[";

    Elem = 1;
    for (int j = 0; j < this->nDim; j++) {
      Elem *= dim[j];
      if ((i + 1) % Elem == 1)
        std::cout << "[";
    }

    std::cout << "\t";
    std::cout.precision(6);
    std::cout.setf(std::ios::showpoint);
    std::cout << data[i];
    // }

    if ((i + 1) % dim[0] != 0)
      std::cout << ",";

    Elem = 1;
    for (int j = 0; j < this->nDim; j++) {
      Elem *= dim[j];
      if ((i + 1) % Elem == 0) {
        if (j == 0)
          std::cout << "\t";
        std::cout << "]";
      }
    }

    if ((i + 1) % dim[0] == 0)
      std::cout << std::endl;
  }
  // std::cout << std::endl;
  delete[] dim;
}

template <typename T> void Tensor<T>::printLinearData() {
  for (int i = 0; i < nElem; i++) {
    std::cout << data[i] << ", ";
  }
  std::cout << std::endl;
}

template <typename T> void Tensor<T>::initData(T data) {
  T *item = new T[nElem];
  for (int i = 0; i < nElem; i++)
    item[i] = data;
  delete[] item;
  for (int i = 0; i < nElem; i++)
    this->data[i] = data;
}

template <typename T> void Tensor<T>::initData(T *data) {
  if (data == nullptr) {
    std::cout << "Data pointer is null, cannot initialize data.\n";
    return;
  }
  if (nElem == 0) {
    std::cout << "No elements to initialize.\n";
    return;
  }
  for (unsigned i = 0; i < nElem; ++i)
    this->data[i] = data[i];
};

template <typename T> void Tensor<T>::initDataScalar(double value) {
  if (!data)
    throw std::runtime_error("Tensor<T>::initDataScalar: storage not initialized");
  if constexpr (std::is_arithmetic_v<T>) {
    const T converted = static_cast<T>(value);
    for (unsigned i = 0; i < nElem; ++i)
      data[i] = converted;
  } else {
    throw std::runtime_error(
        "Tensor<T>::initDataScalar: scalar fill requires an arithmetic dtype");
  }
}

template <typename T> void Tensor<T>::initDataFromRaw(const void *src) {
  if (!src)
    throw std::invalid_argument("Tensor<T>::initDataFromRaw: null source");
  if (!data || nElem == 0)
    throw std::runtime_error("Tensor<T>::initDataFromRaw: storage not initialized");
  std::memcpy(data, src, nElem * sizeof(T));
}

template <typename T> void Tensor<T>::copyFrom(const TensorBase *src) {
  if (!src)
    throw std::invalid_argument("Tensor<T>::copyFrom: null source");
  const auto *typed = dynamic_cast<const Tensor<T> *>(src);
  if (!typed)
    throw std::runtime_error(
        "Tensor<T>::copyFrom: dtype mismatch (target '" +
        std::string(this->dtypeDescriptor().name) + "', source '" +
        std::string(src->dtypeDescriptor().name) + "')");
  *this = *typed;
}

template <typename T> void Tensor<T>::initData(Tensor<T> incData) {

  nDim = incData.getNoOfDimensions();
  nElem = 1;
  dimension = new unsigned[nDim];
  for (unsigned i = 0; i < nDim; i++) {
    dimension[i] = incData.getDimensions()[i];
    nElem *= dimension[i];
  }

  data = new T[nElem];
  T *ptr = incData.getData();

  for (int i = 0; i < nElem; i++)
    this->data[i] = ptr[i];
}

template <typename T>
void Tensor<T>::initPartialData(unsigned index, unsigned n, T *data_source) {
  if (data_source) {
    for (unsigned i = 0; i < n; ++i)
      this->data[index + i] = data_source[i];
  } else {
    std::cout << "Data source, is not valid .\n";
  }
}

template <typename T>
void Tensor<T>::initRandData(double lower_limit, double upper_limit) {
  if constexpr (!std::is_arithmetic_v<T>) {
    // Random initialization is only defined for built-in numeric scalars;
    // custom dtypes stay value-initialized unless explicitly filled.
    for (unsigned i = 0; i < nElem; ++i)
      data[i] = T{};
  } else {
    std::default_random_engine generator;
    if constexpr (std::is_floating_point_v<T>) {
      std::uniform_real_distribution<T> distribution(
          static_cast<T>(lower_limit), static_cast<T>(upper_limit));
      for (unsigned i = 0; i < nElem; i++) {
        data[i] = distribution(generator);
      }
    } else {
      std::uniform_real_distribution<double> distribution(lower_limit,
                                                          upper_limit);
      for (unsigned i = 0; i < nElem; i++) {
        data[i] = static_cast<T>(distribution(generator));
      }
    }
  }
}

template <typename T> void Tensor<T>::initPreinitializedData(T *Data) {
  this->data = Data;
}

template <typename T> bool Tensor<T>::isGradRequired() {
  return this->is_grad_required;
}

template <typename T> void Tensor<T>::copyData(T *data) {
  for (int i = 0; i < nElem; i++)
    data[i] = this->data[i];
  std::cout << std::endl;
}

template <typename T>
void Tensor<T>::resetDimensions(unsigned n, unsigned *arr) {

  nDim = n;
  nElem = 1;
  dimension = new unsigned[nDim];
  delete[] strides;
  strides = new unsigned[nDim];
  for (unsigned i = 0; i < nDim; i++) {
    dimension[i] = arr[i];
    nElem *= dimension[i];
  }
  for (unsigned i = 0; i < nDim; i++)
    strides[i] = i == 0 ? 1 : strides[i - 1] * dimension[i - 1];

  data = new T[nElem];
}



template <typename T> void Tensor<T>::destroy() {
  if (data) {
    delete[] data;
    data = nullptr;
  }
  if (dimension) {
    delete[] dimension;
    dimension = nullptr;
  }
  if (arr_dim) {
    delete[] arr_dim;
    arr_dim = nullptr;
  }
  if (strides) {
    delete[] strides;
    strides = nullptr;
  }
}

template <typename T> T Tensor<T>::operator()(unsigned n) {
  unsigned loc = n;
  if (dim_iterator == nDim - 1) {
    for (int i = 0; i < dim_iterator; i++) {
      loc += arr_dim[i] * dimension[i];
    }
    dim_iterator = 0;

    return data[loc];
  } else {
    std::cout << "Invalid indexing.\n";
    return T{};
  }
}

template <typename T> Tensor<T> &Tensor<T>::operator[](unsigned n) {
  arr_dim[dim_iterator++] = n;
  return *this;
}

template <typename T> void Tensor<T>::setObjName(std::string str) {
  obj_name = str;
}

template <typename T> void Tensor<T>::printNoOfElements() {
  std::cout << nElem << "\n";
}

template <typename T>
void Tensor<T>::reshape(unsigned n, const unsigned *arr) {
  if (this->nDim < n) {
    this->nDim = n;
    delete[] this->dimension;
    delete[] this->arr_dim;
    delete[] this->strides;
    this->dimension = new unsigned[this->nDim];
    this->arr_dim = new unsigned[this->nDim];
    this->strides = new unsigned[this->nDim];
  } else {
    this->nDim = n;
  }

  unsigned temp_nElem = 1;
  for (int i = 0; i < this->nDim; i++) {
    this->dimension[i] = arr[i];
    temp_nElem *= dimension[i];
  }
  for (unsigned i = 0; i < this->nDim; i++)
    strides[i] = i == 0 ? 1 : strides[i - 1] * dimension[i - 1];

  if (this->nElem < temp_nElem) {
    delete[] data;
    this->nElem = temp_nElem;
    data = new T[this->nElem];
  } else {
    this->nElem = temp_nElem;
  }
}


#endif // LEARNDEEP_CORE_FRAMEWORK_NDYNAMIC_ARRAY_TPP
