#ifndef OPS_KERNEL
#define OPS_KERNEL

// CPP header
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <stdfloat>
#include <string>
#include <vector>

// LearnDeep Library Headers
#include <api/ops_api.h>
#include <core/framework/NDynamicArray.h>
#include <core/graph/graph_framework.hpp>

template <typename T> class Tensor;

// Legacy/forward ops inside libcore currently compute on float64 storage.
// These helpers keep the type-erased TensorBase* boundary checked: non-float64
// storage is rejected explicitly instead of being reinterpreted as double.
inline std::float64_t *float64_data(TensorBase *t) {
  if (!t)
    throw std::invalid_argument("null tensor operand");
  auto *ptr = t->dataAs<std::float64_t>();
  if (!ptr)
    throw std::runtime_error(
        "float64 op requires dtype tf_float64, got '" +
        std::string(t->dtypeDescriptor().name) + "'");
  return ptr;
}

inline const std::float64_t *float64_data(const TensorBase *t) {
  if (!t)
    throw std::invalid_argument("null tensor operand");
  auto *ptr = t->dataAs<std::float64_t>();
  if (!ptr)
    throw std::runtime_error(
        "float64 op requires dtype tf_float64, got '" +
        std::string(t->dtypeDescriptor().name) + "'");
  return ptr;
}

inline TensorBase *make_float64_storage() {
  return new Tensor<std::float64_t>();
}

inline TensorBase *make_float64_like(const TensorBase *like) {
  if (!like)
    throw std::invalid_argument("null tensor operand");
  return new Tensor<std::float64_t>(like->getNoOfDimensions(),
                                   like->getDimensions(),
                                   DataType::tf_float64);
}

inline TensorBase *make_float64_copy(const TensorBase *like) {
  TensorBase *copy = make_float64_like(like);
  try {
    copy->copyFrom(like);
  } catch (...) {
    delete copy;
    throw;
  }
  return copy;
}

typedef enum function_names {
  matrix_multiplication,
  matrix_scaler_multiplication,
  matrix_element_wise_multiplication,
  matrix_addition,
  matrix_subtraction,
  matrix_rollingsum,
  matrix_power,
  matrix_transpose,
} function_names;

class Opsmul : public Ops {
  bool isPreInitializationDone;
  bool isBroadCast;
  std::vector<unsigned> broadCastAxies;
  std::vector<unsigned> broadCastDimensionSizes;

  std::vector<TensorBase *> inputs;
  TensorBase *output;
  TensorBase *incoming_gradient;
  TensorBase *outgoing_gradients[2];
  // void recursive_iterator(unsigned index, unsigned *dimension_arr,
  //                         std::string function_name, unsigned *ui_arr,
  //                         std::float64_t *dl_arr,
  //                         TensorBase *misc_arr);

  void kernel_dispatch(std::float64_t **ptr, const unsigned nDimA,
                       const unsigned *dimA, const unsigned nDimB,
                       const unsigned *dimB, const bool isBroadCast);

public:
  Opsmul() : isPreInitializationDone(false), isBroadCast(false) {}
  ~Opsmul() {}
  std::string_view operation_name() const override { return tf::ops::type::mul; }
  void compute();

  void addGradGraph(Graph *gradient_graph);

  TensorBase *
  getIncomingGradientTensor(TensorBase *tensor) override {
    return incoming_gradient;
  }

  TensorBase *
  getOutgoingGradientTensor(TensorBase *gradient_input);

  std::vector<TensorBase *> getAllOutgoingGradientTensors() {
    std::vector<TensorBase *> grads;
    return grads;
  }

  void initializeinputs(TensorBase **inputs);

  void initializeoutput(TensorBase *output);

  std::vector<TensorBase *> getinputs() { return inputs; }

  TensorBase *getoutput() { return output; }

  void printinputs();

  void printoutput();
};

class Opsadd : public Ops {

  bool isPreInitializationDone;
  bool isBroadCast;
  std::vector<unsigned> broadCastAxies;
  std::vector<unsigned> broadCastDimensionSizes;

  std::vector<TensorBase *> inputs;
  TensorBase *output;
  TensorBase *incoming_gradient;
  std::vector<TensorBase *> outgoing_gradients;

  void kernel_dispatch(std::float64_t **ptr, const unsigned nDimA,
                       const unsigned *dimA, const unsigned nDimB,
                       const unsigned *dimB, const bool isBroadCast);

public:
  Opsadd() : isPreInitializationDone(false), isBroadCast(false){};

  ~Opsadd() {}
  std::string_view operation_name() const override { return tf::ops::type::add; }

  void compute();

  void addGradGraph(Graph *gradient_graph);

  TensorBase *
  getOutgoingGradientTensor(TensorBase *gradient_input);

  TensorBase *
  getIncomingGradientTensor(TensorBase *tensor) override;

  std::vector<TensorBase *> getAllOutgoingGradientTensors() {
    std::vector<TensorBase *> grads;
    return grads;
  };
  void initializeinputs(TensorBase **inputs);

  void initializeoutput(TensorBase *output);

  std::vector<TensorBase *> getinputs() { return inputs; }

  TensorBase *getoutput() { return output; }

  unsigned getnoofinputs() { return 2; }

  void printinputs();
  void printoutput();
};

class Opsdiv : public Ops {
  bool isPreInitializationDone;
  bool isBroadCast;
  std::vector<unsigned> broadCastAxies;
  std::vector<unsigned> broadCastDimensionSizes;

  std::vector<TensorBase *> inputs;
  TensorBase *output;
  TensorBase *incoming_gradient;
  TensorBase *outgoing_gradients[2];
  // void recursive_iterator(unsigned index, unsigned *dimension_arr,
  //                         std::string function_name, unsigned *ui_arr,
  //                         std::float64_t *dl_arr,
  //                         TensorBase *misc_arr);

  void kernel_dispatch(std::float64_t **ptr, const unsigned nDimA,
                       const unsigned *dimA, const unsigned nDimB,
                       const unsigned *dimB, const bool isBroadCast);

public:
  Opsdiv() : isPreInitializationDone(false), isBroadCast(false) {}
  ~Opsdiv() {}
  std::string_view operation_name() const override { return tf::ops::type::div; }
  void compute();

  void addGradGraph(Graph *gradient_graph);

  TensorBase *
  getIncomingGradientTensor(TensorBase *tensor) override {
    return incoming_gradient;
  }

  TensorBase *
  getOutgoingGradientTensor(TensorBase *gradient_input);

  std::vector<TensorBase *> getAllOutgoingGradientTensors() {
    std::vector<TensorBase *> grads;
    return grads;
  }

  void initializeinputs(TensorBase **inputs);

  void initializeoutput(TensorBase *output);

  std::vector<TensorBase *> getinputs() { return inputs; }

  TensorBase *getoutput() { return output; }

  void printinputs();

  void printoutput();
};

class Opslog : public Ops {
  std::vector<TensorBase *> inputs;
  TensorBase *output;
  TensorBase *incoming_gradient;
  std::vector<TensorBase *> outgoing_gradients;

  void kernel_dispatch(std::float64_t **, unsigned *);

public:
  Opslog() = default;
  ~Opslog(){};
  void compute();

  void addGradGraph(Graph *gradient_graph);
  TensorBase *
  getOutgoingGradientTensor(TensorBase *gradient_input);

  std::vector<TensorBase *> getAllOutgoingGradientTensors() {
    std::vector<TensorBase *> grads;
    return grads;
  }
  void initializeinputs(TensorBase **inputs);
  void initializeoutput(TensorBase *output);
  std::vector<TensorBase *> getinputs() { return inputs; }
  TensorBase *getoutput() { return output; }
  unsigned getnoofinputs() { return 1; }
  void printinputs();
  void printoutput();
};

class Opsmatmul : public Ops {
  unsigned no_of_inputs;

  std::vector<TensorBase *> inputs;
  TensorBase *output;
  TensorBase *incoming_gradient;
  TensorBase *outgoing_gradients[2];
  void recursive_iterator(unsigned index, unsigned *, std::string, unsigned *,
                          std::float64_t *, TensorBase *);
  void kernel_dispatch(std::float64_t **, unsigned *);

public:
  Opsmatmul() = default;

  ~Opsmatmul();

  void compute();

  void addGradGraph(Graph *gradient_graph);

  TensorBase *
  getOutgoingGradientTensor(TensorBase *gradient_input);

  std::vector<TensorBase *> getAllOutgoingGradientTensors() {
    std::vector<TensorBase *> grads;
    return grads;
  }

  void initializeoutput(TensorBase *output);

  std::vector<TensorBase *> getinputs() { return inputs; }

  TensorBase *getoutput() { return output; }

  void initializeinputs(TensorBase **);

  unsigned getnoofinputs() { return no_of_inputs; }

  void printinputs();

  void printoutput();

  void destory() override;
};

class Opspower : public Ops {

  std::vector<TensorBase *> inputs; // inputs for the op
  TensorBase *output;               // output for the op
  TensorBase
      *incoming_gradient; // z' incoming gradient from next ops
  TensorBase
      *outgoing_gradients[1]; // d/dx * z' outgoing gradient for previous ops

  void kernel_dispatch(std::float64_t **ptr, const unsigned *nDimA,
                       const unsigned dimA);

public:
  Opspower() = default;

  ~Opspower();

  void addGradGraph(Graph *gradient_graph);

  void compute();

  void computeGrad();

  void initializeinputs(TensorBase **inputs);

  void initializeoutput(TensorBase *output);

  std::vector<TensorBase *> getinputs() { return inputs; }

  TensorBase *getoutput() { return output; }

  unsigned getnoofinputs() { return 1; }

  TensorBase *
  getIncomingGradientTensor(TensorBase *tensor) override {
    return incoming_gradient;
  }

  TensorBase *
  getOutgoingGradientTensor(TensorBase *gradient_input);

  std::vector<TensorBase *> getAllOutgoingGradientTensors();

  void printinputs();

  void printoutput();
};

class Opsreducesum : public Ops {
  bool first_init = true;
  bool isFirstRun = true;
  unsigned *arr{nullptr};
  std::float64_t *temp_input{nullptr};
  std::float64_t *temp_output{nullptr};
  std::vector<TensorBase *> inputs;
  TensorBase *output;
  TensorBase *incoming_gradient;
  std::vector<TensorBase *> outgoing_gradients;

public:
  Opsreducesum() = default;
  Opsreducesum(bool keep_dims);
  ~Opsreducesum();
  void configure(const tf::ops::config &config) override;
  void compute();

  void addGradGraph(Graph *gradient_graph);

  TensorBase *
  getOutgoingGradientTensor(TensorBase *gradient_input);

  std::vector<TensorBase *> getAllOutgoingGradientTensors() {
    std::vector<TensorBase *> grads;
    return grads;
  }
  void initializeinputs(TensorBase **inputs);
  void initializeoutput(TensorBase *output);
  std::vector<TensorBase *> getinputs() { return inputs; }
  TensorBase *getoutput() { return output; }
  unsigned getnoofinputs() { return 1; }
  void printinputs();
  void printoutput();
  void kernel_dispatch(std::float64_t **, unsigned *);
};

class Opsscale : public Ops {

  std::vector<TensorBase *> inputs;
  TensorBase *output;
  TensorBase *incoming_gradient;
  TensorBase *outgoing_gradients[1];
  void recursive_iterator(unsigned index, unsigned *dimension_arr,
                          std::string function_name, unsigned *ui_arr,
                          std::float64_t *dl_arr,
                          TensorBase *misc_arr);
  void kernel_dispatch(std::float64_t **, unsigned *);

public:
  Opsscale() = default;
  ~Opsscale() {}

  void compute() override;

  void addGradGraph(Graph *gradient_graph) override;

  TensorBase *
  getOutgoingGradientTensor(TensorBase *gradient_input) override;

  TensorBase *
  getIncomingGradientTensor(TensorBase *gradient_input) override {
    return incoming_gradient;
  }

  std::vector<TensorBase *>
  getAllOutgoingGradientTensors() override;
  void initializeinputs(TensorBase **inputs) override;
  void initializeoutput(TensorBase *outputs) override;

  std::vector<TensorBase *> getinputs() override { return inputs; }

  TensorBase *getoutput() override { return output; }

  void printinputs() override;

  void printoutput() override;
};

class Opssqrt : public Ops {
  std::vector<TensorBase *> inputs;
  TensorBase *output;
  TensorBase *outgoing_gradient;
  void recursive_iterator(unsigned index, unsigned *dimension_arr,
                          std::string function_name, unsigned *ui_arr,
                          std::float64_t *dl_arr,
                          TensorBase *misc_arr);

  void kernel_dispatch(std::float64_t **, unsigned *);

public:
  Opssqrt() = default;
  ~Opssqrt(){};
  void compute();

  void addGradGraph(Graph *gradient_graph) {}
  TensorBase *getOutgoingGradientTensor() {
    return outgoing_gradient;
  }

  std::vector<TensorBase *> getAllOutgoingGradientTensors() {
    std::vector<TensorBase *> grads;
    return grads;
  }
  void initializeinputs(TensorBase **inputs);
  void initializeoutput(TensorBase *output);
  std::vector<TensorBase *> getinputs() { return inputs; }
  TensorBase *getoutput() { return output; }
  unsigned getnoofinputs() { return 1; }
  void printinputs();
  void printoutput();
};

class Opssub : public Ops {

  bool isPreInitializationDone;
  bool isBroadCast;
  std::vector<unsigned> broadCastAxies;
  std::vector<unsigned> broadCastDimensionSizes;

  std::vector<TensorBase *> inputs;
  TensorBase *output;
  TensorBase *incoming_gradient;
  std::vector<TensorBase *> outgoing_gradients;

  void kernel_dispatch(std::float64_t **ptr, const unsigned nDimA,
                       const unsigned *dimA, const unsigned nDimB,
                       const unsigned *dimB, const bool isBroadCast);

public:
  Opssub() = default;
  ~Opssub() {}
  std::string_view operation_name() const override { return tf::ops::type::sub; }
  void compute();
  void addGradGraph(Graph *gradient_graph);
  TensorBase *
  getOutgoingGradientTensor(TensorBase *gradient_input);

  TensorBase *
  getIncomingGradientTensor(TensorBase *tensor) override;

  std::vector<TensorBase *> getAllOutgoingGradientTensors() {
    std::vector<TensorBase *> grads;
    return grads;
  }
  void initializeinputs(TensorBase **inputs);
  void initializeoutput(TensorBase *output);

  std::vector<TensorBase *> getinputs() { return inputs; }

  TensorBase *getoutput() { return output; }

  unsigned getnoofinputs() { return 2; }

  void printinputs();
  void printoutput();
};

class Opsrelu : public Ops {
  std::vector<TensorBase *> inputs;
  TensorBase *output;
  TensorBase *incoming_gradient;
  TensorBase *outgoing_gradients[1];

  void kernel_dispatch(std::float64_t **, unsigned const, unsigned const *);

public:
  Opsrelu() = default;
  ~Opsrelu() {}
  std::string_view operation_name() const override {
    return tf::ops::type::relu;
  }
  void compute();
  void addGradGraph(Graph *gradient_graph);

  TensorBase *
  getOutgoingGradientTensor(TensorBase *gradient_input);

  TensorBase *
  getIncomingGradientTensor(TensorBase *gradient_input) override {
    return incoming_gradient;
  }

  std::vector<TensorBase *> getAllOutgoingGradientTensors();
  void initializeinputs(TensorBase **inputs);
  void initializeoutput(TensorBase *output);
  std::vector<TensorBase *> getinputs() { return inputs; }
  TensorBase *getoutput() { return output; }
  unsigned getnoofinputs() { return 1; }
  void printinputs();
  void printoutput();
};

class Opssigmoid : public Ops {
  std::vector<TensorBase *> inputs;
  TensorBase *output;
  TensorBase *outgoing_gradient;
  void recursive_iterator(unsigned index, unsigned *dimension_arr,
                          std::string function_name, unsigned *ui_arr,
                          std::float64_t *dl_arr,
                          TensorBase *misc_arr);

  void kernel_dispatch(std::float64_t **, unsigned *);

public:
  Opssigmoid() = default;
  ~Opssigmoid() {}
  void compute();
  void addGradGraph(Graph *gradient_graph) {}
  TensorBase *getOutgoingGradientTensor() {
    return outgoing_gradient;
  }

  std::vector<TensorBase *> getAllOutgoingGradientTensors() {
    std::vector<TensorBase *> grads;
    return grads;
  }
  void initializeinputs(TensorBase **inputs);
  void initializeoutput(TensorBase *output);
  std::vector<TensorBase *> getinputs() { return inputs; }
  TensorBase *getoutput() { return output; }
  unsigned getnoofinputs() { return 1; }
  void printinputs();
  void printoutput();
};

class Opssoftmax : public Ops {
  std::vector<TensorBase *> inputs;
  TensorBase *output;
  TensorBase *incoming_gradient;
  std::vector<TensorBase *> outgoing_gradients;

  void kernel_dispatch(std::float64_t *const *const ptr, unsigned const axis,
                       unsigned const axis_len, unsigned const inner_stride,
                       unsigned const outer_stride);

public:
  Opssoftmax() = default;
  ~Opssoftmax() {}
  void compute();
  void addGradGraph(Graph *gradient_graph);
  TensorBase *
  getIncomingGradientTensor(TensorBase *gradient_input);
  TensorBase *
  getOutgoingGradientTensor(TensorBase *gradient_input);

  std::vector<TensorBase *> getAllOutgoingGradientTensors() {
    std::vector<TensorBase *> grads;
    return grads;
  }
  void initializeinputs(TensorBase **inputs);
  void initializeoutput(TensorBase *output);
  std::vector<TensorBase *> getinputs() { return inputs; }
  TensorBase *getoutput() { return output; }
  unsigned getnoofinputs() { return 1; }
  void printinputs();
  void printoutput();
};

class Opstranspose : public Ops {
  std::vector<TensorBase *> inputs;
  unsigned no_of_inputs;
  TensorBase *output;
  TensorBase *outgoing_gradient;
  void recursive_iterator(unsigned index, unsigned *dimension_arr,
                          std::string function_name, unsigned *ui_arr,
                          std::float64_t *dl_arr,
                          TensorBase *misc_arr);

  void kernel_dispatch(std::float64_t **, unsigned *);

public:
  Opstranspose() = default;
  ~Opstranspose() {}
  void compute();
  void addGradGraph(Graph *gradient_graph) {}
  TensorBase *
  getOutgoingGradientTensor(TensorBase *gradient_input);

  std::vector<TensorBase *> getAllOutgoingGradientTensors() {
    std::vector<TensorBase *> grads;
    return grads;
  }
  void initializeinputs(TensorBase **inputs);
  void initializeoutput(TensorBase *output);
  std::vector<TensorBase *> getinputs() { return inputs; }
  TensorBase *getoutput() { return output; }
  unsigned getnoofinputs() { return 1; }
  void printinputs();
  void printoutput();
};

class Opsgreaterthanzero : public Ops {
  std::vector<TensorBase *> inputs;
  unsigned no_of_inputs;
  TensorBase *output;
  TensorBase *outgoing_gradient;

  void kernel_dispatch(std::float64_t **, const unsigned nDim,
                       unsigned const *);

public:
  Opsgreaterthanzero() = default;
  ~Opsgreaterthanzero() {}
  std::string_view operation_name() const override {
    return tf::ops::type::greater_than_zero;
  }
  void compute();
  void addGradGraph(Graph *gradient_graph) {}
  TensorBase *
  getOutgoingGradientTensor(TensorBase *gradient_input);

  std::vector<TensorBase *> getAllOutgoingGradientTensors() {
    std::vector<TensorBase *> grads;
    return grads;
  }
  void initializeinputs(TensorBase **inputs);
  void initializeoutput(TensorBase *output);
  std::vector<TensorBase *> getinputs() { return inputs; }
  TensorBase *getoutput() { return output; }
  unsigned getnoofinputs() { return 1; }
  void printinputs();
  void printoutput();
};

#endif // OPS_kernel
