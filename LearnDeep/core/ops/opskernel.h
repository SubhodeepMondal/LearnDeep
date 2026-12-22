#ifndef OPS_KERNEL
#define OPS_KERNEL

// CPP header
#include <cstdint>
#include <iostream>
#include <stdfloat>
#include <vector>

// LearnDeep Library Headers
#include <api/ops_api.h>
#include <core/graph/graph_framework.hpp>

template <typename T> class Tensor;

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

  std::vector<Tensor<std::float64_t> *> inputs;
  Tensor<std::float64_t> *output;
  Tensor<std::float64_t> *incoming_gradient;
  Tensor<std::float64_t> *outgoing_gradients[2];
  // void recursive_iterator(unsigned index, unsigned *dimension_arr,
  //                         std::string function_name, unsigned *ui_arr,
  //                         std::float64_t *dl_arr,
  //                         Tensor<std::float64_t> *misc_arr);

  void kernel_dispatch(std::float64_t **ptr, const unsigned nDimA,
                       const unsigned *dimA, const unsigned nDimB,
                       const unsigned *dimB, const bool isBroadCast);

public:
  Opsmul() : isPreInitializationDone(false), isBroadCast(false) {}
  ~Opsmul() {}
  std::string_view operation_name() const override { return tf::ops::type::mul; }
  void compute();

  void addGradGraph(Graph *gradient_graph);

  Tensor<std::float64_t> *
  getIncomingGradientTensor(Tensor<std::float64_t> *tensor) override {
    return incoming_gradient;
  }

  Tensor<std::float64_t> *
  getOutgoingGradientTensor(Tensor<std::float64_t> *gradient_input);

  std::vector<Tensor<std::float64_t> *> getAllOutgoingGradientTensors() {
    std::vector<Tensor<std::float64_t> *> grads;
    return grads;
  }

  void initializeinputs(Tensor<std::float64_t> **inputs);

  void initializeoutput(Tensor<std::float64_t> *output);

  std::vector<Tensor<std::float64_t> *> getinputs() { return inputs; }

  Tensor<std::float64_t> *getoutput() { return output; }

  void printinputs();

  void printoutput();
};

class Opsadd : public Ops {

  bool isPreInitializationDone;
  bool isBroadCast;
  std::vector<unsigned> broadCastAxies;
  std::vector<unsigned> broadCastDimensionSizes;

  std::vector<Tensor<std::float64_t> *> inputs;
  Tensor<std::float64_t> *output;
  Tensor<std::float64_t> *incoming_gradient;
  std::vector<Tensor<std::float64_t> *> outgoing_gradients;

  void kernel_dispatch(std::float64_t **ptr, const unsigned nDimA,
                       const unsigned *dimA, const unsigned nDimB,
                       const unsigned *dimB, const bool isBroadCast);

public:
  Opsadd() : isPreInitializationDone(false), isBroadCast(false){};

  ~Opsadd() {}
  std::string_view operation_name() const override { return tf::ops::type::add; }

  void compute();

  void addGradGraph(Graph *gradient_graph);

  Tensor<std::float64_t> *
  getOutgoingGradientTensor(Tensor<std::float64_t> *gradient_input);

  Tensor<std::float64_t> *
  getIncomingGradientTensor(Tensor<std::float64_t> *tensor) override;

  std::vector<Tensor<std::float64_t> *> getAllOutgoingGradientTensors() {
    std::vector<Tensor<std::float64_t> *> grads;
    return grads;
  };
  void initializeinputs(Tensor<std::float64_t> **inputs);

  void initializeoutput(Tensor<std::float64_t> *output);

  std::vector<Tensor<std::float64_t> *> getinputs() { return inputs; }

  Tensor<std::float64_t> *getoutput() { return output; }

  unsigned getnoofinputs() { return 2; }

  void printinputs();
  void printoutput();
};

class Opsdiv : public Ops {
  bool isPreInitializationDone;
  bool isBroadCast;
  std::vector<unsigned> broadCastAxies;
  std::vector<unsigned> broadCastDimensionSizes;

  std::vector<Tensor<std::float64_t> *> inputs;
  Tensor<std::float64_t> *output;
  Tensor<std::float64_t> *incoming_gradient;
  Tensor<std::float64_t> *outgoing_gradients[2];
  // void recursive_iterator(unsigned index, unsigned *dimension_arr,
  //                         std::string function_name, unsigned *ui_arr,
  //                         std::float64_t *dl_arr,
  //                         Tensor<std::float64_t> *misc_arr);

  void kernel_dispatch(std::float64_t **ptr, const unsigned nDimA,
                       const unsigned *dimA, const unsigned nDimB,
                       const unsigned *dimB, const bool isBroadCast);

public:
  Opsdiv() : isPreInitializationDone(false), isBroadCast(false) {}
  ~Opsdiv() {}
  std::string_view operation_name() const override { return tf::ops::type::div; }
  void compute();

  void addGradGraph(Graph *gradient_graph);

  Tensor<std::float64_t> *
  getIncomingGradientTensor(Tensor<std::float64_t> *tensor) override {
    return incoming_gradient;
  }

  Tensor<std::float64_t> *
  getOutgoingGradientTensor(Tensor<std::float64_t> *gradient_input);

  std::vector<Tensor<std::float64_t> *> getAllOutgoingGradientTensors() {
    std::vector<Tensor<std::float64_t> *> grads;
    return grads;
  }

  void initializeinputs(Tensor<std::float64_t> **inputs);

  void initializeoutput(Tensor<std::float64_t> *output);

  std::vector<Tensor<std::float64_t> *> getinputs() { return inputs; }

  Tensor<std::float64_t> *getoutput() { return output; }

  void printinputs();

  void printoutput();
};

class Opslog : public Ops {
  std::vector<Tensor<std::float64_t> *> inputs;
  Tensor<std::float64_t> *output;
  Tensor<std::float64_t> *incoming_gradient;
  std::vector<Tensor<std::float64_t> *> outgoing_gradients;

  void kernel_dispatch(std::float64_t **, unsigned *);

public:
  Opslog() = default;
  ~Opslog(){};
  void compute();

  void addGradGraph(Graph *gradient_graph);
  Tensor<std::float64_t> *
  getOutgoingGradientTensor(Tensor<std::float64_t> *gradient_input);

  std::vector<Tensor<std::float64_t> *> getAllOutgoingGradientTensors() {
    std::vector<Tensor<std::float64_t> *> grads;
    return grads;
  }
  void initializeinputs(Tensor<std::float64_t> **inputs);
  void initializeoutput(Tensor<std::float64_t> *output);
  std::vector<Tensor<std::float64_t> *> getinputs() { return inputs; }
  Tensor<std::float64_t> *getoutput() { return output; }
  unsigned getnoofinputs() { return 1; }
  void printinputs();
  void printoutput();
};

class Opsmatmul : public Ops {
  unsigned no_of_inputs;

  std::vector<Tensor<std::float64_t> *> inputs;
  Tensor<std::float64_t> *output;
  Tensor<std::float64_t> *incoming_gradient;
  Tensor<std::float64_t> *outgoing_gradients[2];
  void recursive_iterator(unsigned index, unsigned *, std::string, unsigned *,
                          std::float64_t *, Tensor<std::float64_t> *);
  void kernel_dispatch(std::float64_t **, unsigned *);

public:
  Opsmatmul() = default;

  ~Opsmatmul();

  void compute();

  void addGradGraph(Graph *gradient_graph);

  Tensor<std::float64_t> *
  getOutgoingGradientTensor(Tensor<std::float64_t> *gradient_input);

  std::vector<Tensor<std::float64_t> *> getAllOutgoingGradientTensors() {
    std::vector<Tensor<std::float64_t> *> grads;
    return grads;
  }

  void initializeoutput(Tensor<std::float64_t> *output);

  std::vector<Tensor<std::float64_t> *> getinputs() { return inputs; }

  Tensor<std::float64_t> *getoutput() { return output; }

  void initializeinputs(Tensor<std::float64_t> **);

  unsigned getnoofinputs() { return no_of_inputs; }

  void printinputs();

  void printoutput();

  void destory() override;
};

class Opspower : public Ops {

  std::vector<Tensor<std::float64_t> *> inputs; // inputs for the op
  Tensor<std::float64_t> *output;               // output for the op
  Tensor<std::float64_t>
      *incoming_gradient; // z' incoming gradient from next ops
  Tensor<std::float64_t>
      *outgoing_gradients[1]; // d/dx * z' outgoing gradient for previous ops

  void kernel_dispatch(std::float64_t **ptr, const unsigned *nDimA,
                       const unsigned dimA);

public:
  Opspower() = default;

  ~Opspower();

  void addGradGraph(Graph *gradient_graph);

  void compute();

  void computeGrad();

  void initializeinputs(Tensor<std::float64_t> **inputs);

  void initializeoutput(Tensor<std::float64_t> *output);

  std::vector<Tensor<std::float64_t> *> getinputs() { return inputs; }

  Tensor<std::float64_t> *getoutput() { return output; }

  unsigned getnoofinputs() { return 1; }

  Tensor<std::float64_t> *
  getIncomingGradientTensor(Tensor<std::float64_t> *tensor) override {
    return incoming_gradient;
  }

  Tensor<std::float64_t> *
  getOutgoingGradientTensor(Tensor<std::float64_t> *gradient_input);

  std::vector<Tensor<std::float64_t> *> getAllOutgoingGradientTensors();

  void printinputs();

  void printoutput();
};

class Opsreducesum : public Ops {
  bool first_init = true;
  bool isFirstRun = true;
  unsigned *arr{nullptr};
  std::float64_t *temp_input{nullptr};
  std::float64_t *temp_output{nullptr};
  std::vector<Tensor<std::float64_t> *> inputs;
  Tensor<std::float64_t> *output;
  Tensor<std::float64_t> *incoming_gradient;
  std::vector<Tensor<std::float64_t> *> outgoing_gradients;

public:
  Opsreducesum() = default;
  Opsreducesum(bool keep_dims);
  ~Opsreducesum();
  void configure(const tf::ops::config &config) override;
  void compute();

  void addGradGraph(Graph *gradient_graph);

  Tensor<std::float64_t> *
  getOutgoingGradientTensor(Tensor<std::float64_t> *gradient_input);

  std::vector<Tensor<std::float64_t> *> getAllOutgoingGradientTensors() {
    std::vector<Tensor<std::float64_t> *> grads;
    return grads;
  }
  void initializeinputs(Tensor<std::float64_t> **inputs);
  void initializeoutput(Tensor<std::float64_t> *output);
  std::vector<Tensor<std::float64_t> *> getinputs() { return inputs; }
  Tensor<std::float64_t> *getoutput() { return output; }
  unsigned getnoofinputs() { return 1; }
  void printinputs();
  void printoutput();
  void kernel_dispatch(std::float64_t **, unsigned *);
};

class Opsscale : public Ops {

  std::vector<Tensor<std::float64_t> *> inputs;
  Tensor<std::float64_t> *output;
  Tensor<std::float64_t> *incoming_gradient;
  Tensor<std::float64_t> *outgoing_gradients[1];
  void recursive_iterator(unsigned index, unsigned *dimension_arr,
                          std::string function_name, unsigned *ui_arr,
                          std::float64_t *dl_arr,
                          Tensor<std::float64_t> *misc_arr);
  void kernel_dispatch(std::float64_t **, unsigned *);

public:
  Opsscale() = default;
  ~Opsscale() {}

  void compute() override;

  void addGradGraph(Graph *gradient_graph) override;

  Tensor<std::float64_t> *
  getOutgoingGradientTensor(Tensor<std::float64_t> *gradient_input) override;

  Tensor<std::float64_t> *
  getIncomingGradientTensor(Tensor<std::float64_t> *gradient_input) override {
    return incoming_gradient;
  }

  std::vector<Tensor<std::float64_t> *>
  getAllOutgoingGradientTensors() override;
  void initializeinputs(Tensor<std::float64_t> **inputs) override;
  void initializeoutput(Tensor<std::float64_t> *outputs) override;

  std::vector<Tensor<std::float64_t> *> getinputs() override { return inputs; }

  Tensor<std::float64_t> *getoutput() override { return output; }

  void printinputs() override;

  void printoutput() override;
};

class Opssqrt : public Ops {
  std::vector<Tensor<std::float64_t> *> inputs;
  Tensor<std::float64_t> *output;
  Tensor<std::float64_t> *outgoing_gradient;
  void recursive_iterator(unsigned index, unsigned *dimension_arr,
                          std::string function_name, unsigned *ui_arr,
                          std::float64_t *dl_arr,
                          Tensor<std::float64_t> *misc_arr);

  void kernel_dispatch(std::float64_t **, unsigned *);

public:
  Opssqrt() = default;
  ~Opssqrt(){};
  void compute();

  void addGradGraph(Graph *gradient_graph) {}
  Tensor<std::float64_t> *getOutgoingGradientTensor() {
    return outgoing_gradient;
  }

  std::vector<Tensor<std::float64_t> *> getAllOutgoingGradientTensors() {
    std::vector<Tensor<std::float64_t> *> grads;
    return grads;
  }
  void initializeinputs(Tensor<std::float64_t> **inputs);
  void initializeoutput(Tensor<std::float64_t> *output);
  std::vector<Tensor<std::float64_t> *> getinputs() { return inputs; }
  Tensor<std::float64_t> *getoutput() { return output; }
  unsigned getnoofinputs() { return 1; }
  void printinputs();
  void printoutput();
};

class Opssub : public Ops {

  bool isPreInitializationDone;
  bool isBroadCast;
  std::vector<unsigned> broadCastAxies;
  std::vector<unsigned> broadCastDimensionSizes;

  std::vector<Tensor<std::float64_t> *> inputs;
  Tensor<std::float64_t> *output;
  Tensor<std::float64_t> *incoming_gradient;
  std::vector<Tensor<std::float64_t> *> outgoing_gradients;

  void kernel_dispatch(std::float64_t **ptr, const unsigned nDimA,
                       const unsigned *dimA, const unsigned nDimB,
                       const unsigned *dimB, const bool isBroadCast);

public:
  Opssub() = default;
  ~Opssub() {}
  std::string_view operation_name() const override { return tf::ops::type::sub; }
  void compute();
  void addGradGraph(Graph *gradient_graph);
  Tensor<std::float64_t> *
  getOutgoingGradientTensor(Tensor<std::float64_t> *gradient_input);

  Tensor<std::float64_t> *
  getIncomingGradientTensor(Tensor<std::float64_t> *tensor) override;

  std::vector<Tensor<std::float64_t> *> getAllOutgoingGradientTensors() {
    std::vector<Tensor<std::float64_t> *> grads;
    return grads;
  }
  void initializeinputs(Tensor<std::float64_t> **inputs);
  void initializeoutput(Tensor<std::float64_t> *output);

  std::vector<Tensor<std::float64_t> *> getinputs() { return inputs; }

  Tensor<std::float64_t> *getoutput() { return output; }

  unsigned getnoofinputs() { return 2; }

  void printinputs();
  void printoutput();
};

class Opsrelu : public Ops {
  std::vector<Tensor<std::float64_t> *> inputs;
  Tensor<std::float64_t> *output;
  Tensor<std::float64_t> *incoming_gradient;
  Tensor<std::float64_t> *outgoing_gradients[1];

  void kernel_dispatch(std::float64_t **, unsigned const, unsigned const *);

public:
  Opsrelu() = default;
  ~Opsrelu() {}
  std::string_view operation_name() const override {
    return tf::ops::type::relu;
  }
  void compute();
  void addGradGraph(Graph *gradient_graph);

  Tensor<std::float64_t> *
  getOutgoingGradientTensor(Tensor<std::float64_t> *gradient_input);

  Tensor<std::float64_t> *
  getIncomingGradientTensor(Tensor<std::float64_t> *gradient_input) override {
    return incoming_gradient;
  }

  std::vector<Tensor<std::float64_t> *> getAllOutgoingGradientTensors();
  void initializeinputs(Tensor<std::float64_t> **inputs);
  void initializeoutput(Tensor<std::float64_t> *output);
  std::vector<Tensor<std::float64_t> *> getinputs() { return inputs; }
  Tensor<std::float64_t> *getoutput() { return output; }
  unsigned getnoofinputs() { return 1; }
  void printinputs();
  void printoutput();
};

class Opssigmoid : public Ops {
  std::vector<Tensor<std::float64_t> *> inputs;
  Tensor<std::float64_t> *output;
  Tensor<std::float64_t> *outgoing_gradient;
  void recursive_iterator(unsigned index, unsigned *dimension_arr,
                          std::string function_name, unsigned *ui_arr,
                          std::float64_t *dl_arr,
                          Tensor<std::float64_t> *misc_arr);

  void kernel_dispatch(std::float64_t **, unsigned *);

public:
  Opssigmoid() = default;
  ~Opssigmoid() {}
  void compute();
  void addGradGraph(Graph *gradient_graph) {}
  Tensor<std::float64_t> *getOutgoingGradientTensor() {
    return outgoing_gradient;
  }

  std::vector<Tensor<std::float64_t> *> getAllOutgoingGradientTensors() {
    std::vector<Tensor<std::float64_t> *> grads;
    return grads;
  }
  void initializeinputs(Tensor<std::float64_t> **inputs);
  void initializeoutput(Tensor<std::float64_t> *output);
  std::vector<Tensor<std::float64_t> *> getinputs() { return inputs; }
  Tensor<std::float64_t> *getoutput() { return output; }
  unsigned getnoofinputs() { return 1; }
  void printinputs();
  void printoutput();
};

class Opssoftmax : public Ops {
  std::vector<Tensor<std::float64_t> *> inputs;
  Tensor<std::float64_t> *output;
  Tensor<std::float64_t> *incoming_gradient;
  std::vector<Tensor<std::float64_t> *> outgoing_gradients;

  void kernel_dispatch(std::float64_t *const *const ptr, unsigned const axis,
                       unsigned const axis_len, unsigned const inner_stride,
                       unsigned const outer_stride);

public:
  Opssoftmax() = default;
  ~Opssoftmax() {}
  void compute();
  void addGradGraph(Graph *gradient_graph);
  Tensor<std::float64_t> *
  getIncomingGradientTensor(Tensor<std::float64_t> *gradient_input);
  Tensor<std::float64_t> *
  getOutgoingGradientTensor(Tensor<std::float64_t> *gradient_input);

  std::vector<Tensor<std::float64_t> *> getAllOutgoingGradientTensors() {
    std::vector<Tensor<std::float64_t> *> grads;
    return grads;
  }
  void initializeinputs(Tensor<std::float64_t> **inputs);
  void initializeoutput(Tensor<std::float64_t> *output);
  std::vector<Tensor<std::float64_t> *> getinputs() { return inputs; }
  Tensor<std::float64_t> *getoutput() { return output; }
  unsigned getnoofinputs() { return 1; }
  void printinputs();
  void printoutput();
};

class Opstranspose : public Ops {
  std::vector<Tensor<std::float64_t> *> inputs;
  unsigned no_of_inputs;
  Tensor<std::float64_t> *output;
  Tensor<std::float64_t> *outgoing_gradient;
  void recursive_iterator(unsigned index, unsigned *dimension_arr,
                          std::string function_name, unsigned *ui_arr,
                          std::float64_t *dl_arr,
                          Tensor<std::float64_t> *misc_arr);

  void kernel_dispatch(std::float64_t **, unsigned *);

public:
  Opstranspose() = default;
  ~Opstranspose() {}
  void compute();
  void addGradGraph(Graph *gradient_graph) {}
  Tensor<std::float64_t> *
  getOutgoingGradientTensor(Tensor<std::float64_t> *gradient_input);

  std::vector<Tensor<std::float64_t> *> getAllOutgoingGradientTensors() {
    std::vector<Tensor<std::float64_t> *> grads;
    return grads;
  }
  void initializeinputs(Tensor<std::float64_t> **inputs);
  void initializeoutput(Tensor<std::float64_t> *output);
  std::vector<Tensor<std::float64_t> *> getinputs() { return inputs; }
  Tensor<std::float64_t> *getoutput() { return output; }
  unsigned getnoofinputs() { return 1; }
  void printinputs();
  void printoutput();
};

class Opsgreaterthanzero : public Ops {
  std::vector<Tensor<std::float64_t> *> inputs;
  unsigned no_of_inputs;
  Tensor<std::float64_t> *output;
  Tensor<std::float64_t> *outgoing_gradient;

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
  Tensor<std::float64_t> *
  getOutgoingGradientTensor(Tensor<std::float64_t> *gradient_input);

  std::vector<Tensor<std::float64_t> *> getAllOutgoingGradientTensors() {
    std::vector<Tensor<std::float64_t> *> grads;
    return grads;
  }
  void initializeinputs(Tensor<std::float64_t> **inputs);
  void initializeoutput(Tensor<std::float64_t> *output);
  std::vector<Tensor<std::float64_t> *> getinputs() { return inputs; }
  Tensor<std::float64_t> *getoutput() { return output; }
  unsigned getnoofinputs() { return 1; }
  void printinputs();
  void printoutput();
};

#endif // OPS_kernel
