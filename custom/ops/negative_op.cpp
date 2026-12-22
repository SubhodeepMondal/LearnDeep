#include <api/ops_api.h>
#include <core/framework/NDynamicArray.h>

#include <cstdint>
#include <vector>

// Forces the custom ops plugin to be linked and loaded, even with --as-needed.
extern "C" void ld_custom_ops_load() {}

namespace {

class CustomNegativeOp final : public tf::ops::behavior {
public:
  void compute() override {
    if (!input_ || !output_)
      return;
    const std::float64_t *in = input_->getData();
    std::float64_t *out = output_->getData();
    const unsigned n = input_->getNoOfElem();
    for (unsigned i = 0; i < n; i++)
      out[i] = -in[i];
  }

  void initializeoutput(Tensor<std::float64_t> *output) override {
    output_ = output;
  }

  void initializeinputs(Tensor<std::float64_t> **inputs) override {
    input_ = inputs ? inputs[0] : nullptr;
  }

  Tensor<std::float64_t> *getoutput() override { return output_; }

  std::vector<Tensor<std::float64_t> *> getinputs() override {
    return input_ ? std::vector<Tensor<std::float64_t> *>{input_}
                  : std::vector<Tensor<std::float64_t> *>{};
  }

private:
  Tensor<std::float64_t> *input_{nullptr};
  Tensor<std::float64_t> *output_{nullptr};
};

} // namespace

REGISTER_OPS("custom_negative",
             [](const tf::ops::config &) -> tf::ops::behavior * {
               return new CustomNegativeOp();
             });
