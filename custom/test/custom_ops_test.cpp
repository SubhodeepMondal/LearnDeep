// Out-of-framework custom ops test. It uses the public ops registration API
// and dispatches through OpsManager (the same path the framework uses).
#include <api/ops_api.h>
#include <core/framework/NDynamicArray.h>
#include <core/ops/ops_manager.hpp>

#include <cmath>
#include <iostream>
#include <memory>
#include <string_view>

// Forces the custom ops plugin to be linked and loaded.
extern "C" void ld_custom_ops_load();

namespace {

int failures = 0;

void check(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAILED: " << message << '\n';
    ++failures;
  }
}

void check_near(double actual, double expected, double tolerance,
                std::string_view where) {
  if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
    std::cerr << "FAILED: " << where << " actual=" << actual
              << " expected=" << expected << '\n';
    ++failures;
  }
}

} // namespace

int main() {
  ld_custom_ops_load();

  std::unique_ptr<tf::ops::behavior> op(
      OpsManager::instance().createBehavior("custom_negative"));
  check(op != nullptr, "out-of-tree ops was registered and created");
  check(OpsManager::instance().createBehavior("no_such_custom_op") == nullptr,
        "unknown op yields null");

  if (!op)
    return 1;

  unsigned dims[2] = {2, 3};
  Tensor<std::float64_t> input(2, dims, tf_float64);
  Tensor<std::float64_t> output(2, dims, tf_float64);
  const std::float64_t values[] = {1.0, -2.5, 3.0, -4.0, 0.5, 9.0};
  input.initData(const_cast<std::float64_t *>(values));

  Tensor<std::float64_t> *inputs[1] = {&input};
  op->initializeinputs(inputs);
  op->initializeoutput(&output);
  op->compute();

  const std::float64_t *out = output.getData();
  for (unsigned i = 0; i < input.getNoOfElem(); i++)
    check_near(out[i], -values[i], 1e-12, "custom_negative output");

  if (failures != 0) {
    std::cerr << failures << " custom ops check(s) failed\n";
    return 1;
  }

  std::cout << "custom ops checks passed\n";
  return 0;
}
