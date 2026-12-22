#include <api/ops_api.h>
#include <core/ops/ops_manager.hpp>
#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

class passthrough_ops : public tf::ops::behavior {
public:
  explicit passthrough_ops(std::string tag) : tag_(std::move(tag)) {}

  void compute() override { computed_ = true; }

  void initializeoutput(Tensor<std::float64_t> *output) override {
    output_ = output;
  }

  void initializeinputs(Tensor<std::float64_t> **inputs) override {
    input_ = inputs[0];
  }

  Tensor<std::float64_t> *getoutput() override { return output_; }

  std::vector<Tensor<std::float64_t> *> getinputs() override {
    return {input_};
  }

  const std::string &tag() const { return tag_; }
  bool computed() const { return computed_; }

private:
  std::string tag_;
  Tensor<std::float64_t> *input_{nullptr};
  Tensor<std::float64_t> *output_{nullptr};
  bool computed_{false};
};

} // namespace

TEST(OpsRegistryTest, ContainsBuiltInOps) {
  for (std::string_view type : {tf::ops::type::add, tf::ops::type::mul,
                                tf::ops::type::sub, tf::ops::type::div,
                                tf::ops::type::matmul, tf::ops::type::relu,
                                tf::ops::type::sigmoid, tf::ops::type::sqrt,
                                tf::ops::type::softmax, tf::ops::type::log,
                                tf::ops::type::reducesum}) {
    auto op = OpsManager::instance().createBehavior(type);
    EXPECT_NE(op, nullptr) << type;
  }
}

TEST(OpsRegistryTest, DuplicateRegistrationIsRejected) {
  const std::string name = "duplicate_ops_regression";
  const tf::ops::behavior_factory factory =
      [](const tf::ops::config &) -> tf::ops::behavior * {
    return new passthrough_ops{"duplicate"};
  };

  EXPECT_TRUE(tf::ops::registerBehavior(name, factory));
  EXPECT_FALSE(tf::ops::registerBehavior(name, factory));

  auto op = OpsManager::instance().createBehavior(name);
  ASSERT_NE(op, nullptr);
  EXPECT_EQ(dynamic_cast<passthrough_ops *>(op.get())->tag(), "duplicate");
}

TEST(OpsRegistryTest, FactoryReceivesConfig) {
  const std::string name = "config_ops_regression";
  ASSERT_TRUE(tf::ops::registerBehavior(
      name, [](const tf::ops::config &config) -> tf::ops::behavior * {
        const std::string *tag = config.getAs<std::string>("tag");
        return new passthrough_ops(tag ? *tag : "default");
      }));

  tf::ops::config config;
  config.set("tag", std::string{"from_config"});

  auto op = OpsManager::instance().createBehavior(name, config);
  ASSERT_NE(op, nullptr);
  auto *custom = dynamic_cast<passthrough_ops *>(op.get());
  ASSERT_NE(custom, nullptr);
  EXPECT_EQ(custom->tag(), "from_config");
}

TEST(OpsRegistryTest, BuiltInOpReadsSemanticConfig) {
  tf::ops::config config;
  config.set(std::string(tf::ops::parameter::scale), 2.5);

  auto op = OpsManager::instance().createBehavior(tf::ops::type::scale, config);
  ASSERT_NE(op, nullptr);

  unsigned dims[1] = {2};
  Tensor<std::float64_t> input(1, dims, tf_float64);
  Tensor<std::float64_t> output(1, dims, tf_float64);
  std::float64_t values[2] = {1.5, -2.0};
  input.initData(values);

  Tensor<std::float64_t> *inputs[1] = {&input};
  op->initializeinputs(inputs);
  op->initializeoutput(&output);
  op->compute();

  EXPECT_DOUBLE_EQ(output.getData()[0], 3.75);
  EXPECT_DOUBLE_EQ(output.getData()[1], -5.0);
}

TEST(OpsRegistryTest, BehaviorStoresConfig) {
  tf::ops::config config;
  config.set(std::string(tf::ops::parameter::scale), 3.0);

  auto op = OpsManager::instance().createBehavior(tf::ops::type::scale, config);
  ASSERT_NE(op, nullptr);

  const double *scale =
      op->getConfig().getAs<double>(std::string(tf::ops::parameter::scale));
  ASSERT_NE(scale, nullptr);
  EXPECT_DOUBLE_EQ(*scale, 3.0);
}

TEST(OpsRegistryTest, UnknownOpsReturnsNull) {
  EXPECT_FALSE(OpsManager::instance().createBehavior("not_a_registered_op"));
}
