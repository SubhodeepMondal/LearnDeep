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
    std::unique_ptr<tf::ops::behavior> op(
        OpsManager::instance().createBehavior(type));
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

  std::unique_ptr<tf::ops::behavior> op(
      OpsManager::instance().createBehavior(name));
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

  std::unique_ptr<tf::ops::behavior> op(
      OpsManager::instance().createBehavior(name, config));
  ASSERT_NE(op, nullptr);
  auto *custom = dynamic_cast<passthrough_ops *>(op.get());
  ASSERT_NE(custom, nullptr);
  EXPECT_EQ(custom->tag(), "from_config");
}

TEST(OpsRegistryTest, UnknownOpsReturnsNull) {
  EXPECT_EQ(OpsManager::instance().createBehavior("not_a_registered_op"),
            nullptr);
}
