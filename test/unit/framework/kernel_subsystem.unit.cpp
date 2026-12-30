#include <api/kernel_api.h>
#include <core/kernels/kernel_manager.hpp>
#include <core/kernels/kernel_registration.hpp>

#include <gtest/gtest.h>

#include <string>

namespace {

// Test-only typed callables used to verify the adapter contract. They are not
// framework microkernels and are never registered into production code.
int stub_sum(int a, int b) { return a + b; }

const std::string &stub_echo(const std::string &text) { return text; }

int stub_invocation_count = 0;
void stub_void(int value) { stub_invocation_count = value; }

template <typename T> T stub_template_id(T value) { return value; }

} // namespace

TEST(KernelSubsystemAdapterTest, AdaptsTypedFreeFunctions) {
  auto sum = tf::kernel::make_kernel_adapter(&stub_sum);
  tf::kernel::kernel_arguments args;
  args.push(20);
  args.push(22);
  EXPECT_EQ(std::any_cast<int>(sum(args)), 42);

  auto echo = tf::kernel::make_kernel_adapter(&stub_echo);
  tf::kernel::kernel_arguments echo_args;
  echo_args.push(std::string("ok"));
  EXPECT_EQ(std::any_cast<std::string>(echo(echo_args)), "ok");

  auto void_fn = tf::kernel::make_kernel_adapter(&stub_void);
  tf::kernel::kernel_arguments void_args;
  void_args.push(7);
  EXPECT_FALSE(void_fn(void_args).has_value());
  EXPECT_EQ(stub_invocation_count, 7);

  auto templated = tf::kernel::make_kernel_adapter(&stub_template_id<double>);
  tf::kernel::kernel_arguments typed_args;
  typed_args.push(3.5);
  EXPECT_DOUBLE_EQ(std::any_cast<double>(templated(typed_args)), 3.5);
}

TEST(KernelSubsystemAdapterTest, RejectsArgumentMismatch) {
  auto sum = tf::kernel::make_kernel_adapter(&stub_sum);
  tf::kernel::kernel_arguments args;
  args.push(1);
  EXPECT_THROW(sum(args), tf::kernel::kernel_invocation_error);

  args.push(std::string("wrong"));
  EXPECT_THROW(sum(args), tf::kernel::kernel_invocation_error);
}

namespace {

tf::kernel::kernel_signature make_signature(std::string operation,
                                            std::string implementation) {
  return tf::kernel::kernel_signature{
      std::move(operation),
      {DataType::tf_float64, DataType::tf_float64},
      DataType::tf_float64,
      tf::kernel::device::cpu,
      std::move(implementation)};
}

} // namespace

TEST(KernelSubsystemRegistrationTest, RegistrationPopulatesManagerInventory) {
  const auto signature =
      make_signature("kan45_phase3_register", "stub_impl_a");
  EXPECT_FALSE(tf::kernel::KernelManager::instance().contains(signature));

  const auto before = tf::kernel::KernelManager::instance().size();
  tf::kernel::register_kernel(signature, &stub_sum);
  EXPECT_EQ(tf::kernel::KernelManager::instance().size(), before + 1);
  EXPECT_TRUE(tf::kernel::KernelManager::instance().contains(signature));
}

TEST(KernelSubsystemRegistrationTest, DuplicateRegistrationIsRejected) {
  const auto signature =
      make_signature("kan45_phase3_duplicate", "stub_impl_a");
  tf::kernel::register_kernel(signature, &stub_sum);
  const auto count = tf::kernel::KernelManager::instance().size();

  EXPECT_THROW(tf::kernel::register_kernel(signature, &stub_sum),
               tf::kernel::duplicate_registration_error);
  EXPECT_EQ(tf::kernel::KernelManager::instance().size(), count);
}

TEST(KernelSubsystemRegistrationTest, InvalidRegistrationsAreRejected) {
  auto signature = make_signature("kan45_phase3_invalid", "stub_impl_a");

  signature.operation.clear();
  EXPECT_THROW(tf::kernel::register_kernel(signature, &stub_sum),
               tf::kernel::registration_error);

  signature = make_signature("kan45_phase3_invalid", "stub_impl_a");
  signature.implementation.clear();
  EXPECT_THROW(tf::kernel::register_kernel(signature, &stub_sum),
               tf::kernel::registration_error);

  signature = make_signature("kan45_phase3_invalid", "stub_impl_a");
  signature.input_dtypes.clear();
  EXPECT_THROW(tf::kernel::register_kernel(signature, &stub_sum),
               tf::kernel::registration_error);

  signature = make_signature("kan45_phase3_invalid", "stub_impl_a");
  EXPECT_THROW(tf::kernel::register_kernel(signature,
                                           tf::kernel::kernel_invoker{}),
               tf::kernel::registration_error);
}
