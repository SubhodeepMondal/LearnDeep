#include <api/kernel_api.h>
#include <api/ops_api.h>
#include <api/tensor.h>
#include <core/kernels/kernel_dispatcher.hpp>
#include <core/kernels/kernel_manager.hpp>
#include <core/kernels/kernel_registration.hpp>
#include <core/ops/kernelmanager.h>

#include <gtest/gtest.h>

#include <any>
#include <array>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// Test-only typed callables used to verify the adapter contract. They are not
// framework microkernels and are never registered into production code.
int stub_sum(int a, int b) { return a + b; }

const std::string &stub_echo(const std::string &text) { return text; }

int stub_invocation_count = 0;
void stub_void(int value) { stub_invocation_count = value; }

int stub_dispatch_calls = 0;
int stub_dispatch_alpha(int a, int b) {
  ++stub_dispatch_calls;
  return a + b;
}

int stub_dispatch_beta(int a, int b) {
  ++stub_dispatch_calls;
  return a * b;
}

void stub_throwing(int) { throw std::runtime_error("boom"); }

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

TEST(KernelSubsystemManagerTest, LookupFindsCompatibleCandidates) {
  const auto impl_a = make_signature("kan45_phase4_lookup", "stub_impl_a");
  const auto impl_b = make_signature("kan45_phase4_lookup", "stub_impl_b");
  tf::kernel::register_kernel(impl_a, &stub_sum);
  tf::kernel::register_kernel(impl_b, &stub_sum);

  tf::kernel::kernel_request request{impl_a};
  request.signature.implementation.clear();
  auto candidates = tf::kernel::KernelManager::instance().find_candidates(request);
  ASSERT_EQ(candidates.size(), 2u);
  EXPECT_EQ(candidates[0].signature.implementation, "stub_impl_a");
  EXPECT_EQ(candidates[1].signature.implementation, "stub_impl_b");

  request.signature.implementation = "stub_impl_b";
  candidates = tf::kernel::KernelManager::instance().find_candidates(request);
  ASSERT_EQ(candidates.size(), 1u);
  EXPECT_EQ(candidates[0].signature.implementation, "stub_impl_b");
}

TEST(KernelSubsystemManagerTest, LookupReportsNoMatch) {
  const auto registered = make_signature("kan45_phase4_nomatch", "stub_impl_a");
  tf::kernel::register_kernel(registered, &stub_sum);

  tf::kernel::kernel_request request{registered};
  request.signature.implementation = "stub_impl_missing";
  EXPECT_TRUE(
      tf::kernel::KernelManager::instance().find_candidates(request).empty());

  request.signature = registered;
  request.signature.dev = tf::kernel::device::cuda;
  EXPECT_TRUE(
      tf::kernel::KernelManager::instance().find_candidates(request).empty());

  request = tf::kernel::kernel_request{registered};
  request.signature.input_dtypes = {DataType::tf_float32, DataType::tf_float32};
  EXPECT_TRUE(
      tf::kernel::KernelManager::instance().find_candidates(request).empty());

  request = tf::kernel::kernel_request{registered};
  request.signature.operation = "kan45_phase4_unregistered";
  EXPECT_TRUE(
      tf::kernel::KernelManager::instance().find_candidates(request).empty());
}

TEST(KernelSubsystemDispatcherTest, ExecutesThroughPublicApi) {
  const auto signature =
      make_signature("kan45_phase5_execute", "stub_impl_a");
  tf::kernel::register_kernel(signature, &stub_sum);

  tf::kernel::kernel_request request{signature};
  request.signature.implementation.clear();
  tf::kernel::kernel_arguments args;
  args.push(19);
  args.push(23);

  const auto result = tf::kernel::execute_kernel(request, args);
  EXPECT_EQ(std::any_cast<int>(result), 42);
}

TEST(KernelSubsystemDispatcherTest, SelectsDeterministicallyAmongCandidates) {
  auto signature = make_signature("kan45_phase5_select", "stub_alpha");
  tf::kernel::register_kernel(signature, &stub_dispatch_alpha);
  signature.implementation = "stub_beta";
  tf::kernel::register_kernel(signature, &stub_dispatch_beta);

  tf::kernel::kernel_request request{signature};
  request.signature.implementation.clear();
  tf::kernel::kernel_arguments args;
  args.push(6);
  args.push(7);

  // Lexicographically smallest implementation name wins deterministically.
  stub_dispatch_calls = 0;
  EXPECT_EQ(std::any_cast<int>(tf::kernel::execute_kernel(request, args)), 13);
  EXPECT_EQ(stub_dispatch_calls, 1);

  request.signature.implementation = "stub_beta";
  stub_dispatch_calls = 0;
  EXPECT_EQ(std::any_cast<int>(tf::kernel::execute_kernel(request, args)), 42);
  EXPECT_EQ(stub_dispatch_calls, 1);
}

TEST(KernelSubsystemDispatcherTest, UnsupportedRequestFailsBeforeInvocation) {
  auto signature = make_signature("kan45_phase5_unsupported", "stub_impl_a");
  tf::kernel::register_kernel(signature, &stub_dispatch_alpha);

  tf::kernel::kernel_request request{signature};
  request.signature.input_dtypes = {DataType::tf_float32, DataType::tf_float32};
  tf::kernel::kernel_arguments args;
  args.push(1);
  args.push(2);

  stub_dispatch_calls = 0;
  EXPECT_THROW(tf::kernel::execute_kernel(request, args),
               tf::kernel::dispatch_error);
  EXPECT_EQ(stub_dispatch_calls, 0);

  request = tf::kernel::kernel_request{signature};
  request.signature.dev = tf::kernel::device::cuda;
  EXPECT_THROW(tf::kernel::execute_kernel(request, args),
               tf::kernel::dispatch_error);
  EXPECT_EQ(stub_dispatch_calls, 0);
}

TEST(KernelSubsystemDispatcherTest, PropagatesInvocationFailures) {
  const auto signature =
      make_signature("kan45_phase5_failure", "stub_impl_a");
  tf::kernel::register_kernel(signature, &stub_throwing);

  tf::kernel::kernel_request request{signature};
  request.signature.implementation.clear();
  tf::kernel::kernel_arguments args;
  args.push(1);

  EXPECT_THROW(tf::kernel::execute_kernel(request, args),
               tf::kernel::kernel_invocation_error);

  args.push(std::string("wrong"));
  EXPECT_THROW(tf::kernel::execute_kernel(request, args),
               tf::kernel::kernel_invocation_error);
}

TEST(KernelSubsystemDispatcherTest, RejectsGpuMetadataForCpuRequests) {
  auto signature = make_signature("kan45_phase5_gpu_metadata", "stub_impl_a");
  tf::kernel::register_kernel(signature, &stub_dispatch_alpha);

  tf::kernel::kernel_request request{signature};
  request.gpu = tf::kernel::gpu_kernel_signature{};
  tf::kernel::kernel_arguments args;
  args.push(3);
  args.push(4);

  stub_dispatch_calls = 0;
  EXPECT_THROW(tf::kernel::execute_kernel(request, args),
               tf::kernel::dispatch_error);
  EXPECT_EQ(stub_dispatch_calls, 0);

  signature.dev = tf::kernel::device::cuda;
  tf::kernel::register_kernel(signature, &stub_dispatch_alpha);
  request.signature = signature;
  EXPECT_EQ(std::any_cast<int>(tf::kernel::execute_kernel(request, args)), 7);
  EXPECT_EQ(stub_dispatch_calls, 1);
}

TEST(KernelSubsystemAddSliceTest, BuiltInAddRunsThroughRegistrationAndDispatch) {
  tf::kernel::kernel_request request{
      tf::kernel::kernel_signature{
          "add",
          {DataType::tf_float64, DataType::tf_float64},
          DataType::tf_float64,
          tf::kernel::device::cpu,
          ""},
      std::nullopt};

  // All compiled/runtime-supported CPU implementations are registered;
  // selection is evaluated at dispatch time based on backend preference.
  const auto candidates =
      tf::kernel::KernelManager::instance().find_candidates(request);
  ASSERT_FALSE(candidates.empty());
  const bool avx2_available = __builtin_cpu_supports("avx2");
  EXPECT_TRUE(tf::kernel::KernelManager::instance().contains(
      tf::kernel::kernel_signature{"add",
                                   {DataType::tf_float64, DataType::tf_float64},
                                   DataType::tf_float64,
                                   tf::kernel::device::cpu,
                                   "cpu_scalar"}));
  if (avx2_available) {
    EXPECT_TRUE(tf::kernel::KernelManager::instance().contains(
        tf::kernel::kernel_signature{"add",
                                     {DataType::tf_float64, DataType::tf_float64},
                                     DataType::tf_float64,
                                     tf::kernel::device::cpu,
                                     "avx2"}));
    ASSERT_EQ(candidates.size(), 2u);
  } else {
    ASSERT_EQ(candidates.size(), 1u);
  }

  std::array<std::float64_t, 6> a{1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  std::array<std::float64_t, 6> b{10.0, 20.0, 30.0, 40.0, 50.0, 60.0};
  std::array<std::float64_t, 6> out{};
  std::float64_t *ptr[3] = {a.data(), b.data(), out.data()};
  const unsigned dims[2] = {2, 3};

  tf::kernel::kernel_arguments args;
  args.push(ptr);
  args.push(2u);
  args.push(dims);
  args.push(2u);
  args.push(dims);
  args.push(false);
  EXPECT_NO_THROW(tf::kernel::execute_kernel(request, args));
  for (std::size_t i = 0; i < out.size(); ++i)
    EXPECT_DOUBLE_EQ(out[i], a[i] + b[i]);

  // Broadcast path uses the same registered implementation.
  std::array<std::float64_t, 2> b_broadcast{10.0, 20.0};
  out.fill(0.0);
  ptr[1] = b_broadcast.data();
  const unsigned b_dims[2] = {2, 1};
  tf::kernel::kernel_arguments broadcast_args;
  broadcast_args.push(ptr);
  broadcast_args.push(2u);
  broadcast_args.push(dims);
  broadcast_args.push(2u);
  broadcast_args.push(b_dims);
  broadcast_args.push(true);
  EXPECT_NO_THROW(tf::kernel::execute_kernel(request, broadcast_args));
  for (unsigned j = 0; j < 3; ++j)
    for (unsigned i = 0; i < 2; ++i)
      EXPECT_DOUBLE_EQ(out[i + j * 2], a[i + j * 2] + b_broadcast[i]);
}

TEST(KernelSubsystemAddSliceTest, UnsupportedRequestsFailBeforeKernelExecution) {
  tf::kernel::kernel_request request{
      tf::kernel::kernel_signature{
          "add",
          {DataType::tf_float32, DataType::tf_float32},
          DataType::tf_float32,
          tf::kernel::device::cpu,
          ""},
      std::nullopt};
  EXPECT_TRUE(
      tf::kernel::KernelManager::instance().find_candidates(request).empty());

  tf::kernel::kernel_arguments args;
  int dummy = 0;
  args.push(&dummy);
  EXPECT_THROW(tf::kernel::execute_kernel(request, args),
               tf::kernel::dispatch_error);

#ifndef ENABLE_CUDA
  request.signature.input_dtypes = {DataType::tf_float64, DataType::tf_float64};
  request.signature.output_dtype = DataType::tf_float64;
  request.signature.dev = tf::kernel::device::cuda;
  EXPECT_THROW(tf::kernel::execute_kernel(request, args),
               tf::kernel::dispatch_error);
#endif
}

TEST(KernelSubsystemAddSliceTest, AddOpRetainsSemanticValidation) {
  tf::tensor a, b;
  a.tf_create(tf_float64, 2, 3);
  b.tf_create(tf_float64, 4, 5);
  EXPECT_THROW(tf::ops::add(a, b), std::invalid_argument);
}

namespace {

tf::kernel::kernel_signature add_implementation_signature(
    const std::string &implementation, tf::kernel::device dev) {
  return tf::kernel::kernel_signature{
      "add",
      {DataType::tf_float64, DataType::tf_float64},
      DataType::tf_float64,
      dev,
      implementation};
}

void expect_add_implementation_correct(const std::string &implementation,
                                       tf::kernel::device dev) {
  const auto signature = add_implementation_signature(implementation, dev);
  EXPECT_TRUE(tf::kernel::KernelManager::instance().contains(signature));

  std::array<std::float64_t, 6> a{1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  std::array<std::float64_t, 6> b{10.0, 20.0, 30.0, 40.0, 50.0, 60.0};
  std::array<std::float64_t, 6> out{};
  std::float64_t *ptr[3] = {a.data(), b.data(), out.data()};
  const unsigned dims[2] = {2, 3};

  tf::kernel::kernel_request request{signature, std::nullopt};
  tf::kernel::kernel_arguments args;
  args.push(ptr);
  args.push(2u);
  args.push(dims);
  args.push(2u);
  args.push(dims);
  args.push(false);
  EXPECT_NO_THROW(tf::kernel::execute_kernel(request, args));
  for (std::size_t i = 0; i < out.size(); ++i)
    EXPECT_DOUBLE_EQ(out[i], a[i] + b[i]);
}

} // namespace

TEST(KernelSubsystemAddSliceTest, ScalarCpuAddIsCorrectWhenRegistered) {
  const auto signature =
      add_implementation_signature("cpu_scalar", tf::kernel::device::cpu);
  if (!tf::kernel::KernelManager::instance().contains(signature))
    GTEST_SKIP() << "scalar CPU add is not registered for this kernel setting";
  expect_add_implementation_correct("cpu_scalar", tf::kernel::device::cpu);
}

TEST(KernelSubsystemAddSliceTest, Avx2AddIsCorrectWhenRegistered) {
  const auto signature =
      add_implementation_signature("avx2", tf::kernel::device::cpu);
  if (!tf::kernel::KernelManager::instance().contains(signature))
    GTEST_SKIP() << "AVX2 add is not registered for this kernel/CPU";
  expect_add_implementation_correct("avx2", tf::kernel::device::cpu);
}

#ifdef ENABLE_CUDA
TEST(KernelSubsystemAddSliceTest, GpuAddIsCorrectWhenRegistered) {
  const auto signature =
      add_implementation_signature("gpu", tf::kernel::device::cuda);
  if (!tf::kernel::KernelManager::instance().contains(signature))
    GTEST_SKIP() << "GPU add is not registered for this kernel setting";
  expect_add_implementation_correct("gpu", tf::kernel::device::cuda);
}
#endif
