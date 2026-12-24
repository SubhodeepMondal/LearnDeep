#include <api/ops_api.h>
#include <core/framework/NDynamicArray.h>
#include <core/ops/kernel_dispatch.hpp>
#include <core/ops/kernelmanager.h>
#include <core/ops/opskernel.h>
#include <core/ops/ops_manager.hpp>

#include <gtest/gtest.h>

#include <array>
#include <memory>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct DispatchScalar {
  int value{0};
  DispatchScalar() = default;
  explicit DispatchScalar(int v) : value(v) {}
  DispatchScalar operator+(const DispatchScalar &rhs) const {
    return DispatchScalar{value + rhs.value};
  }
  bool operator==(const DispatchScalar &) const = default;
};

std::ostream &operator<<(std::ostream &os, const DispatchScalar &s) {
  return os << s.value;
}

struct OtherScalar {
  int value{0};
  OtherScalar() = default;
  explicit OtherScalar(int v) : value(v) {}
  OtherScalar operator+(const OtherScalar &rhs) const {
    return OtherScalar{value + rhs.value};
  }
  bool operator==(const OtherScalar &) const = default;
};

std::ostream &operator<<(std::ostream &os, const OtherScalar &s) {
  return os << s.value;
}

struct ContractScalar {
  int value{0};
  ContractScalar() = default;
  explicit ContractScalar(int v) : value(v) {}
  ContractScalar operator+(const ContractScalar &rhs) const {
    return ContractScalar{value + rhs.value};
  }
  bool operator>(const ContractScalar &rhs) const { return value > rhs.value; }
  bool operator==(const ContractScalar &) const = default;
};

std::ostream &operator<<(std::ostream &os, const ContractScalar &s) {
  return os << s.value;
}

} // namespace

REGISTER_DTYPE(DispatchScalar, "dispatch_scalar");
REGISTER_DTYPE(OtherScalar, "other_scalar");
REGISTER_DTYPE(ContractScalar, "contract_scalar");

namespace {

using tf::dispatch::device;
using tf::dispatch::kernel_key;
using tf::dispatch::run_add;

std::unique_ptr<TensorBase> make_2d(DataType dt, unsigned d0, unsigned d1) {
  unsigned dims[2] = {d0, d1};
  return make_tensor_storage(dt, 2, dims);
}

} // namespace

TEST(KernelDispatchTest, KeyIdentityIsIndependentOfDTypeName) {
  kernel_key k{tf::ops::type::add,
               {DataType::tf_float32, DataType::tf_float32},
               DataType::tf_float32,
               device::cpu,
               "generic"};
  EXPECT_EQ(k.operation, "add");
  EXPECT_EQ(k.input_dtypes[0], DataType::tf_float32);
  EXPECT_EQ(k.dev, device::cpu);
  EXPECT_EQ(tf::dispatch::to_string(k.dev), "cpu");

  kernel_key same = k;
  EXPECT_EQ(k, same);
  same.dev = device::cuda;
  EXPECT_NE(k, same);
  same.dev = device::cpu;
  same.output_dtype = DataType::tf_float64;
  EXPECT_NE(k, same);
}

TEST(KernelDispatchTest, ResolvesOptimizedAndGenericImplementations) {
  auto f64 = make_2d(DataType::tf_float64, 2, 2);
  auto f32 = make_2d(DataType::tf_float32, 2, 2);
  auto i32 = make_2d(DataType::tf_int32, 2, 2);
  auto i64 = make_2d(DataType::tf_int64, 2, 2);

  for (auto op : {tf::ops::type::add, tf::ops::type::sub, tf::ops::type::mul,
                  tf::ops::type::div}) {
    auto k64 = tf::dispatch::resolve_binary_key(op, f64.get(), f64.get(),
                                                f64.get(), device::cpu);
    EXPECT_EQ(k64.operation, op);
    EXPECT_EQ(k64.implementation, "optimized_f64");
    EXPECT_EQ(k64.input_dtypes,
              (std::vector<DataType>{DataType::tf_float64,
                                     DataType::tf_float64}));

    for (const auto &t : {f32.get(), i32.get(), i64.get()}) {
      auto k = tf::dispatch::resolve_binary_key(op, t, t, t, device::cpu);
      EXPECT_EQ(k.operation, op);
      EXPECT_EQ(k.implementation, "generic");
      EXPECT_EQ(k.output_dtype, k.input_dtypes[0]);
    }
  }

  EXPECT_FALSE(tf::dispatch::supports_binary_op("not_a_binary_op"));
  EXPECT_THROW(tf::dispatch::resolve_binary_key("not_a_binary_op", f64.get(),
                                                f64.get(), f64.get(),
                                                device::cpu),
               std::runtime_error);
}

TEST(KernelDispatchTest, RunAddDispatchesGenericTemplatedKernel) {
  {
    auto a = make_2d(DataType::tf_float32, 2, 3);
    auto b = make_2d(DataType::tf_float32, 2, 3);
    auto out = make_2d(DataType::tf_float32, 2, 3);
    auto *pa = static_cast<Tensor<std::float32_t> *>(a.get());
    auto *pb = static_cast<Tensor<std::float32_t> *>(b.get());
    auto *po = static_cast<Tensor<std::float32_t> *>(out.get());
    std::float32_t av[6] = {1, 2, 3, 4, 5, 6};
    std::float32_t bv[6] = {6, 5, 4, 3, 2, 1};
    pa->initData(av);
    pb->initData(bv);

    unsigned dims[2] = {2, 3};
    auto key = run_add(a.get(), b.get(), out.get(),
                       tf::dispatch::add_context{2, dims, 2, dims, false,
                                                 device::cpu});
    EXPECT_EQ(key.implementation, "generic");
    for (unsigned i = 0; i < 6; ++i)
      EXPECT_FLOAT_EQ(po->getData()[i], av[i] + bv[i]);
  }
  {
    auto a = make_2d(DataType::tf_int32, 2, 2);
    auto b = make_2d(DataType::tf_int32, 2, 2);
    auto out = make_2d(DataType::tf_int32, 2, 2);
    auto *pa = static_cast<Tensor<std::int32_t> *>(a.get());
    auto *pb = static_cast<Tensor<std::int32_t> *>(b.get());
    auto *po = static_cast<Tensor<std::int32_t> *>(out.get());
    std::int32_t av[4] = {1, -2, 3, -4};
    std::int32_t bv[4] = {10, 20, -30, -40};
    pa->initData(av);
    pb->initData(bv);

    unsigned dims[2] = {2, 2};
    auto key = run_add(a.get(), b.get(), out.get(),
                       tf::dispatch::add_context{2, dims, 2, dims, false,
                                                 device::cpu});
    EXPECT_EQ(key.implementation, "generic");
    for (unsigned i = 0; i < 4; ++i)
      EXPECT_EQ(po->getData()[i], av[i] + bv[i]);
  }
}

TEST(KernelDispatchTest, SubMulAndDivDispatchGenericAndOptimizedKernels) {
  unsigned dims[2] = {2, 3};
  {
    auto a = make_2d(DataType::tf_int32, 2, 3);
    auto b = make_2d(DataType::tf_int32, 2, 3);
    auto out = make_2d(DataType::tf_int32, 2, 3);
    auto *pa = static_cast<Tensor<std::int32_t> *>(a.get());
    auto *pb = static_cast<Tensor<std::int32_t> *>(b.get());
    auto *po = static_cast<Tensor<std::int32_t> *>(out.get());
    std::int32_t av[6] = {10, 20, 30, 40, 50, 60};
    std::int32_t bv[6] = {1, 2, 3, 4, 5, 6};
    pa->initData(av);
    pb->initData(bv);

    tf::dispatch::binary_context ctx{2, dims, 2, dims, false, device::cpu};
    auto ksub = run_sub(a.get(), b.get(), out.get(), ctx);
    EXPECT_EQ(ksub.operation, "sub");
    EXPECT_EQ(ksub.implementation, "generic");
    for (unsigned i = 0; i < 6; ++i)
      EXPECT_EQ(po->getData()[i], av[i] - bv[i]);

    auto kmul = run_mul(a.get(), b.get(), out.get(), ctx);
    EXPECT_EQ(kmul.operation, "mul");
    EXPECT_EQ(kmul.implementation, "generic");
    for (unsigned i = 0; i < 6; ++i)
      EXPECT_EQ(po->getData()[i], av[i] * bv[i]);

    auto kdiv = run_div(a.get(), b.get(), out.get(), ctx);
    EXPECT_EQ(kdiv.operation, "div");
    EXPECT_EQ(kdiv.implementation, "generic");
    for (unsigned i = 0; i < 6; ++i)
      EXPECT_EQ(po->getData()[i], av[i] / bv[i]);
  }
  {
    auto a = make_2d(DataType::tf_float64, 2, 3);
    auto b = make_2d(DataType::tf_float64, 2, 3);
    auto out = make_2d(DataType::tf_float64, 2, 3);
    auto *pa = static_cast<Tensor<std::float64_t> *>(a.get());
    auto *pb = static_cast<Tensor<std::float64_t> *>(b.get());
    auto *po = static_cast<Tensor<std::float64_t> *>(out.get());
    std::float64_t av[6] = {10, 20, 30, 40, 50, 60};
    std::float64_t bv[6] = {1, 2, 3, 4, 5, 6};
    pa->initData(av);
    pb->initData(bv);

    tf::dispatch::binary_context ctx{2, dims, 2, dims, false, device::cpu};
    auto ksub = run_sub(a.get(), b.get(), out.get(), ctx);
    EXPECT_EQ(ksub.implementation, "optimized_f64");
    for (unsigned i = 0; i < 6; ++i)
      EXPECT_DOUBLE_EQ(po->getData()[i], av[i] - bv[i]);

    auto kmul = run_mul(a.get(), b.get(), out.get(), ctx);
    EXPECT_EQ(kmul.implementation, "optimized_f64");
    for (unsigned i = 0; i < 6; ++i)
      EXPECT_DOUBLE_EQ(po->getData()[i], av[i] * bv[i]);

    auto kdiv = run_div(a.get(), b.get(), out.get(), ctx);
    EXPECT_EQ(kdiv.implementation, "optimized_f64");
    for (unsigned i = 0; i < 6; ++i)
      EXPECT_DOUBLE_EQ(po->getData()[i], av[i] / bv[i]);
  }
}

TEST(KernelDispatchTest, Float64SpecializationHandlesBroadcast) {
  // LearnDeep stores dim[0] as the fastest-changing axis.
  unsigned dimA[2] = {2, 3};
  unsigned dimB[2] = {1, 3};
  auto a = make_2d(DataType::tf_float64, 2, 3);
  auto b = make_2d(DataType::tf_float64, 1, 3);
  auto out = make_2d(DataType::tf_float64, 2, 3);
  auto *pa = static_cast<Tensor<std::float64_t> *>(a.get());
  auto *pb = static_cast<Tensor<std::float64_t> *>(b.get());
  auto *po = static_cast<Tensor<std::float64_t> *>(out.get());

  std::float64_t av[6] = {1, 2, 3, 4, 5, 6};
  std::float64_t bv[3] = {10, 20, 30};
  pa->initData(av);
  pb->initData(bv);

  auto key = run_add(a.get(), b.get(), out.get(),
                     tf::dispatch::add_context{2, dimA, 2, dimB, true,
                                               device::cpu});
  EXPECT_EQ(key.implementation, "optimized_f64");
  for (unsigned row = 0; row < 3; ++row)
    for (unsigned col = 0; col < 2; ++col)
      EXPECT_DOUBLE_EQ(po->getData()[row * 2 + col],
                       av[row * 2 + col] + bv[row]);
}

TEST(KernelDispatchTest, RejectsInvalidDtypesDevicesAndBroadcast) {
  unsigned dims[2] = {2, 2};
  auto f64 = make_2d(DataType::tf_float64, 2, 2);
  auto f32 = make_2d(DataType::tf_float32, 2, 2);
  tf::dispatch::add_context ctx{2, dims, 2, dims, false, device::cpu};

  EXPECT_THROW(run_add(nullptr, f64.get(), f64.get(), ctx), std::runtime_error);
  EXPECT_THROW(run_add(f64.get(), f32.get(), f64.get(), ctx),
               std::runtime_error);
  EXPECT_THROW(run_add(f32.get(), f32.get(), f64.get(), ctx),
               std::runtime_error);

  struct BadDTypeTensor : Tensor<std::float64_t> {
    BadDTypeTensor(unsigned nDim, const unsigned *dims, DataType dt)
        : Tensor<std::float64_t>(nDim, dims, DataType::tf_float64), fake(dt) {}
    DataType fake;
    DataType getDataType() const override { return fake; }
    const tf::dtype::descriptor &dtypeDescriptor() const override {
      static const tf::dtype::descriptor bad{"bad", 0, 0, DataType::tf_bool};
      (void)fake;
      return bad;
    }
  };

  BadDTypeTensor unknown_dtype(2, dims, static_cast<DataType>(999));
  EXPECT_THROW(tf::dispatch::resolve_add_key(&unknown_dtype, f64.get(),
                                             f64.get(), device::cpu),
               std::runtime_error);

  BadDTypeTensor unsupported_dtype(2, dims, DataType::tf_bool);
  EXPECT_THROW(tf::dispatch::resolve_add_key(&unsupported_dtype,
                                             &unsupported_dtype,
                                             &unsupported_dtype, device::cpu),
               std::runtime_error);

  auto cuda_f32_ctx = ctx;
  cuda_f32_ctx.dev = device::cuda;
  EXPECT_THROW(run_add(f32.get(), f32.get(), f32.get(), cuda_f32_ctx),
               std::runtime_error);

  auto broadcast_ctx = ctx;
  broadcast_ctx.isBroadCast = true;
  EXPECT_THROW(run_add(f32.get(), f32.get(), f32.get(), broadcast_ctx),
               std::runtime_error);

#ifndef ENABLE_CUDA
  auto cuda_f64_ctx = ctx;
  cuda_f64_ctx.dev = device::cuda;
  EXPECT_THROW(run_add(f64.get(), f64.get(), f64.get(), cuda_f64_ctx),
               std::runtime_error);
#endif
}

TEST(KernelDispatchTest, UnaryDispatchesGenericAndOptimizedKernels) {
  unsigned dims[2] = {2, 3};
  {
    auto input = make_2d(DataType::tf_int32, 2, 3);
    auto output = make_2d(DataType::tf_int32, 2, 3);
    auto *in = static_cast<Tensor<std::int32_t> *>(input.get());
    auto *out = static_cast<Tensor<std::int32_t> *>(output.get());
    std::int32_t values[6] = {-2, -1, 0, 1, 2, 3};
    in->initData(values);

    tf::dispatch::unary_context ctx{2, dims, 6, device::cpu};
    auto relu_key =
        tf::dispatch::run_relu(input.get(), output.get(), ctx);
    EXPECT_EQ(relu_key.implementation, "generic");
    for (unsigned i = 0; i < 6; ++i)
      EXPECT_EQ(out->getData()[i], values[i] > 0 ? values[i] : 0);

    auto gt_key =
        tf::dispatch::run_greater_than_zero(input.get(), output.get(), ctx);
    EXPECT_EQ(gt_key.implementation, "generic");
    for (unsigned i = 0; i < 6; ++i)
      EXPECT_EQ(out->getData()[i], values[i] > 0 ? 1 : 0);
  }
  {
    auto input = make_2d(DataType::tf_float64, 2, 3);
    auto output = make_2d(DataType::tf_float64, 2, 3);
    auto *in = static_cast<Tensor<std::float64_t> *>(input.get());
    auto *out = static_cast<Tensor<std::float64_t> *>(output.get());
    std::float64_t values[6] = {-2, -1, 0, 1, 2, 3};
    in->initData(values);

    tf::dispatch::unary_context ctx{2, dims, 6, device::cpu};
    auto relu_key =
        tf::dispatch::run_relu(input.get(), output.get(), ctx);
    EXPECT_EQ(relu_key.implementation, "optimized_f64");
    for (unsigned i = 0; i < 6; ++i)
      EXPECT_DOUBLE_EQ(out->getData()[i], values[i] > 0 ? values[i] : 0);
  }

  auto input = make_2d(DataType::tf_float32, 2, 3);
  auto output = make_2d(DataType::tf_float64, 2, 3);
  tf::dispatch::unary_context ctx{2, dims, 6, device::cpu};
  EXPECT_THROW(tf::dispatch::run_relu(input.get(), output.get(), ctx),
               std::runtime_error);
  EXPECT_FALSE(tf::dispatch::supports_unary_op("not_a_unary_op"));
}

TEST(KernelDispatchTest, CustomDTypeKernelRegistrationAndExecution) {
  EXPECT_EQ(tf::dtype::descriptor_of("dispatch_scalar")->data_type,
            DataType::tf_custom);
  EXPECT_FALSE(tf::dispatch::has_custom_binary_kernel(tf::ops::type::add,
                                                      "dispatch_scalar"));

  unsigned dims[2] = {2, 2};
  Tensor<DispatchScalar> a(2, dims, DataType::tf_custom);
  Tensor<DispatchScalar> b(2, dims, DataType::tf_custom);
  Tensor<DispatchScalar> out(2, dims, DataType::tf_custom);
  DispatchScalar av[4] = {DispatchScalar{1}, DispatchScalar{2},
                          DispatchScalar{3}, DispatchScalar{4}};
  DispatchScalar bv[4] = {DispatchScalar{10}, DispatchScalar{20},
                          DispatchScalar{30}, DispatchScalar{40}};
  a.initData(av);
  b.initData(bv);
  tf::dispatch::binary_context ctx{2, dims, 2, dims, false, device::cpu};

  // Custom dtype without a registered kernel is explicitly rejected.
  EXPECT_THROW(run_add(&a, &b, &out, ctx), std::runtime_error);
  EXPECT_FALSE(tf::dispatch::register_custom_binary_kernel(
      tf::ops::type::add, "dispatch_scalar", nullptr));
  EXPECT_FALSE(tf::dispatch::register_custom_binary_kernel(
      "unsupported_op", "dispatch_scalar", [](auto, auto, auto, auto) {}));

  ASSERT_TRUE((tf::dispatch::register_custom_binary_op<
               DispatchScalar, tf::dispatch::kernels::add_op>(
      tf::ops::type::add)));
  EXPECT_TRUE(tf::dispatch::has_custom_binary_kernel(tf::ops::type::add,
                                                     "dispatch_scalar"));
  // Idempotent for the same kernel, rejected for a conflicting kernel.
  EXPECT_TRUE((tf::dispatch::register_custom_binary_op<
               DispatchScalar, tf::dispatch::kernels::add_op>(
      tf::ops::type::add)));
  EXPECT_FALSE(tf::dispatch::register_custom_binary_kernel(
      tf::ops::type::add, "dispatch_scalar",
      [](TensorBase *, TensorBase *, TensorBase *,
         const tf::dispatch::binary_context &) {}));

  auto key = run_add(&a, &b, &out, ctx);
  EXPECT_EQ(key.operation, tf::ops::type::add);
  EXPECT_EQ(key.implementation, "custom");
  EXPECT_EQ(key.output_dtype, DataType::tf_custom);
  EXPECT_EQ(key.input_dtypes,
            (std::vector<DataType>{DataType::tf_custom,
                                   DataType::tf_custom}));
  for (unsigned i = 0; i < 4; ++i)
    EXPECT_EQ(out.getData()[i].value, av[i].value + bv[i].value);

  // Registration is per-operation: mul/div are still unsupported for this dtype.
  EXPECT_THROW(run_mul(&a, &b, &out, ctx), std::runtime_error);
  EXPECT_THROW(run_div(&a, &b, &out, ctx), std::runtime_error);

  // Two distinct custom dtypes share the enum sentinel but must not match.
  Tensor<OtherScalar> other(2, dims, DataType::tf_custom);
  EXPECT_THROW(run_add(&a, &other, &out, ctx), std::runtime_error);
  EXPECT_THROW(run_add(&a, &b, &other, ctx), std::runtime_error);
  // Callables remain valid after another custom kernel entry is inserted into
  // the registry (which may rehash the unordered_map).
  ASSERT_TRUE((tf::dispatch::register_custom_binary_op<
               OtherScalar, tf::dispatch::kernels::add_op>(
      tf::ops::type::add)));
  OtherScalar other_vals[4] = {OtherScalar{5}, OtherScalar{6},
                               OtherScalar{7}, OtherScalar{8}};
  other.initData(other_vals);
  Tensor<OtherScalar> other_out(2, dims, DataType::tf_custom);
  auto other_key = run_add(&other, &other, &other_out, ctx);
  EXPECT_EQ(other_key.implementation, "custom");
  EXPECT_EQ(other_out.getData()[0].value, 10);
  auto first_key = run_add(&a, &b, &out, ctx);
  EXPECT_EQ(first_key.implementation, "custom");
  EXPECT_EQ(out.getData()[0].value, av[0].value + bv[0].value);
}

TEST(KernelDispatchTest, SelectedDeviceMatchesGlobalKernelPolicy) {
  const KernelType global = get_global_kernel();
#ifdef ENABLE_CUDA
  const device expected =
      (global == KernelType::AUTO || global == KernelType::GPU)
          ? device::cuda
          : device::cpu;
#else
  const device expected =
      global == KernelType::GPU ? device::cuda : device::cpu;
#endif
  EXPECT_EQ(tf::dispatch::selected_device(), expected);
  EXPECT_EQ(tf::dispatch::selected_device(), expected);
}

TEST(KernelDispatchTest, DtypeContractsDescribeForwardAndGradientSupport) {
  auto add_contract = tf::dispatch::dtype_constraints_for(tf::ops::type::add);
  EXPECT_EQ(add_contract.operation, tf::ops::type::add);
  EXPECT_TRUE(add_contract.supports_dtype(tf::dtype::names::tf_float64));
  EXPECT_TRUE(add_contract.supports_dtype(tf::dtype::names::tf_float32));
  EXPECT_TRUE(add_contract.supports_dtype(tf::dtype::names::tf_int32));
  EXPECT_TRUE(add_contract.supports_dtype(tf::dtype::names::tf_int64));
  EXPECT_FALSE(add_contract.supports_dtype(tf::dtype::names::tf_int8));
  EXPECT_TRUE(add_contract.supports_gradient_dtype(tf::dtype::names::tf_float64));
  EXPECT_FALSE(add_contract.supports_gradient_dtype(tf::dtype::names::tf_float32));
  EXPECT_FALSE(add_contract.supports_gradient_dtype("contract_scalar"));

  // Built-in op behavior reports the same contract as runtime dispatch.
  Opsadd ops_add;
  EXPECT_EQ(ops_add.operation_name(), tf::ops::type::add);
  EXPECT_EQ(ops_add.dtype_constraints().operation, tf::ops::type::add);
  EXPECT_TRUE(ops_add.dtype_constraints().supports_dtype(
      tf::dtype::names::tf_int64));

  // Step activation has no backward kernel.
  auto gtz_contract =
      tf::dispatch::dtype_constraints_for(tf::ops::type::greater_than_zero);
  EXPECT_TRUE(gtz_contract.supports_dtype(tf::dtype::names::tf_float32));
  EXPECT_TRUE(gtz_contract.gradient_dtypes.empty());
  EXPECT_FALSE(tf::dispatch::supports_gradient_dtype_for_op(
      tf::ops::type::greater_than_zero, tf::dtype::names::tf_float64));

  // Legacy ops without runtime dispatch declare float64-only support.
  auto legacy = OpsManager::instance().createBehavior(tf::ops::type::matmul);
  ASSERT_NE(legacy, nullptr);
  EXPECT_TRUE(legacy->operation_name().empty());
  EXPECT_EQ(legacy->dtype_constraints().supported_dtypes,
            (std::vector<std::string_view>{tf::dtype::names::tf_float64}));
  EXPECT_TRUE(legacy->dtype_constraints().supports_gradient_dtype(
      tf::dtype::names::tf_float64));

  // Registering a custom kernel adds that dtype to the op's forward contract
  // without granting gradient support.
  ASSERT_TRUE((tf::dispatch::register_custom_binary_op<
               ContractScalar, tf::dispatch::kernels::add_op>(
      tf::ops::type::add)));
  ASSERT_TRUE((tf::dispatch::register_custom_unary_op<
               ContractScalar, tf::dispatch::kernels::relu_op>(
      tf::ops::type::relu)));
  EXPECT_TRUE(tf::dispatch::supports_dtype_for_op(tf::ops::type::add,
                                                  "contract_scalar"));
  EXPECT_TRUE(tf::dispatch::supports_dtype_for_op(tf::ops::type::relu,
                                                  "contract_scalar"));
  EXPECT_FALSE(tf::dispatch::supports_dtype_for_op(tf::ops::type::sub,
                                                   "contract_scalar"));
  EXPECT_FALSE(tf::dispatch::supports_gradient_dtype_for_op(tf::ops::type::add,
                                                            "contract_scalar"));
}

TEST(KernelDispatchTest, DiagnosticsReportOperationDtypeDeviceAndImplementations) {
  const kernel_key key{tf::ops::type::add,
                       {DataType::tf_float64, DataType::tf_float64},
                       DataType::tf_float64,
                       device::cuda,
                       "optimized_f64"};
  const std::string text = tf::dispatch::describe(key);
  EXPECT_NE(text.find("operation=add"), std::string::npos);
  EXPECT_NE(text.find("tf_float64"), std::string::npos);
  EXPECT_NE(text.find("device=cuda"), std::string::npos);
  EXPECT_NE(text.find("implementation=optimized_f64"), std::string::npos);

  const std::string available =
      tf::dispatch::describe_available_implementations(tf::ops::type::add);
  EXPECT_NE(available.find("optimized_f64"), std::string::npos);
  EXPECT_NE(available.find("generic"), std::string::npos);
  EXPECT_NE(available.find("tf_float32"), std::string::npos);

  unsigned dims[2] = {2, 2};
  auto f64 = make_2d(DataType::tf_float64, 2, 2);
  auto f32 = make_2d(DataType::tf_float32, 2, 2);
  try {
    run_add(f64.get(), f32.get(), f64.get(),
            tf::dispatch::add_context{2, dims, 2, dims, false, device::cpu});
    FAIL() << "expected dtype mismatch diagnostic";
  } catch (const std::runtime_error &e) {
    const std::string msg = e.what();
    EXPECT_NE(msg.find("dtype mismatch"), std::string::npos);
    EXPECT_NE(msg.find("device=cpu"), std::string::npos);
    EXPECT_NE(msg.find("optimized_f64"), std::string::npos);
    EXPECT_NE(msg.find("generic"), std::string::npos);
  }
}
