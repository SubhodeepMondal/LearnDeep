#include <api/ops_api.h>
#include <core/framework/NDynamicArray.h>
#include <core/ops/kernel_dispatch.hpp>

#include <gtest/gtest.h>

#include <array>
#include <memory>
#include <stdexcept>
#include <string>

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

  for (auto op : {tf::ops::type::add, tf::ops::type::sub, tf::ops::type::mul}) {
    auto k64 = tf::dispatch::resolve_binary_key(op, f64.get(), f64.get(),
                                                f64.get(), device::cpu);
    EXPECT_EQ(k64.operation, op);
    EXPECT_EQ(k64.implementation, "optimized_f64");
    EXPECT_EQ(k64.input_dtypes,
              (std::array<DataType, 2>{DataType::tf_float64,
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

TEST(KernelDispatchTest, SubAndMulDispatchGenericAndOptimizedKernels) {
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

  Tensor<std::float64_t> unknown_dtype(2, dims,
                                       static_cast<DataType>(999));
  EXPECT_THROW(tf::dispatch::resolve_add_key(&unknown_dtype, f64.get(),
                                             f64.get(), device::cpu),
               std::runtime_error);

  Tensor<std::float64_t> unsupported_dtype(2, dims, DataType::tf_bool);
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
