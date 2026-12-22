#include <api/ops_api.h>
#include <api/tensor.h>
#include <core/graph/graph_context.hpp>
#include <core/ops/opskernel.h>

#include <gtest/gtest.h>

#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

TEST(GraphDtypeTest, RetainsDtypeThroughEagerAndRepeatedGraphBackward) {
  std::float64_t av[4] = {1.0, 2.0, -3.0, 4.0};
  std::float64_t bv[4] = {0.5, -1.0, 5.0, 2.0};

  // Eager forward preserves runtime dtype identity.
  tf::tensor a, b;
  a.tf_create(tf_float64, 2, 2);
  b.tf_create(tf_float64, 2, 2);
  a.tensor_of(av);
  b.tensor_of(bv);
  tf::tensor eager = tf::ops::add(a, b, false);
  ASSERT_NE(eager.getPtr(), nullptr);
  EXPECT_EQ(eager.dtype_name(), tf::dtype::names::tf_float64);
  for (unsigned i = 0; i < 4; ++i)
    EXPECT_DOUBLE_EQ(eager.getData()[i], av[i] + bv[i]);

  tf::tensor A, B, C;
  A.tf_create(tf_float64, 2, 2);
  B.tf_create(tf_float64, 2, 2);
  A.tensor_of(av);
  B.tensor_of(bv);

  // Gradient tensors stay alive across repeated graph execution: the current
  // graph owns their storage, while get_gradient() returns a wrapper that
  // adopts ownership via tensor_nodes.
  std::vector<tf::tensor> retained_gradients;
  {
    tf::graph_context ctx;
    C = tf::ops::add(A, B);
    EXPECT_EQ(ctx.graph_dtype_name(), tf::dtype::names::tf_float64);

    for (int pass = 0; pass < 2; ++pass) {
      ctx.run();
      ASSERT_NE(C.getPtr(), nullptr);
      EXPECT_EQ(C.dtype_name(), tf::dtype::names::tf_float64);
      for (unsigned i = 0; i < 4; ++i)
        EXPECT_DOUBLE_EQ(C.getData()[i], av[i] + bv[i]);

      ctx.initialize_gradient();
      ctx.compute_gradient();

      retained_gradients.push_back(ctx.get_gradient(A));
      retained_gradients.push_back(ctx.get_gradient(B));
      tf::tensor &grad_a = retained_gradients[retained_gradients.size() - 2];
      tf::tensor &grad_b = retained_gradients.back();
      ASSERT_NE(grad_a.getPtr(), nullptr);
      ASSERT_NE(grad_b.getPtr(), nullptr);
      EXPECT_EQ(grad_a.dtype_name(), tf::dtype::names::tf_float64);
      EXPECT_EQ(grad_b.dtype_name(), tf::dtype::names::tf_float64);
      for (unsigned i = 0; i < 4; ++i) {
        EXPECT_DOUBLE_EQ(grad_a.getData()[i], 1.0);
        EXPECT_DOUBLE_EQ(grad_b.getData()[i], 1.0);
      }
    }
  }
}

TEST(GraphDtypeTest, RetainsNonFloat64NodeDtypeAndRejectsBackward) {
  unsigned dims[2] = {2, 2};
  const std::float32_t av[4] = {1.f, 2.f, 3.f, 4.f};
  const std::float32_t bv[4] = {10.f, 20.f, 30.f, 40.f};

  auto a = std::make_unique<Tensor<std::float32_t>>(2, dims,
                                                    DataType::tf_float32);
  auto b = std::make_unique<Tensor<std::float32_t>>(2, dims,
                                                    DataType::tf_float32);
  auto out = std::make_unique<Tensor<std::float32_t>>(2, dims,
                                                      DataType::tf_float32);
  a->initData(const_cast<std::float32_t *>(av));
  b->initData(const_cast<std::float32_t *>(bv));
  auto op = std::make_unique<Opsadd>();
  Tensor<std::float64_t> *inputs[2] = {
      reinterpret_cast<Tensor<std::float64_t> *>(a.get()),
      reinterpret_cast<Tensor<std::float64_t> *>(b.get())};
  op->initializeinputs(inputs);
  op->initializeoutput(
      reinterpret_cast<Tensor<std::float64_t> *>(out.get()));

  Graph g;
  g.addNode(a.get());
  g.addNode(b.get());
  g.addNode(out.get());
  g.addNode(op.get());
  g.addEdge(a.get(), op.get());
  g.addEdge(b.get(), op.get());
  g.addEdge(op.get(), out.get());
  TensorBase *out_base = out.get();
  // Graph owns its data/ops nodes on destruction.
  a.release();
  b.release();
  out.release();
  op.release();

  EXPECT_EQ(g.dtype_name(), tf::dtype::names::tf_float32);
  ASSERT_NE(g.dtype_descriptor(), nullptr);
  EXPECT_EQ(g.dtype_descriptor()->size, sizeof(std::float32_t));
  EXPECT_EQ(g.getDataNodes().size(), 3u);

  // No backward kernels are registered for float32, and mismatched graph /
  // injected-gradient dtypes are rejected explicitly.
  EXPECT_THROW(g.createGradientGraph(), std::runtime_error);

  Tensor<std::float64_t> other_dtype(2, dims, DataType::tf_float64);
  EXPECT_THROW(g.addNode(&other_dtype), std::runtime_error);
  EXPECT_THROW(g.injectGradient(out_base, &other_dtype), std::runtime_error);
}

TEST(GraphDtypeTest, RejectsUnsupportedForwardDtype) {
  unsigned dims[2] = {2, 2};
  auto a = std::make_unique<Tensor<std::int8_t>>(2, dims, DataType::tf_int8);
  auto b = std::make_unique<Tensor<std::int8_t>>(2, dims, DataType::tf_int8);
  auto out = std::make_unique<Tensor<std::int8_t>>(2, dims, DataType::tf_int8);
  auto op = std::make_unique<Opsadd>();
  Tensor<std::float64_t> *inputs[2] = {
      reinterpret_cast<Tensor<std::float64_t> *>(a.get()),
      reinterpret_cast<Tensor<std::float64_t> *>(b.get())};
  op->initializeinputs(inputs);
  op->initializeoutput(
      reinterpret_cast<Tensor<std::float64_t> *>(out.get()));

  Graph g;
  g.addNode(a.get());
  g.addNode(b.get());
  g.addNode(out.get());
  g.addNode(op.get());
  g.addEdge(a.get(), op.get());
  g.addEdge(b.get(), op.get());
  g.addEdge(op.get(), out.get());
  a.release();
  b.release();
  out.release();
  op.release();

  EXPECT_EQ(g.dtype_name(), tf::dtype::names::tf_int8);
  EXPECT_THROW(g.compute(), std::runtime_error);
  EXPECT_THROW(g.createGradientGraph(), std::runtime_error);
}
