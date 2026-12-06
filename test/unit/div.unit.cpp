#include <LearnDeep/api/tensor.h>
#include <api/ops_api.h>
#include <core/ops/opskernel.h>
#include <gtest/gtest.h>
#include <stdexcept>

#include "LinearAlgebraFixtures.unit.hpp"

TEST_F(MathTest, Division_Test_1) {
  tf::tensor A, B, C;
  A.tf_create(tf_float64, 32, 11);
  B.tf_create(tf_float64, 32, 11);

  A.tensor_of(load_bin("test/data/MatrixDiv_Test_1_input.bin", 11 * 32).data());
  B.tensor_of(
      load_bin("test/data/MatrixDiv_Test_1_input_b.bin", 11 * 32).data());
  auto c = load_bin("test/data/MatrixDiv_Test_1_output.bin", 11 * 32);

  C = tf::ops::div(A, B);
  for (int i = 0; i < 11 * 32; i++) {
    EXPECT_NEAR(C.getData()[i], c[i], 1e-6) << "at: " << i;
  }
}

TEST_F(MathTest, Division_Test_2) {
  tf::tensor A, B, C;
  A.tf_create(tf_float64, 37, 13, 32, 11);
  B.tf_create(tf_float64, 37, 1, 32, 11);

  A.tensor_of(
      load_bin("test/data/MatrixDiv_Test_2_input.bin", 37 * 13 * 32 * 11)
          .data());
  B.tensor_of(
      load_bin("test/data/MatrixDiv_Test_2_input_b.bin", 37 * 32 * 11).data());
  auto c = load_bin("test/data/MatrixDiv_Test_2_output.bin", 37 * 13 * 32 * 11);

  C = tf::ops::div(A, B);
  for (int i = 0; i < 37 * 13 * 32 * 11; i++) {
    EXPECT_NEAR(C.getData()[i], c[i], 1e-6) << "at: " << i;
  }
}

TEST_F(MathTest, ElementwiseOperationsRejectIncompatibleOperandShapes) {
  tf::tensor matrix, incompatible, higher_rank;
  matrix.tf_create(tf_float64, 2, 3);
  incompatible.tf_create(tf_float64, 2, 4);
  higher_rank.tf_create(tf_float64, 2, 3, 1);

  EXPECT_THROW(tf::ops::add(matrix, incompatible), std::invalid_argument);
  EXPECT_THROW(tf::ops::sub(matrix, incompatible), std::invalid_argument);
  EXPECT_THROW(tf::ops::mul(matrix, incompatible), std::invalid_argument);
  EXPECT_THROW(tf::ops::div(matrix, incompatible), std::invalid_argument);

  EXPECT_THROW(tf::ops::add(matrix, higher_rank), std::invalid_argument);
  EXPECT_THROW(tf::ops::sub(matrix, higher_rank), std::invalid_argument);
  EXPECT_THROW(tf::ops::mul(matrix, higher_rank), std::invalid_argument);
  EXPECT_THROW(tf::ops::div(matrix, higher_rank), std::invalid_argument);

  Tensor<std::float64_t> *missing_second[] = {matrix.getPtr(), nullptr};
  Opsadd add;
  Opssub sub;
  Opsmul mul;
  Opsdiv div;
  EXPECT_THROW(add.initializeinputs(missing_second), std::invalid_argument);
  EXPECT_THROW(sub.initializeinputs(missing_second), std::invalid_argument);
  EXPECT_THROW(mul.initializeinputs(missing_second), std::invalid_argument);
  EXPECT_THROW(div.initializeinputs(missing_second), std::invalid_argument);
}
