#include "LinearAlgebraFixtures.unit.hpp"
#include <LearnDeep/api/tensor.h>
#include <api/ops_api.h>
#include <gtest/gtest.h>

#include "addition.data.hpp"

TEST_F(MathTest, MatrixAddition_Eager_Test_1) {

  //--------------- Test 1 -----------------
  /*
   * Tensor A dim [16, 8]
   * Tensor B dim [16, 8]
   * Output   dim [16, 8]
   */
  tf::tensor A_16_8, B_16_8, C_16_8;
  A_16_8.tf_create(tf_float64, 16, 8);
  B_16_8.tf_create(tf_float64, 16, 8);
  C_16_8.tf_create(tf_float64, 16, 8);

  A_16_8.tensor_of(a_double_16_8);
  B_16_8.tensor_of(b_double_16_8);

  C_16_8 = tf::ops::add(A_16_8, B_16_8);

  for (int j = 0; j < 8; j++) {
    for (int i = 0; i < 16; i++) {
      EXPECT_NEAR(C_16_8.getData()[i + j * 16], out_double_16_8[i + j * 16],
                  0.0001)
          << "at: " << i + j * 16 << " .";
    }
  }
  //----------- End Of Test 1 --------------
}

TEST_F(MathTest, MatrixAddition_Eager_Test_2) {

  //--------------- Test 2 -----------------
  /*
   * Tensor A dim [19, 31]
   * Tensor B dim [19, 31]
   * Output   dim [19, 31]
   */
  tf::tensor A_19_31, B_19_31, C_19_31;
  A_19_31.tf_create(tf_float64, 19, 31);
  B_19_31.tf_create(tf_float64, 19, 31);
  C_19_31.tf_create(tf_float64, 19, 31);

  A_19_31.tensor_of(a_double_19_31);
  B_19_31.tensor_of(b_double_19_31);

  C_19_31 = tf::ops::add(A_19_31, B_19_31);

  for (int j = 0; j < 31; j++) {
    for (int i = 0; i < 19; i++) {
      EXPECT_NEAR(C_19_31.getData()[i + j * 19], out_double_19_31[i + j * 19],
                  0.0001)
          << "at" << i + j * 19 << " .";
    }
  }
  //----------- End Of Test 2 --------------
}

TEST_F(MathTest, MatrixAddition_Eager_Test_3) {

  //--------------- Test 3 -----------------
  /*
   * Tensor A dim [12, 81, 5]
   * Tensor B dim [12, 81, 5]
   * Output   dim [12, 81, 5]
   */
  tf::tensor A_12_81_5, B_12_81_5, C_12_81_5;
  A_12_81_5.tf_create(tf_float64, 12, 81, 5);
  B_12_81_5.tf_create(tf_float64, 12, 81, 5);
  C_12_81_5.tf_create(tf_float64, 12, 81, 5);

  A_12_81_5.tensor_of(a_double_12_81_5);
  B_12_81_5.tensor_of(b_double_12_81_5);

  C_12_81_5 = tf::ops::add(A_12_81_5, B_12_81_5);

  for (unsigned k = 0; k < 5; k++) {
    for (unsigned j = 0; j < 81; j++) {
      for (unsigned i = 0; i < 12; i++) {
        EXPECT_NEAR(C_12_81_5.getData()[i + j * 12 + k * 12 * 81],
                    out_double_12_81_5[i + j * 12 + k * 12 * 81], 1e-6)
            << "at " << i + j * 12 + k * 12 * 81 << " .";
      }
    }
  }
  //----------- End Of Test 3 --------------
}

TEST_F(MathTest, MatrixAddition_Eager_Test_4) {

  //--------------- Test 4 -----------------
  /*
   * Tensor A dim [18, 27, 5]
   * Tensor B dim [18, 27]
   * Output   dim [18, 27, 5]
   */

  tf::tensor A_13_6_5, B_13_6, C_13_6_5;
  A_13_6_5.tf_create(tf_float64, 13, 6, 5);
  B_13_6.tf_create(tf_float64, 13, 6);
  C_13_6_5.tf_create(tf_float64, 13, 6, 5);

  A_13_6_5.tensor_of(a_double_13_6_5);
  B_13_6.tensor_of(b_double_13_6);

  C_13_6_5 = tf::ops::add(A_13_6_5, B_13_6);

  for (unsigned k = 0; k < 5; k++) {
    for (unsigned j = 0; j < 6; j++) {
      for (unsigned i = 0; i < 13; i++) {
        unsigned index = i + j * 13 + k * 13 * 6;
        EXPECT_NEAR(C_13_6_5.getData()[index], out_double_13_6_5[index], 1e-6)
            << "at " << index << " .";
      }
    }
  }
  //----------- End Of Test 3 --------------
}

TEST_F(MathTest, MatrixAddition_Eager_Test_5) {

  //--------------- Test 5 -----------------
  /*
   * Tensor A dim [18, 27, 5]
   * Tensor B dim [18, 27]
   * Output   dim [18, 27, 5]
   */
  tf::tensor A_5_3_4, B_5_1_4, C_5_3_4;
  A_5_3_4.tf_create(tf_float64, 5, 3, 4);
  B_5_1_4.tf_create(tf_float64, 5, 1, 4);
  C_5_3_4.tf_create(tf_float64, 5, 3, 4);

  A_5_3_4.tensor_of(a_double_5_3_4);
  B_5_1_4.tensor_of(b_double_5_1_4);

  C_5_3_4 = tf::ops::add(A_5_3_4, B_5_1_4);

  for (unsigned k = 0; k < 4; k++) {
    for (unsigned j = 0; j < 3; j++) {
      for (unsigned i = 0; i < 5; i++) {
        unsigned index = i + j * 5 + k * 5 * 3;
        EXPECT_NEAR(C_5_3_4.getData()[index], out_double_5_3_4[index], 1e-6)
            << "at " << index << " .";
      }
    }
  }
  //----------- End Of Test 5 --------------
}

TEST_F(MathTest, MatrixAddition_Eager_Test_6) {

  //--------------- Test 5 -----------------
  /*
   * Tensor A dim [18, 27, 5]
   * Tensor B dim [18, 27]
   * Output   dim [18, 27, 5]
   */
  tf::tensor A_12_3_4_7_9, B_1_3_1_1_9, C_12_3_4_7_9;
  A_12_3_4_7_9.tf_create(tf_float64, 12, 3, 4, 7, 9);
  B_1_3_1_1_9.tf_create(tf_float64, 1, 3, 1, 1, 9);
  C_12_3_4_7_9.tf_create(tf_float64, 12, 3, 4, 7, 9);

  A_12_3_4_7_9.tensor_of(a_double_12_3_4_7_9);
  B_1_3_1_1_9.tensor_of(b_double_1_3_1_1_9);

  C_12_3_4_7_9 = tf::ops::add(A_12_3_4_7_9, B_1_3_1_1_9);

  for (unsigned k = 0; k < 189; k++) {
    for (unsigned j = 0; j < 3; j++) {
      for (unsigned i = 0; i < 12; i++) {
        unsigned index = i + j * 12 + k * 12 * 3;
        EXPECT_NEAR(C_12_3_4_7_9.getData()[index], output_12_3_4_7_9[index],
                    1e-6)
            << "at " << index << " .";
      }
    }
  }
  //----------- End Of Test 5 --------------
}

TEST_F(MathTest, MatrixAddition_Graph_Test_7) {

  //--------------- Test 1 -----------------
  tf::tensor A_16_8, B_16_8, C_16_8;
  A_16_8.tf_create(tf_float64, 16, 8);
  B_16_8.tf_create(tf_float64, 16, 8);
  C_16_8.tf_create(tf_float64, 16, 8);

  A_16_8.tensor_of(graph_a_double_16_8);
  B_16_8.tensor_of(graph_b_double_16_8);

  {
    tf::graph_context ctx;

    C_16_8 = tf::ops::add(A_16_8, B_16_8);

    ctx.run();

    for (int j = 0; j < 8; j++) {
      for (int i = 0; i < 16; i++) {
        EXPECT_NEAR(C_16_8.getData()[i + j * 16],
                    graph_out_double_16_8[i + j * 16], 0.0001)
            << "at: " << i + j * 19 << " .";
      }
    }
  }
}

TEST_F(MathTest, MatrixAddition_Graph_Test_8) {
  //--------------- Test 1 -----------------
  tf::tensor A_56_64, B_56, C_56_64;
  A_56_64.tf_create(tf_float64, 56, 64);
  B_56.tf_create(tf_float64, 56);
  C_56_64.tf_create(tf_float64, 56, 64);

  A_56_64.tensor_of(graph_a_double_56_64);
  B_56.tensor_of(graph_b_double_56);

  {
    tf::graph_context ctx;

    C_56_64 = tf::ops::add(A_56_64, B_56);

    ctx.run();

    for (int j = 0; j < 64; j++) {
      for (int i = 0; i < 56; i++) {
        unsigned index = i + j * 56;
        EXPECT_NEAR(C_56_64.getData()[index], graph_out_double_56_64[index],
                    1e-6)
            << "at: " << index << " .";
      }
    }

    ctx.initialize_gradient();
    ctx.compute_gradient();

    tf::tensor A_56_64_grad = ctx.get_gradient(A_56_64);
    tf::tensor B_56_grad = ctx.get_gradient(B_56);

    for (int j = 0; j < 64; j++) {
      for (int i = 0; i < 56; i++) {
        unsigned index = i + j * 56;
        EXPECT_NEAR(A_56_64_grad.getData()[index], 1.0, 1e-6)
            << "at: " << index << " .";
      }
    }

    for (int i = 0; i < 56; i++) {
      unsigned index = i;
      EXPECT_NEAR(B_56_grad.getData()[index], 64.0, 1e-6)
          << "at: " << index << " .";
    }
  }
}

TEST_F(MathTest, MatrixAddition_Graph_Test_9) {
  //--------------- Test 1 -----------------
  tf::tensor A_13_7, B_1, C_13_7;
  A_13_7.tf_create(tf_float64, 13, 7);
  B_1.tf_create(tf_float64, 1);
  C_13_7.tf_create(tf_float64, 13, 7);

  A_13_7.tensor_of(graph_a_double_13_7);
  B_1.tensor_of(graph_b_double_1);

  {
    tf::graph_context ctx;

    C_13_7 = tf::ops::add(A_13_7, B_1);

    ctx.run();
    ctx.initialize_gradient();

    for (int j = 0; j < 7; j++) {
      for (int i = 0; i < 13; i++) {
        unsigned index = i + j * 13;
        EXPECT_NEAR(C_13_7.getData()[index], graph_out_double_13_7[index], 1e-6)
            << "at: " << index << " .";
      }
    }
    ctx.compute_gradient();
    tf::tensor A_13_7_grad = ctx.get_gradient(A_13_7);
    tf::tensor B_1_grad = ctx.get_gradient(B_1);

    for (int j = 0; j < 7; j++) {
      for (int i = 0; i < 13; i++) {
        unsigned index = i + j * 13;
        EXPECT_NEAR(A_13_7_grad.getData()[index], 1, 1e-6)
            << "at: " << index << " .";
      }
    }
    EXPECT_NEAR(B_1_grad.getData()[0], 91, 1e-6) << "at: " << 0 << " .";
  }
}

TEST_F(MathTest, MatrixAddition_GraphGradient_Test_10) {

  //--------------- Test 1 -----------------
  tf::tensor A, A_grad, B, B_grad, C, C_grad, D, D_grad, E, E_grad, F, F_grad;
  A.tf_create(tf_float64, 28, 56);
  B.tf_create(tf_float64, 28, 56);
  C.tf_create(tf_float64, 28, 56);
  D.tf_create(tf_float64, 28, 56);
  E.tf_create(tf_float64, 28, 56);
  F.tf_create(tf_float64, 28, 56);

  A.tensor_of(a_double_28_56);
  B.tensor_of(b_double_28_56);
  E.tensor_of(e_double_28_56);

  {

    // Directed acyclic graph for
    // A         B
    //  \       /
    //   \     /
    //      +
    //      |
    //  E   C
    //   \ / \
  //    *  |
    //    |  |
    //    D  C
    //    \ /
    //     *
    //     |
    //     F
    tf::graph_context ctx;
    C = tf::ops::add(A, B);
    D = tf::ops::mul(C, E);
    F = tf::ops::mul(C, D);

    ctx.run();

    for (int j = 0; j < 56; j++)
      for (int i = 0; i < 28; i++)
        EXPECT_NEAR(F.getData()[i + j * 28], f_out_28_56[i + j * 28], 1e-6);

    ctx.initialize_gradient();
    ctx.compute_gradient();

    A_grad = ctx.get_gradient(A);
    B_grad = ctx.get_gradient(B);
    C_grad = ctx.get_gradient(C);
    E_grad = ctx.get_gradient(E);
    D_grad = ctx.get_gradient(D);

    for (int j = 0; j < 56; j++)
      for (int i = 0; i < 28; i++)
        EXPECT_NEAR(A_grad.getData()[i + j * 28], d_a[i + j * 28], 1e-6);

    for (int j = 0; j < 56; j++)
      for (int i = 0; i < 28; i++)
        EXPECT_NEAR(B_grad.getData()[i + j * 28], d_b[i + j * 28], 1e-6);

    for (int j = 0; j < 56; j++)
      for (int i = 0; i < 28; i++)
        EXPECT_NEAR(C_grad.getData()[i + j * 28], d_c[i + j * 28], 1e-6);

    for (int j = 0; j < 56; j++)
      for (int i = 0; i < 28; i++)
        EXPECT_NEAR(E_grad.getData()[i + j * 28], d_e[i + j * 28], 1e-6);

    for (int j = 0; j < 56; j++)
      for (int i = 0; i < 28; i++)
        EXPECT_NEAR(D_grad.getData()[i + j * 28], d_d[i + j * 28], 1e-6);
  }

  //----------- End Of Test 1 --------------
}

TEST_F(MathTest, MatrixAddition_GraphGradient_Test_11) {

  //--------------- Test 1 -----------------
  tf::tensor A_16_33, B_16, C_16_33, D_16_33, E_16_33, F_16_33;
  A_16_33.tf_create(tf_float64, 16, 33);
  B_16.tf_create(tf_float64, 16);
  C_16_33.tf_create(tf_float64, 16, 33);
  D_16_33.tf_create(tf_float64, 16, 33);
  E_16_33.tf_create(tf_float64, 16, 33);
  F_16_33.tf_create(tf_float64, 16, 33);

  A_16_33.tensor_of(a_16_33_Graph_MatrixAddition2_Grad_2D);
  B_16.tensor_of(b_16_Graph_MatrixAddition2_Grad_2D);
  E_16_33.tensor_of(e_16_33_Graph_MatrixAddition2_Grad_2D);

  {

    // Directed acyclic graph for
    // A         B
    //  \       /
    //   \     /
    //      +
    //      |
    //  E   C
    //   \ / \
    //    *  |
    //    |  |
    //    D  C
    //    \ /
    //     *
    //     |
    //     F
    tf::graph_context ctx;
    C_16_33 = tf::ops::add(A_16_33, B_16);
    D_16_33 = tf::ops::mul(C_16_33, E_16_33);
    F_16_33 = tf::ops::mul(C_16_33, D_16_33);

    ctx.run();

    for (int j = 0; j < 33; j++)
      for (int i = 0; i < 16; i++) {
        unsigned index = i + j * 16;
        EXPECT_NEAR(F_16_33.getData()[index],
                    f_16_33_Graph_MatrixAddition2_Grad_2D[index], 1e-6);
      }

    ctx.initialize_gradient();
    ctx.compute_gradient();

    tf::tensor A_grad = ctx.get_gradient(A_16_33);
    tf::tensor B_grad = ctx.get_gradient(B_16);
    tf::tensor C_grad = ctx.get_gradient(C_16_33);
    tf::tensor D_grad = ctx.get_gradient(D_16_33);
    tf::tensor E_grad = ctx.get_gradient(E_16_33);

    for (int j = 0; j < 33; j++)
      for (int i = 0; i < 16; i++) {
        unsigned index = i + j * 16;
        EXPECT_NEAR(A_grad.getData()[index],
                    a_16_33_grad_Graph_MatrixAddition2_Grad_2D[index], 1e-6);
      }

    for (int i = 0; i < 16; i++) {
      unsigned index = i;
      EXPECT_NEAR(B_grad.getData()[index],
                  b_16_grad_Graph_MatrixAddition2_Grad_2D[index], 1e-6)
          << "\nat : " << index << "\n";
    }

    for (int j = 0; j < 33; j++)
      for (int i = 0; i < 16; i++) {
        unsigned index = i + j * 16;
        EXPECT_NEAR(C_grad.getData()[index],
                    c_16_grad_Graph_MatrixAddition2_Grad_2D[index], 1e-6);
      }

    for (int j = 0; j < 33; j++)
      for (int i = 0; i < 16; i++) {
        unsigned index = i + j * 16;
        EXPECT_NEAR(D_grad.getData()[index],
                    d_16_grad_Graph_MatrixAddition2_Grad_2D[index], 1e-6);
      }

    for (int j = 0; j < 33; j++)
      for (int i = 0; i < 16; i++) {
        unsigned index = i + j * 16;
        EXPECT_NEAR(E_grad.getData()[index],
                    e_16_grad_Graph_MatrixAddition2_Grad_2D[index], 1e-6);
      }
  }

  //----------- End Of Test 1 --------------
}
