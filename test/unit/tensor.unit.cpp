#include "LinearAlgebraFixtures.unit.hpp"
#include <LearnDeep/api/tensor.h>
#include <gtest/gtest.h>
TEST_F(MathTest, MatrixInitialization_test) {
  std::float64_t a[] = {0.00805433, 0.71604533, 0.53269858, 0.34661127,
                        0.56137041, 0.14270995, 0.62471964, 0.31898735,
                        0.32166846, 0.11043887, 0.43579798, 0.68246876,
                        0.91418964, 0.23475763, 0.45345491, 0.52145146};

  std::float64_t b[] = {0.49704563, 0.07919775, 0.28764169, 0.48468005,
                        0.55964598, 0.51628139, 0.81488106, 0.51503196,
                        0.2614797,  0.78048695, 0.91069071, 0.08636421,
                        0.19244527, 0.8450769,  0.84808829, 0.6912999};

  // Check if the dimensions of A and B are as expected
  tf::tensor A, B, C;
  A.tf_create(tf_float64, 4, 4);
  B.tf_create(tf_float64, 4, 4);
  C.tf_create(tf_float64, 4, 4);

  unsigned a_dims = A.getNoOfDimensions();
  unsigned b_dims = B.getNoOfDimensions();
  ASSERT_EQ(a_dims, 2);
  ASSERT_EQ(b_dims, 2);

  // Check if no of elements in A and B are as expected
  ASSERT_EQ(A.getNoOfElem(), 16);
  ASSERT_EQ(B.getNoOfElem(), 16);

  A.tensor_of(a);
  B.tensor_of(b);

  C = B;

  // Check if the data in A and B matches the expected values
  for (int i = 0; i < 16; i++) {
    EXPECT_EQ(A.getData()[i], a[i]);
    EXPECT_EQ(B.getData()[i], b[i]);
    EXPECT_EQ(C.getData()[i], b[i]);
  }
}

TEST_F(MathTest, TensorDTypeInspectionAndCheckedAccess) {
  tf::tensor A;
  A.tf_create(tf_float64, 2, 2);
  std::float64_t a[] = {1, 2, 3, 4};
  A.tensor_of(a);

  EXPECT_EQ(A.dtype_name(), "tf_float64");
  ASSERT_NE(A.data<std::float64_t>(), nullptr);
  EXPECT_EQ(A.data<std::int32_t>(), nullptr);
  EXPECT_DOUBLE_EQ(A.data<std::float64_t>()[3], 4.0);
  ASSERT_NE(A.base_ptr(), nullptr);
  EXPECT_EQ(A.base_ptr()->dtypeDescriptor().name, "tf_float64");

  const tf::tensor &c = A;
  ASSERT_NE(c.data<std::float64_t>(), nullptr);
  EXPECT_EQ(c.data<std::int32_t>(), nullptr);
}

TEST_F(MathTest, TensorRejectsUnsupportedRuntimeDTypeAllocation) {
  // Curated built-in storage is supported through the runtime-typed boundary.
  tf::tensor A;
  A.tf_create(tf_int32, 2, 2);
  ASSERT_NE(A.base_ptr(), nullptr);
  EXPECT_EQ(A.dtype_name(), "tf_int32");
  ASSERT_NE(A.data<std::int32_t>(), nullptr);
  EXPECT_EQ(A.data<std::float64_t>(), nullptr);

  // Dtypes without typed storage or kernel support are still rejected.
  tf::tensor B;
  B.tf_create(tf_bool, 2, 2);
  EXPECT_EQ(B.base_ptr(), nullptr);
  EXPECT_EQ(B.dtype_name(), "");
  EXPECT_EQ(B.data<bool>(), nullptr);

  tf::tensor C;
  C.tf_create(static_cast<DataType>(999), 2, 2);
  EXPECT_EQ(C.base_ptr(), nullptr);
  EXPECT_EQ(C.dtype_name(), "");
}

TEST_F(MathTest, TensorBaseBoundarySupportsMultipleBuiltInDtypes) {
  std::float64_t f64[] = {1.5, 2.5, 3.5, 4.5};
  tf::tensor a;
  a.tf_create(tf_float64, 2, 2);
  a.tensor_of(f64);
  EXPECT_EQ(a.dtype_name(), "tf_float64");
  ASSERT_NE(a.base_ptr(), nullptr);
  ASSERT_NE(a.getPtr(), nullptr);
  ASSERT_NE(a.getData(), nullptr);
  EXPECT_EQ(tf::tensor_nodes.find(a.base_ptr())->second, &a);
  EXPECT_EQ(tf::tensor_to_be_spared.count(a.base_ptr()), 1u);

  // Same public wrapper holds float32/int32/int64 runtime-typed storage.
  tf::tensor b;
  b.tf_create(tf_float32, 2, 2);
  b.tensor_of(f64);
  EXPECT_EQ(b.dtype_name(), "tf_float32");
  EXPECT_EQ(b.getNoOfElem(), 4u);
  ASSERT_NE(b.data<std::float32_t>(), nullptr);
  EXPECT_EQ(b.data<std::float64_t>(), nullptr);
  EXPECT_EQ(b.getData(), nullptr); // legacy float64 accessor is dtype-checked
  EXPECT_FLOAT_EQ(b.data<std::float32_t>()[3], 4.5f);

  tf::tensor c = b.copy();
  EXPECT_EQ(c.dtype_name(), "tf_float32");
  ASSERT_NE(c.data<std::float32_t>(), nullptr);
  EXPECT_NE(c.base_ptr(), b.base_ptr());
  EXPECT_FLOAT_EQ(c.data<std::float32_t>()[2], 3.5f);
  c.data<std::float32_t>()[0] = 9.0f;
  EXPECT_FLOAT_EQ(b.data<std::float32_t>()[0], 1.5f);

  tf::tensor d(std::move(c));
  EXPECT_EQ(d.dtype_name(), "tf_float32");
  EXPECT_EQ(c.base_ptr(), nullptr);
  ASSERT_NE(d.data<std::float32_t>(), nullptr);
  EXPECT_FLOAT_EQ(d.data<std::float32_t>()[0], 9.0f);
  EXPECT_EQ(tf::tensor_nodes.find(d.base_ptr())->second, &d);

  d.gradient_required(true);
  d.reshape({4, 1});
  EXPECT_EQ(d.getNoOfDimensions(), 2u);
  EXPECT_EQ(d.getDimensions()[0], 4u);

  const std::size_t before = tf::released_tensor_count();
  d.release();
  EXPECT_EQ(d.base_ptr(), nullptr);
  EXPECT_EQ(tf::released_tensor_count(), before + 1);

  tf::tensor e;
  e.tf_create(tf_int64, 2, 2);
  std::float64_t iv[] = {-1, 2, -3, 4};
  e.tensor_of(iv);
  EXPECT_EQ(e.dtype_name(), "tf_int64");
  ASSERT_NE(e.data<std::int64_t>(), nullptr);
  EXPECT_EQ(e.data<std::int64_t>()[2], -3);
}

TEST_F(MathTest, GetPtrIsCheckedAgainstRuntimeDType) {
  tf::tensor empty;
  EXPECT_EQ(empty.getPtr(), nullptr);

  std::float64_t values[] = {1, 2, 3, 4};
  for (DataType dt : {tf_float64, tf_float32, tf_int32, tf_int64}) {
    tf::tensor t;
    t.tf_create(dt, 2, 2);
    t.tensor_of(values);
    if (dt == tf_float64) {
      ASSERT_NE(t.getPtr(), nullptr);
      EXPECT_EQ(t.getPtr()->getDataType(), DataType::tf_float64);
    } else {
      EXPECT_EQ(t.getPtr(), nullptr)
          << "non-float64 tensor must not expose a Tensor<double>*";
    }
  }
}

TEST_F(MathTest, NonOwningAliasRebindingPreservesOwnerStorage) {
  tf::tensor owner;
  owner.tf_create(tf_float64, 2, 2);
  std::float64_t values[] = {1, 2, 3, 4};
  owner.tensor_of(values);
  TensorBase *owned = owner.base_ptr();
  ASSERT_NE(owned, nullptr);
  ASSERT_EQ(tf::tensor_nodes.at(owned), &owner);

  tf::tensor alias = owner;
  ASSERT_EQ(alias.base_ptr(), owned);

  // Rebinding the alias via adopt_storage() must detach, not delete the owner's
  // storage even though tensor_nodes identifies owner as its owner.
  alias.tf_create(tf_float64, 2, 2);
  TensorBase *alias_storage = alias.base_ptr();
  ASSERT_NE(alias_storage, nullptr);
  EXPECT_NE(alias_storage, owned);
  EXPECT_EQ(tf::tensor_nodes.at(owned), &owner);
  EXPECT_EQ(tf::tensor_nodes.at(alias_storage), &alias);
  EXPECT_DOUBLE_EQ(owner.getData()[0], 1.0);
  EXPECT_DOUBLE_EQ(owner.getData()[3], 4.0);

  // assign_ptr() on a non-owning alias also detaches without deleting owner.
  unsigned dims[2] = {2, 2};
  Tensor<std::float64_t> external(2, dims, DataType::tf_float64);
  tf::tensor alias2 = owner;
  alias2.assign_ptr(&external);
  EXPECT_EQ(alias2.base_ptr(), &external);
  EXPECT_EQ(tf::tensor_nodes.at(owned), &owner);
  EXPECT_DOUBLE_EQ(owner.getData()[2], 3.0);
  alias2.assign_ptr(nullptr);
  EXPECT_EQ(alias2.base_ptr(), nullptr);
  EXPECT_EQ(tf::tensor_nodes.at(owned), &owner);
}

TEST_F(MathTest, CopyAssignmentReleasesOwnedDestinationStorage) {
  tf::tensor dst, src;
  dst.tf_create(tf_float64, 2, 2);
  src.tf_create(tf_float64, 2, 2);
  TensorBase *old_storage = dst.base_ptr();
  TensorBase *src_storage = src.base_ptr();
  ASSERT_NE(old_storage, nullptr);
  ASSERT_NE(src_storage, nullptr);
  ASSERT_NE(old_storage, src_storage);
  std::float64_t values[] = {10, 20, 30, 40};
  src.tensor_of(values);

  dst = src;
  EXPECT_EQ(dst.base_ptr(), src_storage);
  EXPECT_EQ(tf::tensor_nodes.find(old_storage), tf::tensor_nodes.end());
  EXPECT_EQ(tf::tensor_to_be_spared.count(old_storage), 1u);
  ASSERT_NE(tf::tensor_nodes.find(src_storage), tf::tensor_nodes.end());
  EXPECT_EQ(tf::tensor_nodes.at(src_storage), &src);
  EXPECT_DOUBLE_EQ(dst.getData()[2], 30.0);

  // A non-owning copy of dst must not delete src's storage when destroyed.
  { tf::tensor alias = dst; }
  EXPECT_EQ(tf::tensor_nodes.at(src_storage), &src);
  EXPECT_DOUBLE_EQ(src.getData()[3], 40.0);
}

TEST_F(MathTest, CopyAssignmentOwnerAndAliasSemantics) {
  tf::tensor owner, other_owner;
  owner.tf_create(tf_float64, 2, 2);
  other_owner.tf_create(tf_float64, 2, 2);
  TensorBase *owner_storage = owner.base_ptr();
  TensorBase *old_other_storage = other_owner.base_ptr();
  std::float64_t values[] = {1, 2, 3, 4};
  owner.tensor_of(values);

  // Owner-to-owner: destination releases its own storage and becomes an alias.
  other_owner = owner;
  EXPECT_EQ(other_owner.base_ptr(), owner_storage);
  EXPECT_EQ(tf::tensor_nodes.find(old_other_storage), tf::tensor_nodes.end());
  EXPECT_EQ(tf::tensor_nodes.at(owner_storage), &owner);

  // Alias-to-owner: destination again releases its own storage and stays alias.
  tf::tensor alias = owner;
  tf::tensor third_owner;
  third_owner.tf_create(tf_float64, 2, 2);
  TensorBase *old_third_storage = third_owner.base_ptr();
  third_owner = alias;
  EXPECT_EQ(third_owner.base_ptr(), owner_storage);
  EXPECT_EQ(tf::tensor_nodes.find(old_third_storage), tf::tensor_nodes.end());
  EXPECT_EQ(tf::tensor_nodes.at(owner_storage), &owner);

  // Assigning an owner from its own alias keeps ownership and storage alive.
  owner = alias;
  EXPECT_EQ(owner.base_ptr(), owner_storage);
  EXPECT_EQ(tf::tensor_nodes.at(owner_storage), &owner);
  EXPECT_DOUBLE_EQ(owner.getData()[0], 1.0);
}

TEST_F(MathTest, WrapperRejectsStorageDtypeMismatchOnAllAdoptionPaths) {
  unsigned dims[2] = {2, 2};
  Tensor<std::float32_t> f32(2, dims, DataType::tf_float32);

  EXPECT_THROW(tf::tensor bad(DataType::tf_float64, &f32),
               std::invalid_argument);
  EXPECT_EQ(tf::tensor_nodes.find(&f32), tf::tensor_nodes.end());

  tf::tensor w;
  w.tf_create(tf_float64, 2, 2);
  TensorBase *original = w.base_ptr();
  ASSERT_NE(original, nullptr);
  ASSERT_EQ(tf::tensor_nodes.at(original), &w);

  EXPECT_THROW(w.assign_ptr(&f32), std::invalid_argument);
  EXPECT_THROW(w.setPtr(&f32), std::invalid_argument);
  EXPECT_EQ(w.base_ptr(), original);
  EXPECT_EQ(tf::tensor_nodes.at(original), &w);

  // Matching dtype is adopted and owned by the wrapper.
  auto *heap_f32 = new Tensor<std::float32_t>(2, dims, DataType::tf_float32);
  tf::tensor matched(DataType::tf_float32, heap_f32);
  EXPECT_EQ(matched.base_ptr(), heap_f32);
  EXPECT_EQ(tf::tensor_nodes.at(heap_f32), &matched);
  EXPECT_EQ(matched.getPtr(), nullptr);
  ASSERT_NE(matched.data<std::float32_t>(), nullptr);
}
