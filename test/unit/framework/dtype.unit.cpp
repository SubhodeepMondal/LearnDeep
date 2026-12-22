#include <core/framework/tensor_dtype.hpp>
#include <core/framework/NDynamicArray.h>

#include <gtest/gtest.h>

#include <type_traits>

TEST(DTypeTest, BuiltInTraitsMapToExpectedNamesAndEnums) {
  EXPECT_EQ(tf::dtype::dtype_traits<std::float64_t>::name, "tf_float64");
  EXPECT_EQ(tf::dtype::dtype_traits<std::float64_t>::data_type,
            DataType::tf_float64);

  EXPECT_EQ(tf::dtype::dtype_traits<std::float32_t>::name, "tf_float32");
  EXPECT_EQ(tf::dtype::dtype_traits<std::float32_t>::data_type,
            DataType::tf_float32);

  EXPECT_EQ(tf::dtype::dtype_traits<std::int32_t>::name, "tf_int32");
  EXPECT_EQ(tf::dtype::dtype_traits<std::int32_t>::data_type,
            DataType::tf_int32);

  EXPECT_EQ(tf::dtype::dtype_traits<bool>::name, "tf_bool");
  EXPECT_EQ(tf::dtype::dtype_traits<bool>::data_type, DataType::tf_bool);
}

TEST(DTypeTest, DescriptorOfTypeMatchesSizeAndAlignment) {
  constexpr auto d = tf::dtype::descriptor_of<std::float64_t>();
  EXPECT_EQ(d.name, "tf_float64");
  EXPECT_EQ(d.size, sizeof(std::float64_t));
  EXPECT_EQ(d.alignment, alignof(std::float64_t));
  EXPECT_EQ(d.data_type, DataType::tf_float64);
  EXPECT_TRUE(d.valid());
}

TEST(DTypeTest, DescriptorLookupByEnumAndName) {
  const auto *by_enum = tf::dtype::descriptor_of(DataType::tf_float64);
  ASSERT_NE(by_enum, nullptr);
  EXPECT_EQ(by_enum->name, "tf_float64");
  EXPECT_EQ(by_enum->size, sizeof(double));

  const auto *by_name = tf::dtype::descriptor_of("tf_float64");
  ASSERT_NE(by_name, nullptr);
  EXPECT_EQ(by_name->data_type, DataType::tf_float64);

  EXPECT_EQ(tf::dtype::descriptor_of("not_a_dtype"), nullptr);
}

TEST(DTypeTest, NameAndDataTypeHelpers) {
  EXPECT_EQ(tf::dtype::name_of<std::float64_t>(), "tf_float64");
  EXPECT_EQ(tf::dtype::data_type_of<std::float64_t>(), DataType::tf_float64);
}

TEST(DTypeTest, TensorBaseExposesRuntimeDescriptor) {
  unsigned dims[2] = {2, 3};
  Tensor<std::float64_t> t(2, dims, DataType::tf_float64);
  TensorBase *base = &t;
  EXPECT_EQ(base->getDataType(), DataType::tf_float64);
  EXPECT_EQ(base->getNoOfDimensions(), 2u);
  EXPECT_EQ(base->getNoOfElem(), 6u);
  EXPECT_EQ(base->dtypeDescriptor().name, "tf_float64");
  EXPECT_EQ(base->dtypeDescriptor().size, sizeof(double));
  EXPECT_NE(base->rawData(), nullptr);
}

TEST(DTypeTest, TypedDataAsChecksRuntimeDType) {
  unsigned dims[1] = {2};
  Tensor<std::float64_t> t(1, dims, DataType::tf_float64);
  std::float64_t vals[2] = {1.0, 2.0};
  t.initData(vals);

  EXPECT_NE(t.dataAs<std::float64_t>(), nullptr);
  EXPECT_EQ(t.dataAs<std::float32_t>(), nullptr);
  EXPECT_DOUBLE_EQ(t.dataAs<std::float64_t>()[1], 2.0);
}

TEST(DTypeTest, RuntimeStorageFactoryCreatesSupportedBuiltIns) {
  unsigned dims[2] = {2, 2};
  auto t = make_tensor_storage(DataType::tf_float64, 2, dims);
  ASSERT_NE(t, nullptr);
  EXPECT_EQ(t->getDataType(), DataType::tf_float64);
  EXPECT_EQ(t->getNoOfElem(), 4u);
  EXPECT_EQ(t->dtypeDescriptor().name, "tf_float64");
  EXPECT_NE(dynamic_cast<Tensor<std::float64_t> *>(t.get()), nullptr);

  auto f32 = make_tensor_storage(DataType::tf_float32, 2, dims);
  ASSERT_NE(f32, nullptr);
  EXPECT_EQ(f32->dtypeDescriptor().name, "tf_float32");
  EXPECT_EQ(f32->dtypeDescriptor().size, sizeof(std::float32_t));
  EXPECT_NE(dynamic_cast<Tensor<std::float32_t> *>(f32.get()), nullptr);

  auto i32 = make_tensor_storage(DataType::tf_int32, 2, dims);
  ASSERT_NE(i32, nullptr);
  EXPECT_EQ(i32->dtypeDescriptor().name, "tf_int32");
  EXPECT_EQ(i32->dtypeDescriptor().size, sizeof(std::int32_t));
  EXPECT_NE(dynamic_cast<Tensor<std::int32_t> *>(i32.get()), nullptr);

  auto i64 = make_tensor_storage(DataType::tf_int64, 2, dims);
  ASSERT_NE(i64, nullptr);
  EXPECT_EQ(i64->dtypeDescriptor().name, "tf_int64");
  EXPECT_NE(dynamic_cast<Tensor<std::int64_t> *>(i64.get()), nullptr);

  EXPECT_EQ(make_tensor_storage(DataType::tf_bool, 2, dims), nullptr);
  EXPECT_EQ(make_tensor_storage(static_cast<DataType>(999), 2, dims), nullptr);
}

TEST(DTypeTest, TypedStorageCopyMoveAndCheckedAccess) {
  unsigned dims[2] = {2, 2};
  Tensor<std::float32_t> a(2, dims, DataType::tf_float32);
  std::float32_t vals[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  a.initData(vals);

  EXPECT_FLOAT_EQ(a.dataAs<std::float32_t>()[3], 4.0f);
  EXPECT_EQ(a.dataAs<std::float64_t>(), nullptr);
  EXPECT_EQ(a.dataAs<std::int32_t>(), nullptr);

  Tensor<std::float32_t> copy(a);
  EXPECT_EQ(copy.getDataType(), DataType::tf_float32);
  EXPECT_FLOAT_EQ(copy.dataAs<std::float32_t>()[2], 3.0f);
  copy.dataAs<std::float32_t>()[0] = 9.0f;
  EXPECT_FLOAT_EQ(a.dataAs<std::float32_t>()[0], 1.0f);

  Tensor<std::float32_t> moved(std::move(copy));
  EXPECT_EQ(moved.getDataType(), DataType::tf_float32);
  EXPECT_FLOAT_EQ(moved.dataAs<std::float32_t>()[0], 9.0f);
  EXPECT_EQ(copy.getDataType(), tf::dtype::data_type_of<std::float32_t>());
}


static_assert(tf::dtype::SupportedDType<std::float64_t>);
static_assert(tf::dtype::SupportedDType<std::int8_t>);
static_assert(!tf::dtype::SupportedDType<std::string>);
