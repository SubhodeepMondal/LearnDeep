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

TEST(DTypeTest, RuntimeStorageFactoryCreatesFloat64AndRejectsUnsupported) {
  unsigned dims[2] = {2, 2};
  auto t = make_tensor_storage(DataType::tf_float64, 2, dims);
  ASSERT_NE(t, nullptr);
  EXPECT_EQ(t->getDataType(), DataType::tf_float64);
  EXPECT_EQ(t->getNoOfElem(), 4u);
  EXPECT_EQ(t->dtypeDescriptor().name, "tf_float64");
  EXPECT_NE(dynamic_cast<Tensor<std::float64_t> *>(t.get()), nullptr);

  auto i32 = make_tensor_storage(DataType::tf_int32, 2, dims);
  EXPECT_EQ(i32, nullptr);
}


static_assert(tf::dtype::SupportedDType<std::float64_t>);
static_assert(tf::dtype::SupportedDType<std::int8_t>);
static_assert(!tf::dtype::SupportedDType<std::string>);
