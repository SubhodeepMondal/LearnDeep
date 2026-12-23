#include <core/framework/tensor_dtype.hpp>
#include <core/framework/NDynamicArray.h>

#include <gtest/gtest.h>

#include <ostream>
#include <stdexcept>
#include <type_traits>

namespace {

struct MyScalar {
  double value{0.0};
  MyScalar() = default;
  explicit MyScalar(double v) : value(v) {}
  bool operator==(const MyScalar &) const = default;
};

std::ostream &operator<<(std::ostream &os, const MyScalar &s) {
  return os << s.value;
}

struct UnregisteredScalar {
  double value{0.0};
};

std::ostream &operator<<(std::ostream &os, const UnregisteredScalar &s) {
  return os << s.value;
}

} // namespace

// Declared as a custom dtype, but intentionally never passed to REGISTER_DTYPE.
template <> struct tf::dtype::dtype_traits<UnregisteredScalar> {
  using type = UnregisteredScalar;
  static constexpr std::string_view name = "unregistered_scalar";
  static constexpr DataType data_type = DataType::tf_custom;
};

REGISTER_DTYPE(MyScalar, "my_scalar");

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
  EXPECT_TRUE(d.floating);
  EXPECT_TRUE(d.arithmetic);
  EXPECT_TRUE(d.signed_type);
  EXPECT_FALSE(d.integral);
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
  ASSERT_NE(base->getStrides(), nullptr);
  EXPECT_EQ(base->getStrides()[0], 1u);
  EXPECT_EQ(base->getStrides()[1], 2u);
  EXPECT_EQ(base->getDevice(), TensorBase::storage_device::cpu);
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


TEST(DTypeTest, CustomDTypeRegistrationAndLookup) {
  EXPECT_EQ(tf::dtype::dtype_traits<MyScalar>::name, "my_scalar");
  EXPECT_EQ(tf::dtype::data_type_of<MyScalar>(), DataType::tf_custom);

  const auto *desc = tf::dtype::descriptor_of("my_scalar");
  ASSERT_NE(desc, nullptr);
  EXPECT_EQ(desc->name, "my_scalar");
  EXPECT_EQ(desc->size, sizeof(MyScalar));
  EXPECT_EQ(desc->alignment, alignof(MyScalar));
  EXPECT_EQ(desc->data_type, DataType::tf_custom);
  EXPECT_TRUE(desc->valid());

  // Enum sentinel alone cannot distinguish custom types.
  EXPECT_EQ(tf::dtype::descriptor_of(DataType::tf_custom), nullptr);
  EXPECT_EQ(tf::dtype::descriptor_of("not_registered"), nullptr);
}

TEST(DTypeTest, CustomDTypeRejectsConflictsAndBuiltInNames) {
  EXPECT_THROW(tf::dtype::register_custom_dtype<MyScalar>(""),
               std::runtime_error);
  EXPECT_THROW(tf::dtype::register_custom_dtype<MyScalar>("tf_float64"),
               std::runtime_error);
  EXPECT_THROW(tf::dtype::register_custom_dtype<MyScalar>("other_name"),
               std::runtime_error);
  EXPECT_THROW(tf::dtype::register_custom_dtype<std::float64_t>("my_scalar"),
               std::runtime_error);
  // Idempotent for the same (type, name) pair.
  EXPECT_EQ(tf::dtype::register_custom_dtype<MyScalar>("my_scalar"),
            DataType::tf_custom);
}

TEST(DTypeTest, CustomTypedStorageLifecycleAndCheckedAccess) {
  unsigned dims[2] = {2, 2};
  Tensor<MyScalar> a(2, dims, DataType::tf_custom);
  ASSERT_NE(a.getData(), nullptr);
  EXPECT_DOUBLE_EQ(a.getData()[0].value, 0.0); // value-initialized

  MyScalar vals[4] = {MyScalar{1}, MyScalar{2}, MyScalar{3}, MyScalar{4}};
  a.initData(vals);
  EXPECT_DOUBLE_EQ(a.dataAs<MyScalar>()[3].value, 4.0);
  EXPECT_EQ(a.dataAs<std::float64_t>(), nullptr);

  Tensor<MyScalar> copy(a);
  EXPECT_EQ(copy.getDataType(), DataType::tf_custom);
  EXPECT_EQ(copy.dtypeDescriptor().name, "my_scalar");
  EXPECT_DOUBLE_EQ(copy.dataAs<MyScalar>()[2].value, 3.0);
  copy.dataAs<MyScalar>()[0] = MyScalar{9};
  EXPECT_DOUBLE_EQ(a.dataAs<MyScalar>()[0].value, 1.0);

  Tensor<MyScalar> moved(std::move(copy));
  EXPECT_EQ(moved.getDataType(), DataType::tf_custom);
  EXPECT_DOUBLE_EQ(moved.dataAs<MyScalar>()[0].value, 9.0);

  TensorBase *base = &moved;
  EXPECT_EQ(base->getDataType(), DataType::tf_custom);
  EXPECT_EQ(base->dtypeDescriptor().name, "my_scalar");
  moved.initRandData(-1.0, 1.0); // safe default fill for custom scalars
  EXPECT_DOUBLE_EQ(moved.getData()[0].value, 0.0);
}

TEST(DTypeTest, StorageRejectsMismatchedRuntimeDTypeAndUnregisteredCustomType) {
  unsigned dims[2] = {2, 2};
  EXPECT_THROW((Tensor<std::float64_t>(2, dims, DataType::tf_float32)),
               std::invalid_argument);
  EXPECT_THROW((Tensor<std::float64_t>(2, dims, DataType::tf_int64)),
               std::invalid_argument);
  EXPECT_THROW((Tensor<std::float64_t>(2, dims, DataType::tf_custom)),
               std::invalid_argument);
  EXPECT_THROW((Tensor<std::float32_t>(2, dims, DataType::tf_float64, true)),
               std::invalid_argument);

  // tf_custom is a sentinel; exact C++ type identity must also be registered.
  EXPECT_TRUE(tf::dtype::is_registered_custom_dtype<MyScalar>());
  EXPECT_FALSE(tf::dtype::is_registered_custom_dtype<UnregisteredScalar>());
  EXPECT_THROW((Tensor<UnregisteredScalar>(2, dims, DataType::tf_custom)),
               std::runtime_error);

  Tensor<MyScalar> registered(2, dims, DataType::tf_custom);
  EXPECT_EQ(registered.dtypeDescriptor().name, "my_scalar");
  EXPECT_EQ(registered.getDataType(), DataType::tf_custom);
}

TEST(DTypeTest, TypeErasedHelpersRejectDtypeMismatch) {
  unsigned dims[2] = {2, 2};
  Tensor<std::float32_t> f32(2, dims, DataType::tf_float32);
  Tensor<std::float64_t> f64(2, dims, DataType::tf_float64);
  TensorBase *f32_base = &f32;
  TensorBase *f64_base = &f64;

  EXPECT_EQ(f32_base->dataAs<std::float64_t>(), nullptr);
  ASSERT_NE(f32_base->dataAs<std::float32_t>(), nullptr);
  ASSERT_NE(f64_base->dataAs<std::float64_t>(), nullptr);
  EXPECT_THROW(f64_base->copyFrom(f32_base), std::runtime_error);
  // Built-in arithmetic storage supports type-erased scalar fill; custom
  // non-arithmetic scalars are rejected explicitly.
  f64_base->initDataScalar(2.5);
  for (unsigned i = 0; i < f64.getNoOfElem(); ++i)
    EXPECT_DOUBLE_EQ(f64.getData()[i], 2.5);
  Tensor<MyScalar> custom(2, dims, DataType::tf_custom);
  TensorBase *custom_base = &custom;
  EXPECT_THROW(custom_base->initDataScalar(1.0), std::runtime_error);
  EXPECT_THROW(f64_base->copyFrom(custom_base), std::runtime_error);
}

static_assert(tf::dtype::SupportedDType<std::float64_t>);
static_assert(tf::dtype::SupportedDType<std::int8_t>);
static_assert(!tf::dtype::SupportedDType<std::string>);
