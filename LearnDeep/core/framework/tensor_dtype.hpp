#ifndef LEARNDEEP_CORE_FRAMEWORK_TENSOR_DTYPE_HPP
#define LEARNDEEP_CORE_FRAMEWORK_TENSOR_DTYPE_HPP

#include <core/framework/type.h>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>

namespace tf {
namespace dtype {

namespace names {
inline constexpr std::string_view tf_bfloat16 = "tf_bfloat16";
inline constexpr std::string_view tf_float16 = "tf_float16";
inline constexpr std::string_view tf_float32 = "tf_float32";
inline constexpr std::string_view tf_float64 = "tf_float64";
inline constexpr std::string_view tf_int8 = "tf_int8";
inline constexpr std::string_view tf_int16 = "tf_int16";
inline constexpr std::string_view tf_int32 = "tf_int32";
inline constexpr std::string_view tf_int64 = "tf_int64";
inline constexpr std::string_view tf_uint8 = "tf_uint8";
inline constexpr std::string_view tf_uint16 = "tf_uint16";
inline constexpr std::string_view tf_uint32 = "tf_uint32";
inline constexpr std::string_view tf_uint64 = "tf_uint64";
inline constexpr std::string_view tf_bool = "tf_bool";
} // namespace names

template <typename T> struct dtype_traits; // no default: unsupported types fail at compile time

template <typename T>
concept SupportedDType = requires {
  { dtype_traits<T>::name } -> std::convertible_to<std::string_view>;
  { dtype_traits<T>::data_type } -> std::convertible_to<DataType>;
};

template <> struct dtype_traits<std::float64_t> {
  using type = std::float64_t;
  static constexpr std::string_view name = names::tf_float64;
  static constexpr DataType data_type = DataType::tf_float64;
};

template <> struct dtype_traits<std::float32_t> {
  using type = std::float32_t;
  static constexpr std::string_view name = names::tf_float32;
  static constexpr DataType data_type = DataType::tf_float32;
};

template <> struct dtype_traits<std::float16_t> {
  using type = std::float16_t;
  static constexpr std::string_view name = names::tf_float16;
  static constexpr DataType data_type = DataType::tf_float16;
};

template <> struct dtype_traits<std::bfloat16_t> {
  using type = std::bfloat16_t;
  static constexpr std::string_view name = names::tf_bfloat16;
  static constexpr DataType data_type = DataType::tf_bfloat16;
};

template <> struct dtype_traits<std::int8_t> {
  using type = std::int8_t;
  static constexpr std::string_view name = names::tf_int8;
  static constexpr DataType data_type = DataType::tf_int8;
};

template <> struct dtype_traits<std::int16_t> {
  using type = std::int16_t;
  static constexpr std::string_view name = names::tf_int16;
  static constexpr DataType data_type = DataType::tf_int16;
};

template <> struct dtype_traits<std::int32_t> {
  using type = std::int32_t;
  static constexpr std::string_view name = names::tf_int32;
  static constexpr DataType data_type = DataType::tf_int32;
};

template <> struct dtype_traits<std::int64_t> {
  using type = std::int64_t;
  static constexpr std::string_view name = names::tf_int64;
  static constexpr DataType data_type = DataType::tf_int64;
};

template <> struct dtype_traits<std::uint8_t> {
  using type = std::uint8_t;
  static constexpr std::string_view name = names::tf_uint8;
  static constexpr DataType data_type = DataType::tf_uint8;
};

template <> struct dtype_traits<std::uint16_t> {
  using type = std::uint16_t;
  static constexpr std::string_view name = names::tf_uint16;
  static constexpr DataType data_type = DataType::tf_uint16;
};

template <> struct dtype_traits<std::uint32_t> {
  using type = std::uint32_t;
  static constexpr std::string_view name = names::tf_uint32;
  static constexpr DataType data_type = DataType::tf_uint32;
};

template <> struct dtype_traits<std::uint64_t> {
  using type = std::uint64_t;
  static constexpr std::string_view name = names::tf_uint64;
  static constexpr DataType data_type = DataType::tf_uint64;
};

template <> struct dtype_traits<bool> {
  using type = bool;
  static constexpr std::string_view name = names::tf_bool;
  static constexpr DataType data_type = DataType::tf_bool;
};

template <SupportedDType T>
constexpr std::string_view name_of() {
  return dtype_traits<T>::name;
}

template <SupportedDType T>
constexpr DataType data_type_of() {
  return dtype_traits<T>::data_type;
}

struct descriptor {
  std::string_view name;
  std::size_t size{0};
  std::size_t alignment{0};
  DataType data_type{DataType::tf_float64};
  bool floating{false};
  bool integral{false};
  bool signed_type{false};
  bool arithmetic{false};

  constexpr bool valid() const { return !name.empty() && size > 0 && alignment > 0; }
};

template <SupportedDType T>
constexpr descriptor descriptor_of() {
  constexpr bool floating = std::is_floating_point_v<T>;
  constexpr bool integral = std::is_integral_v<T>;
  constexpr bool signed_type =
      std::is_signed_v<T> || (std::is_integral_v<T> && !std::is_same_v<T, bool>);
  return descriptor{dtype_traits<T>::name, sizeof(T), alignof(T),
                    dtype_traits<T>::data_type, floating, integral,
                    signed_type, floating || integral};
}

constexpr const descriptor *descriptor_of(DataType dt) {
  switch (dt) {
  case DataType::tf_bfloat16: {
    static constexpr descriptor d = descriptor_of<std::bfloat16_t>();
    return &d;
  }
  case DataType::tf_float16: {
    static constexpr descriptor d = descriptor_of<std::float16_t>();
    return &d;
  }
  case DataType::tf_float32: {
    static constexpr descriptor d = descriptor_of<std::float32_t>();
    return &d;
  }
  case DataType::tf_float64: {
    static constexpr descriptor d = descriptor_of<std::float64_t>();
    return &d;
  }
  case DataType::tf_int8: {
    static constexpr descriptor d = descriptor_of<std::int8_t>();
    return &d;
  }
  case DataType::tf_int16: {
    static constexpr descriptor d = descriptor_of<std::int16_t>();
    return &d;
  }
  case DataType::tf_int32: {
    static constexpr descriptor d = descriptor_of<std::int32_t>();
    return &d;
  }
  case DataType::tf_int64: {
    static constexpr descriptor d = descriptor_of<std::int64_t>();
    return &d;
  }
  case DataType::tf_uint8: {
    static constexpr descriptor d = descriptor_of<std::uint8_t>();
    return &d;
  }
  case DataType::tf_uint16: {
    static constexpr descriptor d = descriptor_of<std::uint16_t>();
    return &d;
  }
  case DataType::tf_uint32: {
    static constexpr descriptor d = descriptor_of<std::uint32_t>();
    return &d;
  }
  case DataType::tf_uint64: {
    static constexpr descriptor d = descriptor_of<std::uint64_t>();
    return &d;
  }
  case DataType::tf_bool: {
    static constexpr descriptor d = descriptor_of<bool>();
    return &d;
  }
  case DataType::tf_custom:
    // Custom dtypes are identified by their registered string name;
    // the enum sentinel alone cannot identify a specific custom type.
    return nullptr;
  }
  return nullptr;
}

// --- User-defined dtype registration (KAN-44 phase 7) ---
inline const descriptor *descriptor_of(std::string_view name);

// A custom scalar must be default-constructible, copy-assignable, and
// streamable (for Tensor<T>::printData). Storage uses value-initialization
// and element-wise copy, so non-trivial types are safe. Random
// initialization is only defined for built-in numeric scalars.
namespace detail {

struct custom_dtype_entry {
  descriptor desc;
  const void *type_token;
};

inline std::unordered_map<std::string_view, custom_dtype_entry> &
custom_dtype_registry() {
  static std::unordered_map<std::string_view, custom_dtype_entry> registry;
  return registry;
}

inline std::mutex &custom_dtype_registry_mutex() {
  static std::mutex mutex;
  return mutex;
}

template <typename T> inline const void *type_token() {
  static const char token = 0;
  return &token;
}

} // namespace detail

// Returns true if a custom C++ scalar is registered under its declared name.
// Exact C++ type identity is checked via the per-type token, not just the
// shared tf_custom enum sentinel. Built-in dtypes are always valid.
template <SupportedDType T> inline bool is_registered_custom_dtype() {
  if constexpr (dtype_traits<T>::data_type != DataType::tf_custom) {
    return true;
  } else {
    const void *token = detail::type_token<T>();
    std::lock_guard lock(detail::custom_dtype_registry_mutex());
    const auto &registry = detail::custom_dtype_registry();
    for (const auto &[name, entry] : registry)
      if (entry.type_token == token)
        return name == dtype_traits<T>::name;
    return false;
  }
}

// Registers a user-defined scalar type under a stable string identifier.
// Idempotent for the same (type, name) pair across translation units;
// throws std::runtime_error on empty/built-in names or conflicting mappings.
template <SupportedDType T>
inline DataType register_custom_dtype(std::string_view name) {
  const void *token = detail::type_token<T>();
  std::lock_guard lock(detail::custom_dtype_registry_mutex());
  auto &registry = detail::custom_dtype_registry();
  for (const auto &[existing_name, entry] : registry) {
    if (entry.type_token == token) {
      if (existing_name != name)
        throw std::runtime_error("Custom C++ type already registered as '" +
                                 std::string(existing_name) + "'");
      return DataType::tf_custom; // idempotent across translation units
    }
  }
  if (name.empty() ||
      name == names::tf_bfloat16 || name == names::tf_float16 ||
      name == names::tf_float32 || name == names::tf_float64 ||
      name == names::tf_int8 || name == names::tf_int16 ||
      name == names::tf_int32 || name == names::tf_int64 ||
      name == names::tf_uint8 || name == names::tf_uint16 ||
      name == names::tf_uint32 || name == names::tf_uint64 ||
      name == names::tf_bool ||
      registry.contains(name))
    throw std::runtime_error("Custom dtype name '" + std::string(name) +
                             "' is empty or already registered");

  registry.emplace(name, detail::custom_dtype_entry{descriptor_of<T>(), token});
  return DataType::tf_custom;
}

inline const descriptor *descriptor_of(std::string_view name) {
  if (name == names::tf_bfloat16) return descriptor_of(DataType::tf_bfloat16);
  if (name == names::tf_float16) return descriptor_of(DataType::tf_float16);
  if (name == names::tf_float32) return descriptor_of(DataType::tf_float32);
  if (name == names::tf_float64) return descriptor_of(DataType::tf_float64);
  if (name == names::tf_int8) return descriptor_of(DataType::tf_int8);
  if (name == names::tf_int16) return descriptor_of(DataType::tf_int16);
  if (name == names::tf_int32) return descriptor_of(DataType::tf_int32);
  if (name == names::tf_int64) return descriptor_of(DataType::tf_int64);
  if (name == names::tf_uint8) return descriptor_of(DataType::tf_uint8);
  if (name == names::tf_uint16) return descriptor_of(DataType::tf_uint16);
  if (name == names::tf_uint32) return descriptor_of(DataType::tf_uint32);
  if (name == names::tf_uint64) return descriptor_of(DataType::tf_uint64);
  if (name == names::tf_bool) return descriptor_of(DataType::tf_bool);

  std::lock_guard lock(detail::custom_dtype_registry_mutex());
  const auto &registry = detail::custom_dtype_registry();
  auto it = registry.find(name);
  return it == registry.end() ? nullptr : &it->second.desc;
}

} // namespace dtype
} // namespace tf

#define TF_DTYPE_CONCAT_IMPL(a, b) a##b
#define TF_DTYPE_CONCAT(a, b) TF_DTYPE_CONCAT_IMPL(a, b)

// Invoke at global namespace scope. Registration is separate from kernel
// registration: a custom dtype supports only operations explicitly registered
// for it.
#define REGISTER_DTYPE(CppType, NameLiteral)                                   \
  namespace tf::dtype {                                                        \
  template <> struct dtype_traits<CppType> {                                  \
    using type = CppType;                                                      \
    static constexpr std::string_view name = (NameLiteral);                    \
    static constexpr DataType data_type = DataType::tf_custom;                 \
  };                                                                           \
  inline const bool TF_DTYPE_CONCAT(custom_dtype_registration_, __LINE__) =    \
      register_custom_dtype<CppType>(NameLiteral);                             \
  }

#endif // LEARNDEEP_CORE_FRAMEWORK_TENSOR_DTYPE_HPP
