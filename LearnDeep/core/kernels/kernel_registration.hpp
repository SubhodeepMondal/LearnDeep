#ifndef LEARNDEEP_CORE_KERNELS_KERNEL_REGISTRATION_HPP
#define LEARNDEEP_CORE_KERNELS_KERNEL_REGISTRATION_HPP

#include <api/kernel_api.h>
#include <core/kernels/kernel_signatures.hpp>

#include <cstddef>
#include <functional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace tf::kernel {

class registration_error : public kernel_error {
public:
  using kernel_error::kernel_error;
};

class duplicate_registration_error : public registration_error {
public:
  using registration_error::registration_error;
};

class kernel_invocation_error : public kernel_error {
public:
  using kernel_error::kernel_error;
};

// Common type-erased invocation contract. The Manager stores this callable in
// a registered record; the Dispatcher invokes it without knowing the concrete
// microkernel function signature.
using kernel_invoker = std::function<kernel_result(const kernel_arguments &)>;

namespace detail {

template <typename T> const T &extract_argument(const kernel_arguments &args,
                                                std::size_t index) {
  const std::any *value = nullptr;
  try {
    value = &args.raw(index);
  } catch (const std::out_of_range &) {
    throw kernel_invocation_error("kernel argument index out of range: " +
                                  std::to_string(index));
  }
  const T *typed = std::any_cast<T>(value);
  if (!typed) {
    throw kernel_invocation_error("kernel argument type mismatch at index " +
                                  std::to_string(index));
  }
  return *typed;
}

template <typename Fn, typename... Args, std::size_t... I>
kernel_result invoke_adapted(Fn fn, const kernel_arguments &args,
                             std::index_sequence<I...>) {
  using result_type = std::invoke_result_t<Fn, Args...>;
  if constexpr (std::is_void_v<result_type>) {
    fn(extract_argument<std::remove_cvref_t<Args>>(args, I)...);
    return kernel_result{};
  } else {
    return kernel_result(
        fn(extract_argument<std::remove_cvref_t<Args>>(args, I)...));
  }
}

} // namespace detail

// Bind a typed free function (including an explicit template instantiation
// such as &kernel<float>) to the type-erased invocation contract.
// Parameters must be by-value or const-reference; mutable references are not
// supported by the const kernel_arguments boundary.
template <typename... Args, typename Result>
kernel_invoker make_kernel_adapter(Result (*fn)(Args...)) {
  if (!fn)
    throw registration_error("cannot adapt a null kernel function");
  return [fn](const kernel_arguments &args) -> kernel_result {
    if (args.size() != sizeof...(Args)) {
      throw kernel_invocation_error("kernel argument count mismatch: expected " +
                                    std::to_string(sizeof...(Args)) + ", got " +
                                    std::to_string(args.size()));
    }
    return detail::invoke_adapted<Result (*)(Args...), Args...>(
        fn, args, std::index_sequence_for<Args...>{});
  };
}

// Validation and forwarding to the Kernel Manager; implemented in
// kernel_registration.cpp.
void register_kernel(const kernel_signature &signature, kernel_invoker invoker);

// Convenience overload for registering a typed free function directly.
template <typename... Args, typename Result>
void register_kernel(const kernel_signature &signature, Result (*fn)(Args...)) {
  register_kernel(signature, make_kernel_adapter(fn));
}

// Registration lifecycle helper: a static object in a microkernel translation
// unit registers its adapted callable on library load. The Kernel Manager is a
// function-local singleton, so initialization order between translation units
// does not matter. Because core is a shared library with an explicit source
// list, no linker --whole-archive flags are needed.
struct kernel_registrar {
  kernel_registrar(const kernel_signature &signature, kernel_invoker invoker) {
    register_kernel(signature, std::move(invoker));
  }

  template <typename... Args, typename Result>
  kernel_registrar(const kernel_signature &signature, Result (*fn)(Args...))
      : kernel_registrar(signature, make_kernel_adapter(fn)) {}
};

} // namespace tf::kernel

#endif // LEARNDEEP_CORE_KERNELS_KERNEL_REGISTRATION_HPP
