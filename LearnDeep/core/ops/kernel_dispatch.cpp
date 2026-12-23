#include "kernel_dispatch.hpp"

#ifdef ENABLE_CUDA
#include <core/LAS/gpu_interface.cuh>
#endif

#include "kernelmanager.h"
#include <core/LAS/CPULibrary.h>
#include <core/LAS/avx2_micro_kernels.h>

#include <string>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace tf::dispatch {

device selected_device() {
  const KernelType kernel = get_global_kernel();
  switch (kernel) {
  case KernelType::GPU:
    return device::cuda;
  case KernelType::AUTO:
#ifdef ENABLE_CUDA
    return device::cuda;
#else
    return device::cpu;
#endif
  case KernelType::AVX2:
  case KernelType::AVX512:
  case KernelType::CPU_SCALAR:
  default:
    return device::cpu;
  }
}

namespace {

struct op_dtype_key {
  std::string_view operation;
  std::string_view dtype_name;

  bool operator==(const op_dtype_key &) const = default;
};

struct op_dtype_hash {
  std::size_t operator()(const op_dtype_key &k) const noexcept {
    return std::hash<std::string_view>{}(k.operation) ^
           (std::hash<std::string_view>{}(k.dtype_name) << 1);
  }
};

std::unordered_map<op_dtype_key, custom_binary_kernel_fn, op_dtype_hash> &
custom_binary_kernels() {
  static std::unordered_map<op_dtype_key, custom_binary_kernel_fn,
                            op_dtype_hash>
      registry;
  return registry;
}

std::mutex &custom_binary_kernels_mutex() {
  static std::mutex mutex;
  return mutex;
}

std::unordered_map<op_dtype_key, custom_unary_kernel_fn, op_dtype_hash> &
custom_unary_kernels() {
  static std::unordered_map<op_dtype_key, custom_unary_kernel_fn,
                            op_dtype_hash>
      registry;
  return registry;
}

std::mutex &custom_unary_kernels_mutex() {
  static std::mutex mutex;
  return mutex;
}

custom_binary_kernel_fn
find_custom_binary_kernel(std::string_view operation,
                          std::string_view dtype_name) {
  std::lock_guard lock(custom_binary_kernels_mutex());
  auto &registry = custom_binary_kernels();
  auto it = registry.find(op_dtype_key{operation, dtype_name});
  return it == registry.end() ? nullptr : it->second;
}

custom_unary_kernel_fn
find_custom_unary_kernel(std::string_view operation,
                         std::string_view dtype_name) {
  std::lock_guard lock(custom_unary_kernels_mutex());
  auto &registry = custom_unary_kernels();
  auto it = registry.find(op_dtype_key{operation, dtype_name});
  return it == registry.end() ? nullptr : it->second;
}

void append_custom_dtype_names(std::string_view operation,
                               std::vector<std::string_view> &out) {
  {
    std::lock_guard lock(custom_binary_kernels_mutex());
    for (const auto &[key, fn] : custom_binary_kernels()) {
      if (key.operation == operation)
        out.push_back(key.dtype_name);
    }
  }
  {
    std::lock_guard lock(custom_unary_kernels_mutex());
    for (const auto &[key, fn] : custom_unary_kernels()) {
      if (key.operation == operation)
        out.push_back(key.dtype_name);
    }
  }
}

// Custom dtypes carry their identity in the runtime descriptor (name),
// while the compact enum bridge is the tf_custom sentinel.
const tf::dtype::descriptor *operand_desc(const TensorBase *t) {
  if (t->getDataType() == DataType::tf_custom) {
    const auto &desc = t->dtypeDescriptor();
    return tf::dtype::descriptor_of(desc.name) ? &desc : nullptr;
  }
  return tf::dtype::descriptor_of(t->getDataType());
}

std::string dtype_label(DataType dt) {
  const auto *desc = tf::dtype::descriptor_of(dt);
  return desc ? std::string(desc->name) : std::string("unknown");
}

// Diagnostics are assembled only on failure so successful dispatch stays
// allocation-free (KAN-44 phase 9).
[[noreturn]] void dispatch_error(std::string_view operation, device dev,
                                 std::string_view reason) {
  throw std::runtime_error(std::string(operation) + std::string(reason) +
                           " [device=" + std::string(to_string(dev)) + "; " +
                           describe_available_implementations(operation) + "]");
}

[[noreturn]] void dispatch_error(const kernel_key &key,
                                 const std::string &reason) {
  throw std::runtime_error(reason + " [" + describe(key) + "; " +
                           describe_available_implementations(key.operation) +
                           "]");
}

template <typename Op>
kernel_key run_binary_typed(Op /*op_tag*/, const kernel_key &key,
                            TensorBase *lhs, TensorBase *rhs, TensorBase *out,
                            const binary_context &ctx) {
  if (!lhs->rawData() || !rhs->rawData() || !out->rawData())
    throw std::runtime_error(std::string(key.operation) + ": null storage data");

  switch (key.input_dtypes[0]) {
  case DataType::tf_float64: {
    std::float64_t *ptr[3] = {static_cast<std::float64_t *>(lhs->rawData()),
                              static_cast<std::float64_t *>(rhs->rawData()),
                              static_cast<std::float64_t *>(out->rawData())};
    kernels::binary_kernel<Op, std::float64_t>::run(ptr, ctx);
    break;
  }
  case DataType::tf_float32: {
    std::float32_t *ptr[3] = {static_cast<std::float32_t *>(lhs->rawData()),
                              static_cast<std::float32_t *>(rhs->rawData()),
                              static_cast<std::float32_t *>(out->rawData())};
    kernels::binary_kernel<Op, std::float32_t>::run(ptr, ctx);
    break;
  }
  case DataType::tf_int32: {
    std::int32_t *ptr[3] = {static_cast<std::int32_t *>(lhs->rawData()),
                            static_cast<std::int32_t *>(rhs->rawData()),
                            static_cast<std::int32_t *>(out->rawData())};
    kernels::binary_kernel<Op, std::int32_t>::run(ptr, ctx);
    break;
  }
  case DataType::tf_int64: {
    std::int64_t *ptr[3] = {static_cast<std::int64_t *>(lhs->rawData()),
                            static_cast<std::int64_t *>(rhs->rawData()),
                            static_cast<std::int64_t *>(out->rawData())};
    kernels::binary_kernel<Op, std::int64_t>::run(ptr, ctx);
    break;
  }
  default:
    dispatch_error(key, std::string(key.operation) + ": unsupported binary dtype '" +
                            dtype_label(key.input_dtypes[0]) + "'");
  }
  return key;
}

} // namespace

void kernels::binary_kernel<kernels::add_op, std::float64_t>::run(
    std::float64_t **ptr, const binary_context &ctx) {
  if (ctx.dev == device::cuda) {
#ifdef ENABLE_CUDA
    double *d_arr[3] = {reinterpret_cast<double *>(ptr[0]),
                        reinterpret_cast<double *>(ptr[1]),
                        reinterpret_cast<double *>(ptr[2])};
    gpu::gpu_mat_add_broadcast_f64(d_arr, ctx.nDimA, ctx.dimA, ctx.nDimB,
                                   ctx.dimB, ctx.isBroadCast);
#else
    throw std::runtime_error("GPU kernel requested but CUDA not enabled");
#endif
    return;
  }

  const KernelType kernel = get_global_kernel();
  switch (kernel) {
  case KernelType::GPU:
    throw std::runtime_error("GPU kernel requires cuda device in dispatch key");
  case KernelType::AVX2:
    if (__builtin_cpu_supports("avx2")) {
      avx2::avx2_add_broadcast_f64(ptr, ctx.nDimA, ctx.dimA, ctx.nDimB,
                                  ctx.dimB, ctx.isBroadCast);
    } else {
      throw std::runtime_error("AVX2 not supported on this CPU");
    }
    break;
  case KernelType::CPU_SCALAR:
    cpu::__madd_broadcast(ptr, ctx.nDimA, ctx.dimA, ctx.nDimB, ctx.dimB,
                         ctx.isBroadCast);
    break;
  case KernelType::AUTO:
  default:
    if (__builtin_cpu_supports("avx2")) {
      avx2::avx2_add_broadcast_f64(ptr, ctx.nDimA, ctx.dimA, ctx.nDimB,
                                  ctx.dimB, ctx.isBroadCast);
    } else {
      cpu::__madd_broadcast(ptr, ctx.nDimA, ctx.dimA, ctx.nDimB, ctx.dimB,
                           ctx.isBroadCast);
    }
    break;
  }
}

void kernels::binary_kernel<kernels::sub_op, std::float64_t>::run(
    std::float64_t **ptr, const binary_context &ctx) {
  if (ctx.dev == device::cuda) {
#ifdef ENABLE_CUDA
    double *d_arr[3] = {reinterpret_cast<double *>(ptr[0]),
                        reinterpret_cast<double *>(ptr[1]),
                        reinterpret_cast<double *>(ptr[2])};
    gpu::gpu_mat_sub_broadcast_f64(d_arr, ctx.nDimA, ctx.dimA, ctx.nDimB,
                                   ctx.dimB, ctx.isBroadCast);
#else
    throw std::runtime_error("GPU kernel requested but CUDA not enabled");
#endif
    return;
  }

  const KernelType kernel = get_global_kernel();
  switch (kernel) {
  case KernelType::GPU:
    throw std::runtime_error("GPU kernel requires cuda device in dispatch key");
  case KernelType::AVX2:
    if (__builtin_cpu_supports("avx2")) {
      avx2::avx2_sub_broadcast_f64(ptr, ctx.nDimA, ctx.dimA, ctx.nDimB,
                                  ctx.dimB, ctx.isBroadCast);
    } else {
      throw std::runtime_error("AVX2 not supported on this CPU");
    }
    break;
  case KernelType::CPU_SCALAR:
    cpu::__msub_broadcast(ptr, ctx.nDimA, ctx.dimA, ctx.nDimB, ctx.dimB,
                         ctx.isBroadCast);
    break;
  case KernelType::AUTO:
  default:
#ifdef ENABLE_CUDA
    cpu::__msub_broadcast(ptr, ctx.nDimA, ctx.dimA, ctx.nDimB, ctx.dimB,
                         ctx.isBroadCast);
#else
    if (__builtin_cpu_supports("avx2")) {
      avx2::avx2_sub_broadcast_f64(ptr, ctx.nDimA, ctx.dimA, ctx.nDimB,
                                  ctx.dimB, ctx.isBroadCast);
    } else {
      cpu::__msub_broadcast(ptr, ctx.nDimA, ctx.dimA, ctx.nDimB, ctx.dimB,
                           ctx.isBroadCast);
    }
#endif
    break;
  }
}

void kernels::binary_kernel<kernels::mul_op, std::float64_t>::run(
    std::float64_t **ptr, const binary_context &ctx) {
  if (ctx.dev == device::cuda) {
#ifdef ENABLE_CUDA
    double *d_arr[3] = {reinterpret_cast<double *>(ptr[0]),
                        reinterpret_cast<double *>(ptr[1]),
                        reinterpret_cast<double *>(ptr[2])};
    gpu::gpu_mat_hadamard_mul_broadcast_f64(d_arr, ctx.nDimA, ctx.dimA,
                                            ctx.nDimB, ctx.dimB,
                                            ctx.isBroadCast);
#else
    throw std::runtime_error("GPU kernel requested but CUDA not enabled");
#endif
    return;
  }

  const KernelType kernel = get_global_kernel();
  switch (kernel) {
  case KernelType::GPU:
    throw std::runtime_error("GPU kernel requires cuda device in dispatch key");
  case KernelType::AVX2:
    if (__builtin_cpu_supports("avx2")) {
      avx2::avx2_mul_broadcast_f64(ptr, ctx.nDimA, ctx.dimA, ctx.nDimB,
                                  ctx.dimB, ctx.isBroadCast);
    } else {
      throw std::runtime_error("AVX2 not supported on this CPU");
    }
    break;
  case KernelType::CPU_SCALAR:
    cpu::__mmul_broadcast(ptr, ctx.nDimA, ctx.dimA, ctx.nDimB, ctx.dimB,
                         ctx.isBroadCast);
    break;
  case KernelType::AUTO:
  default:
    if (__builtin_cpu_supports("avx2")) {
      avx2::avx2_mul_broadcast_f64(ptr, ctx.nDimA, ctx.dimA, ctx.nDimB,
                                  ctx.dimB, ctx.isBroadCast);
    } else {
      cpu::__mmul_broadcast(ptr, ctx.nDimA, ctx.dimA, ctx.nDimB, ctx.dimB,
                           ctx.isBroadCast);
    }
    break;
  }
}

void kernels::binary_kernel<kernels::div_op, std::float64_t>::run(
    std::float64_t **ptr, const binary_context &ctx) {
  if (ctx.dev == device::cuda) {
#ifdef ENABLE_CUDA
    double *d_arr[3] = {reinterpret_cast<double *>(ptr[0]),
                        reinterpret_cast<double *>(ptr[1]),
                        reinterpret_cast<double *>(ptr[2])};
    gpu::gpu_div_broadcast_f64(d_arr, ctx.nDimA, ctx.dimA, ctx.nDimB,
                               ctx.dimB, ctx.isBroadCast);
#else
    throw std::runtime_error("GPU kernel requested but CUDA not enabled");
#endif
    return;
  }

  const KernelType kernel = get_global_kernel();
  switch (kernel) {
  case KernelType::GPU:
    throw std::runtime_error("GPU kernel requires cuda device in dispatch key");
  case KernelType::AVX2:
    if (__builtin_cpu_supports("avx2")) {
      avx2::avx2_div_broadcast_f64(ptr, ctx.nDimA, ctx.dimA, ctx.nDimB,
                                  ctx.dimB, ctx.isBroadCast);
    } else {
      throw std::runtime_error("AVX2 not supported on this CPU");
    }
    break;
  case KernelType::CPU_SCALAR:
    cpu::__mdiv_broadcast(ptr, ctx.nDimA, ctx.dimA, ctx.nDimB, ctx.dimB,
                         ctx.isBroadCast);
    break;
  case KernelType::AUTO:
  default:
#ifdef ENABLE_CUDA
    {
      double *d_arr[3] = {reinterpret_cast<double *>(ptr[0]),
                          reinterpret_cast<double *>(ptr[1]),
                          reinterpret_cast<double *>(ptr[2])};
      gpu::gpu_div_broadcast_f64(d_arr, ctx.nDimA, ctx.dimA, ctx.nDimB,
                                 ctx.dimB, ctx.isBroadCast);
    }
#else
    if (__builtin_cpu_supports("avx2")) {
      avx2::avx2_div_broadcast_f64(ptr, ctx.nDimA, ctx.dimA, ctx.nDimB,
                                  ctx.dimB, ctx.isBroadCast);
    } else {
      cpu::__mdiv_broadcast(ptr, ctx.nDimA, ctx.dimA, ctx.nDimB, ctx.dimB,
                           ctx.isBroadCast);
    }
#endif
    break;
  }
}

void kernels::unary_kernel<kernels::relu_op, std::float64_t>::run(
    std::float64_t **ptr, const unary_context &ctx) {
  if (ctx.dev == device::cuda) {
#ifdef ENABLE_CUDA
    double *d_arr[2] = {reinterpret_cast<double *>(ptr[0]),
                        reinterpret_cast<double *>(ptr[1])};
    gpu::gpu_mat_relu_f64(d_arr, ctx.nDim, ctx.dims);
#else
    throw std::runtime_error("GPU kernel requested but CUDA not enabled");
#endif
    return;
  }

  const KernelType kernel = get_global_kernel();
  switch (kernel) {
  case KernelType::GPU:
    throw std::runtime_error("GPU kernel requires cuda device in dispatch key");
  case KernelType::AVX2:
    if (!__builtin_cpu_supports("avx2"))
      throw std::runtime_error("AVX2 not supported on this CPU");
    avx2::avx2_relu_f64(ptr, ctx.nDim, ctx.dims);
    break;
  case KernelType::CPU_SCALAR:
    cpu::__mrelu(ptr, ctx.nDim, ctx.dims);
    break;
  case KernelType::AUTO:
  default:
    if (__builtin_cpu_supports("avx2"))
      avx2::avx2_relu_f64(ptr, ctx.nDim, ctx.dims);
    else
      cpu::__mrelu(ptr, ctx.nDim, ctx.dims);
    break;
  }
}

void kernels::unary_kernel<kernels::greater_than_zero_op,
                           std::float64_t>::run(std::float64_t **ptr,
                                                const unary_context &ctx) {
  // No CUDA kernel for greater_than_zero yet; when CUDA is the selected
  // backend, execute the CPU implementation rather than failing dispatch.
  (void)ctx.dev;

  const KernelType kernel = get_global_kernel();
  switch (kernel) {
  case KernelType::GPU:
  case KernelType::CPU_SCALAR:
    cpu::__mgreaterthanzero(ptr, ctx.dims, ctx.nDim);
    break;
  case KernelType::AVX2:
    if (!__builtin_cpu_supports("avx2"))
      throw std::runtime_error("AVX2 not supported on this CPU");
    avx2::avx2_greater_than_zero_f64(ptr,
                                      const_cast<unsigned *>(ctx.dims),
                                      ctx.nDim);
    break;
  case KernelType::AUTO:
  default:
    if (__builtin_cpu_supports("avx2"))
      avx2::avx2_greater_than_zero_f64(ptr,
                                        const_cast<unsigned *>(ctx.dims),
                                        ctx.nDim);
    else
      cpu::__mgreaterthanzero(ptr, ctx.dims, ctx.nDim);
    break;
  }
}

bool supports_binary_op(std::string_view operation) {
  return operation == tf::ops::type::add || operation == tf::ops::type::sub ||
         operation == tf::ops::type::mul || operation == tf::ops::type::div;
}

kernel_key resolve_binary_key(std::string_view operation,
                              const TensorBase *lhs, const TensorBase *rhs,
                              const TensorBase *out, device dev) {
  if (!supports_binary_op(operation))
    dispatch_error(operation, dev, ": operation not registered in binary dispatch");
  if (!lhs || !rhs || !out)
    dispatch_error(operation, dev, ": null tensor operand");

  const auto *lhs_desc = operand_desc(lhs);
  const auto *rhs_desc = operand_desc(rhs);
  const auto *out_desc = operand_desc(out);
  if (!lhs_desc || !rhs_desc || !out_desc)
    dispatch_error(operation, dev, ": unknown dtype in tensor operands");

  if (lhs_desc->data_type != rhs_desc->data_type ||
      lhs_desc->data_type != out_desc->data_type ||
      lhs_desc->name != rhs_desc->name || lhs_desc->name != out_desc->name)
    dispatch_error(operation, dev,
                   ": dtype mismatch (" + std::string(lhs_desc->name) + ", " +
                       std::string(rhs_desc->name) + ", " +
                       std::string(out_desc->name) + ")");

  std::string_view implementation;
  switch (lhs_desc->data_type) {
  case DataType::tf_float64:
    implementation = kernels::add_kernel<std::float64_t>::implementation;
    break;
  case DataType::tf_float32:
  case DataType::tf_int32:
  case DataType::tf_int64:
    implementation = kernels::add_kernel<std::float32_t>::implementation;
    break;
  case DataType::tf_custom:
    if (!has_custom_binary_kernel(operation, lhs_desc->name))
      dispatch_error(operation, dev,
                     ": no kernel registered for custom dtype '" +
                         std::string(lhs_desc->name) + "'");
    implementation = "custom";
    break;
  default:
    dispatch_error(operation, dev,
                   ": unsupported binary dtype '" +
                       std::string(lhs_desc->name) + "'");
  }

  return kernel_key{operation,
                    {lhs_desc->data_type, rhs_desc->data_type},
                    out_desc->data_type,
                    dev,
                    implementation};
}

bool register_custom_binary_kernel(std::string_view operation,
                                   std::string_view dtype_name,
                                   custom_binary_kernel_fn fn) {
  if (!supports_binary_op(operation) || dtype_name.empty() || !fn)
    return false;
  const auto *desc = tf::dtype::descriptor_of(dtype_name);
  if (!desc || desc->data_type != DataType::tf_custom)
    return false;

  std::lock_guard lock(custom_binary_kernels_mutex());
  auto &registry = custom_binary_kernels();
  const op_dtype_key key{operation, dtype_name};
  auto it = registry.find(key);
  if (it != registry.end()) {
    if (it->second != fn)
      return false; // conflicting kernel registration rejected
    return true;    // idempotent
  }
  registry.emplace(key, fn);
  return true;
}

bool has_custom_binary_kernel(std::string_view operation,
                              std::string_view dtype_name) {
  return find_custom_binary_kernel(operation, dtype_name) != nullptr;
}

bool supports_unary_op(std::string_view operation) {
  return operation == tf::ops::type::relu ||
         operation == tf::ops::type::greater_than_zero;
}

tf::ops::dtype_contract dtype_constraints_for(std::string_view operation) {
  constexpr std::string_view f64 = tf::dtype::names::tf_float64;
  if (!supports_binary_op(operation) && !supports_unary_op(operation))
    return tf::ops::dtype_contract{operation, {f64}, {f64}};

  std::vector<std::string_view> dtypes{
      tf::dtype::names::tf_float64, tf::dtype::names::tf_float32,
      tf::dtype::names::tf_int32, tf::dtype::names::tf_int64};
  append_custom_dtype_names(operation, dtypes);

  // Built-in backward kernels are currently float64-only; a step function has
  // no backward kernel at all. Custom dtypes are never automatically
  // differentiable.
  std::vector<std::string_view> gradients;
  if (operation != tf::ops::type::greater_than_zero)
    gradients.push_back(f64);

  return tf::ops::dtype_contract{operation, std::move(dtypes),
                                 std::move(gradients)};
}

bool supports_dtype_for_op(std::string_view operation,
                           std::string_view dtype_name) {
  return dtype_constraints_for(operation).supports_dtype(dtype_name);
}

bool supports_gradient_dtype_for_op(std::string_view operation,
                                    std::string_view dtype_name) {
  return dtype_constraints_for(operation).supports_gradient_dtype(dtype_name);
}

std::string describe(const kernel_key &key) {
  std::string out = "operation=" + std::string(key.operation) +
                    " input_dtypes=[";
  for (std::size_t i = 0; i < key.input_dtypes.size(); ++i) {
    if (i)
      out += ", ";
    out += dtype_label(key.input_dtypes[i]);
  }
  out += "] output_dtype=" + dtype_label(key.output_dtype);
  out += " device=" + std::string(to_string(key.dev));
  out += " implementation=" + std::string(key.implementation);
  return out;
}

std::string describe_available_implementations(std::string_view operation) {
  const auto contract = dtype_constraints_for(operation);
  std::string out = "available_dtypes=[";
  for (std::size_t i = 0; i < contract.supported_dtypes.size(); ++i) {
    if (i)
      out += ", ";
    out += contract.supported_dtypes[i];
  }
  out += "] implementations=[";
  if (supports_binary_op(operation) || supports_unary_op(operation)) {
    out += "optimized_f64 (float64), generic (float32/int32/int64, cpu)";
    for (std::string_view dt : contract.supported_dtypes) {
      if (tf::dtype::descriptor_of(dt) &&
          tf::dtype::descriptor_of(dt)->data_type == DataType::tf_custom) {
        out += ", custom (" + std::string(dt) + ")";
        break;
      }
    }
  } else {
    out += "none (legacy float64-only op)";
  }
  out += "]";
  return out;
}

kernel_key resolve_unary_key(std::string_view operation,
                             const TensorBase *input, const TensorBase *out,
                             device dev) {
  if (!supports_unary_op(operation))
    dispatch_error(operation, dev, ": operation not registered in unary dispatch");
  if (!input || !out)
    dispatch_error(operation, dev, ": null tensor operand");

  const auto *in_desc = operand_desc(input);
  const auto *out_desc = operand_desc(out);
  if (!in_desc || !out_desc)
    dispatch_error(operation, dev, ": unknown dtype in tensor operands");
  if (in_desc->data_type != out_desc->data_type ||
      in_desc->name != out_desc->name)
    dispatch_error(operation, dev,
                   ": dtype mismatch (" + std::string(in_desc->name) + ", " +
                       std::string(out_desc->name) + ")");
  if (dev != device::cpu && dev != device::cuda)
    dispatch_error(operation, dev, ": unsupported unary device");

  std::string_view implementation;
  switch (in_desc->data_type) {
  case DataType::tf_float64:
    implementation = "optimized_f64";
    break;
  case DataType::tf_float32:
  case DataType::tf_int32:
  case DataType::tf_int64:
    implementation = "generic";
    break;
  case DataType::tf_custom:
    if (!has_custom_unary_kernel(operation, in_desc->name))
      dispatch_error(operation, dev,
                     ": no kernel registered for custom dtype '" +
                         std::string(in_desc->name) + "'");
    implementation = "custom";
    break;
  default:
    dispatch_error(operation, dev,
                   ": unsupported unary dtype '" +
                       std::string(in_desc->name) + "'");
  }

  return kernel_key{operation,
                    {in_desc->data_type},
                    out_desc->data_type,
                    dev,
                    implementation};
}

bool register_custom_unary_kernel(std::string_view operation,
                                  std::string_view dtype_name,
                                  custom_unary_kernel_fn fn) {
  if (!supports_unary_op(operation) || dtype_name.empty() || !fn)
    return false;
  const auto *desc = tf::dtype::descriptor_of(dtype_name);
  if (!desc || desc->data_type != DataType::tf_custom)
    return false;

  std::lock_guard lock(custom_unary_kernels_mutex());
  auto &registry = custom_unary_kernels();
  const op_dtype_key key{operation, dtype_name};
  auto it = registry.find(key);
  if (it != registry.end())
    return it->second == fn;
  registry.emplace(key, fn);
  return true;
}

bool has_custom_unary_kernel(std::string_view operation,
                             std::string_view dtype_name) {
  return find_custom_unary_kernel(operation, dtype_name) != nullptr;
}

template <typename Op>
kernel_key run_unary_typed(Op /*op_tag*/, const kernel_key &key,
                           TensorBase *input, TensorBase *out,
                           const unary_context &ctx) {
  if (!input->rawData() || !out->rawData())
    throw std::runtime_error(std::string(key.operation) + ": null storage data");

  switch (key.input_dtypes[0]) {
  case DataType::tf_float64: {
    std::float64_t *ptr[2] = {static_cast<std::float64_t *>(input->rawData()),
                              static_cast<std::float64_t *>(out->rawData())};
    kernels::unary_kernel<Op, std::float64_t>::run(ptr, ctx);
    break;
  }
  case DataType::tf_float32: {
    std::float32_t *ptr[2] = {static_cast<std::float32_t *>(input->rawData()),
                              static_cast<std::float32_t *>(out->rawData())};
    kernels::unary_kernel<Op, std::float32_t>::run(ptr, ctx);
    break;
  }
  case DataType::tf_int32: {
    std::int32_t *ptr[2] = {static_cast<std::int32_t *>(input->rawData()),
                            static_cast<std::int32_t *>(out->rawData())};
    kernels::unary_kernel<Op, std::int32_t>::run(ptr, ctx);
    break;
  }
  case DataType::tf_int64: {
    std::int64_t *ptr[2] = {static_cast<std::int64_t *>(input->rawData()),
                            static_cast<std::int64_t *>(out->rawData())};
    kernels::unary_kernel<Op, std::int64_t>::run(ptr, ctx);
    break;
  }
  default:
    dispatch_error(key, std::string(key.operation) + ": unsupported unary dtype");
  }
  return key;
}

kernel_key run_unary(std::string_view operation, TensorBase *input,
                     TensorBase *out, const unary_context &ctx) {
  const kernel_key key = resolve_unary_key(operation, input, out, ctx.dev);
  if (key.input_dtypes[0] == DataType::tf_custom) {
    const auto fn =
        find_custom_unary_kernel(operation, input->dtypeDescriptor().name);
    if (!fn)
      throw std::runtime_error(std::string(operation) +
                               ": no kernel registered for custom dtype '" +
                               std::string(input->dtypeDescriptor().name) + "'");
    fn(input, out, ctx);
    return key;
  }
  if (operation == tf::ops::type::relu)
    return run_unary_typed(kernels::relu_op{}, key, input, out, ctx);
  return run_unary_typed(kernels::greater_than_zero_op{}, key, input, out, ctx);
}

kernel_key run_binary(std::string_view operation, TensorBase *lhs,
                      TensorBase *rhs, TensorBase *out,
                      const binary_context &ctx) {
  const kernel_key key = resolve_binary_key(operation, lhs, rhs, out, ctx.dev);
  if (key.input_dtypes[0] == DataType::tf_custom) {
    const auto fn =
        find_custom_binary_kernel(operation, lhs->dtypeDescriptor().name);
    if (!fn)
      throw std::runtime_error(std::string(operation) +
                               ": no kernel registered for custom dtype '" +
                               std::string(lhs->dtypeDescriptor().name) + "'");
    if (!lhs->rawData() || !rhs->rawData() || !out->rawData())
      throw std::runtime_error(std::string(operation) + ": null storage data");
    fn(lhs, rhs, out, ctx);
    return key;
  }
  if (operation == tf::ops::type::add)
    return run_binary_typed(kernels::add_op{}, key, lhs, rhs, out, ctx);
  if (operation == tf::ops::type::sub)
    return run_binary_typed(kernels::sub_op{}, key, lhs, rhs, out, ctx);
  if (operation == tf::ops::type::mul)
    return run_binary_typed(kernels::mul_op{}, key, lhs, rhs, out, ctx);
  return run_binary_typed(kernels::div_op{}, key, lhs, rhs, out, ctx);
}

} // namespace tf::dispatch
