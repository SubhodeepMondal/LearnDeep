#include "kernel_dispatch.hpp"

#ifdef ENABLE_CUDA
#include <core/LAS/gpu_interface.cuh>
#endif

#include "kernelmanager.h"
#include <core/LAS/CPULibrary.h>
#include <core/LAS/avx2_micro_kernels.h>

#include <string>
#include <unordered_map>
#include <utility>

namespace tf::dispatch {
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

const custom_binary_kernel_fn *
find_custom_binary_kernel(std::string_view operation,
                          std::string_view dtype_name) {
  auto &registry = custom_binary_kernels();
  auto it = registry.find(op_dtype_key{operation, dtype_name});
  return it == registry.end() ? nullptr : &it->second;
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
    throw std::runtime_error(std::string(key.operation) +
                             ": unsupported binary dtype '" +
                             std::string(tf::dtype::descriptor_of(
                                             key.input_dtypes[0])
                                             ->name) +
                             "'");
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

bool supports_binary_op(std::string_view operation) {
  return operation == tf::ops::type::add || operation == tf::ops::type::sub ||
         operation == tf::ops::type::mul || operation == tf::ops::type::div;
}

kernel_key resolve_binary_key(std::string_view operation,
                              const TensorBase *lhs, const TensorBase *rhs,
                              const TensorBase *out, device dev) {
  const std::string op(operation);
  if (!supports_binary_op(operation))
    throw std::runtime_error(op + ": operation not registered in binary dispatch");
  if (!lhs || !rhs || !out)
    throw std::runtime_error(op + ": null tensor operand");

  // Custom dtypes carry their identity in the runtime descriptor (name),
  // while the compact enum bridge is the tf_custom sentinel.
  auto operand_desc = [](const TensorBase *t) -> const tf::dtype::descriptor * {
    if (t->getDataType() == DataType::tf_custom) {
      const auto &desc = t->dtypeDescriptor();
      return tf::dtype::descriptor_of(desc.name) ? &desc : nullptr;
    }
    return tf::dtype::descriptor_of(t->getDataType());
  };
  const auto *lhs_desc = operand_desc(lhs);
  const auto *rhs_desc = operand_desc(rhs);
  const auto *out_desc = operand_desc(out);
  if (!lhs_desc || !rhs_desc || !out_desc)
    throw std::runtime_error(op + ": unknown dtype in tensor operands");

  if (lhs_desc->data_type != rhs_desc->data_type ||
      lhs_desc->data_type != out_desc->data_type ||
      lhs_desc->name != rhs_desc->name || lhs_desc->name != out_desc->name)
    throw std::runtime_error(op + ": dtype mismatch (" +
                             std::string(lhs_desc->name) + ", " +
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
      throw std::runtime_error(op + ": no kernel registered for custom dtype '" +
                               std::string(lhs_desc->name) + "'");
    implementation = "custom";
    break;
  default:
    throw std::runtime_error(op + ": unsupported binary dtype '" +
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

kernel_key run_binary(std::string_view operation, TensorBase *lhs,
                      TensorBase *rhs, TensorBase *out,
                      const binary_context &ctx) {
  const kernel_key key = resolve_binary_key(operation, lhs, rhs, out, ctx.dev);
  if (key.input_dtypes[0] == DataType::tf_custom) {
    const auto *fn = find_custom_binary_kernel(operation,
                                               lhs->dtypeDescriptor().name);
    if (!fn)
      throw std::runtime_error(std::string(operation) +
                               ": no kernel registered for custom dtype '" +
                               std::string(lhs->dtypeDescriptor().name) + "'");
    if (!lhs->rawData() || !rhs->rawData() || !out->rawData())
      throw std::runtime_error(std::string(operation) + ": null storage data");
    (*fn)(lhs, rhs, out, ctx);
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
