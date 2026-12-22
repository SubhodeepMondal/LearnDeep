#include "kernel_dispatch.hpp"

#ifdef ENABLE_CUDA
#include <core/LAS/gpu_interface.cuh>
#endif

#include "kernelmanager.h"
#include <core/LAS/CPULibrary.h>
#include <core/LAS/avx2_micro_kernels.h>

#include <string>

namespace tf::dispatch {
namespace {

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

bool supports_binary_op(std::string_view operation) {
  return operation == tf::ops::type::add || operation == tf::ops::type::sub ||
         operation == tf::ops::type::mul;
}

kernel_key resolve_binary_key(std::string_view operation,
                              const TensorBase *lhs, const TensorBase *rhs,
                              const TensorBase *out, device dev) {
  const std::string op(operation);
  if (!supports_binary_op(operation))
    throw std::runtime_error(op + ": operation not registered in binary dispatch");
  if (!lhs || !rhs || !out)
    throw std::runtime_error(op + ": null tensor operand");

  const auto *lhs_desc = tf::dtype::descriptor_of(lhs->getDataType());
  const auto *rhs_desc = tf::dtype::descriptor_of(rhs->getDataType());
  const auto *out_desc = tf::dtype::descriptor_of(out->getDataType());
  if (!lhs_desc || !rhs_desc || !out_desc)
    throw std::runtime_error(op + ": unknown dtype in tensor operands");

  if (lhs_desc->data_type != rhs_desc->data_type ||
      lhs_desc->data_type != out_desc->data_type)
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

kernel_key run_binary(std::string_view operation, TensorBase *lhs,
                      TensorBase *rhs, TensorBase *out,
                      const binary_context &ctx) {
  const kernel_key key = resolve_binary_key(operation, lhs, rhs, out, ctx.dev);
  if (operation == tf::ops::type::add)
    return run_binary_typed(kernels::add_op{}, key, lhs, rhs, out, ctx);
  if (operation == tf::ops::type::sub)
    return run_binary_typed(kernels::sub_op{}, key, lhs, rhs, out, ctx);
  return run_binary_typed(kernels::mul_op{}, key, lhs, rhs, out, ctx);
}

} // namespace tf::dispatch
