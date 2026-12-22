#include "kernel_dispatch.hpp"

#ifdef ENABLE_CUDA
#include <core/LAS/gpu_interface.cuh>
#endif

#include "kernelmanager.h"
#include <core/LAS/CPULibrary.h>
#include <core/LAS/avx2_micro_kernels.h>

#include <string>

namespace tf::dispatch {

void kernels::add_kernel<std::float64_t>::run(std::float64_t **ptr,
                                              const add_context &ctx) {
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

kernel_key resolve_add_key(const TensorBase *lhs, const TensorBase *rhs,
                           const TensorBase *out, device dev,
                           std::string_view operation) {
  const std::string op(operation);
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
    throw std::runtime_error(op + ": unsupported add dtype '" +
                             std::string(lhs_desc->name) + "'");
  }

  return kernel_key{operation,
                    {lhs_desc->data_type, rhs_desc->data_type},
                    out_desc->data_type,
                    dev,
                    implementation};
}

kernel_key run_add(TensorBase *lhs, TensorBase *rhs, TensorBase *out,
                   const add_context &ctx, std::string_view operation) {
  kernel_key key = resolve_add_key(lhs, rhs, out, ctx.dev, operation);
  if (!lhs->rawData() || !rhs->rawData() || !out->rawData())
    throw std::runtime_error(std::string(operation) + ": null storage data");

  switch (key.input_dtypes[0]) {
  case DataType::tf_float64: {
    std::float64_t *ptr[3] = {static_cast<std::float64_t *>(lhs->rawData()),
                              static_cast<std::float64_t *>(rhs->rawData()),
                              static_cast<std::float64_t *>(out->rawData())};
    kernels::add_kernel<std::float64_t>::run(ptr, ctx);
    break;
  }
  case DataType::tf_float32: {
    std::float32_t *ptr[3] = {static_cast<std::float32_t *>(lhs->rawData()),
                              static_cast<std::float32_t *>(rhs->rawData()),
                              static_cast<std::float32_t *>(out->rawData())};
    kernels::add_kernel<std::float32_t>::run(ptr, ctx);
    break;
  }
  case DataType::tf_int32: {
    std::int32_t *ptr[3] = {static_cast<std::int32_t *>(lhs->rawData()),
                            static_cast<std::int32_t *>(rhs->rawData()),
                            static_cast<std::int32_t *>(out->rawData())};
    kernels::add_kernel<std::int32_t>::run(ptr, ctx);
    break;
  }
  case DataType::tf_int64: {
    std::int64_t *ptr[3] = {static_cast<std::int64_t *>(lhs->rawData()),
                            static_cast<std::int64_t *>(rhs->rawData()),
                            static_cast<std::int64_t *>(out->rawData())};
    kernels::add_kernel<std::int64_t>::run(ptr, ctx);
    break;
  }
  default:
    throw std::runtime_error(std::string(operation) +
                             ": unsupported add dtype '" +
                             std::string(tf::dtype::descriptor_of(
                                             key.input_dtypes[0])
                                             ->name) +
                             "'");
  }
  return key;
}

} // namespace tf::dispatch
