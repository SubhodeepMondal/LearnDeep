#ifndef LEARNDEEP_CORE_KERNELS_GPU_KERNEL_SIGNATURE_HPP
#define LEARNDEEP_CORE_KERNELS_GPU_KERNEL_SIGNATURE_HPP

#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>

namespace tf::kernel {

// GPU-specific execution metadata only. Common kernel identity (operation,
// dtype, device, implementation kind) lives in kernel_signatures.hpp and must
// not be duplicated here. This header intentionally has no CUDA dependency.
struct gpu_kernel_signature {
  std::array<std::uint32_t, 3> grid_dim{1, 1, 1};
  std::array<std::uint32_t, 3> block_dim{1, 1, 1};
  std::size_t shared_memory_bytes{0};

  auto operator<=>(const gpu_kernel_signature &) const = default;
};

} // namespace tf::kernel

#endif // LEARNDEEP_CORE_KERNELS_GPU_KERNEL_SIGNATURE_HPP
