# KAN-44 dtype and kernel extension contracts

This document records the user-facing contracts implemented for the loose
tensor template design (KAN-44 phases 7–9). It complements
[`KAN-44_loose_tensor_template_design.md`](KAN-44_loose_tensor_template_design.md).

## 1. Registering a custom element dtype

A custom element type must satisfy `tf::dtype::SupportedDType`: it must be
default-constructible, copy-assignable, streamable (`operator<<`), and usable in
value-initialized `new T[n]`. Random initialization is only implemented for
built-in numeric types.

```cpp
#include <core/framework/tensor_dtype.hpp>
#include <core/framework/NDynamicArray.h>

struct MyScalar {
  double value{0};
  MyScalar operator+(const MyScalar &rhs) const { return {value + rhs.value}; }
};
std::ostream &operator<<(std::ostream &os, const MyScalar &s) {
  return os << s.value;
}

REGISTER_DTYPE(MyScalar, "my_scalar"); // at global namespace scope
```

`REGISTER_DTYPE` specializes `tf::dtype::dtype_traits<MyScalar>` with
`DataType::tf_custom` and registers a `tf::dtype::descriptor` under the stable
string name `"my_scalar"`. Identity is the descriptor name; the compact enum
bridge is always `DataType::tf_custom` for user types. `Tensor<MyScalar>`
definitions are header-only (`NDynamicArray.tpp`), so user translation units can
instantiate typed storage without modifying `libcore`.

`tf::dtype::descriptor_of(name)` resolves built-in and registered custom
descriptors; `descriptor_of(DataType::tf_custom)` intentionally returns
`nullptr` because the enum alone carries no type identity.

## 2. Registering custom operation kernels

Registering a dtype grants **storage only**. A dtype must opt into each
operation by registering a kernel for that (operation, dtype name) pair:

```cpp
#include <core/ops/kernel_dispatch.hpp>

tf::dispatch::register_custom_binary_op<MyScalar, tf::dispatch::kernels::add_op>(
    tf::ops::type::add);
```

The lower-level entry points are `register_custom_binary_kernel` and
`register_custom_unary_kernel`, which accept type-erased
`void (*)(TensorBase *, TensorBase *, TensorBase *, const binary_context &)`
(and the unary equivalent). Custom kernels receive `TensorBase *` operands and
must validate `rawData()` and shape before casting to `T *`. The generic
templated kernels (`binary_kernel<Op, T>`, `unary_kernel<Op, T>`) are CPU-only
and do not support broadcasting; the explicit `std::float64_t` specializations
preserve the existing CPU/AVX2/CUDA and broadcast backends.

### Capability and gradient contracts

`tf::dispatch::dtype_constraints_for(operation)` returns a
`tf::ops::dtype_contract` containing `operation`, `supported_dtypes`, and
`gradient_dtypes`. `behavior::dtype_constraints()` exposes the same information
for op instances (`operation_name()` defaults to empty for legacy/out-of-tree
ops, which conservatively declare float64-only forward and gradient support).

Built-in runtime dispatch supports `float64`, `float32`, `int32`, and `int64`
in the forward pass, plus registered custom dtypes per operation. Built-in
backward kernels are float64-only; `greater_than_zero` has no backward kernel;
custom dtypes are never automatically differentiable. Graph execution validates
forward contracts in `topo_schedule_ops` and gradient contracts in
`Graph::createGradientGraph()` before allocating or running kernels.

### Duplicate registration and registration order

All registries are protected by mutexes and are safe for concurrent reads and
writes:

| Registry | Duplicate behavior | Conflict behavior |
| --- | --- | --- |
| `tf::dtype::register_custom_dtype<T>(name)` | Idempotent for the same `(C++ type, name)` pair | Throws `std::runtime_error` if a registered C++ type is given a different name, if a name maps to a different C++ type, or if the name is empty or built-in |
| `register_custom_binary_kernel` / `register_custom_unary_kernel` | Idempotent for the same `(operation, dtype name, function pointer)` | Returns `false` for a different function pointer, an unsupported operation, an empty/unknown dtype name, or a non-custom dtype |

Registration order: `REGISTER_DTYPE` uses namespace-scope inline variables, so
its order relative to other translation units' static initializers is
unspecified. Kernel registration checks that the custom dtype descriptor
already exists, so call `register_custom_*` from an explicit initialization
function (or after confirming `descriptor_of(name) != nullptr`) rather than
relying on cross-translation-unit static initialization order. Within a single
translation unit, declarations execute in order.

## 3. Diagnostics and dispatch overhead

Dispatch failures report the operation, input/output dtypes, device,
implementation, and available implementations via `tf::dispatch::describe` and
`describe_available_implementations`. Diagnostics are constructed only on the
error path so successful dispatch stays allocation-free.

A microbenchmark of `resolve_binary_key` and `run_binary` on 16-element
float64 CPU tensors (`-O2`, `add`, `optimized_f64`) measured approximately:

- `resolve_binary_key`: 0.12 us/call
- `run_binary` (validation + key resolution + kernel): 0.25 us/call
- direct `binary_kernel<add_op, std::float64_t>::run`: 0.02 us/call
- dispatch overhead: ~0.23 us/call

Because the resolved key construction cost is not material for typical tensor
sizes, resolved-selection caching remains deferred.

## 4. Lifetime, alignment, aliasing, and device ownership

- **Storage:** `Tensor<T>` allocates element storage with `new T[nElem]()` and
  dimension/stride arrays with `new unsigned[nDim]`, releasing them via
  `delete[]` in `destroy()` / destructor. Descriptor `size` and `alignment` come
  from `sizeof(T)` and `alignof(T)`, so `new T[]` honors each type's alignment
  requirement (including custom over-aligned types).
- **Aliasing and ownership:** `tf::tensor` wrappers can alias the same raw
  `TensorBase *`. Ownership is tracked in `tf::tensor_nodes`; `release()`
  leaves a tombstone in `tf::tensor_to_be_spared` so graph teardown does not
  double-delete released tensors. `Graph` destroys unspared data/gradient nodes
  through `TensorBase *` and its virtual destructor, which is valid because
  `TensorBase` is the unique non-virtual base of `Tensor<T>`.
- **Device:** `Tensor<T>::getDevice()` reports `cpu`, and all tensor buffers are
  host-allocated. A `device::cuda` dispatch key selects the CUDA execution
  backend, which copies host buffers to/from the device; it does not transfer
  buffer ownership. Non-float64 generic kernels are CPU-only. Backward kernels
  still follow the global kernel manager (`DL_KERNEL`: `CPU_SCALAR`, `AVX2`,
  `GPU`, or `AUTO`; `AUTO` maps to `cuda` when `ENABLE_CUDA` is set).

## 5. ABI and shared-library constraints

External binary plugins are **out of scope**. Registration relies on C++ type
identity (a TU-local `type_token<T>()` address), inline `dtype_traits<T>`
specializations, and header-defined `Tensor<T>` instantiations. Loading separate
shared libraries that register the same dtype name with different C++ layouts
would violate ODR and cannot be detected reliably at runtime; custom dtypes and
their kernels should be built into the same binary or a shared library linked
with the exact same headers and compiler settings.
