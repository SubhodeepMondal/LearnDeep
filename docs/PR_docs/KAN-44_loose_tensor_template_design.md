# Runtime-Typed Tensor and Kernel Dispatch Refactor

## Goal

Introduce runtime-typed tensors in LearnDeep while preserving
compile-time type safety and specialization inside storage and kernels.

The intended separation is:

-   **Tensor API:** runtime-typed, non-templated public interface.
-   **DType identity:** human-readable identifiers for built-in and
    user-defined types.
-   **Storage:** type-erased at the Tensor boundary, with typed
    allocation and access underneath.
-   **Kernels:** templated implementations, including optional explicit
    specializations.
-   **Dispatch:** runtime selection of an operation/device
    implementation, using runtime polymorphism where it adds value.
-   **Extensibility:** users can introduce custom dtypes and register
    the operations they actually support.

This plan deliberately avoids `std::variant` for the initial
implementation.

------------------------------------------------------------------------

## Design principles and decisions

1.  Do not weaken type safety merely to make the public Tensor API
    runtime-typed.
2.  Keep runtime dtype identity separate from kernel registration and
    kernel capability.
3.  Keep templated kernels. Runtime dispatch selects the C++
    type/implementation; the compiler resolves template specialization.
4.  Do not build a general-purpose plugin or dynamic-library system in
    the first iteration.
5.  Avoid introducing a registry where a simple compile-time mapping or
    fixed collection is sufficient.
6.  Keep each phase independently testable and mergeable.
7.  Preserve existing eager execution, autograd, graph behavior, CPU
    kernels, and CUDA kernels unless a phase explicitly changes them.

## Phase 0 --- Audit the existing architecture

### Status

-   [x] Map the current `Tensor<T>`, `NDArray<T>`, storage, and
    operation relationships.
-   [x] Identify every place where the C++ template parameter `T` leaks
    into public APIs, graph nodes, layers, callbacks, or operation
    interfaces.
-   [x] Identify ownership rules, aliasing, views, copies, and lifetime
    guarantees for tensor memory.
-   [x] Record how CPU and CUDA kernels are currently selected.
-   [x] Identify how operation outputs are allocated and how output
    dtype is determined.
-   [x] Identify how autograd stores tensor references and gradients.
-   [x] List currently supported scalar types and the kernels that
    support each type.

### Audit findings (code-backed)

-   **Public tensor boundary is already non-templated** (`tf::tensor` in
    `LearnDeep/api/tensor.h/.cpp`) but is hardwired to
    `Tensor<std::float64_t>` storage and `tf_float64` behavior.
-   **Storage/NDArray:** `LearnDeep/core/framework/NDynamicArray.h/.cpp`
    defines `Tensor<T>` (name is `Tensor`, not `NDArray`) owning raw
    `T* data`, dims/strides metadata; template definitions live in `.cpp`
    and only `Tensor<std::float64_t>` is explicitly instantiated.
-   **Dtype enum:** `LearnDeep/core/framework/type.h` defines `DataType`
    and `EnumToDataType<T>` mappings. The enum-to-type mappings are
    currently placed after the header include guard (fragile); new dtype
    identity work should provide a canonical bridge.
-   **Ownership/lifetime:** `tf::tensor` aliases/copies share the same
    `Tensor<std::float64_t>*`; `tf::tensor_nodes` tracks owning wrapper,
    destructor deletes only when wrapper owns pointer; `release()` leaves
    a tombstone in `tf::tensor_to_be_spared` so graph teardown does not
    double-delete.
-   **Graph/autograd identity:** graph/node maps and sets key by
    `Tensor<std::float64_t>*` (`core/graph/graph_framework.hpp`,
    `graph_node.*`, `graph_context.hpp`). Graph stores raw `Ops*` after
    wiring (KAN-42 follow-up).
-   **Ops contract:** `tf::ops::behavior` (KAN-42) uses
    `Tensor<std::float64_t>*` for inputs/output/gradients.
    `api/ops_api.cpp` validates `tf_float64`, allocates
    `Tensor<std::float64_t>` outputs, and dispatches by op name via
    `OpsManager`/registry.
-   **Kernels:** CPU/AVX2 kernels in `core/LAS/*` are
    `std::float64_t`-specific; CUDA path (`core/LAS/gpu_interface.cu`)
    copies host buffers (`cudaMemcpy`) and operates on `double*`.
-   **Kernel selection:** runtime kernel backend selected by
    `KernelType`/kernel manager (AUTO/CPU/AVX2/AVX512/GPU path as
    available); op implementation selects kernel, then kernel calls LAS.
-   **Output dtype/allocation:** currently allocated in
    `api/ops_api.cpp` as float64 tensor matching input shape (or
    op-specific shape rules).
-   **Supported scalar type in practice:** float64 end-to-end; other
    `DataType` enum values are not wired through storage/ops/kernels.

### Migration risks

-   Graph/tensor ownership keys are typed raw pointers; changing pointer
    type can break release/tombstone and gradient lookup semantics.
-   `tf::tensor::getData()` returns `std::float64_t*` (public leak).
-   Template definitions in `NDynamicArray.cpp` with explicit
    instantiation constrain how typed storage can be introduced.
-   CUDA currently assumes host-buffer copy path, not device-resident
    typed storage.

### Exit criteria

The current ownership and dispatch paths are understood well enough that
the new abstractions will not accidentally change their semantics.


------------------------------------------------------------------------

## Phase 1 --- Establish dtype identifiers and traits

### Status (implemented foundation)

-   [x] Add a central dtype header: `LearnDeep/core/framework/tensor_dtype.hpp`.
-   [x] Define built-in identifiers (`tf::dtype::names::*`) using
    `inline constexpr std::string_view`.
-   [x] Add `dtype_traits<T>` specializations for supported built-in C++
    types (no default definition).
-   [x] Provide compile-time helpers: `tf::dtype::name_of<T>()`,
    `tf::dtype::data_type_of<T>()`, `descriptor_of<T>()`.
-   [x] Unsupported C++ types fail at compile time via
    `SupportedDType`/missing `dtype_traits` specialization.
-   [x] Decision (initial): keep existing `DataType` enum as compact
    runtime id/compat bridge; string names are canonical human-readable
    IDs. No extra registry.
-   [x] Documented static-lifetime rule by using constexpr string_view
    identifiers.

### Notes

-   Canonical bridge added: `DataType` <-> descriptor <-> traits.
-   `core/framework/type.h` was also made safe for repeated inclusion by
    moving `EnumToDataType` specializations inside the include guard.

### Example direction

``` cpp
namespace Tensor_dt {
inline constexpr std::string_view tf_float32 = "tf_float32";
inline constexpr std::string_view tf_float64 = "tf_float64";
inline constexpr std::string_view tf_int32   = "tf_int32";
inline constexpr std::string_view tf_int64   = "tf_int64";
inline constexpr std::string_view tf_int8    = "tf_int8";
}

template<class T>
struct dtype_traits; // No default definition.

template<>
struct dtype_traits<float> {
    static constexpr auto name = Tensor_dt::tf_float32;
};
```

### Tests

-   [x] Each built-in C++ type maps to the expected identifier
    (`DTypeTest.BuiltInTraitsMapToExpectedNamesAndEnums`).
-   [x] Identifiers are usable from multiple translation units (`inline constexpr`
    names and explicit `dtype_traits` specializations).
-   [x] Unsupported types produce a clear compile-time diagnostic where
    applicable (`SupportedDType` concept; no default `dtype_traits`).

### Exit criteria

Built-in dtype identity is available without introducing runtime
registration or changing tensor storage.

------------------------------------------------------------------------

## Phase 2 --- Introduce a runtime dtype descriptor

### Status (implemented minimal descriptor)

-   [x] Defined `tf::dtype::descriptor` (name, size, alignment,
    `DataType` enum id).
-   [x] Built-in descriptors are created/accessed as constexpr/static
    descriptors via `descriptor_of<T>()` and `descriptor_of(DataType)`.
-   [x] Unknown dtype identifiers return `nullptr` (safe rejection at
    lookup boundary).
-   [x] String lookup is boundary-only; runtime compact identity is the
    existing `DataType` enum.
-   [x] Added semantic flags (floating/integral/signed/arithmetic) to the
    runtime descriptor.

### Tests

-   [x] Descriptor size and alignment match the underlying C++ type.
-   [x] Built-in identifiers resolve consistently.
-   [x] Unknown identifiers are rejected safely.

### Exit criteria

The framework can inspect the essential runtime properties of every
built-in dtype.

------------------------------------------------------------------------

## Phase 3 --- Design type-erased storage

### Status (minimal seam started, float64-preserving)

-   [x] Added non-templated runtime identity/inspection base:
    `LearnDeep/core/framework/TensorBase.hpp` (`dtypeDescriptor()`,
    `getDataType()`, shape accessors, `rawData()`).
-   [x] `Tensor<T>` now derives from `TensorBase` and exposes runtime
    dtype descriptor (backed by `tf::dtype` traits/descriptor).
-   [x] Stable identity preserved for existing code: `Tensor<std::float64_t>`
    object remains the same allocation/identity (now also a `TensorBase`),
    so existing graph/ownership pointer-keyed maps remain valid.
-   [x] Added checked typed access `data<T>()` on public `tf::tensor`
    (nullptr on null/dtype mismatch).
-   [x] Enforce the invariant that the concrete `Tensor<T>` storage type
    agrees with its runtime `DataType`/descriptor; dtype-accepting constructors
    reject mismatches (including `Tensor<double>` with `tf_float32`), and
    `Tensor<T>::dataAs<U>()` checks descriptor names.
-   [x] For custom dtypes, validate exact registered C++ type identity via
    `tf::dtype::is_registered_custom_dtype<T>()` (type token + name), not only
    the shared `tf_custom` enum sentinel.
-   [x] Added dtype-descriptor validation in `tf::tensor` allocation path
    (unknown dtype rejected; unsupported dtypes rejected via factory).
-   [x] Added minimal runtime storage factory
    `make_tensor_storage(DataType, nDim, dims)` (float64 supported;
    unsupported dtypes return `nullptr`).
-   [x] `tf::tensor` allocation path now uses runtime storage factory.
-   [x] Added `tf::tensor::base_ptr()` for runtime-base introspection (no ownership transfer).
-   [x] Expand typed-storage factory for a curated fixed set of built-ins:
    `tf_float32`, `tf_float64`, `tf_int32`, `tf_int64` (fixed explicit
    instantiations in `NDynamicArray.cpp`; `initRandData` uses `if constexpr`
    for non-floating-point types). Other enum dtypes remain descriptor-only
    until storage/kernels support them.
-   [x] Fixed copy/move/default-construction bugs where `Tensor<T>` did not
    initialize or propagate `tensor_type`/`is_grad_required`, so runtime
    dtype identity survives copy and move.
-   [x] Added copy/move/checked-access tests for non-float64 storage.
-   [ ] Define full storage ownership contract (unique/shared/control block)
    for non-float64/runtime-allocated typed storage.
-   [ ] Define CPU versus CUDA storage behavior explicitly (current CUDA
    path remains host-buffer + copy; storage is host-resident for all dtypes).
-   [ ] Add alias/view/resize contract tests for new storage path.

### Notes

-   This phase was intentionally started as a no-behavior-change seam:
    existing float64 tensor/ops/graph behavior unchanged.
-   Fixed explicit instantiations avoid weakening type safety or forcing a
    header-only template refactor; adding a built-in storage dtype is a
    two-line change (instantiation + factory case) once its kernels exist.

### Tests

-   [x] Runtime descriptor exposure via `TensorBase` (float64).
-   [x] Allocate and destroy supported built-in dtypes correctly.
-   [x] Move and copy tensors according to the chosen ownership contract,
      preserving runtime dtype identity.
-   [ ] Verify aliasing and view behavior.
-   [x] Reject mismatched `data<T>()` / `dataAs<T>()` access.
-   [ ] Verify allocation and access on each supported device.

### Exit criteria

A non-templated Tensor can safely own or reference typed storage for
built-in dtypes.

## Phase 4 --- Introduce the non-templated Tensor boundary

### Status (runtime-typed boundary implemented)

-   [x] `tf::tensor` is already non-templated (existing codebase state).
-   [x] Added runtime dtype inspection on `tf::tensor`: `dtype_name()` and
    `base_ptr()`.
-   [x] Added checked typed access on `tf::tensor`: `data<T>()` (returns
    `nullptr` on null/dtype mismatch; uses descriptor name for strict identity).
-   [x] `tf::tensor` now stores `TensorBase*`; constructor, `setPtr`,
    `tensor_nodes`, and `tensor_to_be_spared` are type-erased.
-   [x] Staged graph/ownership identity migration:
    `Graph::tensors_to_be_spared` and `GraphContext::tensor_to_be_spared`
    now key on `TensorBase*`; `TensorBase`'s virtual destructor deletes the
    concrete `Tensor<T>` safely.
-   [x] Public `tf::tensor` construction (`tf_create`, `assign_pointer`)
    now allocates runtime dtype-selected typed storage for curated built-ins
    (`tf_float32`, `tf_float64`, `tf_int32`, `tf_int64`); `copy()`,
    `tensor_of`, `print_data`, `reshape`, and `gradient_required` are
    dtype-agnostic; `tf_custom` is rejected until named storage factories
    exist.
-   [x] `getPtr()` / `getData()` remain temporary float64 compatibility
    adapters, but now use an explicit runtime dtype guard (`dt_type ==
    tf_float64`) so non-float64 storage returns `nullptr` instead of an
    invalid `Tensor<double>*`. Stale-pointer comparison behavior is preserved
    without dereferencing `ptr`; tests cover every non-float64 built-in dtype.
-   [x] Fixed move construction/assignment so null pointers no longer insert
    bogus `tensor_nodes` entries and ownership transfer/cleanup is consistent.
-   [x] Define output allocation rules by dtype descriptor in the ops API
    (`allocate_output_tensor` rejects unknown/unsupported dtypes explicitly;
    built-in kernel support remains float64-only until Phase 5).

### Goal

Expose a runtime-typed Tensor API while retaining typed storage
underneath.

### Tasks

-   [x] Introduce or refactor the public `tf::tensor` interface to be
    non-templated (already non-templated; removed remaining typed ctor/setter).
-   [x] Store or reference tensor metadata and type-erased storage.
-   [x] Expose `dtype()`, shape, strides, device, and safe typed data
    access. Strides are runtime metadata and storage currently reports its
    host/CUDA device identity.
-   [x] Add construction/factory functions that create the appropriate
    `TypedStorage<T>` for curated built-ins.
-   [x] Define output allocation rules independently of individual
    public API functions.
-   [x] Migrate a small vertical slice first; do not refactor every
    operation at once.
-   [x] Keep compatibility adapters temporarily if they reduce migration
    risk.

### Tests

-   [x] Construct tensors of different dtypes through the same public
    Tensor type.
-   [x] Inspect dtype and metadata at runtime.
-   [x] Verify copy, move, views, and output allocation.
-   [x] Confirm existing tensor behavior remains unchanged for migrated
    cases (169/169 non-benchmark unit tests pass, excluding known hangers).

### Exit criteria

The public API can hold tensors of different dtypes without exposing
`Tensor<T>` as its central abstraction.

------------------------------------------------------------------------

## Phase 5 --- Build the kernel dispatch foundation

### Status (vertical slice implemented for `add`)

-   [x] Added dtype-aware validation at the ops API dispatch boundary
    (`api/ops_api.cpp`) using `tf::dtype::descriptor_of(DataType)`, plus
    `allocate_output_tensor` for descriptor-checked output allocation.
-   [x] Unsupported/unknown dtypes fail explicitly/diagnosably at the
    public ops boundary (public `tf::tensor` remains float64-only; core
    storage/dispatch support curated built-ins).
-   [x] Added `LearnDeep/core/ops/kernel_dispatch.hpp/.cpp`:
    -   Operation identity independent of dtype names (`tf::ops::type::*`).
    -   Device identity (`tf::dispatch::device::{cpu,cuda}`).
    -   Kernel key (`operation`, input dtype combination, output dtype,
        device, resolved implementation).
    -   `resolve_add_key` / `run_add` validating all operand descriptors
        and dispatching into templated `kernels::add_kernel<T>`.
-   [x] Implemented generic templated `add_kernel<T>` (CPU same-shape
    built-ins: float32, int32, int64) and explicit specialization
    `add_kernel<std::float64_t>` preserving the existing optimized
    CPU/AVX2/CUDA backends and broadcast support.
-   [x] Fallback order: exact optimized specialization (float64) ->
    generic templated implementation -> explicit unsupported error.
-   [x] Migrated `Opsadd::kernel_dispatch` to the runtime dtype dispatcher;
    eager/graph/autograd semantics and backend selection preserved.
-   [x] Validate input dtype compatibility for multi-input ops (all operands
    checked via descriptors, not just the first input).
-   [x] Ensure dispatch failures are explicit and diagnosable
    (typed `std::runtime_error` with op/dtype/device context + API logs).
-   [x] Runtime-polymorphic dispatcher interface (deferred heavy virtual
    hierarchy; fixed compile-time dispatch table covers the initial built-in
    set with `TensorBase*` operands).
-   [x] Kernel key/device handling extended to all Phase 6 operations
    (add/sub/mul/div/relu/greater_than_zero) and mixed-input dtype rules;
    remaining legacy ops declare float64-only contracts.

### Tests

-   [x] `test/unit/framework/kernel_dispatch.unit.cpp`: key identity,
    specialization vs generic selection, float32/int32 generic kernel
    execution, float64 optimized broadcast execution, and rejection of
    mismatched/unknown/unsupported dtypes, unsupported devices, and
    unsupported generic broadcast.
-   [x] Existing `MathTest.MatrixAddition*` eager and graph-gradient tests
    pass unchanged through the migrated `Opsadd` dispatch path.

### Important distinction

C++ template specialization is resolved by the compiler once the
dispatcher invokes the relevant specialization. The runtime dispatcher
does not need to know whether the selected template has a generic body
or an explicit specialization.

Framework-level alternatives such as CPU versus CUDA or optimized versus
generic kernels are separate implementation-selection decisions.

### Tests

-   [x] Dispatch each supported built-in dtype to the expected typed
    kernel.
-   [x] Verify generic template fallback.
-   [x] Verify explicit specialization selection.
-   [x] Reject unsupported dtype combinations and devices.
-   [x] Test mixed-input dtype rules explicitly.

### Exit criteria

At least one operation uses runtime dtype dispatch and templated kernels
end-to-end.

------------------------------------------------------------------------

## Phase 6 --- Migrate operations incrementally

### Status (binary elementwise slice)

-   [x] Generalized `kernel_dispatch.hpp/.cpp` into operation-tagged
    templated `kernels::binary_kernel<Op, T>` with `add_op`, `sub_op`,
    `mul_op`; `add_kernel<T>` etc. remain as compatibility aliases.
-   [x] `Opsadd`, `Opssub`, `Opsmul`, and `Opsdiv` now dispatch through
    `run_add`/`run_sub`/`run_mul`/`run_div` after validating all operand
    dtype descriptors and the resolved device.
-   [x] `Opsrelu` and `Opsgreaterthanzero` dispatch through runtime unary
    kernels, with float64 optimized kernels and generic built-in fallbacks.
-   [x] Existing float64 optimized CPU/AVX2/CUDA backends and broadcast
    behavior are preserved by explicit `binary_kernel<Op, std::float64_t>`
    specializations; other supported built-ins use the generic template.
-   [x] Added unit tests for sub/mul/div generic and optimized dispatch.

### Goal

Move existing operations to the new Tensor and dispatch model without a
risky all-at-once rewrite.

### Suggested order

1.  [x] A simple elementwise operation such as add.
2.  [x] Subtract and multiply.
3.  [x] Broadcasting operations (add/sub/mul/div elementwise broadcast).
4.  [ ] Reduction operations.
5.  [x] Activation functions (`relu`, `greater_than_zero`).
6.  [ ] Matrix multiplication.
7.  [ ] Softmax and log/exp-related operations.
8.  [ ] Loss functions, including categorical cross entropy.

### For each operation

-   [ ] Define supported input and output dtype combinations.
-   [ ] Implement or adapt the typed kernel.
-   [ ] Add dispatcher selection.
-   [ ] Verify output shape and dtype.
-   [ ] Verify CPU and CUDA behavior where supported.
-   [ ] Verify autograd forward and backward behavior.
-   [ ] Add numerical comparison tests against a trusted reference.

### Exit criteria

The selected operation set works through the runtime-typed Tensor API
with equivalent numerical and gradient behavior.

------------------------------------------------------------------------

## Phase 7 --- User-defined dtype support

### Status (dtype registration and storage slice)

-   [x] Added `DataType::tf_custom` sentinel so custom dtypes can use the
    compact enum bridge while identity is their stable string name.
-   [x] Added `REGISTER_DTYPE(CppType, "name")` and
    `tf::dtype::register_custom_dtype<T>`, with idempotent same-type
    registration and explicit rejection of duplicate names/conflicting
    C++ type mappings.
-   [x] Extended `tf::dtype::descriptor_of(std::string_view)` to consult
    the custom descriptor registry; `descriptor_of(DataType::tf_custom)`
    deliberately returns `nullptr`.
-   [x] Moved `Tensor<T>` definitions into `NDynamicArray.tpp` (included by
    `NDynamicArray.h`) so user-defined scalars can instantiate typed
    storage in their own translation units; replaced raw `memset`/`memcpy`
    with value-initialization and element-wise copy.
-   [x] Documented custom dtype contract (default-constructible,
    copy-assignable, streamable; random init is built-in numeric only).
-   [x] Added `tf::dispatch::register_custom_binary_kernel` and the
    `register_custom_binary_op<T, Op>` adapter: kernel registration is
    per-(operation, custom dtype name), idempotent for identical kernels,
    and rejects conflicts or non-custom dtypes.
-   [x] `resolve_binary_key`/`run_binary` compare custom dtype identity by
    descriptor name (not just the `tf_custom` enum sentinel) and dispatch
    registered custom kernels; unregistered operations fail explicitly.
-   [x] Added matching custom unary kernel registration and dispatch.

### Goal

Allow users to introduce a C++ element type and make it available to
selected parts of the framework.

### Tasks

-   [x] Define the minimum custom dtype contract: stable identifier, C++
    type, size, alignment, and construction/destruction requirements.
-   [x] Provide a compile-time mapping from a registered C++ type to its
    runtime descriptor (`tf::dtype::dtype_traits` / `descriptor_of<T>()`).
-   [x] Decide whether custom dtype registration is explicit or uses a
    static-registration macro (`REGISTER_DTYPE`, static inline initializer).
-   [x] If a macro is provided, make duplicate names and duplicate C++
    type registrations detectable.
-   [x] Ensure registration does not imply that every operation supports
    the dtype.
-   [x] Define how custom typed storage is instantiated (header-defined
    `Tensor<T>` in `NDynamicArray.tpp`).
-   [x] Define how a custom dtype opts into particular operations
    (`register_custom_binary_kernel` / `register_custom_unary_kernel`).
-   [x] Keep dynamic library loading and cross-module ABI guarantees out
    of scope initially (documented in `KAN-44_extension_contracts.md`).

### Possible user-facing direction

``` cpp
struct MyScalar {
    // User-defined representation.
};

// Illustrative API; finalize only after the registration contract is settled.
REGISTER_DTYPE(MyScalar, "my_scalar");
```

A custom dtype registration and a kernel registration are separate
actions. A user may register a type for storage and selected operations
without claiming support for all arithmetic, autograd, or device
backends.

### Tests

-   [x] Register and retrieve a custom dtype.
-   [x] Reject duplicate identifiers and conflicting type mappings.
-   [x] Allocate, copy, move, and inspect custom typed storage.
-   [x] Verify unsupported operations fail clearly (including unregistered
    custom kernels and mismatched custom dtype names).
-   [x] Register and execute one custom operation kernel
    (`KernelDispatchTest.CustomDTypeKernelRegistrationAndExecution`).

### Exit criteria

A user-defined type can be represented in a Tensor and can execute
explicitly registered supported operations.

------------------------------------------------------------------------

## Phase 8 --- Autograd and graph integration

### Status (implemented dtype-preserving eager/graph boundary)

-   [x] Added `tf::ops::dtype_contract` (operation, supported forward dtypes,
    supported gradient dtypes) and `behavior::operation_name()` /
    `behavior::dtype_constraints()`. Legacy and out-of-tree ops conservatively
    declare float64-only forward and gradient support.
-   [x] Added `tf::dispatch::dtype_constraints_for`,
    `supports_dtype_for_op`, and `supports_gradient_dtype_for_op`, including
    registered custom dtypes per operation and explicit gradient capability
    (float64 only; `greater_than_zero` has no backward kernel).
-   [x] Migrated binary/unary/activation ops report their operation identity and
    dtype constraints through `behavior`.
-   [x] Graph data/gradient node identity, `node::tensor`, and the sparing/injection
    maps now use `TensorBase*` so runtime dtype identity is retained at graph
    nodes. `TensorBase::printData()` makes graph traversal dtype-agnostic.
-   [x] Graph scheduling and `createGradientGraph()` validate op dtype contracts
    before running forward/backward kernels; unsupported forward or gradient
    dtypes fail explicitly with operation and dtype context. Injected gradients
    must match graph dtype, and backward tensor access is checked before the
    float64 compatibility downcast.
-   [x] Do not treat graph dtype metadata tests as proof that non-float64 Ops
    execution works end-to-end. Removed the `reinterpret_cast` bridges;
    `GraphDtypeTest` now uses the type-erased `TensorBase*` Ops contract while
    non-float64 forward/gradient execution remains unsupported end-to-end.
-   [x] Backward kernel device selection still follows the existing global kernel
    manager (CPU/AVX2/CUDA) for supported float64 gradients.
-   [x] Verified repeated graph execution (forward + backward) does not depend
    on temporary dispatcher objects; existing graph optimization and composite
    op behavior are unchanged (174/174 non-benchmark unit tests pass, excluding
    known hangers).
-   [ ] Cache resolved dispatch decisions (deferred; no profiling yet).
-   [ ] CPU/CUDA consistency tests for non-float64 dtypes (generic kernels are
        currently CPU-only; `AUTO` maps to CUDA when `ENABLE_CUDA` is set).
-   [x] Establish one authoritative backend-selection policy:
    `tf::dispatch::selected_device()` resolves the global kernel setting once,
    all binary/unary op call sites use it, and unary specializations no longer
    conflict with it.

### Goal

Ensure runtime dtype identity is preserved through eager execution,
graph construction, and backward execution.

### Tasks

-   [x] Ensure graph nodes retain runtime dtype information required for
    execution.
-   [x] Add operation metadata describing forward and gradient dtype
    capabilities.
-   [x] Complete the type-erased Ops contract (`TensorBase*` inputs, outputs,
    and gradient references on `behavior`, `Graph`, and `GraphContext`).
    Built-in Ops kernels remain float64-only and validate dtype explicitly.
-   [x] Verify backward kernels are selected using the correct dtype and
    device (`Graph::createGradientGraph()` checks `dtype_contract` and
    `require_float64_gradient()`; float64-only backward kernels follow the
    centralized backend policy).
-   [x] Define whether gradients are supported for each dtype via
    `dtype_contract::gradient_dtypes`; only float64 has backward kernels and
    `greater_than_zero` has none.
-   [ ] Verify graph execution does not depend on the lifetime of
    temporary dispatcher objects.
-   [ ] Consider caching resolved dispatch decisions only after
    correctness is established.
-   [ ] Preserve graph optimization and composite-operation behavior.

### Tests

-   [x] Eager forward and backward tests (`GraphDtypeTest`, existing eager tests).
-   [x] Graph forward and backward tests (`GraphDtypeTest`).
-   [x] Unsupported-gradient dtype tests (`GraphDtypeTest`,
    `KernelDispatchTest`).
-   [x] Repeated graph execution tests (`GraphDtypeTest`).
-   [ ] CPU/CUDA consistency tests.

### Exit criteria

Runtime dtype handling works through both eager and graph execution for
the supported operation set.

------------------------------------------------------------------------

## Phase 9 --- Hardening and optimization

### Status (hardening implemented; full sanitizer/CUDA regression pending)

-   [x] Measured dispatch overhead on 16-element float64 CPU `add`:
    `resolve_binary_key` ~0.12 us, `run_binary` ~0.25 us, direct kernel
    ~0.02 us (~0.23 us dispatch overhead). Resolved-key caching is not
    material for typical tensor sizes and remains deferred.
-   [x] Diagnostics are built only on failure and report operation, input and
    output dtypes, device, implementation, and available implementations.
-   [x] Validate diagnostic/device information against the resolved backend:
    backend selection is centralized in `tf::dispatch::selected_device()` and
    all binary/unary op call sites and specializations use it consistently.
-   [x] Custom dtype and custom kernel registry lookups/updates use mutexes.
-   [x] Fixed custom kernel registry lookup lifetime: `find_custom_*_kernel()`
    now returns the function pointer by value while holding the mutex, and
    callers invoke the copied callable after unlocking.
-   [x] Defined duplicate-registration and registration-order behavior,
    audited storage lifetime/alignment/aliasing/device ownership, and audited
    ABI/shared-library constraints. See
    [`KAN-44_extension_contracts.md`](KAN-44_extension_contracts.md) for the
    complete contracts and measurements.
-   [x] Earlier non-benchmark CPU test subset passed (175/175, with the
    previously documented environment-specific exclusions).
-   [x] Latest PR head `ff84f15` (2026-12-23): CPU scalar and AVX2 CI jobs
    passed.
-   [x] Fixed the `ff84f15` CUDA regression locally: unary op contexts now
    select the global/CUDA backend via `tf::dispatch::selected_device()`,
    `greater_than_zero` falls back to its CPU implementation when CUDA is
    selected (no CUDA kernel exists), and the full local non-benchmark suite
    passes with `ENABLE_CUDA=ON` (178/178).
-   [ ] Rerun CUDA CI on the updated head (merge blocker until green) and run
    sanitizers plus the full CPU/CUDA suite.

### Tasks

-   [x] Measure dispatch overhead before optimizing it.
-   [x] Cache resolved kernel selections if lookup overhead is material
    (measured ~0.23 us/call; intentionally deferred).
-   [x] Make custom dtype and custom kernel registry access safe under
    concurrent registration and execution. `find_custom_*_kernel()` now
    returns callable values copied under the mutex, so rehash cannot
    invalidate an in-flight lookup.
-   [x] Define duplicate-registration and registration-order behavior.
-   [x] Audit storage lifetime, alignment, aliasing, and device
    ownership.
-   [x] Audit ABI and shared-library constraints before supporting
    external binary plugins.
-   [x] Add diagnostics that report operation, input dtypes, device, and
    available implementations.
-   [ ] Run sanitizers and the full CPU/CUDA test suite.
-   [x] Document dtype and kernel extension contracts.

### Exit criteria

The new system is stable under repeated execution, concurrent use where
supported, and the full regression suite.

------------------------------------------------------------------------

## Review checkpoint --- PR #37 follow-up (2026-12-23)

This checkpoint records findings from review of the three commits added after
base revision `7eb93e1`, through head `ff84f15`. It supplements the phase
checklists above; it does not mark the remaining migration as complete.

### Positive progress

-   Generic typed dispatch now covers selected binary operations and unary
    activations, while float64 retains optimized specializations.
-   Forward and gradient dtype capabilities are represented separately.
-   Graph node identity and several graph bookkeeping paths now retain
    `TensorBase*` rather than requiring a float64 pointer.
-   Dispatch diagnostics and overhead measurements were added. The measured
    overhead did not justify resolved-key caching, so caching remains deferred.

### Required fixes before merge

1.  [x] **Checked float64 compatibility access:** `tf::tensor::getPtr()` now
    guards on `dt_type == tf_float64` before returning a typed pointer, so
    float32/integer/custom tensors return `nullptr`. Stale-pointer comparisons
    never dereference `ptr`. Covered by
    `MathTest.GetPtrIsCheckedAgainstRuntimeDType`.
2.  [x] **Storage/runtime dtype invariant:** `Tensor<T>` constructors that
    accept a `DataType` reject any mismatch with `data_type_of<T>()`. Custom
    types additionally require exact registered C++ type identity via
    `tf::dtype::is_registered_custom_dtype<T>()` (type token plus name), not
    only the `tf_custom` sentinel. Covered by
    `DTypeTest.StorageRejectsMismatchedRuntimeDTypeAndUnregisteredCustomType`.
3.  [x] **Custom registry lifetime:** `find_custom_binary_kernel()` and
    `find_custom_unary_kernel()` return function pointers by value under their
    mutex; callers invoke the copied callable after unlocking.
4.  [x] **Backend selection consistency:** `tf::dispatch::selected_device()`
    is the single backend-resolution point; binary/unary op call sites and
    kernel specializations no longer make conflicting global-vs-context
    decisions. `greater_than_zero` explicitly falls back to CPU when CUDA is
    selected, because it has no CUDA kernel.
5.  [x] **CUDA regression (local):** the `ff84f15` CUDA failures are resolved
    locally with `ENABLE_CUDA=ON` (178/178 local non-benchmark tests pass).
    CUDA CI must still be rerun on the updated head before merge.

### Migration work still outstanding

-   The public `tf::tensor` wrapper is runtime-typed, but the public ops API
    remains float64-only (`is_float64`, float64 output allocation and
    float64 execution requests). Generic kernel support does not yet mean
    public float32 support.
-   [x] Graph metadata and the Ops/behavior interface are now type-erased:
    `behavior` inputs, outputs, and gradient references use `TensorBase*`, as
    do `Graph::getGradient`, `Graph::getGradientTensor`, and
    `GraphContext`. Built-in Ops implementations remain float64-only at their
    compute kernels and validate dtype via `float64_data()` /
    `TensorBase::dataAs<T>()` / `copyFrom()`; this is not yet fully
    runtime-typed graph execution.
-   [x] Removed all `reinterpret_cast<Tensor<double>*>` bridges from
    `GraphDtypeTest`; non-float64 storage now passes through type-erased
    `TensorBase*` Ops signatures.
-   Keep dtype capabilities explicit at each layer: storage support, kernel
    support, operation support, public API support and gradient support are
    distinct claims.

### Recommended next sequence

1.  [x] Fix `getPtr()` and enforce `Tensor<T>`/descriptor consistency.
2.  [x] Fix custom registry callable lifetime under concurrent registration.
3.  [x] Centralize backend resolution and restore CUDA CI locally (CI rerun
    pending).
4.  [x] Migrate Ops/behavior inputs, outputs and gradient references to
    `TensorBase*` and remove reinterpret-cast bridge tests.
5.  [ ] Only then extend the public ops API beyond float64, with output
    allocation and gradient support declared explicitly per operation and
    dtype.

**Merge gate (original checkpoint):** do not merge while the CUDA regression remains unresolved or
while typed access can reinterpret a non-float64 tensor as `Tensor<double>`.
The 2026-12-24 checkpoint below adds ownership-safe adoption, copy-assignment
bookkeeping, and wrapper/storage dtype validation as further merge gates.


------------------------------------------------------------------------

## Review checkpoint --- PR #37 ownership and wrapper invariants (2026-12-24)

This checkpoint records three blocking findings from review of the latest PR
head `9079209`. These findings are limited to `tf::tensor` ownership and the
runtime-dtype invariant; the broader Ops/kernel migration remains separate
work and is not a prerequisite for addressing these issues.

### Required fixes before merge

1.  [x] **Do not delete storage owned by another wrapper during adoption.**
    All pointer replacement now flows through `setPtr()`, which deletes the
    previous storage only when `tensor_nodes` identifies this wrapper as its
    owner; non-owning aliases detach without deleting shared storage or
    disturbing the owner's registration. `adopt_storage()` also avoids
    deleting storage when re-adopting the same pointer.

2.  [x] **Preserve ownership bookkeeping during copy assignment.**
    `tf::tensor::operator=(const tensor&)` validates the source, releases
    destination-owned storage via the ownership map (removing its stale
    `tensor_nodes` entry while keeping the sparing tombstone), then establishes
    the non-owning alias. Pointer-equivalent and self-assignment preserve the
    existing owner registration; move assignment uses the same release path.

3.  [x] **Validate runtime dtype whenever external storage enters a wrapper.**
    `validate_storage_dtype()` checks `TensorBase::dtypeDescriptor()` and
    `getDataType()` against the wrapper's declared `DataType` before any
    ownership state changes. Applied in the `tensor(DataType, const TensorBase*)`
    constructor, `adopt_storage()`, `assign_ptr(void*)`, `setPtr()`, and copy
    assignment; mismatches throw `std::invalid_argument`.

### Regression tests required

-   [x] `MathTest.NonOwningAliasRebindingPreservesOwnerStorage`: rebinding a
        non-owning alias via `tf_create()`/`assign_ptr()` does not delete or
        invalidate the original owner's storage; both wrappers destroy cleanly.
-   [x] `MathTest.CopyAssignmentReleasesOwnedDestinationStorage`: copy-assigning
        over an owning destination removes its stale ownership-map entry and
        keeps the source owner's registration intact.
-   [x] `MathTest.CopyAssignmentOwnerAndAliasSemantics`: owner-to-owner,
        alias-to-owner, and owner-from-own-alias assignments preserve
        non-owning copy semantics and correct owner registration.
-   [x] `MathTest.WrapperRejectsStorageDtypeMismatchOnAllAdoptionPaths`:
        mismatched wrapper/storage dtype is rejected before adoption.
-   [x] The same test covers all public pointer-adoption paths, including
        `assign_ptr()` and `setPtr()`, without disturbing existing ownership.

### Clarification to earlier phase status

The checks in Phases 3 and 4 establish that `Tensor<T>` constructors validate
`T` against their own runtime descriptor and that the compatibility `getPtr()`
checks the wrapper's declared dtype. The fixes and tests above now also cover
wrapper dtype validation, alias rebinding, and copy-assignment ownership for
every `TensorBase*` entering a `tf::tensor` wrapper, so the corresponding phase
exit criteria are no longer provisional.

### Updated merge gate

All three required fixes and their regression tests are implemented locally.
CUDA CI must still be green on this head before merge; local non-benchmark
suites pass 183/183 under `DL_KERNEL=CUDA`, `AVX2`, and `CPU`, and valgrind
reports zero errors/leaks on the new ownership tests.


------------------------------------------------------------------------

## Explicitly out of scope for the first implementation

-   `std::variant`-based storage.
-   Automatic support for every operation when a dtype is registered.
-   Dynamic loading of third-party kernel libraries.
-   A universal type-conversion/promotion system.
-   Kernel fusion and graph-level kernel optimization changes.
-   Dispatch caching before profiling demonstrates a need.

## Suggested first milestone

Do not implement all phases in one branch.

The first useful milestone should be:

1.  Phase 0 audit.
2.  Phase 1 built-in dtype identifiers and traits.
3.  Phase 2 minimal dtype descriptor.
4.  A small Phase 3 storage prototype.
5.  One end-to-end Phase 5 dispatch test using a simple operation.

That milestone will validate the central design before the public Tensor
API and the rest of LearnDeep are migrated.
