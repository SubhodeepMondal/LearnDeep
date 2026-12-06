# KAN-40: Separate operations from ndarray/tensor

## Goal (confirmed)
- `ndarray` should NOT be base class for `Tensor`.
- Rename `ndarray` -> `Tensor` (storage/container only).
- Rename current `Tensor` (ops/math class) -> `TensorOperations` (operations only).
- Two classes must exist independently (no inheritance).
- Public op style target: `tf::ops::matmul(x, y)` (already introduced in Phase 0).

## Phase status
- [x] Phase 0 (`1df4f83`): Added separate API integration for ops (`tf::ops::*`, wrappers wired into `tensor_api`).
- [x] Phase 1 (`db79317`): Core type split/rename (no inheritance) + core compile fixes.
- [x] Phase 2 (`2fd3517`): API/core runtime migrated to `TensorOperations` / `tf::ops` (layers/loss/optimizer paths).
- [x] Phase 3 (this phase): Validation + plan cleanup; kept `tf::tensor` member-op wrappers for compatibility (tests/benchmarks still use them).

## Target design

### `Tensor<T>` (renamed from `ndarray<T>`)
- Location: `LearnDeep/core/framework/NDynamicArray.h/.cpp` (filename kept for now).
- Responsibility: data buffer, shape, dtype, grad flag, init/reshape/print/accessors, copy/move/destructor.
- No math operation methods.

### `TensorOperations<T>` (renamed from current `Tensor<T>`)
- Location: `LearnDeep/core/framework/MathLibrary.h/.cpp` (filename kept for now).
- Responsibility: operation orchestration only (shape checks, output allocation, op-node wiring, graph/eager dispatch).
- **No inheritance, no storage members**.
- Stateless/static API operating on storage `Tensor<T>`:

```cpp
template <typename T>
class TensorOperations {
public:
  static Tensor<T> *matmul(Tensor<T> &a, Tensor<T> &b, bool graph_flag = true);
  static Tensor<T> *add(Tensor<T> &a, Tensor<T> &b, bool graph_flag = true);
  // ...
};
```

### `tf::tensor` / `tf::ops`
- `tf::tensor` remains public wrapper over storage `Tensor<std::float64_t>*`.
- `tf::ops::*` remains public operation namespace and delegates to `TensorOperations<std::float64_t>::*`.
- `tf::tensor` member ops remain temporary compatibility wrappers (can be removed later).

## Compact execution plan

### Phase 1 (commit after completion)
- Rename `ndarray<T>` -> `Tensor<T>` in `NDynamicArray.h/.cpp`.
- Rename `Tensor<T>` (math/ops, derived from ndarray) -> `TensorOperations<T>` in `MathLibrary.h/.cpp`.
- Remove inheritance (`TensorOperations` has no base class).
- Convert op methods to static methods taking storage `Tensor<T>&` operands.
- Update template instantiations / internal references in framework files.

### Phase 2 (commit after completion)
- Update core consumers (ops/graph forward decls and includes) for renamed storage type.
- Update `api/ops.cpp` to call `TensorOperations<std::float64_t>::...`.
- Update `api/tensor.*` / includes as needed for new type meaning.
- Build and fix compile fallout.

### Phase 3 (commit after completion)
- Migrate remaining internal call sites that still use old member-op style on core/storage tensors where needed.
- Run targeted tests (matmul/add/mul/scale/mean/reducesum/transpose/graph/dense smoke).
- Leave notes/follow-ups (file renames, optional removal of deprecated wrappers).

## Risks / invariants
- Name collision during rename (`ndarray`->`Tensor` while old `Tensor` exists): handle atomically.
- Preserve `tf::tensor` ownership semantics (`tensor_nodes`, `tensor_to_be_spared`, release tombstone).
- Preserve graph-vs-eager behavior and `graph_flag` semantics.
- Keep `Ops*`/graph internals working with storage tensor pointers.
