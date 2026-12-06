# KAN-40: Separate operations from ndarray/tensor

## Goal (confirmed)
- `ndarray` should NOT be base class for `Tensor`.
- Rename `ndarray` -> `Tensor` (storage/container only).
- Rename current `Tensor` (ops/math class) -> `TensorOperations` (operations only).
- Two classes must exist independently (no inheritance).
- Public op style target: `tf::ops::matmul(x, y)`.
- `tf::tensor` must NOT expose math op methods/operators; ops live only in `tf::ops` (which delegates to `TensorOperations`).

## Phase status
- [x] Phase 0 (`1df4f83`): Added separate API integration for ops (`tf::ops::*`, wrappers wired into `tensor_api`).
- [x] Phase 1 (`db79317`): Core type split/rename (no inheritance) + core compile fixes.
- [x] Phase 2 (`2fd3517`): API/core runtime migrated to `TensorOperations` / `tf::ops` (layers/loss/optimizer paths).
- [x] Phase 3 (`047312c`): Initial validation + plan cleanup (temporarily kept `tf::tensor` member-op wrappers).
- [x] Phase 4: Removed math op methods/operators from `tf::tensor` scope (`tensor.h/.cpp`).
- [x] Phase 5: Migrated remaining runtime/source call sites to `tf::ops` (`categorical_cross_entropy` calc path, dense_layer comment cleanup).
- [x] Phase 6: Migrated tests/benchmarks to `tf::ops` and made `tensor_api`/`unit_test`/`benchmark_test` build green.
- [x] Phase 7: Cleanup/validation complete (targeted tests pass); `tf::tensor` member math ops removed.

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
- `tf::tensor` is a public wrapper over storage `Tensor<std::float64_t>*` (ownership/metadata/shape/data/ptr access only).
- `tf::ops::*` is the only public math operation namespace and delegates to `TensorOperations<std::float64_t>::*`.
- `tf::tensor` member math ops/operators are removed (no compatibility wrappers).

## Ops removed from `tf::tensor` (moved to `tf::ops` only)
- Binary: `add`, `sub`, `mul`, `div`, `matmul`
- Unary: `greater_than_zero`, `log`, `relu`, `sigmoid`, `sqrt`, `transpose`
- Parametric/reduction: `pow`, `scale`, `softmax`, `mean`, `reducesum`
- Operators: `operator+`, `operator*`

Mapping:
- `a.add(b, f)` -> `tf::ops::add(a,b,f)` (same pattern for other ops)
- `a.relu(f)` -> `tf::ops::relu(a,f)` etc.
- `a + b` -> `tf::ops::add(a,b)` (confirm by usage)
- `a * b` -> `tf::ops::mul/matmul` based on existing semantics/usages (confirm by usage)

## Execution plan (compact)

### Phase 4
- Remove op declarations/operators from `LearnDeep/api/tensor.h`.
- Remove op definitions from `LearnDeep/api/tensor.cpp`.
- Keep non-op tensor API intact.

### Phase 5
- Migrate remaining non-test runtime/source call sites to `tf::ops`.
- Add missing `#include <api/ops_api.h>` where needed.

### Phase 6
- Migrate unit tests/benchmarks to `tf::ops`.
- Build `tensor_api`, `unit_test`, `benchmark_test`.

### Phase 7
- Grep/confirm no `tf::tensor` member-op usage remains.
- Run targeted tests and finalize this plan/status.

## Risks / invariants
- Preserve `tf::tensor` ownership semantics (`tensor_nodes`, `tensor_to_be_spared`, release tombstone).
- Preserve graph-vs-eager behavior and `graph_flag` semantics.
- Keep `Ops*`/graph internals working with storage tensor pointers.
- Be careful with `operator+`/`operator*` replacements (use existing semantics).
- Exclude `LearnDeep/build` from migration greps.
