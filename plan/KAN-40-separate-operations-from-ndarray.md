# KAN-40: Separate operations from ndarray/tensor (plan)

## Goal
Refactor the public API so tensor operations are called as free functions under an ops namespace, e.g.:

```cpp
tf::tensor c = tf::ops::matmul(a, b);
```

instead of member-style calls:

```cpp
tf::tensor c = a.matmul(b);
```

This aligns with the issue title: separate operations from `ndarray` (and from the tensor object surface).

## Current architecture (as-is)

### Layers
1. **`ndarray<T>` (storage/base)** — `LearnDeep/core/framework/NDynamicArray.h/.cpp`
   - Owns raw storage/shape/metadata (`data`, dims, dtype, grad flag).
   - No math operations.

2. **`Tensor<T> : ndarray<T>` (core math tensor, global namespace)** — `LearnDeep/core/framework/MathLibrary.h/.cpp`
   - Currently owns operation methods (`matmul`, `add`, `mul`, `div`, `scale`, `pow`, `sqrt`, `relu`, `sigmoid`, `softmax`, `mean`, `reducesum`, `transpose`, etc.).
   - Each op method orchestrates: shape/validation, output allocation, `Ops*` creation, `initializeinputs/initializeoutput` (+ params), then:
     - graph mode: attach nodes/edges to current graph (`GraphManager::instance().getCurrentGraph()`), or
     - eager mode: `compute()` and delete op.
   - Example: `Tensor<T>::matmul()` creates `Opsmatmul`.

3. **`tf::tensor` (public API wrapper)** — `LearnDeep/api/tensor.h/.cpp`
   - Wraps/owns `Tensor<std::float64_t>*` and manages ownership/lifecycle (`tensor_nodes`, `tensor_to_be_spared`, `release()` tombstone semantics).
   - Public methods forward to `Tensor<T>` methods (e.g. `tf::tensor::matmul()` -> `ptr->matmul(...)`).

4. **Op nodes (internal execution/autograd)** — `LearnDeep/core/ops/opskernel.h`, `LearnDeep/core/ops/*.cpp`
   - Concrete `Ops*` classes (`Opsmatmul`, `Opsadd`, etc.) implement compute + `addGradGraph()` and kernel dispatch.
   - Operate on internal `Tensor<std::float64_t>*`, not `tf::tensor`.

5. **Graph/runtime** — `LearnDeep/core/graph/*`
   - `Graph`, `GraphManager`, `GraphContext` manage graph capture/execution/autograd.

### Current matmul flow
`tf::tensor::matmul()` (`api/tensor.cpp`) -> `Tensor<std::float64_t>::matmul()` (`core/framework/MathLibrary.cpp`) -> `Opsmatmul` (`core/ops/matmul.cpp`) -> graph attach or eager compute.

### Notes
- No `tf::ops` namespace exists today.
- Internal/layer code already uses public tensor API in places (e.g. `LearnDeep/layers/dense_layer.cpp` uses `inputs[0].matmul(weight, false)`).
- Tests/benchmarks use member style (`A.matmul(B)`, `A.add(B)`, etc.).

## Target architecture

- **Public ops API:** `namespace tf::ops` free functions taking/returning `tf::tensor` (and primitive params like axis/scale/exponent).
- **`tf::tensor`:** data/ownership/shape/utility wrapper; op methods become thin compatibility wrappers (or removed in a follow-up).
- **`Tensor<T>` / `ndarray<T>`:** remain internal storage/math implementation; op orchestration should not be the primary public-facing design.
- **`Ops*` classes and graph:** remain internal execution/autograd implementation details.

## Prerequisites / decisions

1. **Compatibility mode (default for this implementation): Option A (additive)**
   - Introduce `tf::ops::*`.
   - Keep existing `tf::tensor` member methods as thin wrappers delegating to `tf::ops::*` to avoid breaking all call sites/tests at once.
   - Migrate internal call sites/tests incrementally.
   - Hard-removal of member ops can be a follow-up once migration is complete.

2. **API surface location**
   - Add `LearnDeep/api/ops.h` and `LearnDeep/api/ops.cpp`.
   - Register in `LearnDeep/api/CMakeLists.txt` (`tensor_api` target).
   - Keep include structure acyclic (ops header may include tensor header; tensor header should not depend on ops header).

3. **Signature normalization (preserve behavior)**
   - Use const-correct tensor inputs where possible (e.g. `const tf::tensor&`).
   - Preserve `graph_flag` defaults/semantics.
   - Preserve existing validation/error behavior.

4. **Internal consolidation (recommended, reduces risk)**
   - `MathLibrary.cpp` duplicates graph/eager wiring across ops. Consolidate common wiring/helpers before/while migrating.
   - Not strictly required for the additive public API, but required for a clean separation.

5. **Lifecycle/graph invariants**
   - Preserve `tf::tensor` ownership tracking (`tensor_nodes`, `tensor_to_be_spared`, `release()` tombstone behavior).
   - Preserve GraphManager/GraphContext behavior and eager-vs-graph dispatch.

## Implementation plan (execution order)

### Phase 1 — Add public `tf::ops` API (additive, low risk)
- [ ] Create `LearnDeep/api/ops.h` declaring `namespace tf::ops` functions for existing operations.
- [ ] Create `LearnDeep/api/ops.cpp` implementing functions by delegating to existing `tf::tensor`/internal tensor methods (no behavior change).
- [ ] Add `ops.h/.cpp` to `LearnDeep/api/CMakeLists.txt`.
- [ ] Build `tensor_api`/`unit_test` target(s) to confirm compile.

Ops to cover (initial/full set, matching existing API):
- binary: `add`, `sub`, `mul`, `div`, `matmul`
- unary: `log`, `relu`, `sigmoid`, `sqrt`, `transpose`, `greater_than_zero`
- param/reduction: `pow`, `scale`, `softmax`, `mean`, `reducesum`

### Phase 2 — Compatibility wrappers on `tf::tensor`
- [ ] Update `tf::tensor` member methods in `LearnDeep/api/tensor.cpp` to delegate to `tf::ops::*` (or share one implementation) so the member API remains compatible.
- [ ] Keep method signatures stable.
- [ ] Ensure no include cycles.

### Phase 3 — Migrate internal call sites
- [ ] Replace member-style op calls in internal code (layers/losses/optimizers/custom/api examples) with `tf::ops::*` where appropriate.
- [ ] Known example: `LearnDeep/layers/dense_layer.cpp` (`inputs[0].matmul(weight, false)` -> `tf::ops::matmul(inputs[0], weight, false)`).

### Phase 4 — Migrate tests/benchmarks (mechanical)
- [ ] Update unit tests/benchmarks/custom tests to use `tf::ops::*` style.
- [ ] Optionally keep a small compatibility test for old member style while wrappers exist.

### Phase 5 — Core cleanup (optional follow-up / if time allows)
- [ ] Consolidate duplicated graph/eager orchestration in `LearnDeep/core/framework/MathLibrary.cpp`.
- [ ] Move op orchestration out of `Tensor<T>` methods into internal helpers/free functions.
- [ ] Consider removing member ops from `Tensor<T>`/`tf::tensor` after migration (breaking change).

## Risks / gotchas
- **Include cycles:** `tensor.h` <-> `ops.h` (solve by one-way dependency).
- **Const-correctness drift:** existing signatures are inconsistent; wrappers must remain compatible.
- **Graph/eager parity:** must preserve `graph_flag` and GraphManager-active behavior.
- **Lifecycle/ownership:** tensor wrappers rely on ownership maps/tombstones.
- **Composite ops:** `mean` is composed from reducesum+scale (no dedicated `Opsmean`).
- **Legacy stubs:** some `Tensor` operators (`operator+/-`, `vectoradd`) are inconsistent/stubbed; do not accidentally change behavior.

## Validation
- Build: `cmake --build build -j$(nproc)` (or targeted `tensor_api`/`unit_test`).
- Run relevant unit tests (at minimum matmul/add/mul/scale/reducesum/transpose/mean/graph suites affected by migration).
- Smoke-check graph mode and eager mode paths for representative ops.

## Status
- [x] Branch created: `KAN-40_separate_operations_from_ndarray`
- [x] Plan saved
- [ ] Implementation started
