# KAN-42 Remove redundant TensorOperations / make ops extendable

## Context
- Branch: `KAN-42_remove_redundent_TensorOperation_class`
- Goal: remove redundant `TensorOperations` (`MathLibrary.*`) and make ops extensible using the same registry/factory/registration pattern as callbacks.
- Validation policy: unit tests only (no benchmark runs). Build with `-j $(nproc)`. Commit after every phase. No co-author in commits.

## Status
- [x] Phase 0 - Baseline refactor (already committed)
- [x] Phase 1 - Validation of committed refactor
- [x] Phase 2 - Custom ops extension example + test
- [x] Phase 3 - Cleanup / consistency
- [x] Phase 4 - Raw-pointer ownership / exception-safety hardening
- [x] Phase 5 - Internal execution coordinator (dedupe orchestration)
- [x] Phase 6 - Config-driven op parameter initialization

## Completed phases

### Phase 0 - Baseline refactor (done)
- `tf::ops::behavior` + `tf::ops::config` + `tf::ops::behavior_factory` + `tf::ops::registerBehavior()` + `REGISTER_OPS(...)` added (`LearnDeep/api/ops_api.h`).
- Public `tf::ops::*` functions dispatch through `OpsManager`/`OpsRegistry` (`LearnDeep/api/ops_api.cpp`, `LearnDeep/core/ops/ops_manager.*`, `LearnDeep/core/ops/ops_registry.*`).
- Built-in ops self-register via `REGISTER_OPS` and implement `tf::ops::behavior`.
- `TensorOperations`/`core/framework/MathLibrary.*` removed; graph/runtime uses `tf::ops::behavior`.
- Unit test added: `test/unit/framework/ops_registry.unit.cpp`.

### Phase 1 - Validation (done)
- Built with `cmake --build build -j $(nproc)`.
- `ctest --test-dir build -R OpsRegistryTest --output-on-failure` passed.
- Full non-benchmark suite passed: `ctest --test-dir build -E benchmark_test --output-on-failure` (150/150).

### Phase 2 - Custom ops extension example + test (done)
- Added `custom/ops/negative_op.cpp` (self-registering out-of-tree op via `REGISTER_OPS`).
- Added `custom/test/custom_ops_test.cpp` (load anchor, registration/creation, compute check).
- Wired `custom/CMakeLists.txt` and updated `custom/README.md` (ops section, stale MathLibrary note removed, ownership/ABI caveats documented).
- Fixed existing custom layer/loss examples to use `tf::ops::*` after tensor member-op removal.
- Validation: custom build/tests passed (`ctest --test-dir build/custom --output-on-failure`, 6/6).

### Phase 3 - Cleanup / consistency (done)
- Deduped repeated `opskernel.h` includes in op implementations.
- Build + unit tests passed (no benchmark).

### Phase 4 - Raw-pointer ownership / exception-safety hardening (done)
- `OpsManager::createBehavior()` returns `std::unique_ptr<tf::ops::behavior>`; factories keep the raw-pointer contract and are wrapped at the manager boundary.
- `ops_api.cpp` holds ops, outputs, and `mean` temporaries in `unique_ptr`s until explicit handoff; eager wrapper construction no longer leaks if it throws.
- Graph handoff still uses the existing raw `Ops*` API: `release()` happens only after wiring succeeds.
- Unit/custom ops tests updated for the new return type; custom CMake now discards stale cached framework library paths when the build directory changes.
- Validation: build with `-j $(nproc)`, `OpsRegistryTest` (4/4), custom suite (6/6), full non-benchmark suite (150/150).

### Phase 5 - Internal execution coordinator (done)
- Added an internal `execute(execution_request&)` in `ops_api.cpp` covering creation, input/output binding, output allocation, eager/graph dispatch, node/edge wiring, and ownership handoff.
- Migrated binary/unary wrappers, `matmul`, `pow`, `scale`, `softmax`, and `reducesum` to the coordinator; output-shape overrides and parameter binding remain request hooks.
- `mean` remains composed: its intermediate tensor is graph-owned in graph mode and needs different lifetime handling than a returned public tensor.
- Validation: build with `-j $(nproc)`, `OpsRegistryTest` (4/4), custom suite (6/6), full non-benchmark suite (150/150).

### Phase 6 - Config-driven op parameter initialization (done)
- Added `tf::ops::parameter::reduction_dims` and `std::vector<unsigned>` support to `tf::ops::config`.
- Added a single generic `behavior::configure(const config&)` hook; removed op-specific setters from the public base interface.
- `pow`, `scale`, `softmax`, and `reducesum` registrations configure semantic parameters from config; API wrappers now pass exponent/scale/axis/reduction dims through config.
- `mean` passes keep_dims + reduction axes and scale through config for its two composed ops.
- Internal gradient-graph code now configures `Opsreducesum` reduction dims, `Opspower` exponent, `Opssoftmax` axis, and `Opsscale` factor through `tf::ops::config`; the redundant `initializeReductionDims()`, `initializeExpoent()`, `initializeAxis()`, and `initializeScale()` setters and all their call sites were removed.
- No class-specific parameter setters remain; `configure(const config&)` is the single hook and the base interface does not grow per parameter.
- Added `OpsRegistryTest.BuiltInOpReadsSemanticConfig`.
- Validation: build with `-j $(nproc)`, focused op/registry tests (24/24), custom suite (6/6), full non-benchmark suite (151/151). One earlier full run hit the pre-existing flaky `MathTest.MatrixSubtraction_GraphGradient_Test_6`; it passed 3/3 in isolation and the rerun was clean.

## Planned phases (architectural follow-up)

### Phase 4 - Raw-pointer ownership / exception-safety hardening
**Problem:** `OpsManager::createBehavior()` returns raw `behavior*`; eager path deletes manually; graph path transfers ownership implicitly when node is added/stored. If allocation/binding/graph wiring throws after creation, ops/temp tensors can leak. `mean` composes multiple raw-owned objects.

**Plan:**
- Change `OpsManager::createBehavior()` to return `std::unique_ptr<tf::ops::behavior>` (manager/registry still do not own live ops; they transfer ownership).
- Keep `tf::ops::behavior_factory` raw-pointer factory contract for now (minimal registration churn) and wrap at manager boundary.
- Update `ops_api.cpp` to hold ops/outputs/temp tensors in `std::unique_ptr` until successful handoff.
- Explicit handoff rule:
  - Eager: `compute()` then unique_ptrs clean up automatically.
  - Graph: only `release()` op/output/temp after graph wiring succeeds and graph takes ownership.
- Update unit/custom ops tests for new `createBehavior()` return type.
- Do not widen graph ownership API in this phase (graph still stores raw `Ops*`); contain risk.

**Validation:** build + `OpsRegistryTest` + full `ctest --test-dir build -E benchmark_test --output-on-failure`.

### Phase 5 - Internal execution coordinator (dedupe orchestration)
**Problem:** public `tf::ops::*` functions own execution mechanics (create op, allocate output, init inputs/output, graph/eager branching, node/edge wiring, lifetime). `run_binary`/`run_unary` reduce duplication but `matmul/pow/scale/softmax/reducesum/mean` still duplicate logic.

**Plan:**
- Introduce internal executor helpers in `LearnDeep/api/ops_api.cpp` (internal-only, not public API):
  - common path for: create behavior, bind inputs, allocate/init output, configure/bind params, eager-vs-graph dispatch, ownership handoff.
  - support output-shape override and parameter binding hook.
- Migrate `run_binary`/`run_unary` and special ops (`matmul`, `pow`, `scale`, `softmax`, `reducesum`, `mean`) to shared helpers where practical.
- Keep `reducesum` shape-finalization behavior compatible (it currently reshapes in `initializeoutput()`); do not force eager shape inference redesign in this phase.
- Keep public `tf::ops::*` signatures unchanged.

**Validation:** build + full non-benchmark ctest.

### Phase 6 - Config-driven op parameter initialization
**Problem:** `behavior` exposes op-specific setters (`initializeAxis/Expoent/Scale/ReductionDims`), which does not scale as ops/params grow.

**Plan:**
- Keep execution bindings explicit: `initializeinputs(...)`, `initializeoutput(...)`.
- Move semantic parameters to `tf::ops::config` (axis/exponent/scale/reduction dims/keep_dims) and add a generic config hook (`configure(const config&)` or constructor/config application path) for ops.
- Extend config value support only as needed for existing params (e.g. reduction dims vector) while keeping compatibility.
- Migrate built-in ops + API to pass/read params via config.
- Keep legacy setters as thin compatibility adapters temporarily (or remove if no internal callers remain) to avoid widening the base interface further.
- Leave op-by-name public dispatch handle as a follow-up (requires arity/shape/param metadata contract).

**Validation:** build + full non-benchmark ctest + custom tests.

## Notes / risks
- Semantic op parameters now flow through `tf::ops::config`; `initializeinputs()`/`initializeoutput()` remain the execution bindings. Class-specific setters are only used by internal gradient-graph construction.
- Ops behavior instances are runtime-owned (graph owns after successful wiring; eager path owns until compute completes).
- `mean` remains composed (no dedicated mean op class/registration) unless separated later.
- Custom ops currently have same internal-header/ABI caveat as custom layers; no public op-by-name dispatch handle/API yet.
- Graph currently stores raw `Ops*`; unique_ptr graph ownership is a larger follow-up.
- `MathTest.MatrixSubtraction_GraphGradient_Test_6` is intermittently flaky in full-suite runs (passes in isolation); this predates KAN-42 changes.
