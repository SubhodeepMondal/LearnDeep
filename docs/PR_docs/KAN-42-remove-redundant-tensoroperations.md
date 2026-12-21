# KAN-42 Remove redundant TensorOperations / make ops extendable

## Context
- Branch: `KAN-42_remove_redundent_TensorOperation_class`
- Goal: remove redundant `TensorOperations` (`MathLibrary.*`) and make ops extensible using the same registry/factory/registration pattern as callbacks.

## Current state (already on branch)
- `tf::ops::behavior` + `tf::ops::config` + `tf::ops::behavior_factory` + `tf::ops::registerBehavior()` + `REGISTER_OPS(...)` added (`LearnDeep/api/ops_api.h`).
- Public `tf::ops::*` functions dispatch through `OpsManager`/`OpsRegistry` (`LearnDeep/api/ops_api.cpp`, `LearnDeep/core/ops/ops_manager.*`, `LearnDeep/core/ops/ops_registry.*`).
- Built-in ops self-register via `REGISTER_OPS` and implement `tf::ops::behavior`.
- `TensorOperations`/`core/framework/MathLibrary.*` removed; graph/runtime uses `tf::ops::behavior`.
- Unit test added: `test/unit/framework/ops_registry.unit.cpp`.

## Execution plan (phase-wise)

### Phase 0 - Plan
- Save this plan under `docs/PR_docs/`.
- Commit: `KAN-42 docs: add PR execution plan`.

### Phase 1 - Validate committed refactor (no benchmarks)
- Build: `cmake --build build -j $(nproc)`
- Run focused tests: `ctest --test-dir build -R OpsRegistryTest --output-on-failure`
- Run all unit tests (no benchmark): `ctest --test-dir build -E benchmark_test --output-on-failure`
- If failures are caused by this refactor, fix and commit: `KAN-42 fix: <issue>`.

### Phase 2 - Custom ops extension example + test
- Add `custom/ops/` self-registering plugin example (out-of-tree op using `REGISTER_OPS` and `tf::ops::behavior`).
- Add standalone custom test under `custom/test/` that loads plugin, confirms registration/dispatch, and validates compute result.
- Wire plugin/test in `custom/CMakeLists.txt`.
- Update `custom/README.md` (add ops section; remove stale MathLibrary reference; document ownership/ABI limitations).
- Build + run unit tests (no benchmark): `cmake --build build -j $(nproc)` and `ctest --test-dir build -E benchmark_test --output-on-failure`.
- Commit: `KAN-42 custom: add custom ops plugin and test`.

### Phase 3 - Cleanup / consistency
- Remove duplicate/stale includes and minor leftovers from refactor.
- Keep behavior/API stable; no functional behavior change intended.
- Build + run unit tests (no benchmark).
- Commit: `KAN-42 cleanup: tidy ops refactor leftovers`.

## Validation policy
- Only unit tests for validation (no benchmark runs).
- Use `-j $(nproc)` for builds.

## Notes / risks
- Ops behavior instances are raw-owned by graph/runtime (factory returns `behavior*`); this matches current eager/graph lifetime.
- `mean` remains composed in `tf::ops::mean` (no dedicated mean op class/registration).
- Custom ops currently have the same ABI/internal-header caveat as custom layers (no clean public-header-only stable ABI / no op-by-name public dispatch handle).
