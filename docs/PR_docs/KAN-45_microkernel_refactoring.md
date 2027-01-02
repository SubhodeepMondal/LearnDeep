# KAN-45: Microkernel Refactoring

## 1. Objective

Refactor LearnDeep's kernel execution architecture so high-level operation
semantics are separated from backend-specific microkernel implementations.

The refactor introduces a common kernel subsystem that:

- Organizes typed, focused microkernel implementations.
- Registers available implementations and their capabilities.
- Maintains one authoritative inventory of registered kernels.
- Resolves a compatible implementation for an operation request.
- Invokes the selected implementation through a type-erased boundary.

The architecture is intended to support the framework's kernels and Ops
in general. Implementation and migration will be incremental: `add` is the
first vertical slice used to establish and validate the infrastructure.

## Special note

Do not add/modify any new kernel only use/migragte existing microkernel.

## 2. Target Directory Layout

### Public API

```text
api/
└── kernel_api.h
```

### Kernel infrastructure and implementations

```text
core/kernels/
├── kernel_registration.hpp
├── kernel_registration.cpp
├── kernel_manager.hpp
├── kernel_manager.cpp
├── kernel_dispatcher.hpp
├── kernel_dispatcher.cpp
├── gpu_kernel_signature.hpp
├── kernel_signatures.hpp
├── add_cpu_microkernels.cpp
├── add_avx2_microkernels.cpp
└── add_gpu_microkernels.cpp
```

The `add_*_microkernels.cpp` files are the initial concrete implementations.
As more Ops are migrated, their microkernel implementation files can be
added following the same organization. The infrastructure files should
remain operation-independent wherever practical.

## 3. Architectural Responsibilities

| Component | Responsibility |
|---|---|
| Ops | Define operation semantics, validate inputs and prepare an execution request. |
| Microkernels | Perform focused, low-level computation for a particular implementation/backend. |
| Kernel registration | Make a concrete implementation known to the kernel subsystem by registering its identity, capabilities and callable adapter. |
| Kernel Manager | Own the authoritative inventory of registered kernels and provide lookup/candidate discovery. |
| Dispatcher | Resolve a suitable registered implementation for a request and invoke it. |
| Adapters | Bridge typed free-function implementations to the dispatcher's type-erased invocation contract. |
| Public Kernel API | Expose the supported kernel-subsystem entry point to Ops and other permitted framework components without exposing internal management details. |

### 3.1 Ops

Ops own the meaning and validity of an operation, not the choice of a
backend-specific implementation.

An Op is responsible for:

1. Validating operation-specific semantic requirements.
2. Validating operand count, shapes, broadcasting rules and other relevant
   input constraints.
3. Determining the required dtype/device and preparing the execution
   arguments/request.
4. Requesting execution through the public kernel API.
5. Reporting semantic errors and propagating execution failures.

Ops must not directly select or call scalar CPU, AVX2, CUDA, or other
backend-specific microkernels.

### 3.2 Microkernels

Microkernels implement the low-level computation requested by an Op.

Design constraints:

- Keep implementations typed and focused.
- Prefer free functions over an unnecessary object hierarchy for individual
  kernels.
- Keep backend-specific implementation details inside the relevant
  microkernel/backend implementation.
- Use templated implementations where appropriate and specialized
  implementations where required by the backend or operation.
- Do not make microkernels responsible for validating the full semantics
  of a high-level operation.
- Keep registration and dispatch policy out of the mathematical kernel body.

A microkernel's invocation arguments describe the concrete work to perform;
they are distinct from the metadata used to identify and discover that
implementation.

### 3.3 Kernel Registration

Registration is the mechanism by which an implementation becomes
discoverable by the kernel subsystem.

The registration layer should:

- Provide a consistent registration contract.
- Accept kernel identity/capability metadata and an invocation adapter.
- Forward registrations to the Kernel Manager.
- Define and report duplicate or conflicting registrations.
- Support typed free functions, including templated implementations through
  suitable adapters or explicit instantiations.

Registration should not become a second inventory of kernels. The Kernel
Manager owns the inventory.

The initialization strategy (for example, explicit registration during
framework initialization versus static registration) remains a design
decision to settle before implementation. Static initialization and linker
behavior should be considered, especially for implementations in separate
translation units and CUDA-enabled builds.

### 3.4 Kernel Manager

The Kernel Manager is the **single source of truth for registered kernel
capabilities and implementation records**.

It should:

- Store registered kernel descriptors/records.
- Maintain the association between kernel identity, capability metadata and
  the type-erased callable/adapter.
- Provide lookup or candidate-discovery operations for a request.
- Enforce registration consistency, including duplicate/conflicting entries.
- Report when no registered implementation satisfies a request.

The Manager owns inventory and discovery. It should not execute kernels,
validate Tensor-level operation semantics, or contain backend selection
policy that belongs to the Dispatcher.

### 3.5 Kernel Dispatcher

The Dispatcher connects an execution request to a registered implementation.

It should:

1. Receive a request through the public kernel API.
2. Query the Kernel Manager for compatible registered candidates.
3. Resolve a candidate according to the supported selection policy.
4. Invoke the selected type-erased adapter/callable.
5. Return results or propagate a well-defined failure.

Start with a simple, deterministic selection policy. More sophisticated
prioritization should be introduced only when there is a concrete need to
choose among multiple compatible implementations.

### 3.6 Adapters and Type-Erased Invocation

Concrete microkernels can remain ordinary typed free functions. They do not
need to inherit from a common virtual base class merely to support runtime
dispatch.

A registration adapter should bind a concrete function (including its
required template instantiation) to a common type-erased invocation
contract. The manager stores that callable as part of the registered
implementation record, and the Dispatcher invokes it after resolution.

The exact erased argument/result representation is an implementation
decision to settle during the signature and registration phases. It should
be type-safe at the boundary and should not leak backend-specific function
signatures into Ops.

## 4. File-by-File Responsibilities

This section defines the intended ownership of the files in the target
layout. It describes responsibilities, not final class or function names.

### 4.1 `api/kernel_api.h`

Public entry point for requesting kernel execution.

It should:

- Expose the minimal API that Ops need to submit an execution request.
- Expose only public request/argument/result types that callers must know.
- Hide direct access to Kernel Manager internals and registration details.
- Avoid exposing backend-specific microkernel functions to Ops.

It should not contain the registry implementation, kernel inventory,
registration macros, or concrete microkernel bodies.

### 4.2 `core/kernels/kernel_registration.hpp/.cpp`

Registration interface and its non-template implementation.

The header should define the registration-facing contract and any small
registration helpers/templates needed to adapt typed free functions. The
source file should implement non-template registration behavior and forward
validated registration records to the Kernel Manager.

It should own registration mechanics, not the long-term kernel inventory
(that belongs to the Manager) or implementation selection (that belongs to
the Dispatcher).

### 4.3 `core/kernels/kernel_manager.hpp/.cpp`

Authoritative registry of available kernel implementations.

The header should declare the manager interface and the data structures
needed to describe/store registered entries. The source file should
implement storage, registration consistency checks, and lookup/candidate
discovery.

The Manager should not invoke the stored implementation. It returns a
registered candidate/record for the Dispatcher to use.

### 4.4 `core/kernels/kernel_dispatcher.hpp/.cpp`

Resolution and invocation layer.

The header should declare the dispatch request and execution-facing
interface, subject to the public/private boundary established by
`kernel_api.h`. The source file should implement candidate resolution,
selection policy, and invocation of the selected type-erased callable.

It should not own a separate registry or duplicate capability metadata.

### 4.5 `core/kernels/kernel_signatures.hpp`

Common, backend-independent kernel identity and signature definitions.

This file should contain the shared vocabulary used to describe and request
kernels, such as (subject to final design):

- Operation identity.
- Data type identity.
- Device/backend identity.
- Implementation identity or implementation-kind information, if needed.
- Common kernel signature/request metadata.

Keep implementation identity distinct from invocation arguments. A kernel
signature identifies the kind of implementation being requested; invocation
arguments describe the actual buffers, dimensions, strides, and other
per-call data.

The precise fields and uniqueness key must be finalized before the
registration contract is implemented.

### 4.6 `core/kernels/gpu_kernel_signature.hpp`

GPU-specific execution/signature metadata that is not part of the common
backend-independent signature.

Potential contents include GPU launch-related information such as grid and
block dimensions, shared-memory requirements, or stream-related execution
metadata, if the chosen invocation model requires them.

Do not put general kernel identity or common operation/dtype/device metadata
here. Keep this file limited to GPU-specific concerns and avoid adding fields
that the initial GPU implementation does not need.

### 4.7 Microkernel implementation files

These files contain concrete low-level implementations and any local
backend-specific helpers needed by those implementations.

- `add_cpu_microkernels.cpp`: scalar CPU implementations of addition.
- `add_avx2_microkernels.cpp`: AVX2 implementations of addition, including
  vector processing and any required remainder handling.
- `add_gpu_microkernels.cpp`: GPU addition implementation and its backend-
  specific launch wrapper/configuration.

These files should not own global registration policy, the Kernel Manager,
or dispatch selection. Their implementations become discoverable through
the registration pipeline.

As additional Ops are migrated, add corresponding implementation files
(e.g. operation/backend-specific microkernel translation units) without
changing the responsibilities of the shared infrastructure.

## 5. Registration and Capability Model

Registration is the sole mechanism by which a microkernel becomes
discoverable. Avoid a second capability table in Ops, the Dispatcher, or
backend-specific code.

The initial capability model should include only what is required to
identify and select the first implementations. At minimum, the design must
account for:

- Operation identity.
- Data type/signature.
- Device/backend.

The design must also decide whether implementation kind (for example,
scalar CPU versus AVX2) is part of the unique identity, a selection
attribute, or both. It should allow multiple implementations to exist for
the same operation/dtype/device combination when that is a legitimate
configuration.

Do not assume that `operation + dtype + device + implementation` is
necessarily the final uniqueness key until duplicate and multi-candidate
behavior have been specified.

### Potential future capability metadata

These are possible extensions, not requirements for the initial vertical
slice:

- Memory layout and strides.
- Alignment requirements.
- Broadcasting support or constraints.
- CPU architecture/features and runtime feature availability.
- Workspace requirements.
- Determinism guarantees.
- Other operation- or backend-specific constraints.

Add metadata when a concrete kernel or resolution requirement needs it.
Do not implement speculative capability systems in advance.

## 6. High-Level Execution and Registration Flows

### 6.1 Registration flow

```text
Concrete typed microkernel
          |
          v
Registration adapter
          |
          v
Kernel registration interface
          |
          v
Kernel Manager
          |
          v
Authoritative registered-kernel inventory
```

### 6.2 Execution flow

```text
             Op
              |
              v
   Validate operation semantics
              |
              v
   Prepare kernel execution request
              |
              v
       Public Kernel API
              |
              v
        Dispatcher
              |
              v
     Kernel Manager lookup
              |
              v
     Resolve compatible entry
              |
              v
  Type-erased adapter / callable
              |
              v
      Typed microkernel
              |
              v
            Result
```

**Ops request a computation; they do not select or call a backend-specific
microkernel directly.**

## 7. Phased Implementation Plan

The architecture is generalized for all kernels and Ops, but the initial
implementation is deliberately limited to `add`. Each phase should produce
a testable result before the next phase begins.

### Phase 1 — Define kernel concepts and signatures

- Define the common kernel identity and signature vocabulary in
  `kernel_signatures.hpp`.
- Define the minimum request metadata needed to identify an implementation.
- Decide how operation, dtype, device/backend, and implementation kind are
  represented.
- Decide the uniqueness/duplicate-registration rules, including how
  multiple implementations for one operation/dtype/device are represented.
- Define the boundary between identity metadata and per-invocation arguments.
- Define GPU-specific signature/execution metadata separately in
  `gpu_kernel_signature.hpp`, only where required.

**Exit condition:** A kernel implementation and an execution request can be
described consistently without coupling the description to the Manager or
to a concrete microkernel function signature.

### Phase 2 — Define the invocation and adapter contract

- Define the common type-erased invocation contract used by the Dispatcher.
- Define how typed free functions and template instantiations are adapted
  to that contract.
- Define how invocation arguments and results/errors cross the erased
  boundary.
- Ensure the contract can represent the initial CPU, AVX2, and GPU `add`
  implementations without introducing a virtual microkernel hierarchy.

**Exit condition:** A typed microkernel can be wrapped in an adapter that
satisfies the common invocation contract.

### Phase 3 — Implement registration

- Define the registration interface in `kernel_registration.hpp`.
- Implement non-template registration behavior in
  `kernel_registration.cpp`.
- Accept identity/capability metadata together with the adapted callable.
- Forward registrations to the Kernel Manager.
- Define duplicate/conflicting registration behavior and error reporting.
- Choose and implement the registration lifecycle (explicit initialization
  or another deliberate mechanism); account for translation-unit and linker
  behavior.

**Exit condition:** A concrete adapted microkernel can be registered through
one consistent mechanism, and registration makes it available to the
Manager's inventory.

### Phase 4 — Implement the Kernel Manager

- Implement the authoritative registered-kernel inventory.
- Store each entry's identity/capability metadata and invocation adapter.
- Implement lookup/candidate discovery from a kernel request.
- Enforce the registration uniqueness rules established in Phase 1.
- Return a clear result when no compatible implementation is registered.
- Keep execution and selection policy out of the Manager.

**Exit condition:** Registered entries can be discovered by request, and
unregistered implementations cannot be discovered through a parallel
fallback table.

### Phase 5 — Implement the Dispatcher and public API

- Implement the Dispatcher interface and resolution path.
- Query the Manager for compatible candidates.
- Apply the initial simple and deterministic selection policy.
- Invoke the selected adapter through the type-erased contract.
- Define and propagate lookup, resolution, and invocation failures.
- Expose the required execution entry point through `api/kernel_api.h`.
- Keep Manager and registration internals out of the Ops-facing API.

**Exit condition:** A caller can submit a valid request through the public
API and execute a registered typed microkernel without knowing its concrete
backend function signature.

### Phase 6 — Implement and register the `add` vertical slice

- Implement or adapt scalar CPU `add` in `add_cpu_microkernels.cpp`.
- Implement or adapt AVX2 `add` in `add_avx2_microkernels.cpp`.
- Implement or adapt GPU `add` in `add_gpu_microkernels.cpp`.
- Register each supported dtype/backend/implementation combination using
  the same registration pipeline.
- Route the Add Op through the public Kernel API.
- Keep shape, broadcasting, dtype, and other operation-semantic validation
  in the Add Op or its existing semantic layer.
- Ensure the Add Op does not branch on or directly call backend-specific
  implementations.

**Exit condition:** Add executes through registration → discovery →
resolution → invocation for each implementation supported by the build and
runtime environment.

### Phase 7 — Tests and hardening of the vertical slice

Test the infrastructure independently and as an end-to-end path:

- Registration adds an implementation to the Manager inventory.
- Duplicate/conflicting registrations follow the defined policy.
- Lookup finds compatible registered implementations.
- Lookup reports no match for unsupported requests.
- Multiple compatible candidates are handled according to the defined
  selection policy.
- The Dispatcher invokes the selected adapter correctly.
- CPU scalar `add` produces correct results.
- AVX2 `add` produces correct results when built and available.
- GPU `add` produces correct results when built and available.
- Unsupported dtype/device/backend requests fail before invalid kernel
  execution.
- Add Op preserves its semantic validation and does not depend on backend
  implementation details.

**Exit condition:** The complete registration → discovery → resolution →
invocation path is covered by tests, including supported and unsupported
requests.

### Phase 8 — Generalize the migration to other Ops and kernels

After the `add` vertical slice is stable:

- Migrate additional Ops incrementally using the established public API and
  registration/dispatch contract.
- Add operation-specific microkernel implementation files as needed.
- Reuse the common registration, Manager, Dispatcher, signature, and
  adapter infrastructure.
- Add capability metadata only when a migrated kernel requires it.
- Add tests for each newly migrated operation and backend.
- Revisit abstractions only when experience from multiple migrated Ops
  demonstrates a concrete limitation.

**Exit condition:** Additional Ops can be integrated by implementing and
registering their microkernels and routing their Ops through the same
kernel API, without duplicating registry or dispatch infrastructure.

## 8. Initial Scope and Explicit Non-Goals

### Initial implementation scope

The first implementation is the `add` vertical slice and the shared
infrastructure needed to support it:

- Common kernel signatures and GPU-specific signature boundary.
- Type-erased invocation and adapters.
- Registration interface and lifecycle.
- Kernel Manager inventory and lookup.
- Dispatcher resolution and invocation.
- Public Kernel API.
- CPU scalar, AVX2, and GPU `add` implementations where supported.
- Unit and end-to-end tests for the above.

### Explicit non-goals for this refactor's initial phases

Do not expand the first vertical slice into unrelated framework redesign:

- Migrating all Ops before `add` proves the architecture.
- Autograd changes.
- Graph optimization or graph execution redesign.
- Memory-pool implementation or redesign.
- General-purpose kernel scheduling.
- Advanced autotuning or performance-based selection.
- Speculative metadata or capability systems without a concrete use case.
- A virtual class hierarchy for every microkernel without a demonstrated need.

These are not necessarily permanent exclusions from LearnDeep; they are
outside the initial kernel-infrastructure implementation.

## 9. Acceptance Criteria

### Shared infrastructure

1. Kernel identity and capability metadata are defined independently of
   concrete implementation functions.
2. Typed free-function microkernels can be adapted to a common type-erased
   invocation contract.
3. Registration is the sole mechanism that makes implementations
   discoverable.
4. The Kernel Manager is the single source of truth for registered
   implementations and their capabilities.
5. The Dispatcher resolves and invokes registered implementations without
   maintaining a separate inventory.
6. Ops-facing code uses the public Kernel API rather than internal Manager
   or registration details.
7. Duplicate registration, missing implementation, and invocation failure
   behavior are defined and tested.

### Initial `add` vertical slice

8. Add Op owns operation-semantic validation.
9. CPU scalar, AVX2, and GPU `add` implementations use the same registration
   and dispatch pipeline where supported.
10. Add Op does not know which backend-specific implementation is selected.
11. Tests cover registration, lookup, resolution, invocation, supported
    execution, and unsupported requests.

### Generalization

12. The shared infrastructure is not structurally tied to `add`.
13. Additional Ops can be migrated incrementally without redesigning the
    registration/Manager/Dispatcher pipeline for each operation.

## 10. Design Constraints

- Preserve the distinction between **operation semantics** and **kernel
  implementation**.
- Keep microkernels typed and focused.
- Keep registration as the only discoverability mechanism.
- Keep registered-kernel inventory and capability ownership centralized in
  the Kernel Manager.
- Keep implementation resolution and invocation in the Dispatcher.
- Avoid backend-specific implementation branching inside Ops.
- Keep the public Kernel API narrower than the internal infrastructure.
- Keep kernel identity/signature metadata separate from per-invocation
  arguments.
- Do not introduce a virtual object hierarchy for microkernels unless a
  concrete requirement justifies it.
- Do not build speculative scheduling, optimization, or metadata systems.
- Establish the architecture with `add` before migrating other Ops.

## 11. Deferred Follow-up Work

Potential follow-up work after the initial vertical slice includes:

- Migrating the remaining Ops and their kernels.
- Extending capability metadata for concrete layout, alignment, feature,
  workspace, or determinism requirements.
- Supporting more backend implementations and device-specific execution
  metadata.
- Introducing more sophisticated selection policies if multiple compatible
  implementations require prioritization.
- Evaluating registration performance, initialization lifecycle, and
  registry ownership as the number of kernels grows.
- Revisiting common abstractions after multiple Ops have adopted the design.

These are follow-up considerations, not reasons to enlarge the first
implementation prematurely.

## 12. Core Architectural Principle

**Ops define what computation is valid. Microkernels define how the
computation is performed. Registration makes implementations discoverable.
The Kernel Manager owns the authoritative inventory. The Dispatcher resolves
and invokes a registered implementation. The public Kernel API provides the
boundary through which Ops request execution.**

The architecture is intended for all kernels and Ops, but it should be
proven through one complete, testable `add` execution path before being
expanded incrementally across LearnDeep.
