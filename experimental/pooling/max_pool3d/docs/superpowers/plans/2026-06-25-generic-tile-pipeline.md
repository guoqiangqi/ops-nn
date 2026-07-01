# MaxPool3d Generic Tile Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add host-selected output tiling, reusable input spans, double-buffered queues, and incremental coordinate traversal while preserving all current fallback behavior.

**Architecture:** Extend shared tiling metadata, select conservative format-aware tiles on Host, and route eligible FP32/FP16 cases through contiguous NDHWC/NCDHW tile kernels. Existing specialized and scalar implementations remain available for unsupported cases.

**Tech Stack:** C++17 Host tiling, Ascend C kernel APIs, PowerShell structural regression checks.

---

### Task 1: Define Failing Structural Expectations

**Files:**
- Modify: `max_pool3d/tests/static_check_project.ps1`

- [x] Add checks for the six new tiling fields, double-buffer depth, generic
  strategy identifiers, and both format-specific tiled kernel entry points.
- [x] Run the checker and confirm it fails because the fields are absent.

### Task 2: Extend Shared Tiling ABI

**Files:**
- Modify: `max_pool3d/op_kernel/max_pool3d_tiling_data.h`
- Modify: `max_pool3d/op_kernel/max_pool3d_common.h`

- [x] Append strategy and tile metadata to `MaxPool3dTilingData`.
- [x] Define conservative UB budgets, strategy IDs, and queue depth two.
- [x] Run the checker and confirm remaining Host/Kernel markers still fail.

### Task 3: Add Host Tile Selection

**Files:**
- Modify: `max_pool3d/op_host/max_pool3d_tiling.cpp`

- [x] Add format-aware tile selection based on dtype size and contiguous span.
- [x] Select blockDim from tile count for the generic tiled strategy.
- [x] Serialize all tile metadata.

### Task 4: Add Generic NDHWC Tile Kernel

**Files:**
- Modify: `max_pool3d/op_kernel/max_pool3d.cpp`

- [x] Read tile metadata in `Init`.
- [x] Add an FP32/FP16 predicate that validates contiguous aligned input spans.
- [x] Load one W input span per KD/KH plane and reuse shifted LocalTensor views.
- [x] Traverse output rows and W tiles with incremental coordinates.

### Task 5: Add Generic NCDHW Tile Kernel

**Files:**
- Modify: `max_pool3d/op_kernel/max_pool3d.cpp`

- [x] Add an FP32/FP16 predicate for contiguous W spans.
- [x] Load each W span once per KD/KH plane.
- [x] Reduce shifted W vectors and preserve existing tail fallback.

### Task 6: Verify

**Files:**
- Verify: `max_pool3d/tests/static_check_project.ps1`

- [x] Run the complete structural checker.
- [x] Inspect all modified files for ABI consistency.
- [x] Document that server-side build, seven accuracy cases, and profiling cases
  remain required because the local machine lacks the Ascend compiler/runtime.
