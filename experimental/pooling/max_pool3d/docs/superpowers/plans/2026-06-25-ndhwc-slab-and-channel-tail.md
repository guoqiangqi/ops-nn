# MaxPool3d NDHWC Slab And Channel-Tail Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add category-based small-channel, channel-tail, and NDHWC D/H/W slab reuse without changing established aligned medium-workload routes.

**Architecture:** Host emits a dedicated slab strategy with D/H/W tile sizes and an aligned channel stride. Kernel packs the input slab once, reduces all output points from UB, and chooses vector-body plus scalar-tail computation.

**Tech Stack:** C++17 Host tiling, Ascend C TPipe/TQue/LocalTensor, PowerShell structural checks.

---

### Task 1: Add Failing Structural Checks

- [x] Require slab strategy constants, six slab dimensions, padded channel,
  Host selector, and Kernel slab entry point.
- [x] Run the checker and observe the expected failure.

### Task 2: Extend Tiling ABI And Host Plan

- [x] Append D/H tile and input slab fields.
- [x] Search divisor tiles that fit input and output queue slots.
- [x] Preserve legacy and existing W-Tile route thresholds.

### Task 3: Implement Packed Slab Kernel

- [x] Load aligned rows with DataCopy and pack unaligned rows once.
- [x] Apply vector Max to aligned channel bodies.
- [x] Apply scalar UB updates to residual channels.
- [x] Copy aligned rows or scalar-write non-aligned output tails.

### Task 4: Verify

- [x] Run structural checks.
- [x] Verify route selection for Cases 01, 02, 05, 06-11.
- [x] Simulate slab indexing for representative small-channel, non-aligned,
  and large-shape inputs.
