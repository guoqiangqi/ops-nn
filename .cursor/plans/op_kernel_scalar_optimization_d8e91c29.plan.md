---
name: Op Kernel Scalar Optimization
overview: Optimize op_kernel code by reducing scalar processing through bitfield structures for register settings, reordering tiling data structures, and offloading redundant computations from op_kernel to op_host. Keep arch32 unchanged.
todos:
  - id: precompute-load3d-regs
    content: Pre-pack Load3D config1 register (xt_) in op_host, pass via tiling
    status: completed
  - id: bitfield-tiling-flags
    content: Replace individual uint8_t flag fields in TConv2DTiling with bitfield struct
    status: completed
  - id: precompute-k-direction
    content: Move InitKDirectionValue CeilDiv/AlignB/modulo to op_host tiling
    status: completed
    dependencies:
      - bitfield-tiling-flags
  - id: precompute-loop-bounds
    content: Pre-compute ddr2l0LoopK, maxKL0Iter, kL0Tail, and M/HW tail values in op_host
    status: completed
    dependencies:
      - precompute-k-direction
  - id: inline-batch-sizes
    content: Pre-compute fmapOneBatchSize, outputOneBatchSize, dilatedKernelH/W in op_host
    status: completed
    dependencies:
      - bitfield-tiling-flags
  - id: reorder-tiling-struct
    content: Reorder TConv2DTiling/TConv3DTiling fields by kernel access pattern
    status: pending
    dependencies:
      - precompute-load3d-regs
      - bitfield-tiling-flags
      - precompute-loop-bounds
      - inline-batch-sizes
  - id: eliminate-init-copy
    content: Remove redundant InitBaseValue copies, use convTiling-> directly
    status: pending
    dependencies:
      - reorder-tiling-struct
  - id: narrow-ctx-widths
    content: Narrow ContextData uint64_t fields to uint32_t/uint16_t where safe
    status: in_progress
    dependencies:
      - eliminate-init-copy
  - id: apply-conv3d
    content: Apply same optimizations to conv3d_v2, conv3d_backprop, deformable_conv2d
    status: pending
    dependencies:
      - narrow-ctx-widths
  - id: update-tests
    content: Update test tiling_def headers and UT to match new struct layouts
    status: completed
    dependencies:
      - apply-conv3d
---

# Op Kernel Scalar Processing Optimization Plan

---

## Scope

Optimize all **op_kernel** code under `conv/` (arch35 only; arch32 untouched). The changes split into two coordinated parts: (A) host-side tiling struct changes, (B) kernel-side code simplification that consumes them.

---

## 1. Pre-Pack Load3D Config1 Register (`xt_`) in op_host

**Problem**: The Load3D instruction config1 register is built via 8 shift-and-mask operations every iteration in the kernel, using values (strideW, strideH, kernelW, kernelH, dilationW, dilationH) that are constant per-operator invocation.

Current kernel code in [conv_instr_hw_mode_impl.h](conv/common/op_kernel/arch35/conv_instr_hw_mode_impl.h) and [conv_instr_m_mode_impl.h](conv/common/op_kernel/arch35/conv_instr_m_mode_impl.h):

```cpp
xt_ = ((static_cast<uint64_t>(self_->ctx.convTiling->strideW) & MASK_6) << 0) |
      ((static_cast<uint64_t>(self_->ctx.convTiling->strideH) & MASK_6) << STRIDEH_OFFSET) |
      ((static_cast<uint64_t>(self_->ctx.kernelW) & MASK_8) << KERNELW_OFFSET) |
      ((static_cast<uint64_t>(self_->ctx.kernelW) & NINTH_BIT_MASK) << KERNELW_HIGHEST_BIT_OFFSET) |
      ((static_cast<uint64_t>(self_->ctx.kernelH) & MASK_8) << KERNELH_OFFSET) |
      ((static_cast<uint64_t>(self_->ctx.kernelH) & NINTH_BIT_MASK) << KERNELH_HIGHEST_BIT_OFFSET) |
      ((static_cast<uint64_t>(self_->ctx.convTiling->dilationW) & MASK_8) << DILATIONW_OFFSET) |
      ((static_cast<uint64_t>(self_->ctx.convTiling->dilationH) & MASK_8) << DILATIONH_OFFSET);
```

**Action**:

- Add a `uint64_t load3dConfig1Base` field to `TConv2DTiling` and `TConv3DTiling` (host tiling structs).
- Pre-compute the static portion (everything except `channelSize_ << CIN_OFFSET`) in op_host tiling code.
- In kernel, `xt_` becomes: `xt_ = convTiling->load3dConfig1Base | ((channelSize_ & MASK_16) << CIN_OFFSET)`.
- This eliminates ~7 shift/mask operations per kernel iteration.
- Apply same pattern to `LoadAL0ToolsMMode` and `LoadAL0ToolsHWMode`.

**Files to change**:

- Host: tiling struct definitions and tiling algorithm code in `conv/common/op_host/op_tiling/arch35/`
- Kernel: [conv_instr_hw_mode_impl.h](conv/common/op_kernel/arch35/conv_instr_hw_mode_impl.h), [conv_instr_m_mode_impl.h](conv/common/op_kernel/arch35/conv_instr_m_mode_impl.h)
- Test: [conv2d_v2_tiling_def.h](conv/conv2d_v2/tests/ut/op_kernel/conv2d_v2_tiling_def.h), [conv3d_v2_tiling_data.h](conv/conv3d_v2/op_kernel/conv3d_v2_tiling_data.h)

---

## 2. Bitfield Structure for Tiling Flags

**Problem**: `TConv2DTiling` has 14 individual `uint8_t` flag fields (`biasFullLoadFlag`, `fixpParamsFullLoadFlag`, `hf32Enable`, `hf32TransMode`, `hasBias`, `hasScale`, `dualOutput`, `quantMode0`, `reluMode0`, `clipMode0`, `quantMode1`, `reluMode1`, `clipMode1`, `roundMode`, etc.) totaling 14+ bytes. These are accessed individually, causing scattered scalar loads.

**Action**:

- Define a bitfield struct packing all flags into a single `uint32_t`:
```cpp
struct ConvTilingFlags {
    uint32_t biasFullLoadFlag  : 1;  // 0
    uint32_t fixpParamsFullLoadFlag : 1;  // 1
    uint32_t hf32Enable        : 1;  // 2
    uint32_t hf32TransMode     : 1;  // 3
    uint32_t hasBias           : 1;  // 4
    uint32_t hasScale          : 1;  // 5
    uint32_t dualOutput        : 1;  // 6
    uint32_t quantMode0        : 2;  // 7-8
    uint32_t reluMode0         : 2;  // 9-10
    uint32_t clipMode0         : 2;  // 11-12
    uint32_t quantMode1        : 2;  // 13-14
    uint32_t reluMode1         : 2;  // 15-16
    uint32_t clipMode1         : 2;  // 17-18
    uint32_t roundMode         : 2;  // 19-20
    uint32_t iterateMNOrder    : 1;  // 21
    uint32_t reserved          : 10; // 22-31
};
```

- Replace 14 separate `uint8_t` fields with `ConvTilingFlags flags`.
- Reduces tiling struct size by ~10 bytes and enables single-load flag access.
- Similarly for `pBufferFlag` which is already packed but extracted manually: define a proper bitfield struct for it too.

**Files to change**:

- Tiling struct definitions: [conv2d_v2_tiling_def.h](conv/conv2d_v2/tests/ut/op_kernel/conv2d_v2_tiling_def.h), [conv3d_v2_tiling_data.h](conv/conv3d_v2/op_kernel/conv3d_v2_tiling_data.h)
- All kernel files accessing these flags (grep for `convTiling->quantMode`, `convTiling->hasBias`, etc.)
- Op_host tiling code that sets these flags

---

## 3. Offload K/M/N Direction Init Calculations to op_host

**Problem**: `InitKDirectionValue`, `InitMDirectionValue`, `InitHoDirectionValue`, `InitWoDirectionValue`, `InitCoDirectionValue` in [conv2d_v2_common_func.h](conv/conv2d_v2/op_kernel/arch35/conv2d_v2_common_func.h) perform heavy scalar math (CeilDiv, AlignB, modulo) that depend only on tiling parameters and singleCore values -- all deterministic from the host side.

For example, `InitKDirectionValue` computes ~20 derived values:

```cpp
self->ctx.maxKAL1Iter = CeilDiv(totalKAlignK0, self->ctx.convTiling->kAL1) - 1;
self->ctx.maxKBL1Iter = CeilDiv(totalKAlignK0, self->ctx.convTiling->kBL1) - 1;
self->ctx.ddr2l0LoopK = CeilDiv(totalKAlignK0, self->ctx.convTiling->kL0);
self->ctx.kAL1Tail = ...;
self->ctx.kBL1Tail = ...;
self->ctx.kL0Tail = ...;
self->ctx.multiKAL1 = ...;
self->ctx.multiKBL1 = ...;
// ... plus lastLoopK positions, BL1AlignK0Tail, etc.
```

**Action**:

- Add the following pre-computed fields to `TConv2DTiling` / `TConv3DTiling`:
  - `maxKAL1Iter`, `maxKBL1Iter`, `maxKL0Iter`, `ddr2l0LoopK`
  - `kAL1Tail`, `kBL1Tail`, `kL0Tail`, `kAL0Tail`
  - `multiKAL1`, `multiKBL1`
  - `lastLoopKAL1StartPos`, `lastLoopKBL1StartPos` (for preload)
  - `kAL1AlignK0Tail`, `kBL1AlignK0Tail`
  - `lastLoopKAL1StartPosTail`, `lastLoopKBL1StartPosTail`
- For M-direction: `maxMAL1Iter`, `maxML0Iter`, `mAL1Tail`, `mAL0Tail`, `ddr2l1LoopM`, `l12l0LoopM`
- For HW-direction: `maxHoL1Iter`, `maxWoL1Iter`, `maxHoL0Iter`, `maxWoL0Iter`, tail values
- For N-direction: `maxNBL1Iter`, `maxNL0Iter`, tail values
- Compute these in the host-side tiling algorithm, then the kernel Init functions become simple loads from the tiling struct.

NOTE: The `singleCore*` values for tail blocks are set by `SetSingleOutputShape` at runtime (per-core), which calls these init functions again. Two approaches:

  1. **Preferred**: Pre-compute the non-tail values in op_host (the common case), and only recompute in kernel for actual tail cores (the `unlikely` path). This saves scalar ops on the majority of cores.
  2. **Alternative**: Pre-compute per-core tiling (per blockIdx), which would require array-based tiling or per-core tiling generation in op_host.

**Files to change**:

- Host: tiling algorithm files in `conv/common/op_host/op_tiling/arch35/`
- Kernel: [conv2d_v2_common_func.h](conv/conv2d_v2/op_kernel/arch35/conv2d_v2_common_func.h), equivalent conv3d files, [conv_common_func.h](conv/common/op_kernel/arch35/conv_common_func.h)

---

## 4. Pre-compute `fmapOneBatchSize` and `outputOneBatchSize`

**Problem**: These are computed in the kernel (`CalcStartAddrCommon`):

```cpp
convOps->fmapOneBatchSize = convRunInfo->cin * din * hwIn;
convOps->outputOneBatchSize = convRunInfo->cout * dout * hwOut;
```

And again in `InitBaseValue`:

```cpp
self->ctx.fmapOneBatchSize = orgCi * orgHi * orgWi;
self->ctx.outputOneBatchSize = orgCo * orgHo * orgWo;
```

These values are fully deterministic from op_host.

**Action**: Add `fmapOneBatchSize` and `outputOneBatchSize` to `TConv2DTiling` / `TConv3DTiling`, computed in op_host.

---

## 5. Eliminate Redundant `InitBaseValue` Copy to Context

**Problem**: `InitBaseValue` in [conv2d_v2_common_func.h](conv/conv2d_v2/op_kernel/arch35/conv2d_v2_common_func.h) copies 9+ fields from `convTiling` to `ctx`:

```cpp
self->ctx.orgCi = self->ctx.convTiling->orgCi;
self->ctx.orgHi = self->ctx.convTiling->orgHi;
// ... etc.
```

Then all kernel code reads from `ctx`. This double-stores values that are already in the tiling struct.

**Action**: Replace `ctx.orgCi` / `ctx.orgHi` / etc. usage across kernel code with direct `convTiling->orgCi` / `convTiling->orgHi`. Remove the corresponding context fields and the copy code. This reduces init-time scalar stores and context struct size.

NOTE: Ensure fields that are genuinely mutable (e.g., `singleCoreCi` which may be overwritten for tail cases) remain in context.

---

## 6. Narrow ContextData Field Widths

**Problem**: The `ContextData` struct in [conv_config.h](conv/common/op_kernel/arch35/conv_config.h) uses `uint64_t` for ~60 fields. Most values (loop counters, iteration indices, tile sizes) never exceed 32 bits. This doubles register pressure for scalar operations.

For example:

```cpp
uint64_t mStartPos = 0;         // M position in HoWo space -- fits uint32
uint64_t singleCoreM = 0;       // M per core -- fits uint32
uint64_t mAL1Iter = 0;          // iteration counter -- fits uint16
uint64_t maxMAL1Iter = 0;       // max iterations -- fits uint16
```

**Action**:

- Change iteration counters (`*Iter`, `max*Iter`) to `uint32_t` or `uint16_t`.
- Change loop counts (`ddr2l1Loop*`, `l12l0Loop*`, `ddr2l0LoopK`) to `uint32_t`.
- Change tile sizes (`mAL1`, `mL0`, `kAL1Tail`, etc.) to `uint32_t`.
- Keep `uint64_t` only for fields that genuinely need it: `fmapOneBatchSize`, `outputOneBatchSize`, `hiStartPos` (signed), batch-size fields for very large batches.
- Also narrow `LoadAL1ToolsHWMode` / `LoadAL1ToolsMMode` local variables (`hiLoadL1`, `wiLoadL1`, etc.) to `int32_t` / `uint32_t`.

---

## 7. Reorder `TConv2DTiling` Fields by Access Pattern

**Problem**: Fields in `TConv2DTiling` are laid out without regard to kernel access order. During the inner loop, the kernel hot-path accesses `kL0`, `nL0`, `kStep`, `nStep`, `mStep`, `pBufferFlag`, `kAL1`, `kBL1`, `nBL1` together, but they are scattered across the struct.

**Action**: Reorder fields into groups matching kernel access phases:

```
// Group 1: Inner-loop hot fields (cache line 0-1)
kL0, nL0, kStep, nStep, mStep, pBufferFlag, fmapKStride, weightKStride

// Group 2: L1 tile sizes
hoL1, woL1, kAL1, kBL1, nBL1, aL1SpaceSize, nL1DivBlockSize

// Group 3: L0 tile sizes
hoL0, woL0, multiNBL1

// Group 4: Shape info (used in init)
orgHi, orgWi, orgHo, orgWo, orgCi, orgCo, kernelH, kernelW

// Group 5: Single-core dimensions
singleCoreBatch, singleCoreHo, singleCoreWo, singleCoreCi, singleCoreCo

// Group 6: Convolution parameters (stride, pad, dilation)
strideH, strideW, dilationH, dilationW, padTop, padBottom, padLeft, padRight

// Group 7: Flags (bitfield packed)
flags (ConvTilingFlags)

// Group 8: Precomputed values (new)
load3dConfig1Base, fmapOneBatchSize, outputOneBatchSize, maxKAL1Iter, ...
```

---

## 8. `dilatedKernelH/W` Precomputation

**Problem**: `dilatedKernelH` and `dilatedKernelW` are computed in `InitBaseValue`:

```cpp
self->ctx.dilatedKernelH = 1 + (kernelH - 1) * dilationH;
self->ctx.dilatedKernelW = 1 + (kernelW - 1) * dilationW;
```

These are deterministic from op_host values.

**Action**: Add to tiling struct, remove from kernel init.

---

## Execution Order

```mermaid
flowchart TD
  A["1. Define bitfield flags struct"] --> B["2. Define new tiling struct layout"]
  B --> C["3. Add pre-computed fields to tiling struct"]
  C --> D["4. Update op_host tiling to populate new fields"]
  D --> E["5. Update kernel Init to use pre-computed fields"]
  E --> F["6. Replace xt_ assembly with pre-packed value"]
  F --> G["7. Eliminate InitBaseValue copies"]
  G --> H["8. Narrow ContextData field widths"]
  H --> I["9. Update conv3d and other operators"]
  I --> J["10. Update tests and tiling_def headers"]
```

---

## Impact Estimate

| Optimization | Scalar Ops Saved per Kernel Call | Code Size Impact |

|---|---|---|

| Pre-pack Load3D config1 | ~7 shift/mask per L0 load | Slight reduction |

| Bitfield flags | ~10 scattered loads -> 1 load | ~10 bytes smaller tiling |

| Offload K/M/N init to host | ~40-60 CeilDiv/AlignB/mod ops | Major reduction in Init |

| Pre-compute batch sizes | ~4 multiplies | Minor |

| Eliminate InitBaseValue copy | ~10 store ops | Minor reduction |

| Narrow field widths | Register pressure reduction | ~200 bytes smaller context |

| Reorder tiling struct | Better cache utilization | No size change |

Total: **~70-80 fewer scalar instructions** in the kernel init path, significant reduction in inner-loop scalar overhead, and improved cache/register efficiency.