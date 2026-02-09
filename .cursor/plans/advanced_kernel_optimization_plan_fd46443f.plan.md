---
name: Advanced Kernel Optimization Plan
overview: Comprehensive optimization plan to reduce kernel computation, minimize tiling data size, and reduce code size for better cache performance on Ascend NPU A2/A3.
todos:
  - id: eliminate-modulo-ops
    content: Replace kIter % multiKAL1/BL1 with incrementing counters that reset at boundaries in ReduceK loops
    status: completed
  - id: precompute-posk
    content: Pre-compute posK = kAL0Iter * kL0 once per L0 iteration and cache in ctx
    status: completed
  - id: narrow-tiling-widths
    content: Change orgHi/Wi/Ho/Wo, singleCoreBatch/Ho/Wo, orgHixWi from uint64_t to uint32_t in TConv2DTiling
    status: completed
  - id: cache-direction-vars
    content: Cache maxWoL0Iter, maxHoL0Iter, maxNL0Iter calculations when inputs unchanged
    status: completed
  - id: narrow-context-widths
    content: Narrow ContextData uint64_t fields to uint32_t/uint16_t where safe (singleCoreHo/Wo/M, iterators, currentHoL1/WoL1/L0)
    status: completed
  - id: precompute-division
    content: Replace kIter / multiKAL1/BL1 with incrementing kAL1Iter/kBL1Iter counters
    status: completed
    dependencies:
      - eliminate-modulo-ops
  - id: reorder-tiling-fields
    content: Reorder TConv2DTiling fields by access frequency for better cache locality
    status: completed
    dependencies:
      - narrow-tiling-widths
  - id: eliminate-init-copies
    content: Remove redundant copies from convTiling-> to ctx., use convTiling-> directly where possible
    status: completed
    dependencies:
      - narrow-context-widths
  - id: optimize-ceildiv
    content: Pre-compute or cache CeilDiv results in InitCoDirectionValue and CalcWo/HoDirectionVar
    status: completed
    dependencies:
      - cache-direction-vars
  - id: reduce-code-size
    content: Extract common patterns between HW/M modes, use if constexpr more aggressively
    status: completed
---

# Advanced Kernel Optimization Plan

## Analysis Summary

After analyzing the conv kernel codebase, the following optimization opportunities were identified:

1. **Modulo operations in hot loops**: `kIter % multiKAL1` and `kIter % multiKBL1` computed repeatedly in `ReduceK` loops
2. **Division operations**: `kIter / multiKAL1` and `kIter / multiKBL1` computed in hot paths
3. **Repeated multiplications**: `posK = kAL0Iter * kL0` computed multiple times per iteration
4. **Tiling data size**: Many `uint64_t` fields that could be `uint32_t` (orgHi, orgWi, orgHo, orgWo, singleCoreBatch, singleCoreHo, singleCoreWo, orgHixWi)
5. **Repeated calculations**: `CalcWoDirectionVar`, `CalcHoDirectionVar`, `CalcCoDirectionVar` perform modulo/CeilDiv that could be cached
6. **ContextData size**: Many `uint64_t` fields that could be narrowed to `uint32_t` or `uint16_t`
7. **Code duplication**: Similar patterns in HW mode and M mode implementations

## Optimization Tasks

### 1. Eliminate Modulo Operations in Hot Loops

**Files**: `conv/common/op_kernel/arch35/conv_iterate_base_impl.h`, `conv/common/op_kernel/arch35/conv_iterate_impl.h`

**Changes**:

- Replace `kIter % multiKAL1` and `kIter % multiKBL1` with incrementing counters that reset at boundaries
- Use `kAL0Iter++` and reset when `kAL0Iter == multiKAL1` instead of modulo
- Use `kBL0Iter++` and reset when `kBL0Iter == multiKBL1` instead of modulo
- This eliminates expensive modulo operations in the hottest loop (`ReduceK`)

**Impact**: Reduces ~6-8 modulo operations per K-iteration, significant performance gain

### 2. Pre-compute posK Values

**Files**: `conv/common/op_kernel/arch35/conv_instr_hw_mode_impl.h`, `conv/common/op_kernel/arch35/conv_instr_m_mode_impl.h`

**Changes**:

- Pre-compute `posK = kAL0Iter * kL0` once per L0 iteration instead of multiple times
- Store in `self->ctx.posK` and reuse
- Update `posK` only when `kAL0Iter` changes

**Impact**: Reduces 2-3 multiplications per LoadAL0 call

### 3. Narrow Tiling Data Field Widths

**Files**: `conv/conv2d_v2/op_host/op_tiling/arch35/conv2d_v2_api_tilingdata.h`, `conv/conv2d_v2/op_host/op_tiling/arch35/conv2d_v2_api_tiling.cpp`

**Changes**:

- Change `orgHi`, `orgWi`, `orgHo`, `orgWo` from `uint64_t` to `uint32_t` (max value ~2^31, sufficient for image dimensions)
- Change `singleCoreBatch`, `singleCoreHo`, `singleCoreWo` from `uint64_t` to `uint32_t`
- Change `orgHixWi` from `uint64_t` to `uint32_t`
- Keep `fmapOneBatchSize` and `outputOneBatchSize` as `uint64_t` (may exceed 2^32 for very large tensors)

**Impact**: Reduces tiling struct size by ~32 bytes, faster data loading from GM to L1

### 4. Cache Direction Variable Calculations

**Files**: `conv/common/op_kernel/arch35/conv_iterate_hw_mode_impl.h`, `conv/common/op_kernel/arch35/conv_iterate_m_mode_impl.h`

**Changes**:

- In `CalcWoDirectionVar`, cache `maxWoL0Iter` and `l12l0LoopW` when `currentWoL1` hasn't changed
- In `CalcHoDirectionVar`, cache `maxHoL0Iter` and `l12l0LoopH` when `currentHoL1` hasn't changed
- In `CalcCoDirectionVar`, cache `maxNL0Iter` and `l12l0LoopN` when `nBL1Iter` and `nBL1Tail` haven't changed
- Add flags to track if recalculation is needed

**Impact**: Reduces repeated CeilDiv and modulo operations in frequently called functions

### 5. Narrow ContextData Field Widths

**Files**: `conv/common/op_kernel/arch35/conv_config.h`

**Changes**:

- Analyze each `uint64_t` field in `ContextData` and narrow where safe:
- `singleCoreHo`, `singleCoreWo`, `singleCoreM`: `uint32_t` (sufficient for per-core dimensions)
- `hoAL1Iter`, `woAL1Iter`, `mAL1Iter`, `nBL1Iter`: `uint16_t` (iteration counts typically < 65535)
- `hoL0Iter`, `woL0Iter`, `mL0Iter`, `nL0Iter`: `uint16_t`
- `currentHoL1`, `currentWoL1`, `currentHoL0`, `currentWoL0`: `uint32_t`
- Keep `kIter`, `batchIter`, `fmapOneBatchSize`, `outputOneBatchSize` as `uint64_t` (may be large)

**Impact**: Reduces ContextData size, improving cache locality and reducing memory bandwidth

### 6. Pre-compute Division Results

**Files**: `conv/common/op_kernel/arch35/conv_iterate_impl.h`

**Changes**:

- Replace `kIter / multiKAL1` with `kAL1Iter` counter that increments when `kAL0Iter` wraps
- Replace `kIter / multiKBL1` with `kBL1Iter` counter that increments when `kBL0Iter` wraps
- Update these counters in the same loop where modulo is eliminated

**Impact**: Eliminates division operations in hot paths

### 7. Reorder Tiling Struct Fields by Access Frequency

**Files**: `conv/conv2d_v2/op_host/op_tiling/arch35/conv2d_v2_api_tilingdata.h`

**Changes**:

- Reorder fields so most frequently accessed fields are grouped together
- Place hot-path fields (kL0, nL0, multiKAL1, multiKBL1, flags, load3dConfig1Base) near the beginning
- Group rarely accessed fields (padTop, padBottom, padLeft, padRight, offsetx) near the end
- This improves cache line utilization when accessing tiling data

**Impact**: Better cache locality, reduced cache misses

### 8. Eliminate Redundant InitBaseValue Copies

**Files**: `conv/conv2d_v2/op_kernel/arch35/conv2d_v2_common_func.h`

**Changes**:

- Remove redundant copies from `convTiling->` to `ctx.` for values that are only read
- Use `convTiling->` directly in hot paths where possible
- Only copy values that are modified in the kernel

**Impact**: Reduces memory writes and ContextData size

### 9. Optimize CeilDiv Operations

**Files**: `conv/common/op_kernel/arch35/conv_iterate_base_impl.h`, `conv/common/op_kernel/arch35/conv_iterate_hw_mode_impl.h`

**Changes**:

- Pre-compute `CeilDiv(nBL1Tail, nL0)` for all possible `nBL1Tail` values in `InitCoDirectionValue`
- Store results in a lookup table or cache
- For `CalcWoDirectionVar` and `CalcHoDirectionVar`, pre-compute CeilDiv results when `currentWoL1`/`currentHoL1` are known

**Impact**: Reduces expensive CeilDiv operations in frequently called functions

### 10. Code Size Reduction: Template Specialization

**Files**: `conv/common/op_kernel/arch35/conv_instr_hw_mode_impl.h`, `conv/common/op_kernel/arch35/conv_instr_m_mode_impl.h`

**Changes**:

- Extract common patterns between HW mode and M mode into shared template functions
- Use `if constexpr` more aggressively to eliminate dead code paths
- Consider using macros for repeated register setup patterns (with caution for maintainability)

**Impact**: Reduces compiled code size, improving instruction cache hit rate

## Implementation Priority

1. **High Priority** (Biggest performance impact):

- Task 1: Eliminate modulo operations
- Task 2: Pre-compute posK values
- Task 3: Narrow tiling data widths

2. **Medium Priority** (Good performance/effort ratio):

- Task 4: Cache direction variable calculations
- Task 5: Narrow ContextData widths
- Task 6: Pre-compute division results

3. **Lower Priority** (Code quality and cache optimization):

- Task 7: Reorder tiling struct fields
- Task 8: Eliminate redundant copies
- Task 9: Optimize CeilDiv operations
- Task 10: Code size reduction

## Expected Benefits

- **Performance**: 5-15% improvement from eliminating modulo/division in hot loops
- **Tiling Data Size**: ~32 bytes reduction (faster GM->L1 transfer)
- **ContextData Size**: ~100-200 bytes reduction (better cache locality)
- **Code Size**: 5-10% reduction (better instruction cache utilization)
- **Overall**: Reduced cache misses, lower memory bandwidth, faster kernel execution