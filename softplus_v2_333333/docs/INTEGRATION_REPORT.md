# SoftplusV2 Iteration 2 Integration Report

## Overview

| Item | Detail |
|------|--------|
| Iteration | 2 (Strategy Integration) |
| Goal | Integrate FP16/BF16 compute paths based on probe results |
| Status | Compilation passed, 3 kernel binaries generated |

## Probe Results Summary

| Probe Task | TilingKey | Probe Status | Applied to Main Code |
|-----------|-----------|--------------|---------------------|
| fp16_cast_probe | TilingKey_1 (FP16->FP32) | Partial success (99.7%) | Yes - core Compute logic reused |
| bf16_cast_probe | TilingKey_2 (BF16->FP32) | Success (100%) | Yes - core Compute logic reused |

## Key Probe Findings Applied

### 1. Compare Does Not Support Scalar Parameters

**Problem**: `Compare<float>(cmpMask, tmp, threshold_scalar, LE, count)` fails; Compare API requires two tensor operands.

**Solution**: Use `Duplicate<float>()` to fill threshold into a tensor, then call two-tensor Compare.

**Applied in**: `ComputeFp32()` (uses yLocal as temp), `ComputeCast()` (uses castLocal as temp).

### 2. Select<bfloat16_t> Not Available on dav_c220

**Problem**: The underlying `vsel` instruction only supports `half` and `float` on dav_c220. Calling `Select<bfloat16_t>()` would fail.

**Solution**: Perform Select in fp32 space for both FP16 and BF16 paths. The unified `ComputeCast()` method handles both types identically.

### 3. Two-Pass Cast Approach

**Problem**: After `Duplicate(castLocal, threshold, ...)` overwrites castLocal with threshold values, the original fp32 x data is lost. Select needs the original x as its false-branch operand.

**Solution**: Re-Cast from the original `xLocal` (still in inQueue as half/bfloat16_t) back to fp32 into castLocal before calling Select.

**Compute sequence**:
1. Cast T -> fp32 into castLocal
2. Muls(tmp, castLocal, beta) -- beta * x
3. Duplicate(castLocal, threshold) -- **overwrites fp32 x**
4. Compare(cmpMask, tmp, castLocal, LE)
5. Exp -> Adds -> Log -> Muls chain on tmp
6. Cast T -> fp32 into castLocal -- **restores fp32 x**
7. Select(castLocal, cmpMask, tmp, castLocal)
8. Cast fp32 -> T into yLocal

### 4. UB Capacity with TPipe Overhead

**Problem**: Select mode2 uses internal temporary memory (~8KB). Must account for this in Tiling.

**Solution**: Tiling already reserves 8KB (`SELECT_RESERVE = 8 * 1024`) in both `ComputeFp32TileLength()` and `ComputeFp16TileLength()`. No code change needed.

## Code Changes

### Modified Files

| File | Changes |
|------|---------|
| `op_kernel/arch32/softplus_v2.h` | Added `ComputeCast()` method, added `castBuf` member, updated `Init()` buffer allocation, replaced skeleton stub with actual dispatch |

### Unchanged Files (No Modification Needed)

| File | Reason |
|------|--------|
| `op_kernel/arch32/softplus_v2_tiling_key.h` | TilingKey definitions already pre-registered for FP32/FP16/BF16 in iteration 1 |
| `op_kernel/arch32/softplus_v2_tiling_data.h` | TilingData structure unchanged, supports all dtypes |
| `op_kernel/softplus_v2_arch32.cpp` | Kernel entry template already parameterized on `D_T_X` |
| `op_host/arch32/softplus_v2_tiling.cpp` | Already has `ComputeFp16TileLength()` and dtype-based TilingKey selection |
| `op_host/softplus_v2_def.cpp` | Already registers FP32/FP16/BF16 data types |
| `op_host/softplus_v2_infershape.cpp` | Shape inference is dtype-agnostic |
| `op_host/CMakeLists.txt` | No new source files |
| `op_kernel/CMakeLists.txt` | No new source files |

## Buffer Allocation Summary

### FP32 Path (TilingKey_0)

| Buffer | Size | Notes |
|--------|------|-------|
| inQueue (depth=2) | 2 * tileLength * 4 | fp32 double buffer |
| outQueue (depth=2) | 2 * tileLength * 4 | fp32 double buffer |
| tmpBuf | tileLength * 4 | Intermediate computation |
| cmpMaskBuf | ceil(tileLength/8) aligned 256B | Compare output bitmask |
| **castBuf** | **not allocated** | Not needed for fp32 |

### FP16/BF16 Path (TilingKey_1 / TilingKey_2)

| Buffer | Size | Notes |
|--------|------|-------|
| inQueue (depth=2) | 2 * tileLength * 2 | half/bf16 double buffer |
| outQueue (depth=2) | 2 * tileLength * 2 | half/bf16 double buffer |
| castBuf | tileLength * 4 | fp32 workspace: Cast result + threshold temp + Select output |
| tmpBuf | tileLength * 4 | fp32 intermediate computation |
| cmpMaskBuf | ceil(tileLength/8) aligned 256B | Compare output bitmask |

## Build Verification

| Check | Result |
|-------|--------|
| Compilation | PASSED (no errors) |
| Kernel binaries generated | 3 (FP32 + FP16 + BF16) |
| Package generated | custom_opp_ubuntu_aarch64.run |
| Naming conflicts | None |

## Design Consistency Check

| Design Item | Design Doc | Implementation | Match |
|-------------|-----------|----------------|-------|
| Chip + Architecture | Ascend910B3 / arch32 | ascend910b / arch32 | Yes |
| TilingKey definitions | TilingKey_0/1/2 (FP32/FP16/BF16) | ASCENDC_TPL_SEL with C_DT_FLOAT/C_DT_FLOAT16/C_DT_BF16 | Yes |
| TilingData structure | 6 fields (totalLength, blockFactor, tileLength, beta, threshold, invBeta) | Matching struct | Yes |
| Compute chain | Muls->Compare->Exp->Adds->Log->Muls->Select | Implemented as designed | Yes |
| FP16/BF16 Cast approach | Cast T->fp32, compute, Cast fp32->T | Two-pass Cast with probe-validated pattern | Yes |
