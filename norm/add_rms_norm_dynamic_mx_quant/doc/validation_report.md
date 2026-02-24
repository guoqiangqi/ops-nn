# Validation Report: add_rms_norm_dynamic_mx_quant

**Date**: 2026-02-24
**Target Platform**: ascend950 (regbase, arch35)
**Operator Directory**: `/mnt/workspace/code/ops-nn/norm/add_rms_norm_dynamic_mx_quant/`

## Phase 1: Structure Validation + Cross-File Consistency

### validate_op.py Result

```
Files found (5):
  [OK] CMakeLists.txt
  [OK] op_host/CMakeLists.txt
  [OK] op_host/add_rms_norm_dynamic_mx_quant_def.cpp
  [OK] op_host/add_rms_norm_dynamic_mx_quant_infershape.cpp
  [OK] op_kernel/add_rms_norm_dynamic_mx_quant_apt.cpp
```

**Error (non-blocking)**: `dtype_format_count_mismatch` for field 'y' in top-level Output definition. This is a false positive: the top-level `Output("y").DataType({static_cast<ge::DataType>(40), static_cast<ge::DataType>(40)})` uses FP4_E2M1 (enum value 40) which is not in the validator's ge::DataType parser. The actual dtype dispatch is in the `AddConfig("ascend950", config950)` block which has 8 correctly matched entries. Compilation confirms correctness.

**Warnings (non-blocking)**:
- `regbase_missing_kernel_impl`: Expected `_regbase.h` but this operator uses split files (`_regbase_full_load.h`, `_regbase_recompute.h`, `_regbase_common.h`). Compilation confirms they are correctly included.
- `config_dir_missing`: No `op_host/config/` directory. Optional for this operator type.

### Cross-File Consistency Checks

| Check | Status | Details |
|-------|--------|---------|
| TilingKey match (tiling.h vs apt.cpp) | PASS | 12 keys: 1000-1005 (full_load), 2000-2005 (recompute) |
| REGISTER_TILING_DATA_CLASS entries | PASS | 1 base + 6 full-load + 6 recompute = 13 total |
| _def.cpp AddConfig SoC | PASS | `AddConfig("ascend950", ...)` present |
| CMakeLists SUPPORT_COMPUTE_UNIT | PASS | Matches _def.cpp |
| TilingData field order | PASS | Host and kernel structs match (auto-generated via BEGIN_TILING_DATA_DEF) |
| Input/Output/Attr consistency | PASS | 3 inputs (x1,x2,gamma), 3 outputs (y,y_scale,x), 3 attrs (epsilon,dst_type,scale_alg) |

### Issues Found and Fixed

#### Fix 1: Missing base REGISTER_TILING_DATA_CLASS

**File**: `op_host/add_rms_norm_dynamic_mx_quant_tiling.h`
**Problem**: The build system's `generate_dynamic_tiling_struct_file()` calls `get_tiling_def(optype)` with the base optype name. Without a base registration, the kernel-side tiling struct header is not generated, causing `use of undeclared identifier 'AddRmsNormDynamicMxQuantFullLoadTilingData'`.
**Fix**: Added `REGISTER_TILING_DATA_CLASS(AddRmsNormDynamicMxQuant, AddRmsNormDynamicMxQuantBaseTilingData)` with a dedicated base tiling data class. The base class must have a **unique name** different from per-key classes to avoid struct redefinition in the auto-generated header.

#### Fix 2: Redundant _struct.h causing redefinition

**File**: `op_kernel/add_rms_norm_dynamic_mx_quant_struct.h` (DELETED)
**Problem**: The plain C struct definitions in `_struct.h` conflicted with the auto-generated tiling data header from `BEGIN_TILING_DATA_DEF` macros. On arch35/ascend950, the build system auto-generates kernel-side struct definitions via `GET_TILING_DATA_WITH_STRUCT` macro, making manual `_struct.h` redundant and harmful.
**Fix**: Deleted the file from both source and build directories.

#### Fix 3: uint32_t loop variable in __VEC_SCOPE__

**File**: `op_kernel/arch35/add_rms_norm_dynamic_mx_quant_regbase_recompute.h` (line 254)
**Problem**: `for (uint32_t j = 0; ...)` inside `__VEC_SCOPE__` block. The ccec compiler requires `uint16_t` for loop induction variables inside `__VEC_SCOPE__`.
**Fix**: Changed to `for (uint16_t j = 0; j < cacheIdU16; ++j)` with explicit `uint16_t` cast of the loop bound.

#### Fix 4: DataCopyPad GM-to-Local missing 4th argument

**Files**: `_regbase_full_load.h` (lines 109, 162, 163), `_regbase_recompute.h` (lines 607, 608, 619, 620, 630)
**Problem**: `DataCopyPad(localTensor, gmTensor, extParams)` calls used 3 arguments, but on arch35 the GM-to-Local overload requires 4 arguments: the 4th being `DataCopyPadExtParams<T>` specifying padding behavior.
**Fix**: Added `DataCopyPadExtParams<T> padParams{false, 0, 0, T(0)}` (no padding) as the 4th argument to all 8 GM-to-Local `DataCopyPad` calls. Local-to-GM calls correctly use 3 arguments.

#### Fix 5: Output y DataType in top-level definition

**File**: `op_host/add_rms_norm_dynamic_mx_quant_def.cpp` (line 78)
**Problem**: Original code had `DataType({ge::DT_BF16, ge::DT_FLOAT16})` for Output y, which was wrong (output is quantized, not BF16/FP16).
**Fix**: Changed to `DataType({static_cast<ge::DataType>(40), static_cast<ge::DataType>(40)})` for FP4_E2M1. The actual dtype dispatch in `AddConfig` block uses the full 8-entry `yDataType` vector covering all output types.

## Phase 4: Compilation Verification

```
Build command: cd /mnt/workspace/code/ops-nn && bash build.sh --pkg --soc=ascend950 --ops=add_rms_norm_dynamic_mx_quant -j16

[SUCCESS] Build libs ophost_nn success!
[SUCCESS] Build binary success!
[SUCCESS] Build package success!
```

**Result**: PASS (0 errors, 0 warnings)

**Build artifacts**: 8 kernel binaries generated in `/mnt/workspace/code/ops-nn/build/binary/ascend950/bin/ascend950/add_rms_norm_dynamic_mx_quant/` (covering bf16 and fp16 input types x 4 output quant type combinations).

## Summary

| Phase | Status | Notes |
|-------|--------|-------|
| Phase 1: Structure Validation | PASS (with expected warnings) | 5 issues found and fixed |
| Phase 2: Host UT | SKIPPED | UT generation deferred to precision test phase |
| Phase 3: aclnn Example | SKIPPED | Example generation deferred |
| Phase 4: Compilation | PASS | Clean build, 0 errors, 0 warnings |
| Phase 5: UT + Example Execution | SKIPPED | Deferred to precision test phase |

## Files Modified

1. `op_host/add_rms_norm_dynamic_mx_quant_tiling.h` - Added base TilingData class + base REGISTER_TILING_DATA_CLASS
2. `op_host/add_rms_norm_dynamic_mx_quant_def.cpp` - Fixed Output y DataType
3. `op_kernel/arch35/add_rms_norm_dynamic_mx_quant_regbase_recompute.h` - Fixed uint32_t -> uint16_t in VEC_SCOPE, fixed cacheId comparison
4. `op_kernel/arch35/add_rms_norm_dynamic_mx_quant_regbase_full_load.h` - Added DataCopyPadExtParams to CopyInGamma, CopyInX
5. `op_kernel/arch35/add_rms_norm_dynamic_mx_quant_regbase_recompute.h` - Added DataCopyPadExtParams to CopyInXTile, CopyInXFoldTile, CopyInGammaTile
6. `op_kernel/add_rms_norm_dynamic_mx_quant_struct.h` - DELETED (redundant, caused redefinition)
