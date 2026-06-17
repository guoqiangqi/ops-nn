## Summary

This PR implements the first 10 operators from PR #5404 to use the 910b kernel on ascend950, reducing maintenance cost by eliminating separate arch35/regbase kernel implementations.

### Pattern A (7 operators) - removed `_apt` kernel suffix
- **add_layer_norm** (+ grad)
- **add_layer_norm_quant**
- **add_rms_norm**
- **add_rms_norm_cast**
- **add_rms_norm_dynamic_quant**
- **ascend_quant_v2**
- **batch_norm_v3** (+ grad)

Changes for Pattern A:
1. `def.cpp`: Change `ExtendCfgInfo("opFile.value", "xxx_apt")` → `ExtendCfgInfo("opFile.value", "xxx")`
2. `tiling.cpp`: Remove `IsRegbaseSocVersion` branching and `IsCapable()` regbase checks
3. `binary.json`: Align 950 format with 910b (remove `format_match_mode`)

### Pattern B (3 operators) - removed separate regbase config
- **apply_adam_w_v2**
- **cross_entropy_loss** (+ grad)

Changes for Pattern B:
1. `def.cpp`: Remove `aicoreRegbaseConfig`, reuse `aicore_config` for 950
2. `tiling.cpp`: Remove `isRegbase` dispatch
3. `op_kernel/CMakeLists.txt`: Change `KERNEL_SRC arch35/xxx.cpp` → `KERNEL_SRC xxx.cpp` for 950
4. `binary.json`: Align 950 format with 910b

### Skipped
- **bn_infer_grad**: 950-only regbase operator without 910b kernel implementation

### Reference
- PR #5404: https://gitcode.com/cann/ops-nn/pull/5404
