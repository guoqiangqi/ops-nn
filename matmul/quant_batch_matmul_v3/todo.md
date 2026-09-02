# 任务：310P pertoken FP32 bias inf 修复

## 目标
ATK case1 NPU 全 inf：FP32 bias 被当 INT32 加进 L0C。改为反量化后 UB Add，并放行 aclnn/tiling/combo。

## 待办事项
- [x] Kernel：IS_FP32_BIAS，跳过 L0C BroadCast，Mul 后 Add；invoke 传入 format_x1/y
- [x] aclnn V4/V5：pertoken bias 允许 INT32|FLOAT
- [x] tiling：bias INT32|FLOAT；DoTiling 检查 GetShapeAttrsInfo
- [x] def.cpp + binary.json + CMake/ascendc_config 310P combo
- [x] 文档 + Host UT
- [x] 交叉编译 310P（本机无 310P 真机）

## 进度
6/6

## 交付
- 包：`/home/c00953094/0814nn/ops-nn/build_out/cann-ops-nn-qmm310p_linux-aarch64.run`
- Kernel `.o`：`QuantBatchMatmulV3_ND_NZ_int8_int8_fp16_bias_fp32` 与 `NZ_NZ_..._bias_fp32`（约 26KB）
