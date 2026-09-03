# 任务：310P pertoken FP32 bias 改为同一 .o 运行时分发

## 目标
删掉与 INT32 撞 integral key 的 `_bias_fp32` 静态条。tiling 带 biasDtype，arch20 pertoken kernel 在同一份 FLOAT-scale 二进制里分发 INT32/FP32。

## 待办事项
- [x] tiling 结构体 + GetShapeAttrsInfo 写入 biasDtype
- [x] kernel：IS_FP32_BIAS 跟 BIAS_TYPE；invoke 按 tiling 实例化
- [x] binary.json：删 NZ_NZ `_bias_fp32`；ND FLOAT-scale 条改为 `ND_NZ_int8_int8_fp32_fp16`（bias json 占位 int32）
- [x] 保持 def.cpp FLOAT bias combo（IR 合法）

## 进度
4/4
