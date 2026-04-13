# QuantMax 迭代执行计划

## 迭代一穿刺列表

> 单 dtype，选择 fp16 作为穿刺 dtype。dst_type 选择 HIFLOAT8(0) 作为主线，穿刺验证 FP8_E5M2(1) 和 FP8_E4M3(2)。

| 任务类型 | TilingKey | Dtype(x) | DstType | Shape | 验证重点 |
|---------|-----------|----------|---------|-------|---------|
| 主线 | D_T_X=fp16, DST_TYPE=0 | fp16 | HIFLOAT8 | [1024] | 骨架搭建：完整计算流程、Cast fp16->fp32->HIFLOAT8、amax AtomicCas 跨核合并 |
| 穿刺1 | D_T_X=fp16, DST_TYPE=1 | fp16 | FP8_E5M2 | [512, 256] | 验证 Cast fp32→FP8_E5M2 路径正确性 |
| 穿刺2 | D_T_X=fp16, DST_TYPE=2 | fp16 | FP8_E4M3 | [64, 32, 16] | 验证 Cast fp32→FP8_E4M3 路径正确性 + 多维 shape |

**并行要求**：主线 + 穿刺1 + 穿刺2 必须同一次响应发起

**穿刺验证要点**：
- 主线重点验证：fp16 输入完整量化流程（Cast提精度 -> Abs -> ReduceMax -> Muls -> Cast到FP8）、workspace AtomicCas 跨核合并、amax Cast-back 到 fp16
- 穿刺1/2 重点验证：Cast API 对三种 FP8 目标类型的支持，round_mode 参数传递正确性
- 所有穿刺均使用 cannsim 仿真验证（当前物理设备为 Ascend910B，目标为 Ascend950）

## 迭代二整合目标

整合迭代一的 3 个 TilingKey（fp16 + 3 种 FP8 类型），形成多 TilingKey 统一实现：
- D_T_X=fp16, DST_TYPE=0 (HIFLOAT8)
- D_T_X=fp16, DST_TYPE=1 (FP8_E5M2)
- D_T_X=fp16, DST_TYPE=2 (FP8_E4M3)

## 迭代二穿刺列表

> 验证迭代三任务：fp32 和 bf16 输入类型

| 任务类型 | 验证目标 | Dtype(x) | DstType | Shape | 说明 |
|---------|---------|----------|---------|-------|------|
| 穿刺1 | fp32 直接量化路径 | fp32 | HIFLOAT8 | [2048] | 验证无需提精度的 fp32 路径：直接 Muls → Cast → FP8，amax 直接 fp32 输出 |
| 穿刺2 | bf16 提精度量化路径 | bf16 | FP8_E5M2 | [256, 128] | 验证 bf16→fp32 Cast 路径，amax Cast-back 到 bf16 |

**穿刺验证要点**：
- 穿刺1 验证 fp32 路径下不做 Cast 提精度的正确性，amax 输出为 fp32（无需 Cast-back）
- 穿刺2 验证 bf16 与 fp16 路径的差异点：Cast(bf16→fp32) 和 Cast(fp32→bf16)

## 迭代三全覆盖目标

> 整合迭代二穿刺结果，完成全功能覆盖

| 覆盖维度 | 内容 | 说明 |
|---------|------|------|
| 全 dtype | fp32, fp16, bf16 | 3 种输入数据类型全覆盖 |
| 全 dst_type | HIFLOAT8(0), FP8_E5M2(1), FP8_E4M3(2) | 3 种 FP8 输出类型全覆盖 |
| 全组合 | 3 x 3 = 9 种 dtype x dst_type 组合 | TilingKey 全覆盖 |
| 边界 case | shape=[1]（最小shape）、totalLength < coreNum（少于核数）、totalLength 非 32B 对齐、大 shape [4096, 4096] | 边界条件覆盖 |
| 多维 shape | 1维到8维 shape | shape 维度覆盖 |
| scale 边界值 | scale=1.0、scale 极小值、scale 极大值 | scale 参数边界 |

## 穿刺结果判定

| 状态 | 处理 |
|------|------|
| 通过 | 复用代码，直接整合到主线 |
| 部分成功 | 参考逻辑，修复问题后整合 |
| 失败 | 下一迭代重做，分析失败原因并调整方案 |

**通过标准**：
1. 编译成功（cannsim 环境下）
2. 精度验证通过（二进制一致）
3. amax 计算正确（与 Golden 完全一致）
4. 无运行时错误（无越界、无挂死）
