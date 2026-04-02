# SoftplusV2 迭代执行计划

## 迭代一穿刺列表

> 迭代一目标：单 TilingKey 骨架（fp32 直算），穿刺验证 fp16/bf16 提升 fp32 路径

| 任务类型 | task_name | tiling_key | dtype | memory_strategy |
|---------|-----------|------------|-------|-----------------|
| 主线 (A1-Main) | fp32_skeleton | TilingKey_0 (FP32直算) | fp32 | 5 buffer + cmpMask: inQueue(2) + outQueue(2) + tmpBuf(1) + cmpMask，tileLength=9728 |
| 穿刺1 (A1-P) | fp16_cast_probe | TilingKey_1 (FP16提升FP32) | fp16 | 6 buffer + cmpMask: inQueue(2) + outQueue(2) + castBuf(1) + tmpBuf(1) + cmpMask，tileLength=12160 |
| 穿刺2 (A1-P) | bf16_cast_probe | TilingKey_2 (BF16提升FP32) | bf16 | 6 buffer + cmpMask: inQueue(2) + outQueue(2) + castBuf(1) + tmpBuf(1) + cmpMask，tileLength=12160 |

**并行要求**：主线 + 穿刺1 + 穿刺2 必须同一次响应发起

**穿刺验证重点**：
- fp16_cast_probe：验证 Cast(half->float) + 计算 + Cast(float->half) 路径精度是否达标
- bf16_cast_probe：验证 Cast(bfloat16->float) + 计算 + Cast(float->bfloat16) 路径精度是否达标

## 迭代二整合目标

整合 TilingKey_0 (FP32直算) + TilingKey_1 (FP16提升FP32) + TilingKey_2 (BF16提升FP32)

**整合内容**：
- 基于迭代一穿刺结果，将 fp16/bf16 Cast 路径整合到主线代码
- Host 侧 Tiling 根据 dtype 选择不同 TilingKey，计算对应 buffer 配置
- Kernel 侧通过模板参数 D_T_X 区分计算路径

## 迭代二穿刺列表

> 验证迭代三任务：边界场景和特殊参数

| 任务类型 | 验证目标 | dtype | shape | 特殊参数 | 说明 |
|---------|---------|-------|-------|---------|------|
| 穿刺1 | 非默认 beta | fp32 | [1024] | beta=0.5, threshold=20.0 | 验证 beta != 1.0 时计算正确性 |
| 穿刺2 | 非默认 threshold | fp32 | [1024] | beta=1.0, threshold=10.0 | 验证 threshold 分支切换正确性 |

## 迭代三全覆盖目标

> 整合迭代二穿刺结果，全功能覆盖

| 覆盖维度 | 内容 | 说明 |
|---------|------|------|
| 全dtype | fp16, fp32, bf16 | 三种数据类型全部支持 |
| 边界case | 空 Tensor (元素数为0)、单元素、非对齐元素数、极大 shape | 验证 Tiling 边界处理 |
| 特殊值 | beta*x 恰好等于 threshold、x 接近 0、x 为极大值 | 验证计算路径分支 |
| 属性参数 | beta=0.5/1.0/2.0, threshold=10.0/20.0/50.0 | 验证不同属性组合 |

## 穿刺结果判定

| 状态 | 条件 | 处理 |
|------|------|------|
| ✅ 成功 | Kernel 编译通过 + 精度验证通过（atol/rtol 达标） | 复用穿刺代码，直接整合到主线 |
| ⚠️ 部分成功 | Kernel 编译通过但精度未完全达标 | 参考穿刺逻辑，整合时调整精度策略 |
| ❌ 失败 | 编译失败或运行时错误 | 分析失败原因，下一迭代重新实现 |
