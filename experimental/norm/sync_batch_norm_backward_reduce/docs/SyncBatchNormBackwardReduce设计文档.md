# 需求背景（required）

## 需求来源

基于 `SyncBatchNormBackwardReduce` 算子历史 TBE/内置实现，使用 Ascend C 编程语言进行自定义算子实现和优化。

## 背景介绍

### SyncBatchNormBackwardReduce 算子实现优化

基于 `SyncBatchNormBackwardReduce` 算子历史 TBE 版本，使用 Ascend C 实现功能一致的自定义算子，并接入 ACLNN 两段式调用接口。

`SyncBatchNormBackwardReduce` 算子 TBE 实现路径和相关 API 路径如下：

- TBE kernel 实现目录：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/`
- 算子原型目录：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/`
- 算子信息库目录：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b`

`SyncBatchNormBackwardReduce` 用于同步 BatchNorm 反向计算中的局部归约后处理。算子接收 `sum_dy`、`sum_dy_dx_pad`、`mean`、`invert_std` 四个输入，输出 `sum_dy_xmu` 和 `y` 两个张量。计算公式如下：

```text
sum_dy_xmu_i = sum_dy_dx_pad_i - mean_i * sum_dy_i
y_i = sum_dy_xmu_i * invert_std_i
```

### SyncBatchNormBackwardReduce 算子现状分析

通过对 `SyncBatchNormBackwardReduce` 算子 TBE 版本和 ACLNN 调用方式的功能分析，当前需要支持的能力如下：

1. `sum_dy`、`sum_dy_dx_pad`、`mean`、`invert_std`、`sum_dy_xmu` 和 `y` 支持 `float16`、`float32`、`bfloat16` 三种数据类型。
2. 算子为逐元素四输入二输出计算，四个输入 shape 需要保持一致，不涉及 broadcast、reduce axis 属性或可选输入。
3. `float16`、`bfloat16` 路径使用 FP32 临时缓冲完成中间计算，再按照目标 dtype 写回输出。
4. 需要支持多输入、多输出、非 32B 对齐长度、近零消减和多核非均匀切分场景。

# 需求分析

## 外部组件依赖

不涉及外部组件依赖。

## 内部适配模块

适配 ACLNN 接口和图模式调用，主要模块如下：

- `op_host/sync_batch_norm_backward_reduce_def.cpp`：注册四个输入、两个输出、dtype、format 和 soc 配置。
- `op_host/sync_batch_norm_backward_reduce_infershape.cpp`：以 `sum_dy` 的 shape 设置 `sum_dy_xmu` 和 `y` 两个输出 shape。
- `op_host/sync_batch_norm_backward_reduce_tiling.cpp`：根据元素个数、dtype、UB 大小和 AIV 核数生成多核切分、tiling key 和 UB tile 参数。
- `op_kernel/sync_batch_norm_backward_reduce.h`：实现 Ascend C kernel 的四输入搬入、两输出计算和搬出流程。

## 需求模块设计

### 算子原型

1. 原型设计

| 名称 | 类别 | dtype | format | shape | 介绍 |
| --- | --- | --- | --- | --- | --- |
| `sum_dy` | 输入 | fp16/fp32/bf16 | ND | all | dy 的通道归约和 |
| `sum_dy_dx_pad` | 输入 | fp16/fp32/bf16 | ND | 与 `sum_dy` 相同 | dy 与 x 相关项的 padding 后归约结果 |
| `mean` | 输入 | fp16/fp32/bf16 | ND | 与 `sum_dy` 相同 | 前向保存的均值 |
| `invert_std` | 输入 | fp16/fp32/bf16 | ND | 与 `sum_dy` 相同 | 前向保存的标准差倒数 |
| `sum_dy_xmu` | 输出 | fp16/fp32/bf16 | ND | 同输入 | 中间结果 |
| `y` | 输出 | fp16/fp32/bf16 | ND | 同输入 | 最终输出 |

2. 相关约束

Atlas A2 训练系列产品/Atlas 800I A2 推理产品支持 `float16`、`float32`、`bfloat16`。四个输入和两个输出的 dtype、format、shape 需要保持一致。

# 需求详细设计

## 使能方式

| 上层框架 | 涉及的框架勾选 |
| --- | --- |
| TF训练/推理 |  |
| Pytorch训练/推理 |  |
| ATC推理 | √ |
| Aclnn直调 | √ |
| OPAT调优 |  |
| SGAT子图切分 |  |

## 需求总体设计

### Host 侧设计

1. tiling 策略

`SyncBatchNormBackwardReduce` 不涉及广播，算子计算过程不依赖原始维度信息。Host 侧将输入数据视为连续一维向量，根据元素总数 `totalNum`、dtype、UB 大小和 AIV 核数生成切分参数。

2. 分核策略

优先使用满核原则。Host 侧先计算 `rawBlockFactor = ceil(totalNum / coreNum)`，再根据 dtype 的 32B 对齐粒度计算 `minBlockFactor = 32 / typeSize`，最终设置 `blockFactor = ceil_align(max(rawBlockFactor, minBlockFactor), minBlockFactor)`。该策略使多核 GM 写回区间尽量按 32B 边界切分，避免相邻核写同一 32B cache line。

3. 数据分块和 UB 内存优化策略

充分使用 UB 空间。Host 侧根据四个输入队列、两个输出队列和 double buffer 估算单次 tile 可处理的元素数；对 `float16`、`bfloat16` 路径额外预留 6 路 FP32 临时缓冲；`ubFactor` 按 `minBlockFactor` 对齐。尾块不足对齐长度时由 kernel 侧 `DataCopyPad` 处理。

4. tiling key 规划策略

根据输入 dtype 设置 tiling key，使 kernel 侧选择对应模板实例。当前规划为 `float16`、`float32`、`bfloat16` 三类实现路径。

### Kernel 侧设计

Kernel 侧包含 `Init` 和 `Process` 两个阶段，其中 `Process` 包括数据搬入 `CopyIn`、计算 `Compute`、数据搬出 `CopyOut` 三个步骤。

1. `CopyIn` 使用 `DataCopyPad` 将 `sum_dy`、`sum_dy_dx_pad`、`mean`、`invert_std` 四个输入按 tile 搬入 UB。
2. `Compute` 计算 `sum_dy_xmu = sum_dy_dx_pad - mean * sum_dy`，再计算 `y = sum_dy_xmu * invert_std`。
3. `float32` 路径直接使用目标 dtype local tensor 执行 `Mul/Sub/Mul`；`float16`、`bfloat16` 路径先将四个输入 cast 到 FP32 临时缓冲中计算，再使用 `CAST_RINT` 写回两个输出。
4. `CopyOut` 使用 `DataCopyPad` 分别写回 `sum_dy_xmu` 和 `y`，支持非对齐尾块。
5. 算子无跨核数据依赖，各核写回区间互不重叠。核内通过 `TPipe` 和 `TQue` 管理四路输入队列与两路输出队列的生产消费关系。

### Workspace

不需要 workspace，`workspace_bytes = 0`。

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| 香橙派 OrangePi AIpro |  |
| Atlas 200I/500 A2 推理产品 |  |
| Atlas 800I/T A2 | √ |

## 算子约束限制

当前实现支持 ND 连续张量，要求四个输入 dtype、format、shape 完全一致，两个输出 shape 与输入一致。

# 特性交叉分析

本算子为逐元素四输入二输出算子，不涉及 broadcast、归约、atomic 或跨核同步。实现需要关注多输出队列生命周期、尾块 `DataCopyPad` 写回，以及 `float16`/`bfloat16` 路径的中间计算精度。

# 可维可测分析

## 精度标准/性能标准

| 验收标准 | 描述（不涉及说明原因） | 标准来源 |
| --- | --- | --- |
| 精度标准 | 不低于 TBE 版本 | TBE 对比、自验证用例 |
| 性能标准 | 不低于 TBE 版本 | TBE 对比、CANNJudge |

## 兼容性分析

新算子，不涉及历史版本兼容。
