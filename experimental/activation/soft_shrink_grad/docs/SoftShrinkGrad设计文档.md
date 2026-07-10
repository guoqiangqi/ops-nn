# 需求背景（required）

## 需求来源

基于 `SoftShrinkGrad` 算子历史 TBE/内置实现，使用 Ascend C 编程语言进行自定义算子实现和优化。

## 背景介绍

### SoftShrinkGrad 算子实现优化

基于 `SoftShrinkGrad` 算子历史 TBE 版本，使用 Ascend C 实现功能一致的自定义算子，并接入 ACLNN 两段式调用接口。

`SoftShrinkGrad` 算子 TBE 实现路径和相关 API 路径如下：

- TBE kernel 实现目录：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/`
- 算子原型目录：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/`
- 算子信息库目录：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b`

`SoftShrinkGrad` 用于 SoftShrink 激活函数反向传播。算子根据前向输入 `input_x` 是否落在阈值区间外，决定上游梯度 `input_grad` 是否继续传递。计算公式如下：

```text
y_i = input_grad_i  if input_x_i > lambd or input_x_i < -lambd
y_i = 0             otherwise
```

### SoftShrinkGrad 算子现状分析

通过对 `SoftShrinkGrad` 算子 TBE 版本和 ACLNN 调用方式的功能分析，当前需要支持的能力如下：

1. `input_grad`、`input_x` 和 `output_y` 支持 `float16`、`float32`、`bfloat16` 三种数据类型。
2. `lambd` 为 float 属性，默认值为 0.5，也可由 ACLNN 调用传入。
3. 算子为逐元素计算，输入 shape 需要保持一致，不涉及 broadcast 和跨元素归约。
4. 阈值判断使用严格比较，`input_x == lambd` 或 `input_x == -lambd` 时输出 0。
5. 需要支持小张量、大张量、非 32B 对齐尾块和多核非均匀切分场景。

# 需求分析

## 外部组件依赖

不涉及外部组件依赖。

## 内部适配模块

适配 ACLNN 接口和图模式调用，主要模块如下：

- `op_host/soft_shrink_grad_def.cpp`：注册输入、输出、`lambd` 属性、dtype、format 和 soc 配置。
- `op_host/soft_shrink_grad_infershape.cpp`：校验 `input_grad` 与 `input_x` shape 一致，并设置输出 shape。
- `op_host/soft_shrink_grad_tiling.cpp`：根据元素个数、UB 大小、AIV 核数和 `lambd` 属性生成 tiling 参数。
- `op_kernel/soft_shrink_grad.h`：实现 Ascend C kernel 的数据搬入、阈值判断和数据搬出流程。

## 需求模块设计

### 算子原型

1. 原型设计

| 名称 | 类别 | dtype | format | shape | 介绍 |
| --- | --- | --- | --- | --- | --- |
| `input_grad` | 输入 | fp16/fp32/bf16 | ND | all | 上游梯度 |
| `input_x` | 输入 | fp16/fp32/bf16 | ND | 与 `input_grad` 相同 | SoftShrink 前向输入 |
| `lambd` | 属性 | float | - | - | 阈值，默认 0.5 |
| `output_y` | 输出 | fp16/fp32/bf16 | ND | 同输入 | 反向梯度输出 |

2. 相关约束

Atlas A2 训练系列产品/Atlas 800I A2 推理产品支持 `float16`、`float32`、`bfloat16`。`input_grad`、`input_x` 和 `output_y` 的 dtype、format、shape 需要保持一致。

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

`SoftShrinkGrad` 不涉及广播，算子计算过程不依赖原始维度信息。Host 侧将输入数据视为连续一维向量，根据元素总数 `totalNum`、数据类型、UB 大小、AIV 核数和 `lambd` 属性生成切分参数。

2. 分核策略

优先使用满核原则。Host 侧通过 `blockFactor = ceil(totalNum / coreNum)` 计算单核最大处理元素数，并根据 `ceil(totalNum / blockFactor)` 设置实际 block 数。各核处理连续区间，最后一个核在不能均分时处理剩余元素。

3. 数据分块和 UB 内存优化策略

充分使用 UB 空间。Host 侧预留比较选择所需临时空间，再根据两个输入队列、一个输出队列、double buffer、比较掩码和低精度 dtype 的 FP32 临时缓冲估算单次 tile 可处理的元素数，并按 64 元素对齐调整 `ubFactor`。尾块不足对齐长度时由 kernel 侧 `DataCopyPad` 处理。

4. tiling key 规划策略

根据输入 dtype 设置 tiling key，使 kernel 侧选择对应模板实例。当前规划为 `float16`、`float32`、`bfloat16` 三类实现路径。

### Kernel 侧设计

Kernel 侧包含 `Init` 和 `Process` 两个阶段，其中 `Process` 包括数据搬入 `CopyIn`、计算 `Compute`、数据搬出 `CopyOut` 三个步骤。

1. `CopyIn` 使用 `DataCopyPad` 将 `input_grad` 和 `input_x` 按 tile 搬入 UB，非对齐尾块由 padding 处理。
2. `Compute` 判断 `input_x > lambd || input_x < -lambd`，满足条件时输出 `input_grad`，否则输出 0。
3. 对 `float16` 输入，阈值比较前将 `input_x` 转为 FP32；对 `bfloat16` 输入，将 `input_x`、`input_grad` 和中间结果转为 FP32 处理后再写回；`float32` 输入直接在原 dtype 上进行比较和选择。
4. 对 `currentNum <= 64` 的小 tile，使用逐元素路径降低向量比较和选择的固定开销。
5. `CopyOut` 使用 `DataCopyPad` 将真实有效长度写回 GM，保证尾块场景输出正确。
6. 算子无跨核数据依赖，各核写回区间互不重叠。核内通过 `TPipe` 和 `TQue` 管理 MTE2、VEC、MTE3 阶段间的同步。

### Workspace

不需要 workspace，`workspace_bytes = 0`。

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| 香橙派 OrangePi AIpro |  |
| Atlas 200I/500 A2 推理产品 |  |
| Atlas 800I/T A2 | √ |

## 算子约束限制

不支持广播；输入需为 dtype、format、shape 完全一致的 ND 连续张量。

# 特性交叉分析

本算子为逐元素反向梯度算子，不涉及融合、归约、atomic、多输出或跨核同步特性。

# 可维可测分析

## 精度标准/性能标准

| 验收标准 | 描述（不涉及说明原因） | 标准来源 |
| --- | --- | --- |
| 精度标准 | 不低于 TBE 版本 | TBE 对比、自验证用例 |
| 性能标准 | 不低于 TBE 版本 | TBE 对比、CANNJudge |

## 兼容性分析

新算子，不涉及历史版本兼容。
