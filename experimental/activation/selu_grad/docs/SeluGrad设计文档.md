# 需求背景（required）

## 需求来源

基于 `SeluGrad` 算子历史 TBE/内置实现，使用 Ascend C 编程语言进行自定义算子实现和优化。

## 背景介绍

### SeluGrad 算子实现优化

基于 `SeluGrad` 算子历史 TBE 版本，使用 Ascend C 实现功能一致的自定义算子，并接入 ACLNN 两段式调用接口。

`SeluGrad` 算子 TBE 实现路径和相关 API 路径如下：

- TBE kernel 实现目录：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/`
- 算子原型目录：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/`
- 算子信息库目录：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b`

`SeluGrad` 用于 SELU 激活函数反向传播，输入为上游梯度 `gradients` 和 SELU 前向输出 `outputs`，输出 `y` 为反向梯度。计算公式如下：

```text
scale = 1.0507009873554804934
scale_alpha = 1.75809934084737686
y_i = gradients_i * scale                      if outputs_i >= 0
y_i = gradients_i * (outputs_i + scale_alpha)  if outputs_i < 0
```

边界说明：本算子第二个输入 `outputs` 为 SELU 前向输出，设计参考官方 `SeluGrad` 图算子原型、README 和 Ascend C kernel 实现。官方实现以 `outputs < 0` 作为负分支选择条件，其余情况走正分支，因此 `outputs == 0` 时按 `gradients * scale` 计算。

### SeluGrad 算子现状分析

通过对 `SeluGrad` 算子 TBE 版本和 ACLNN 调用方式的功能分析，当前需要支持的能力如下：

1. `gradients`、`outputs` 和 `y` 支持 `float16`、`float32`、`bfloat16` 三种数据类型。
2. 算子为逐元素计算，输入 shape 需要保持一致，不涉及 broadcast 和跨元素归约。
3. 计算过程包含正负分支判断：`outputs >= 0` 时输出 `gradients * scale`，否则输出 `gradients * (outputs + scale_alpha)`。
4. 需要支持小张量、大张量、非 32B 对齐尾块和多核非均匀切分场景。

# 需求分析

## 外部组件依赖

不涉及外部组件依赖。

## 内部适配模块

适配 ACLNN 接口和图模式调用，主要模块如下：

- `op_host/selu_grad_def.cpp`：注册算子输入、输出、dtype、format 和 soc 配置。
- `op_host/selu_grad_infershape.cpp`：校验 `gradients` 与 `outputs` shape 一致，并设置输出 shape。
- `op_host/selu_grad_tiling.cpp`：根据元素个数、UB 大小和 AIV 核数生成 tiling 参数。
- `op_kernel/selu_grad.h`：实现 Ascend C kernel 的数据搬入、计算和搬出流程。

## 需求模块设计

### 算子原型

1. 原型设计

| 名称 | 类别 | dtype | format | shape | 介绍 |
| --- | --- | --- | --- | --- | --- |
| `gradients` | 输入 | fp16/fp32/bf16 | ND | all | 上游梯度 |
| `outputs` | 输入 | fp16/fp32/bf16 | ND | 与 `gradients` 相同 | SELU 前向输出 |
| `y` | 输出 | fp16/fp32/bf16 | ND | 同输入 | 反向梯度输出 |

2. 相关约束

Atlas A2 训练系列产品/Atlas 800I A2 推理产品支持 `float16`、`float32`、`bfloat16`。`gradients`、`outputs` 和 `y` 的 dtype、format、shape 需要保持一致。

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

`SeluGrad` 不涉及广播，算子计算过程不依赖原始维度信息。Host 侧将输入数据视为连续一维向量，仅根据元素总数 `totalNum`、数据类型、UB 大小和 AIV 核数生成切分参数。

2. 分核策略

优先使用满核原则。Host 侧通过 `blockFactor = ceil(totalNum / coreNum)` 计算单核最大处理元素数，并根据 `ceil(totalNum / blockFactor)` 设置实际 block 数。各核处理连续区间，最后一个核在不能均分时处理剩余元素。

3. 数据分块和 UB 内存优化策略

充分使用 UB 空间。Host 侧预留比较选择所需临时空间，再根据两个输入队列、一个输出队列、double buffer、比较掩码和 FP32 临时缓冲估算单次 tile 可处理的元素数，并按 64 元素对齐调整 `ubFactor`。尾块不足对齐长度时由 kernel 侧 `DataCopyPad` 处理，避免越界访问。

4. tiling key 规划策略

根据输入 dtype 设置 tiling key，使 kernel 侧选择对应模板实例。当前规划为 `float16`、`float32`、`bfloat16` 三类实现路径。

### Kernel 侧设计

Kernel 侧包含 `Init` 和 `Process` 两个阶段，其中 `Process` 包括数据搬入 `CopyIn`、计算 `Compute`、数据搬出 `CopyOut` 三个步骤。

1. `CopyIn` 使用 `DataCopyPad` 将 `gradients` 和 `outputs` 按 tile 搬入 UB，非对齐尾块由 padding 处理。
2. `Compute` 对 `outputs >= 0` 的元素计算 `gradients * scale`，对 `outputs < 0` 的元素计算 `gradients * (outputs + scale_alpha)`；该边界与官方 `SeluGrad` kernel 中使用 `outputs < 0` 生成负分支掩码的实现保持一致。
3. 对 `float16`、`bfloat16` 输入，计算中使用 FP32 临时缓冲提高中间结果精度，再按目标 dtype 写回。
4. `CopyOut` 使用 `DataCopyPad` 将真实有效长度写回 GM，保证尾块场景输出正确。
5. 算子无跨核数据依赖，各核写回区间互不重叠。核内通过 `TPipe` 和 `TQue` 管理 MTE2、VEC、MTE3 阶段间的同步。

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
