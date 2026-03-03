# 1需求背景（required）

## 1.1需求来源

通过社区任务完成开源仓L1LossGrad算子贡献的需求。

## 1.2背景介绍

基于L1LossGrad算子历史TBE版本使用Ascend C编程语言进行优化。

L1LossGrad算子（TBE）实现路径和相关API路径

算子原型：
/usr/local/Ascend/8.5.0.alpha001/opp_legacy/built-in/op_impl/ai_core/tbe/impl/dynamic/l1_loss_grad.py 

算子信息库：
/usr/local/Ascend/8.5.0.alpha001/opp_legacy/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info-legacy.json

### 1.2.2 L1LossGrad算子现状分析

基于 L1LossGrad 算子 TBE 版本的功能分析，当前支持的能力如下：
输入 `predict`、`label`、`grads` 均支持 float16、float32 和 bfloat16 三种数据格式。算子信息库配置显示其支持动态形状（Dynamic Shape）和动态秩（Dynamic Rank）输入。

平台自适应与精度处理内部计算精度根据平台能力自适应选择策略：

当运行在 Ascend910 等高性能平台（非 Ascend310 平台）时，若输入数据为 float16，算子内部会自动将其转换为 float32 进行中间计算，以保证梯度计算和归约的精度。

当检测到运行在 Ascend310 平台时，若输入为 float32，会将其转换为 float16进行计算，以适配硬件限制。

通过输入参数校验（`check_dtype`）和内部显式的 `cast_to` 操作，确保输入、计算及输出阶段的数据类型一致性，并在计算结束后将结果转换回目标输出类型。

核心计算与数值逻辑：
计算表达式实现的核心数学公式为$dx = \text{grads} \times \text{sign}(\text{predict} - \text{label}) \\$,TBE实现通过组会基本算子完成：

1.首先通过 `vcmpsel` 组合操作计算符号函数：先通过比较 `predict > label` 得到初步符号（1.0 或 -1.0），再处理相等情况，最终得到准确的 Sign 值。

2.通过 `vmul` 实现梯度与符号的逐元素乘法。

3.根据 `reduction` 属性（支持 "mean", "sum", "none"）进行后处理：当 `reduction="mean"` 时，计算输入 Tensor 的元素总数并求倒数（`cof`），通过 `vmuls` 乘法实现均值计算。

特殊场景与稳定性处理
在处理 `reduction="mean"` 时包含数值稳定性保护：在计算归约系数时，代码逻辑中包含了对元素总数是否为 0 的判断。若归约元素数量趋近于 0，会通过赋予特定极大值（如 65504 或 2^62）并结合加法操作来避免除零错误或计算异常，增强了算子在极端 Shape 下的鲁棒性。

L1LossGrad算子TBE版本的整体流程图如下图所示：

![TBE流程图.png](https://raw.gitcode.com/user-images/assets/8957366/30dae107-e3f2-4069-bf09-0be0226726bd/TBE流程图.png 'TBE流程图.png')



# 2需求分析

## 2.1 外部组件依赖

不涉及外部组件依赖。

## 2.2 内部适配模块

适配Aclnn接口和图模式调用。

### 2.3.1 算子原型

#### 1) 原型设计

|   **名称**    | **类别** |        **dtype**         | **format** |           **shape**            |                           **介绍**                           |
| :-----------: | :------: | :----------------------: | :--------: | :----------------------------: | :----------------------------------------------------------: |
|   **grads**   | 必选输入 | float16/float32/bfloat16 |     ND     | 任意形状 (支持动态形状/动态秩) | 输入的梯度张量，表示上一层传回的梯度，形状需与` predict `保持一致。 |
|  **predict**  | 必选输入 | float16/float32/bfloat16 |     ND     | 任意形状 (支持动态形状/动态秩) |           预测值张量，数据类型需与 `grads` 一致。            |
|   **label**   | 必选输入 | float16/float32/bfloat16 |     ND     | 任意形状 (支持动态形状/动态秩) |          真实标签张量，数据类型需与 `grads` 一致。           |
|     **y**     | 必选输出 | float16/float32/bfloat16  |     ND     |   与输入 `predict` 形状一致    | 输出梯度张量。计算公式为 $dx = \text{grads} \times \text{sign}(\text{predict} - \text{label}) \\$ |
| **reduction** | 可选属性 |          string          |     -      |               -                | 指定归约模式，支持 "none"、"mean"、"sum"。默认为 "mean"。若为 "mean"，输出结果会除以输入元素总数 $N$ 进行缩放。 |

#### 2)相关约束

无。



# 3 需求详细设计

## 3.1 使能方式

Aclnn直调。

## 3.2 需求总体设计

### 3.2.1 host侧设计：

**Tiling策略：**

L1_loss_grad属于典型的Element-wise（逐元素）计算算子。在host侧获取输入predict、label以及grads的shape大小。由于梯度计算输出y的形状与输入predict一致，因此以predict的总元素数量作为计算基准。

计算输入数据总大小 `totalLength`，以及根据 `reduction` 参数确定的归约系数 `scaleValue`：

- `totalLength` = ∏(shapeNum[i]) for i in [0, dimNum-1]
- 根据 `reduction` 属性计算缩放系数 `scaleValue`：
  - 若 `reduction` 为 "mean"：`scaleValue = 1.0 / totalLength`
  - 若 `reduction` 为 "sum" 或 "none"：`scaleValue = 1.0`

**1) 分核策略**

优先使用满核的原则，结合32B内存对齐规则：

- 如果核间能均分，可视作无大小核区分，大核小核数据块一致；
- 如果核间不能均分，需要将余出的数据块分配到前几个核上。

输入数据大小计算（基于总元素数分核，对齐32B内存）：

- `inputBytes`：根据输入数据类型确定（float32为4，float16/bfloat16为2）。
- `totalLengthAligned` = (totalLength * inputBytes + BLOCK_SIZE - 1) / BLOCK_SIZE * BLOCK_SIZE // 对齐后的总字节数覆盖范围
- `totalBlockNum` = totalLengthAligned / BLOCK_SIZE // 总块数
- `everyCoreBlockNum` = totalBlockNum / coreNum // 每个核心基础处理块数
- `tailBlockNum` = totalBlockNum % coreNum // 需要额外处理块的核数
- `smallCoreDataNum` = (everyCoreBlockNum * BLOCK_SIZE) / inputBytes // 小核处理元素数
- `bigCoreDataNum` = ((everyCoreBlockNum + 1) * BLOCK_SIZE) / inputBytes // 大核处理元素数

前 `tailBlockNum` 个核心（大核）处理 `bigCoreDataNum` 个元素，其余核心（小核）处理 `smallCoreDataNum` 个元素。

**核心数边界约束**：若单块数据量（tileDataNum）≥ 输入总数据量（totalLength），强制核数=1，避免资源浪费；若核心数超过输入总块数，核数取输入总块数。

**2) 数据分块和内存优化策略**

充分使用UB空间的原则，兼顾Double Buffer机制和不同精度适配：

需要考虑不同硬件的UB大小不同、开启double buffer（BUFFER_NUM=2）、不同数据类型（float32/float16/bfloat16）的内存占用。

本算子涉及3个输入（predict, label, grads）和1个输出（y），以及可能的临时计算空间。

- 获取UB内存大小：`ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize)`
- 按数据类型分配UB分块数（保证UB不溢出）：
  - 设定UB中主要存放 predict, label, grads, output 以及 diff 临时tensor。
  - 假设占用空间系数 `UB_FACTOR`（约为4~5，视具体实现使用的临时Tensor数量而定）。
- 计算分块基础参数（兼容不同数据类型）：
  - `tileBlockNum` = (ubSize / BLOCK_SIZE) / UB_FACTOR / BUFFER_NUM // 考虑Double Buffer的单核块数
  - `tileDataNum` = (tileBlockNum * BLOCK_SIZE) / inputBytes // 单核单次处理元素数
- 计算单核分块数量：
  - 大核（处理 bigCoreDataNum 个元素）：
    - `bigTileNum` = bigCoreDataNum / tileDataNum // 大核分块数
    - `finalBigTileNum` = (bigCoreDataNum % tileDataNum == 0) ? bigTileNum : bigTileNum + 1 // 大核最终分块数
    - `bigTailDataNum` = bigCoreDataNum % tileDataNum // 大核最后一个分块的数据量（若为0则等于tileDataNum）
  - 小核（处理 smallCoreDataNum 个元素）：
    - `smallTileNum` = smallCoreDataNum / tileDataNum // 小核分块数
    - `finalSmallTileNum` = (smallCoreDataNum % tileDataNum == 0) ? smallTileNum : smallTileNum + 1 // 小核最终分块数
    - `smallTailDataNum` = smallCoreDataNum % tileDataNum // 小核最后一个分块的数据量（若为0则等于tileDataNum）

对于每个核心，按照 `tileDataNum` 大小分块处理数据，每次搬运 `tileDataNum` 个元素进行 Element-wise 计算。若为动态形状，设置默认分块参数兜底。

**3) tilingkey规划策略**

由于 L1_loss_grad 算子的计算模式固定，结合 AscendC 标准 TilingKey 生成规范，采用极简的标准化策略：

tilingKey = GET_TPL_TILING_KEY(0) // 基于模板的标准化TilingKey

同时需将 BlockDim 设置为实际使用的核心数（coreNum），保证核数分配正确。

数据检测：

支持 float32 / float16 / bfloat16。若输入其他类型（如 int64 / double），返回不支持的错误日志并终止 Tiling 流程。

### 3.2.2 kernel侧设计：

#### 3.2.2.1 Kernel侧实现描述

Kernel侧核心分为 Init 初始化阶段和 Process 计算阶段，其中 Process 阶段严格拆分为数据搬入（CopyIn）、核心计算（Compute）、数据搬出（CopyOut）三个子阶段，整体逻辑完全对齐 AscendC Element-wise 编程范式，且支持 **float16 / float32 / bfloat16**，具体实现如下：

**1. Init初始化阶段**

- 核心目标：完成输入输出地址绑定、TilingData参数读取、流水线（Pipe）内存初始化；
- 关键操作：
  - 校验输入（Predict, Label, Grads）、输出（Y）、TilingData指针非空，若为空则返回 GRAPH_FAILED 并输出错误日志；
  - 从 TilingData 中读取 `totalLength`（该核处理总长度）、`tileNum`（分块数）、`tileLength`（单块长度）、`scaleValue`（归约系数）等参数；
  - 绑定输入 Predict、Label、Grads 及输出 Y 的 Global Memory (GM) 地址，设置当前核的偏移量；
  - 初始化 Pipe 及 TQue（输入队列：inQueuePredict, inQueueLabel, inQueueGrads；输出队列：outQueueY）。

**2. Process计算阶段**

- 核心目标：按该核分配的总数据量循环，单次处理按 tileDataNum 分块，整体循环逻辑为：

  for (int32_t i = 0; i < tileNum; i++) { CopyIn → Compute → CopyOut }

分阶段详细实现：

**（1）CopyIn数据搬入阶段**

- 核心目标：从 GM 读取指定范围的输入数据到 Unified Buffer (UB)，按 `tileLength` 分块；
- 关键操作：
  - 计算当前 tile 对应的 GM 偏移地址；
  - 申请 LocalTensor：从 inQueuePredict、inQueueLabel、inQueueGrads 中 AllocTensor；
  - 调用 `DataCopy` 指令：
    - 将 predict 数据从 GM 搬运至 UB；
    - 将 label 数据从 GM 搬运至 UB；
    - 将 grads 数据从 GM 搬运至 UB；
  - 将 LocalTensor 入队（EnQue）。

**（2）Compute核心计算阶段**

- 核心目标：实现 $dx = \text{grads} \times \text{sign}(\text{predict} - \text{label}) \times \text{scale}$ 的计算逻辑，保证 float32 / float16 / bfloat16精度；
- 关键操作：
  - 从输入队列 DeQue 获取 `predictLocal`, `labelLocal`, `gradsLocal`；
  - 从输出队列 AllocTensor 获取 `outputLocal`；
  - 步骤1：计算差值
    - 调用 `Sub(outputLocal, predictLocal, labelLocal, tileLength)`，计算 $diff = predict - label$。（复用 outputLocal 暂存 diff，节省 UB 空间）。
  - 步骤2：计算符号
    - 调用 AscendC 提供的 `Sign(outputLocal, outputLocal, tileLength)` 指令。
    - 逻辑：若 $x>0$ 则 1，若 $x<0$ 则 -1，若 $x=0$ 则 0。
    - 此时 `outputLocal` 中存储的是符号值。
  - 步骤3：计算梯度
    - 调用 `Mul(outputLocal, outputLocal, gradsLocal, tileLength)`，计算 $sign \times grads$。
  - 步骤4：应用归约系数 (Mean Reduction)
    - 若 `reduction` 为 "mean"（即 `scaleValue != 1.0`），调用 `Muls(outputLocal, outputLocal, scaleValue, tileLength)`。
    - *注意*：对于 bfloat16 类型，若 `Muls` 接口对标量类型有严格要求，需将 `scaleValue` (float) 转换为对应的 `bfloat16` 类型或确认接口支持混合类型标量乘法。
  - 资源释放：
    - 释放输入 LocalTensor（FreeTensor）；
    - 将结果 `outputLocal` 入队（EnQue）。

**（3）CopyOut数据搬出阶段**

- 核心目标：将计算结果从 UB 写入 GM 的输出地址；
- 关键操作：
  - 从输出队列 DeQue 获取 `outputLocal`；
  - 计算 GM 输出地址偏移；
  - 调用 `DataCopy` 指令将 `outputLocal` 数据写入 GM 指定地址；
  - 释放 `outputLocal`（FreeTensor）。

**3.核函数调度与模板化适配**

基于 DataType（数据类型）实现编译期分支选择，与 Host 侧 TilingKey 联动：

- 支持 `KernelL1LossGrad<float>` 类执行计算；
- 支持 `KernelL1LossGrad<half>` 类执行计算；
- 支持 `KernelL1LossGrad<bfloat16_t>` 类执行计算；

  核函数启动时，直接复用 Host 侧 Tiling 设置的 BlockDim（核心数），保证核间数据分配与 Host 侧分核策略一致。

#### 3.2.2.2 AscendC实现流程图

![AscendC流程图.png](https://raw.gitcode.com/user-images/assets/8957366/2e5a828f-0d2d-40a9-ac59-543ca02db2c4/AscendC流程图.png 'AscendC流程图.png')

#### 3.2.2.3 AscendC实现流程图与TBE流程图存在差异点和原因

符号函数（Sign）的实现方式不同：因为TBE DSL中未直接提供能够同时处理大于、小于和等于0三种情况的标准`Sign`接口，原Python代码通过组合两次`vcmpsel`指令（先判断`gt`得到1/-1，再判断`ne`处理0值）来模拟符号函数。因此，在AscendC实现中，直接调用了硬件原生支持的`Sign`指令接口，无需组合逻辑，从而减少了指令数量，简化了计算流程。

归约系数（Mean Reduction）的计算位置不同：因为TBE算子是在图构建阶段（Python端）分析Shape并计算归约系数（`cof = 1/N`），同时在DSL中混入了针对$N \approx 0$的数值保护分支逻辑（构造`inf_data`）。因此，AscendC采用Host与Device分离的设计，将归约系数`scaleValue`的计算以及输入Shape的合法性校验完全移至Host侧Tiling阶段完成，Kernel侧不再包含分支判断逻辑，仅需执行单纯的标量乘法（`Muls`），提升了流水线效率。

流水线调度的控制方式不同：因为TBE依赖`auto_schedule`自动生成数据搬运和计算的流水线，开发者在DSL中只关注计算逻辑。因此，AscendC实现中，开发者需显式构建`CopyIn` -> `Compute` -> `CopyOut`的三阶段流水线，通过手动管理`TQue`队列和内存同步，实现了对数据搬运粒度（Tile）和双缓冲（Double Buffer）机制的精确控制.

## 3.3支持硬件

|      支持的芯片版本       | 涉及勾选 |
| :-----------------------: | :------: |
|   香橙派OrangePi AIpro    |          |
| Atlas 200I/500 A2推理产品 |          |
|      Atlas 800I/T A2      |    √     |

### 3.4 算子约束限制

- 不支持广播：输入张量 `grads`、`predict` 和 `label` 的形状必须完全一致，不支持通过广播机制对齐形状。
- 数据类型一致性：输入参数 `grads`、`predict` 和 `label` 的数据类型必须保持一致并且仅支持 `float16`、`float32`、`bfloat16`。
- 属性取值限制：`reduction` 属性仅支持字符串 `"mean"`、`"sum"` 或 `"none"`，若传入其他值将报错。

# 4特性交叉分析

无

# 5可维可测分析

## 5.1精度标准/性能标准

| 验收标准 | 描述(不涉及说明原因) | 标准来源 |
| :------: | :------------------: | :------: |
| 精度标准 |    不低于TBE版本     |          |
| 性能标准 |    不低于TBE版本     |          |

## 5.2兼容性分析

新算子,不涉及兼容性分析

