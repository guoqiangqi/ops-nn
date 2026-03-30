# 1需求背景（required）

## 1.1需求来源

通过社区任务完成开源仓SmoothL1LossV2算子贡献的需求。

## 1.2背景介绍

### 1.2.1 SmoothL1LossV2算子实现优化

基于SmoothL1LossV2算子历史TBE版本使用Ascend C编程语言进行优化。

SmoothL1LossV2算子（TBE）实现路径和相关API路径  
算子原型：
/usr/local/Ascend/8.5.0.alpha001/opp_legacy/builtin/op_impl/ai_core/tbe/impl/dynamic/smooth_l1_loss_v2.py
算子信息库：
/usr/local/Ascend/8.5.0.alpha001/opp_legacy/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info-legacy.json



### 1.2.2 LpLoss算子现状分析

基于SmoothL1LossV2算子TBE版本的功能分析，当前支持的能力如下：

### SmoothL1LossV2 算子现状分析

SmoothL1LossV2 算子用于计算预测值 `predict` 与真实标签 `label` 之间的平滑 L1 损失，当前在昇腾平台上以 TBE（Tensor Boost Engine）方式实现。算子支持输入 `predict` 和 `label` 为 **float16**、**float32** 和 **bfloat16** 三种数据类型，且二者的形状和数据类型必须保持一致。算子通过属性 `sigma` 控制分段函数的阈值，并支持 `none`、`sum` 和 `mean` 三种归约模式。

在 TBE 实现中，算子通过组合基础算子完成上述计算流程。首先使用 `vsub` 计算 `predict` 与 `label` 的差值，并在此基础上分别构造平方分支与绝对值分支。平方分支通过 `vmul` 与 `vmuls` 完成 $(x^2 / 2\sigma)$ 的计算，线性分支通过 `vabs` 与常数偏移完成 $|x| - 0.5\sigma$ 的计算，最终借助 `vcmpsel` 指令根据 $|x|$ 与 `sigma` 的大小关系选择对应的计算结果。

在计算精度处理方面，为保证数值稳定性与计算精度，算子内部优先采用较高精度的数据类型进行运算。当输入数据类型为 `float16` 或 `bfloat16` 时，会通过 `tbe.cast_to` 将输入提升至更高精度参与差值、平方及条件判断等核心计算；计算完成后，再将结果转换回输入的原始数据类型。其中，对于 `bfloat16` 类型，回转阶段采用 `tbe.round` 进行舍入处理，其余类型则通过 `tbe.cast_to` 完成类型转换，确保输出数据类型符合预期。

在归约行为方面，算子根据 `reduction` 参数决定输出形式。当 `reduction` 为 `none` 时，直接输出逐元素损失结果；当设置为 `sum` 或 `mean` 时，对所有元素执行全归约操作。其中，`mean` 模式在求和结果的基础上进一步除以参与计算的元素总数。归约过程中统一采用 `keepdims=False` 策略，即归约后不保留原有维度。

在平台适配方面，SmoothL1LossV2 算子包含针对硬件能力的自适应检测机制。例如在执行 `mean` 归约模式时，会通过 `tbe_platform.api_check_support` 检测平台是否支持指定数据类型的相关指令；若平台能力受限，则会对中间结果进行必要的精度降级处理，以保证算子在不同昇腾硬件平台上的正确性与兼容性。

在形状处理能力上，该算子支持动态形状（Dynamic Shape）与动态秩（Unknown Rank）输入。在动态场景下，算子通过运行时分类机制动态确定归约轴信息，从而确保在多种输入形态下均能够正确完成计算。

SmoothL1LossV2算子TBE版本的整体流程图如下图所示：

![Untitled diagram-2026-01-13-073046.png](https://s3.bmp.ovh/imgs/2026/01/13/fa1a638aa19cdfcb.png)

# 2 需求分析

## 2.1 外部组件依赖

不涉及外部组件依赖。

## 2.2 内部适配模块

适配 Aclnn 接口和图模式调用，基于 TBE (Tensor Boost Engine) 开发，支持动态形状（Dynamic Shape）及动态秩（Unknown Rank）场景。

### 2.2.1 算子原型

**1) 原型设计**

| **名称**      | **类别** | **dtype**                  | **format** | **shape**                       |                           **介绍**                           |
| ------------- | -------- | -------------------------- | ---------- | ------------------------------- | :----------------------------------------------------------: |
| **predict**   | 必选输入 | float16, float32, bfloat16 | ND         | 任意形状（支持动态形状/动态秩） |        预测值张量，作为 Smooth L1 Loss 计算的被减数。        |
| **label**     | 必选输入 | float16, float32, bfloat16 | ND         | 与 predict 形状一致             |        真实标签张量，作为 Smooth L1 Loss 计算的减数。        |
| **y**         | 必选输出 | float16, float32, bfloat16 | ND         | 由 reduction 属性决定           | 输出张量。若 reduction 为 `'none'`，形状与输入一致；若为 `'mean'` 或 `'sum'`，则输出为标量（全归约）。 |
| **sigma**     | 可选属性 | float                      | -          | -                               | 平滑系数，用于控制 Smooth L1 Loss 分段函数的阈值，默认值为 1.0。 |
| **reduction** | 可选属性 | string                     | -          | -                               | 指定输出的归约模式。可选值为 `'none'`、`'mean'`、`'sum'`，默认值为 `'mean'`。 |

**2) 相关约束**

1. **输入一致性**：`predict` 与 `label` 的数据类型（dtype）和形状（shape）必须完全一致，算子不支持两者之间的广播计算。  
2. **参数限制**：属性 `sigma` 作为平滑系数需为正数，用于控制 Smooth L1 Loss 分段函数的阈值，不支持非正数取值。  
3. **维度处理**：当 `reduction` 为 `'mean'` 或 `'sum'` 时，算子内部统一采用 `keepdims=False` 策略执行全维度归约操作，归约后不保留原有维度；当 `reduction` 为 `'none'` 时，输出张量形状与输入保持一致。  
4. **精度约束**：为保证数值稳定性与计算精度，算子内部计算优先采用较高精度类型进行运算。当输入为 `float16` 或 `bfloat16` 时，会先提升精度参与核心计算，计算完成后再回转至输入类型，其中 `bfloat16` 类型采用 Round 舍入方式，其余类型采用 Cast 转换方式。



# 3 需求详细设计

## 3.1 使能方式

Aclnn直调。

## 3.2 需求总体设计

### 3.2.1 host侧设计：

**tiling策略：** 在逐元素计算场景下，在 host 侧获取输入 `predict` 和 `label` 的 shape 与 dtype。由于 SmoothL1LossV2 算子要求 `predict` 与 `label` 形状严格一致且不支持广播，直接读取各维度大小 `shapeNum[i]`、维度数量 `dimNum`，并计算元素总数  
`elem_num = ∏(shapeNum[i])`。  
属性 `sigma` 作为平滑系数仅透传至 Kernel 侧参与计算逻辑控制，`reduction` 属性用于控制 Kernel 侧执行路径（当为 `none` 时输出逐元素结果，当为 `sum` 或 `mean` 时需执行归约处理）。

**1）分核策略** 遵循满核优先并结合 32B 内存对齐原则进行核间划分：

- `totalBlockNum = (elem_num * inputBytes + BLOCK_SIZE - 1) / BLOCK_SIZE`  // 32B 对齐后的总块数  
- `everyCoreBlockNum = totalBlockNum / coreNum`  // 每个核心的基础块数  
- `tailBlockNum = totalBlockNum % coreNum`  // 需要多处理 1 个块的核心数  

- `smallCoreDataNum = (everyCoreBlockNum * BLOCK_SIZE) / inputBytes`  // 小核处理的元素数  
  - `bigCoreDataNum = ((everyCoreBlockNum + 1) * BLOCK_SIZE) / inputBytes`  // 大核处理的元素数  

  前 `tailBlockNum` 个核心处理 `bigCoreDataNum` 个元素，其余核心处理 `smallCoreDataNum` 个元素；当单块即可覆盖全部数据或总块数小于核心数时，强制设置 `coreNum = 1`，避免核心空转。

  **2）数据分块和内存优化策略** 充分利用 UB 空间并兼顾 Double Buffer（`BUFFER_NUM = 2`）与不同 dtype 的内存占用情况。由于 SmoothL1LossV2 在计算过程中涉及差值、平方、绝对值以及条件选择操作，且在 `float16` / `bfloat16` 输入场景下需提升至 `float32` 进行高精度计算，因此需预留足够的 UB 空间用于中间计算结果存储。
  
  - **获取 UB 大小**：  
    `ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize)`  
  
  - **依据 dtype 确定每块数据量**：  
    - 当输入为 `float32` 时，计算过程涉及 `predict`、`label` 及中间结果和输出，UB 中需同时容纳多个 `float32` Buffer，设定 `UB_DATA_NUM_FLOAT = 3U`（可根据实际临时变量数量调整）。  
  - 当输入为 `float16` / `bfloat16` 时，需考虑 Cast 到 `float32` 带来的空间膨胀，UB 中同时存在输入低精度数据、提升后的 `float32` 数据以及输出 Buffer，设定 `UB_DATA_NUM_MIX = 6U`。  
  
- **计算分块参数**：  
    `tileBlockNum = (ubSize / BLOCK_SIZE) / ubDataNumber / BUFFER_NUM`  
  `tileDataNum = (tileBlockNum * BLOCK_SIZE) / inputBytes`  
  
- **计算对齐长度**：  
    `inputLengthAlign32 = (((elem_num * inputBytes) + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE`  

  - **每核分块数计算**：  
    `smallTileNum = smallCoreDataNum / tileDataNum`  
    `finalSmallTileNum = (smallCoreDataNum % tileDataNum == 0) ? smallTileNum : smallTileNum + 1`  
  大核分块数计算方式与小核一致。各核心按 `tileDataNum` 为单位循环搬运 `predict` 和 `label` 数据参与计算。
  

**3）tilingKey 规划策略** 采用标准化模板方式生成：  
  `tilingKey = GET_TPL_TILING_KEY(0)`，BlockDim 设置为最终参与计算的核心数，以保证核间负载分配一致。  
  在 Host 侧完成基础数据检测，包括输入 dtype 是否为 `float16` / `float32` / `bfloat16`，`predict` 与 `label` 形状一致性校验，以及 `sigma` 与 `reduction` 属性的合法性检查。

  ### 3.2.2 kernel侧设计：

  SmoothL1LossV2 算子 Kernel 侧实现遵循 Ascend C 编程模型，整体计算流程划分为 Init 与 Process 两个阶段，其中 Process 阶段进一步包含 CopyIn、Compute 和 CopyOut 三个子阶段。Kernel 侧主要负责完成逐元素 Smooth L1 Loss 的核心计算逻辑，并根据 `reduction` 属性执行相应的归约操作。

  **Init 初始化阶段：**  
  Kernel 在启动后首先完成基础运行环境的初始化工作，包括校验 `predict`、`label` 和输出 `y` 的 GM 指针有效性，以及从 tilingData 中读取 Host 侧下发的 tiling 参数信息。初始化阶段会获取当前核心的处理范围（起始偏移与处理元素数量）、每次分块处理的 `tileDataNum`、输入数据类型、`sigma` 参数以及 `reduction` 模式。同时完成 GM 地址与 UB Buffer 的绑定，为后续计算阶段做准备。

  **Process 计算阶段：**  
  Process 阶段以 tile 为单位循环执行计算流程，充分利用 Double Buffer 机制实现数据搬运与计算的流水并行。

  - **CopyIn 阶段**  
    按照 Host 侧规划的 `tileDataNum`，将当前 tile 对应的 `predict` 与 `label` 数据从 GM 搬运至 UB。若启用 Double Buffer，则在一个 Buffer 进行计算的同时，另一个 Buffer 预取下一 tile 数据，以减少访存等待时间。
  
  - **Compute 阶段**  
    在 UB 中完成 SmoothL1LossV2 的核心计算逻辑。首先对 `predict` 与 `label` 执行逐元素差值计算，得到中间结果 `diff`。当输入数据类型为 `float16` 或 `bfloat16` 时，先将其 Cast 为 `float32` 以保证后续计算的数值稳定性。  
    随后计算 `diff` 的绝对值，并基于 `sigma` 执行条件判断：当 `abs(diff) < sigma` 时，计算平方分支结果 `diff^2 / (2 * sigma)`；否则计算线性分支结果 `abs(diff) - 0.5 * sigma`。条件分支通过向量条件选择指令完成，避免显式分支跳转带来的性能损失。  
    在完成逐元素 Smooth L1 Loss 计算后，根据 `reduction` 属性决定后续处理流程：当 `reduction` 为 `none` 时，直接进入输出阶段；当为 `sum` 或 `mean` 时，在 Kernel 内对当前 tile 的结果执行局部求和，并将中间结果累加到对应的归约 Buffer 中，为最终全局归约做准备。
  
  - **CopyOut 阶段**  
    对于 `reduction = none` 的场景，将当前 tile 的逐元素损失结果从 UB 写回 GM 输出地址；对于 `sum` 或 `mean` 场景，将当前核心的局部归约结果写回 GM 或 Workspace，用于后续跨核心归约。  
    在输出前，根据输入数据类型执行必要的类型回转操作：若原始输入为 `float16`，将结果 Cast 回 `float16`；若为 `bfloat16`，则使用 Round 指令完成舍入回转；`float32` 类型则保持不变。

  Kernel 在完成所有 tile 的处理后结束执行，最终输出由 Host 侧或后续 Kernel 完成全局归约与结果整理（适用于 `sum` / `mean` 模式）。

## 3.3 AscendC实现流程图

![Untitled diagram-2026-01-13-072743.png](https://s3.bmp.ovh/imgs/2026/01/13/90df8748a7dd869d.png)

## 3.4 AscendC实现与TBE差异

SmoothL1LossV2 算子在 Ascend 平台上同时支持基于 TBE 的图模式实现与基于 Ascend C 的 Kernel 级实现，两种实现方式在设计目标、执行粒度及性能控制能力等方面存在明显差异。

从实现层级来看，TBE 实现属于计算图构建层，通过组合基础算子（如 vsub、vabs、乘除运算及 reduce 操作）来描述 SmoothL1LossV2 的数学计算逻辑，重点在于功能正确性与平台通用性。TBE 更关注算子语义表达，而具体的执行调度、内存分配及指令映射由编译器和后端自动完成，开发成本低，适合快速支持算子功能及多平台适配。

Ascend C 实现则工作在 Kernel 执行层，开发者需要显式管理计算流程、数据搬运与内存使用。Kernel 内部通过 GM 与 UB 的分层存储结构，结合 tile 分块与 Double Buffer 机制，实现数据搬运与计算的流水并行。相比 TBE，Ascend C 能够更精细地控制每个核心的数据范围、计算顺序以及中间 Buffer 的复用方式，对性能和资源利用率具有更强的掌控能力。

在计算流程上，TBE 实现将 SmoothL1LossV2 的条件分支逻辑交由向量算子与条件选择算子隐式完成，整体流程清晰但缺乏对中间数据生命周期的显式控制；而 Ascend C 实现需要在 Kernel 内明确区分 CopyIn、Compute 和 CopyOut 阶段，并在 Compute 阶段手动组织差值计算、绝对值计算、条件判断及分支结果合并，使计算逻辑与硬件执行模型一一对应。

在归约处理方面，TBE 通过调用 reduce_sum 或 reduce_mean 算子完成归约操作，归约过程由后端自动调度；Ascend C 实现则通常采用“先局部归约、再全局归约”的方式，在 Kernel 内完成每个核心的局部累加，并通过后续 Kernel 或 Host 侧逻辑完成最终归约，更有利于在大规模数据场景下优化性能。

在精度与类型管理上，两种实现均遵循“内部高精度计算、输出回转”的设计原则，但 TBE 的类型提升与回转由算子组合自动完成，而 Ascend C 需要显式插入 Cast 或 Round 操作，对 bfloat16 等类型的处理更加可控。

总体而言，TBE 实现适合作为 SmoothL1LossV2 算子的基础实现方案，保证算子功能正确性、接口一致性与平台兼容性；Ascend C 实现则面向高性能场景，通过精细化的内存与计算调度，在大规模张量和高并发执行条件下具备更优的性能潜力。两种实现方式相互补充，共同满足算子在功能性与性能方面的需求。

## 3.5 支持硬件

| **支持的芯片版本**        | **涉及勾选** |
| ------------------------- | ------------ |
| 香橙派OrangePi Alpro      |              |
| Atlas 200I/500 A2推理产品 |              |
| Atlas 800I/T A2           | √            |

## 3.6 算子约束限制

- **广播机制**：算子不支持 `predict` 与 `label` 之间的自动广播操作，二者的 Shape 必须严格一致。
- **属性限制**：`sigma` 为平滑因子，用于控制 Smooth L1 Loss 的分段阈值，仅支持正数取值。
- **数据类型**：输入数据类型（dtype）仅支持 **float16**、**float32** 和 **bfloat16**，且 `predict` 与 `label` 的数据类型必须一致。
- **归约模式**：`reduction` 参数支持 `'none'`、`'mean'`、`'sum'`。当取 `'none'` 时，输出张量形状与输入保持一致；当取 `'mean'` 或 `'sum'` 时，输出为标量。

# 4特性交叉分析

无。

# 5可维可测分析

## 5.1精度标准/性能标准

| 验收标准 |     描述      | 标准来源 |
| :------: | :-----------: | :------: |
| 精度标准 | 不低于TBE版本 |          |
| 性能标准 | 不低于TBE版本 |          |

## 5.2兼容性分析

新算子，不涉及兼容性分析。