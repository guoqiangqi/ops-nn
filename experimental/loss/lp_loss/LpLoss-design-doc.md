# 1需求背景（required）

## 1.1需求来源

通过社区任务完成开源仓LpLoss算子贡献的需求。

## 1.2背景介绍

### 1.2.1 LpLoss算子实现优化

基于LpLoss算子历史TBE版本使用Ascend C编程语言进行优化。

LpLoss算子（TBE）实现路径和相关API路径  

算子原型：
/usr/local/Ascend/cann-9.0.0-beta.1/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/dynamic/lp_loss.py 

算子信息库：
/usr/local/Ascend/cann-9.0.0-beta.1/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info-legacy.json



### 1.2.2 LpLoss算子现状分析

基于LpLoss算子TBE版本的功能分析，当前支持的能力如下：

输入 `predict` 和 `label` 支持 **float16**、**float32** 和 **bfloat16** 三种数据格式。输入参数 `p` 目前仅支持取值为1，即当前仅实现 L1 Loss 的计算逻辑。

在计算精度处理方面，为了保证数值稳定性与精确度，内部计算优先采用 **float32**。当输入数据类型为 float16 或 bfloat16 时，会通过 `tbe.cast_to` 将其提升为 float32 后再进行后续的差值与绝对值计算，防止低精度计算带来的误差。

计算表达式实现的核心数学表达式为 $loss = |predict - label|$。TBE实现通过组合基本算子完成：首先通过 `res = tbe.vabs(tbe.vsub(predict, label))` 计算预测值与标签值的绝对差值。随后根据 `reduction` 参数（mean, sum, none）决定后续路径：若为 "none" 则直接输出；若为 "sum" 或 "mean" 则调用 `reduce_sum` 或 `reduce_mean` 进行归约。

平台自适应特性方面，代码中包含针对硬件能力的自动检测机制。特别是在执行 `mean` 归约模式时，会调用 `tbe_platform.api_check_support` 检测平台是否支持 float32 格式的 `reduce_mean`。若不支持，会将中间结果降级转换为 float16 再进行归约计算，从而确保在不同算力平台上的兼容性。

形状处理能力支持动态形状（Dynamic Shape）和动态秩（Unknown Rank）输入。在归约操作中，代码逻辑强制设定 `keepdims=False`，即在进行 sum 或 mean 归约后会压缩维度，不保留原有的维度数量。

类型安全保证通过严格的类型转换机制确保数据类型一致性：输入类型转换为计算精度类型（float32）进行核心运算，计算结束后，结果会转换回输入的原始数据类型。针对 bfloat16 类型，回转时使用了 `tbe.round` 进行处理，其他类型则使用 `tbe.cast_to`，确保输出数据类型符合预期。

LpLoss算子TBE版本的整体流程图如下图所示：

![Lp_loss算子tbe整体流程图.png](https://raw.gitcode.com/user-images/assets/8957047/f70eea4e-b965-46be-b435-c2878719e2ff/Lp_loss算子tbe整体流程图.png 'Lp_loss算子tbe整体流程图.png')



# 2 需求分析

## 2.1 外部组件依赖

不涉及外部组件依赖。

## 2.2 内部适配模块

适配 Aclnn 接口和图模式调用，基于 TBE (Tensor Boost Engine) 开发，支持动态形状（Dynamic Shape）及动态秩（Unknown Rank）场景。

## 2.3.1 算子原型

**1) 原型设计**

|   **名称**    | **类别** |         **dtype**          | **format** |           **shape**            |                           **介绍**                           |
| :-----------: | :------: | :------------------------: | :--------: | :----------------------------: | :----------------------------------------------------------: |
|  **predict**  | 必选输入 | float16, float32, bfloat16 |     ND     | 任意形状 (支持动态形状/动态秩) |              预测值张量，作为损失计算的被减数。              |
|   **label**   | 必选输入 | float16, float32, bfloat16 |     ND     |      与 predict 形状一致       |              真实标签张量，作为损失计算的减数。              |
|     **y**     | 必选输出 | float16, float32, bfloat16 |     ND     |     由 reduction 属性决定      | 输出张量。若 reduction 为 'none'，形状与输入一致；若为 'mean' 或 'sum'，则输出为标量 (全归约)。 |
|     **p**     | 必选属性 |            int             |     -      |               -                |        范数阶数。当前仅支持取值为 1，即计算 L1 Loss。        |
| **reduction** | 可选属性 |           string           |     -      |               -                | 指定输出的归约模式。可选值为 'none', 'mean', 'sum'，默认值为 'mean'。 |

**2) 相关约束**

1. **输入一致性**：`predict` 与 `label` 的数据类型（dtype）和形状（shape）必须完全一致。
2. **参数限制**：属性 `p` 当前仅支持整型值 1，暂不支持其他范数计算。
3. **维度处理**：在 `mean` 或 `sum` 模式下，算子内部实现采用 `keepdims=False` 策略，即归约后不保留原维度。
4. **精度约束**：内部计算优先转换为 float32 进行以保证精度，输出时会回转至输入类型（bfloat16 类型采用 Round 舍入，其他类型采用 Cast 截断）。



# 3 需求详细设计

## 3.1 使能方式

 Aclnn直调。

## 3.2 需求总体设计

### 3.2.1 host侧设计：

**tiling策略：** 在逐元素计算的情况下，在 host 侧获取输入 `predict` 和 `label` 的 shape 和 dtype。由于 `lp_loss` 算子要求 `predict` 与 `label` 形状严格一致且不支持广播，直接获取各维度大小 shapeNum[i]，维度数量 dimNum，计算元素总数 `elem_num = ∏(shapeNum[i])`。`reduction` 属性仅透传，用于控制 Kernel 侧计算流（若为 none 则输出向量，若为 sum/mean 则需后续处理）。

**1）分核策略** 遵循满核优先并结合 32B 内存对齐：

- `totalBlockNum = (elem_num * inputBytes + BLOCK_SIZE - 1) / BLOCK_SIZE` // 32B对齐的总块数
- `everyCoreBlockNum = totalBlockNum / coreNum` // 基础块数
- `tailBlockNum = totalBlockNum % coreNum` // 需要多处理1块的核心数
- `smallCoreDataNum = (everyCoreBlockNum * BLOCK_SIZE) / inputBytes` // 小核元素数
- `bigCoreDataNum = ((everyCoreBlockNum + 1) * BLOCK_SIZE) / inputBytes` // 大核元素数

前 `tailBlockNum` 个核心处理 `bigCoreDataNum` 个元素，其余核心处理 `smallCoreDataNum` 个元素；若单块覆盖全部数据或总块数小于核心数，则强制 `coreNum=1` 防止空转。

**2）数据分块和内存优化策略** 充分利用 UB 并兼顾 Double Buffer（BUFFER_NUM=2）和 dtype 占用。由于 `lp_loss` 在计算时需将 float16/bfloat16 转换为 float32 进行高精度计算，需预留足够的 UB 空间。

- **获取UB大小**：`ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize)`。
- **依据dtype确定每块数据量**：
  - 若输入为 `float32`，计算涉及 `predict`、`label` 和 `output`，使用 `UB_DATA_NUM_FLOAT = 3U`（或根据实际临时变量调整）。
  - 若输入为 `float16/bfloat16`，需考虑 Cast 带来的空间膨胀，使用 `UB_DATA_NUM_MIX = 6U`（输入2个FP16，转为2个FP32计算，输出1个FP16/BF16及中间Buffer）。
- **计算分块参数**：`tileBlockNum = (ubSize / BLOCK_SIZE) / ubDataNumber / BUFFER_NUM`，`tileDataNum = (tileBlockNum * BLOCK_SIZE) / inputBytes`。
- **计算对齐长度**：`inputLengthAlign32 = (((elem_num * inputBytes) + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE`。
- **每核分块数**：`smallTileNum = smallCoreDataNum / tileDataNum`，`finalSmallTileNum = (smallCoreDataNum % tileDataNum == 0) ? smallTileNum : smallTileNum + 1`；big 核同理。各核按 `tileDataNum` 循环搬运 `predict` 和 `label` 参与计算。

**3）tilingkey规划策略** 采用标准化模板：`tilingKey = GET_TPL_TILING_KEY(0)`，BlockDim 设置为最终核心数，保证核间分配一致。 **数据检测**：支持 `float32`/`float16`/`bfloat16`；`predict` 与 `label` 形状必须严格一致；属性 `p` 必须为 1，否则返回不支持。

### 3.2.2 kernel侧设计：

**3.2.2.1 Kernel侧实现描述** Kernel 分为 Init 与 Process 阶段，Process 包含数据搬入（CopyIn）、核心计算（Compute）、数据搬出（CopyOut）。

**Init初始化阶段**

- 校验 `predict`/`label` GM 指针和 tilingData 非空；dtype 仅允许 `fp16`/`fp32`/`bf16`。
- 从 tilingData 读取 `elem_num`、`tileDataNum`、`core` 范围、`reduction` mode。
- 绑定 `predict`/`label` 和输出 `y` 的 GM 地址。

**Process计算阶段**

- **CopyIn**：按 `tileDataNum` 从 GM 搬运 `predict` 和 `label` 到 UB；开启双 Buffer 交替加速。
- **Compute**：
  - **精度提升**：若输入为 `fp16` 或 `bf16`，首先调用 Cast 指令将其转换为 `fp32`，以保证差值计算的数值稳定性。
  - **归约处理 (根据 reduction)**：
    - **路径A：若 reduction == 'none'**
      - **类型回转**：
        - 若原输入为 `float32`，保持结果不变。
        - 若原输入为 `float16`，将 `res_fp32` Cast 回 `float16` 。
        - 若原输入为 `bfloat16`，使用 Round 指令将 `res_fp32` 舍入回 `bfloat16` 。
      - 直接进入 CopyOut 阶段。
    - **路径B：若 reduction == 'sum'/'mean'**
      - **高精度归约**：必须在 fp32 精度下进行 Block 级规约（ReduceSum），防止低精度累加导致的溢出 。
      - **Mean处理**：若 `reduction == 'mean'`，需将归约后的结果执行除法操作：`res_fp32 = Div(res_fp32, elem_num)` 。
      - **类型回转**：
        - 归约（及平均）完成后，将最终的 scalar 结果从 `float32` 转换回原输入类型（bfloat16 使用 Round，float16 使用 Cast）。
- **CopyOut**：将计算完成的当前 tile 的 loss 结果写回 GM。

#### 3.2.2.2 AscendC实现流程图

![lp_lossAscend c流程图.png](https://raw.gitcode.com/user-images/assets/8957047/e8c08c9c-f8a8-4e2e-b854-b25e025dcad7/lp_lossAscend_c流程图.png 'lp_lossAscend c流程图.png')



#### 3.2.2.3 AscendC实现与TBE差异

- **调度方式**：AscendC 采用显式流水线编程，需开发者手动管理 Tiling 切分、内存搬运（CopyIn/CopyOut）及同步队列，实现精细化的流水并行；TBE 基于声明式 DSL（Domain Specific Language）描述计算逻辑，依赖编译器进行自动调度和代码生成。
- **精度处理**：两者在数值稳定性策略上保持一致。针对 float16 和 bfloat16 输入，AscendC 与 TBE 均采用 **float32** 作为中间计算精度（$res = |predict - label|$），计算完成后再转换回原类型，以避免低精度下的溢出或误差积累。
- **接口实现**：TBE 通过组合 `vsub`、`vabs` 等高级语义接口实现；AscendC 则需要在 Kernel 侧显式调用 `Sub`、`Abs` 指令，并针对 bfloat16 类型手动处理 `Round` 舍入逻辑，逻辑控制更为底层。

## 3.3 支持硬件

| **支持的芯片版本** | **涉及勾选** |
| :------------------------ | :----------: |
| 香橙派OrangePi Alpro      |              |
| Atlas 200I/500 A2推理产品 |              |
| Atlas 800I/T A2           |      √       |

## 3.4 算子约束限制

- **广播机制**：算子不支持 `predict` 与 `label` 之间的自动广播操作，两者的 Shape 必须严格一致。
- **属性限制**：`p` 值仅支持取整数 **1**，即当前仅实现 L1 Loss 计算逻辑。
- **数据类型**：输入数据类型（dtype）仅支持 **float16**、**float32** 和 **bfloat16**，且 `predict` 与 `label` 的类型必须一致。
- **归约模式**：`reduction` 参数支持 `'none'`、`'mean'`、`'sum'`。当设为 `'none'` 时，输出张量形状与输入一致；否则输出为标量。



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