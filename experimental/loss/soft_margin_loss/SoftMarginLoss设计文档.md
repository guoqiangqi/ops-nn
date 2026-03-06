# 1 需求背景（required）

## 1.1 需求来源

通过社区任务完成开源仓SoftMarginLoss算子贡献的需求。

## 1.2 背景介绍

### 1.2.1 SoftMarginLoss算子实现优化

基于SoftMarginLoss算子历史TBE版本使用Ascend C编程语言进行优化。

SoftMarginLoss算子（TBE）实现路径和相关API路径

算子原型：
/opt/atomgit/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/soft_margin_loss.py

算子信息库：
/opt/atomgit/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info-legacy.json

### 1.2.2 SoftMarginLoss算子现状分析

基于SoftMarginLoss算子TBE版本的功能分析，当前支持的能力如下：

输入 `input_x` 和 `input_y` 支持 **float16**、**float32** 和 **bfloat16** 三种数据格式。

在计算精度处理方面，为了保证数值稳定性与精确度，内部计算优先采用 **float32**。当输入数据类型为 float16 或 bfloat16 时，会通过 `tbe.cast_to` 将其提升为 float32 后再进行后续的指数与对数计算，防止低精度计算带来的误差。

计算表达式实现的核心数学表达式为 $loss = \log(1 + \exp(-input\_x \times input\_y))$。TBE实现通过组合基本算子完成：首先通过 `x_mul = tbe.vmuls(input_x, tvm.const(-1, ...))` 和 `x_y_mul = tbe.vmul(x_mul, input_y)` 计算负乘积，然后调用 `res_exp = tbe.vexp(x_y_mul)` 计算指数，接着通过 `res_add = tbe.vadds(res_exp, tvm.const(1, ...))` 加1，最后调用 `result = tbe.vlog(res_add)` 取自然对数得到最终结果。随后根据 `reduction` 参数（mean, sum, none）决定后续路径：若为 "none" 则直接输出；若为 "sum" 或 "mean" 则调用 `tbe.sum` 进行归约，并在 `mean` 模式下通过累乘维度大小获取总元素数 `size`，最终调用 `tbe.vmuls(result, 1.0 / size)` 乘以相应的倒数系数实现平均归约。

形状处理能力支持动态形状（Dynamic Shape）和动态秩（Unknown Rank）输入。在归约操作中，代码逻辑强制设定 `keepdims=False`，即在进行 sum 或 mean 归约后会压缩维度，不保留原有的维度数量。

类型安全保证通过严格的类型转换机制确保数据类型一致性：输入类型转换为计算精度类型（float32）进行核心运算，计算结束后，结果会转换回输入的原始数据类型。针对 bfloat16 类型，回转时会采用 `Round` 舍入逻辑处理，其他类型则使用 `tbe.cast_to`，确保输出数据类型符合预期。

SoftMarginLoss算子TBE版本的整体流程图如下图所示：

![soft_margin_loss算子tbe整体流程图.png](https://raw.gitcode.com/user-images/assets/9278719/dfdf9fd2-6faf-419d-bc0b-6b7be2cc98c1/soft_margin_loss算子tbe整体流程图.png 'soft_margin_loss算子tbe整体流程图.png')

# 2 需求分析

## 2.1 外部组件依赖

不涉及外部组件依赖。

## 2.2 内部适配模块

适配 Aclnn 接口和图模式调用，基于 TBE (Tensor Boost Engine) 开发，支持动态形状（Dynamic Shape）及动态秩（Unknown Rank）场景。

## 2.3.1 算子原型

**1) 原型设计**

| **名称** | **类别** | **dtype** | **format** | **shape** | **介绍** |
| --- | --- | --- | --- | --- | --- |
| **input_x** | 必选输入 | float16, float32, bfloat16 | ND | 任意形状 (支持动态形状/动态秩) | 预测值张量，作为损失计算的第一个输入。 |
| **input_y** | 必选输入 | float16, float32, bfloat16 | ND | 与 input_x 形状一致 | 目标值张量，作为损失计算的第二个输入。 |
| **output_z** | 必选输出 | float16, float32, bfloat16 | ND | 由 reduction 属性决定 | 输出张量。若 reduction 为 'none'，形状与输入一致；若为 'mean' 或 'sum'，则输出为标量 (全归约)。 |
| **reduction** | 可选属性 | string | - | - | 指定输出的归约模式。可选值为 'none', 'mean', 'sum'，默认值为 'mean'。 |

**2) 相关约束**

1. **输入一致性**：`input_x` 与 `input_y` 的数据类型（dtype）和形状（shape）必须完全一致。
2. **广播机制**：暂不支持 `input_x` 与 `input_y` 之间的自动广播操作，两者的 Shape 必须严格一致。
3. **维度处理**：在 `mean` 或 `sum` 模式下，算子内部实现采用 `keepdims=False` 策略，即归约后不保留原维度。
4. **精度约束**：内部计算优先转换为 float32 进行以保证精度，输出时会回转至输入类型（bfloat16 类型采用 Round 舍入，其他类型采用 Cast 截断）。

# 3 需求详细设计

## 3.1 使能方式

Aclnn直调。

## 3.2 需求总体设计

### 3.2.1 host侧设计：

**tiling策略：** 在逐元素计算的情况下，在 host 侧获取输入 `input_x` 和 `input_y` 的 shape 和 dtype。由于 `soft_margin_loss` 算子要求 `input_x` 与 `input_y` 形状严格一致且不支持广播，直接获取各维度大小 shapeNum[i]，维度数量 dimNum，计算元素总数 `elem_num = ∏(shapeNum[i])`。`reduction` 属性仅透传，用于控制 Kernel 侧计算流（若为 none 则输出向量，若为 sum/mean 则需后续进行归约处理）。

**1）分核策略** 遵循满核优先并结合 32B 内存对齐：

- `totalBlockNum = (elem_num * inputBytes + BLOCK_SIZE - 1) / BLOCK_SIZE` // 32B对齐的总块数
- `everyCoreBlockNum = totalBlockNum / coreNum` // 基础块数
- `tailBlockNum = totalBlockNum % coreNum` // 需要多处理1块的核心数
- `smallCoreDataNum = (everyCoreBlockNum * BLOCK_SIZE) / inputBytes` // 小核元素数
- `bigCoreDataNum = ((everyCoreBlockNum + 1) * BLOCK_SIZE) / inputBytes` // 大核元素数

前 `tailBlockNum` 个核心处理 `bigCoreDataNum` 个元素，其余核心处理 `smallCoreDataNum` 个元素；若单块覆盖全部数据或总块数小于核心数，则强制 `coreNum=1` 防止空转。

**2）数据分块和内存优化策略** 充分利用 UB 并兼顾 Double Buffer（BUFFER_NUM=2）和 dtype 占用。由于 `soft_margin_loss` 在计算时需将 float16/bfloat16 转换为 float32 进行高精度计算，且涉及多步指数和对数运算，需预留足够的 UB 空间。

- **获取UB大小**：`ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize)`。
- **依据dtype确定每块数据量**：
  - 若输入为 `float32`，计算涉及 `input_x`、`input_y` 和 `output_z` 及中间结果缓冲，使用 `UB_DATA_NUM_FLOAT = 4U`（或根据实际临时变量调整）。
  - 若输入为 `float16/bfloat16`，需考虑 Cast 带来的空间膨胀，使用 `UB_DATA_NUM_MIX = 7U`（包含输入的FP16转FP32缓冲，中间计算exp/adds的额外buffer，及最后的输出回转）。
- **计算分块参数**：`tileBlockNum = (ubSize / BLOCK_SIZE) / ubDataNumber / BUFFER_NUM`，`tileDataNum = (tileBlockNum * BLOCK_SIZE) / inputBytes`。
- **计算对齐长度**：`inputLengthAlign32 = (((elem_num * inputBytes) + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE`。
- **每核分块数**：`smallTileNum = smallCoreDataNum / tileDataNum`，`finalSmallTileNum = (smallCoreDataNum % tileDataNum == 0) ? smallTileNum : smallTileNum + 1`；big 核同理。各核按 `tileDataNum` 循环搬运 `input_x` 和 `input_y` 参与计算。

**3）tilingkey规划策略** 采用标准化模板：`tilingKey = GET_TPL_TILING_KEY(0)`，BlockDim 设置为最终核心数，保证核间分配一致。 **数据检测**：支持 `float32`/`float16`/`bfloat16`；`input_x` 与 `input_y` 形状必须严格一致。

### 3.2.2 kernel侧设计：

**3.2.2.1 Kernel侧实现描述** Kernel 分为 Init 与 Process 阶段，Process 包含数据搬入（CopyIn）、核心计算（Compute）、数据搬出（CopyOut）。

**Init初始化阶段**

* 校验 `input_x`/`input_y` GM 指针和 tilingData 非空；dtype 仅允许 `fp16`/`fp32`/`bf16`。
* 从 tilingData 读取 `elem_num`、`tileDataNum`、`core` 范围、`reduction` mode。
* 绑定 `input_x`/`input_y` 和输出 `output_z` 的 GM 地址。

**Process计算阶段**

- **CopyIn**：按 `tileDataNum` 从 GM 搬运 `input_x` 和 `input_y` 到 UB；开启双 Buffer 交替加速。
- **Compute**：
  - **精度提升**：若输入为 `fp16` 或 `bf16`，首先调用 Cast 指令将其转换为 `fp32`，以保证指数和对数计算的数值稳定性。
  - **核心计算**：
    - 计算 `z = Muls(input_x, -1)`
    - 计算 `z = Mul(z, input_y)`
    - 计算 `exp_z = Exp(z)`
    - 计算 `add_z = Adds(exp_z, 1)`
    - 计算 `loss_fp32 = Ln(add_z)` （在 Ascend C 中自然对数对应 `Ln` 指令）
  - **归约处理 (根据 reduction)**：
    - 若 reduction == 'none'，不进行规约
    - 若 reduction == 'sum'/'mean'
      - 若 `reduction == 'mean'`，需将归约后的结果执行乘以倒数的操作：`loss_fp32 = Muls(loss_fp32, 1.0 / elem_num)`
  - **类型回转**：
    - 若原输入为 `float32`，保持结果不变。
    - 若原输入为 `float16`，将 `loss_fp32` Cast 回 `float16` 。
    - 若原输入为 `bfloat16`，使用 Round 指令将 `loss_fp32` 舍入回 `bfloat16` 。
- **CopyOut**：将计算完成的 loss 结果写回 GM。

#### 3.2.2.2 AscendC实现流程图

![soft_margin_loss算子Ascendc流程图.png](https://raw.gitcode.com/user-images/assets/9278719/8cbe21b9-a374-4bbe-b05f-195dcc9e3de2/soft_margin_loss算子Ascendc流程图.png 'soft_margin_loss算子Ascendc流程图.png')

#### 3.2.2.3 AscendC实现与TBE差异

* **调度方式**：AscendC 采用显式流水线编程，需开发者手动管理 Tiling 切分、内存搬运（CopyIn/CopyOut）及同步队列，实现精细化的流水并行；TBE 基于声明式 DSL（Domain Specific Language）描述计算逻辑，依赖编译器进行自动调度和代码生成。
* **精度处理**：两者在数值稳定性策略上保持一致。针对 float16 和 bfloat16 输入，AscendC 与 TBE 均采用 **float32** 作为中间计算精度，计算完成后再转换回原类型，以避免低精度下的溢出或误差积累。
* **数值稳定性**：TBE 实现使用标准的数学公式组合指令，AscendC 实现同样需要确保在极端数值（如极大的负值）情况下的稳定性。
* **接口实现**：TBE 通过组合 `vmuls`、`vmul`、`vexp`、`vadds`、`vlog` 等高级语义接口实现；AscendC 则需要在 Kernel 侧显式调用 `Muls`、`Mul`、`Exp`、`Adds`、`Ln` 指令，并针对 bfloat16 类型手动处理 `Round` 舍入逻辑，逻辑控制更为底层。

## 3.3 支持硬件

| **支持的芯片版本** | **涉及勾选** |
| --- | --- |
| 香橙派OrangePi Alpro |  
| Atlas 200I/500 A2推理产品 |  
| Atlas 800I/T A2 | √ |

## 3.4 算子约束限制

* **广播机制**：算子不支持 `input_x` 与 `input_y` 之间的自动广播操作，两者的 Shape 必须严格一致。
* **数据类型**：输入数据类型（dtype）仅支持 **float16**、**float32** 和 **bfloat16**，且 `input_x` 与 `input_y` 的类型必须一致。
* **归约模式**：`reduction` 参数支持 `'none'`、`'mean'`、`'sum'`。当设为 `'none'` 时，输出张量形状与输入一致；否则输出为标量。

# 4 特性交叉分析

无。

# 5 可维可测分析

## 5.1 精度标准/性能标准

| 验收标准 | 描述 |
| --- | --- | 
| 精度标准 | 不低于TBE版本 ，float32最大绝对误差≤1e-5，float16/bfloat16最大绝对误差≤1e-3 |
| 性能标准 | 不低于TBE版本 |

## 5.2 兼容性分析

无。