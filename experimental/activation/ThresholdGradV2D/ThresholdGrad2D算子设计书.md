## 需求背景（required）

### 需求来源背景介绍

#### ThresholdGradV2D算子实现优化

基于 `ThresholdGradV2D` 算子历史TBE版本使用Ascend C编程语言进行优化，提升算子性能并统一代码架构。

**ThresholdGradV2D算子（TBE）实现路径和相关API路径**
ThresholdGradV2D算子实现路径为：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy`
ThresholdGradV2D算子实现中的API路径：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b`

#### ThresholdGradV2D算子现状分析

通过对 `ThresholdGradV2D` 算子TBE版本的Python代码（`threshold_grad_v2_d.py`）进行功能分析，当前支持的能力如下：

① **参数结构**：
输入参数包含 `input_gradients` 和 `input_features`，输出参数为 `output_backprops`。此外包含一个标量属性 `threshold`。支持的数据类型（dtype）包括：`float16`, `float32`, `int32`, `int8`, `uint8`。TBE版本中通过 `shape_util.refine_shapes_for_broadcast` 支持了输入参数之间的广播（Broadcast）操作。

② **算子功能**：
`ThresholdGradV2D` 主要用于阈值梯度的计算。其底层逻辑表现为：将特征输入（`input_features`）与阈值（`threshold`）进行比较，如果特征值大于阈值（`gt`），则输出对应的梯度值（`input_gradients`）；否则输出 `0`。
*核心计算等价公式：* `output = (input_features > threshold) ? input_gradients : 0`

**ThresholdGradV2D算子TBE版本的整体流程图如下图所示：**

 **TBE 版本流程图**

```mermaid
graph TD
    Start(("开始"))
    ParseInput["解析获取输入参数<br/>input_gradients, input_features, threshold"]
    CheckShape["Shape检查与广播推导<br/>refine_shapes_for_broadcast"]
    CheckDtype["数据类型校验<br/>float16, float32, int32等"]
    MakePlaceholder["创建TVM占位符<br/>tvm.placeholder"]
    Compute["核心计算: tbe.vcmpsel<br/>result = (features > threshold) ? gradients : 0"]
    Schedule["自动调度<br/>auto_schedule"]
    Build["编译生成Kernel<br/>build"]
    End(("结束"))

    Start --> ParseInput
    ParseInput --> CheckShape
    CheckShape --> CheckDtype
    CheckDtype --> MakePlaceholder
    MakePlaceholder --> Compute
    Compute --> Schedule
    Schedule --> Build
    Build --> End

    classDef process fill:#f9f9f9,stroke:#333,stroke-width:2px;
    class Compute process;
```

---

## 需求分析

### 外部组件依赖

不涉及外部组件依赖。

### 内部适配模块

适配Aclnn接口调用。

### 需求模块设计

#### 算子原型

1. 原型设计

| 名称             | 类别 | dtype                      | format | shape               | 介绍                         |
| ---------------- | ---- | -------------------------- | ------ | ------------------- | ---------------------------- |
| input_gradients  | 输入 | fp16/fp32/int32/int8/uint8 | ND     | all                 | 梯度输入张量                 |
| input_features   | 输入 | fp16/fp32/int32/int8/uint8 | ND     | all                 | 特征输入张量                 |
| threshold        | 属性 | fp32/与输入一致            | 1      | 1                   | 必传属性，用于比较的阈值标量 |
| output_backprops | 输出 | fp16/fp32/int32/int8/uint8 | ND     | 同broadcast后的输入 | 输出计算后的梯度张量         |

1. 相关约束

支持 Atlas A2 训练系列产品 / Atlas 800I A2推理产品。支持数据类型：`float16`、`float32`、`int32`、`int8`、`uint8`。

------

## 需求详细设计

### 使能方式

| **上层框架**     | **涉及的框架勾选** |
| ---------------- | ------------------ |
| TF训练/推理      |                    |
| Pytorch训练/推理 |                    |
| ATC推理          | √                  |
| Aclnn直调        | √                  |
| OPAT调优         |                    |
| SGAT子图切分     |                    |

### 需求总体设计

#### host侧设计：

**Tiling策略：**

`ThresholdGradV2D` 涉及双输入（`gradients` 和 `features`），需要考虑**是否开启广播（Broadcast）**。

1. **不涉及广播的情况**：算子计算过程不涉及数据的维度信息，故在host侧将数据视为一维向量，仅考虑数据个数。
2. **涉及广播的情况**：需要调用框架提供的 `BcastTiling` 接口，计算出广播后两路输入的 shape 以及对应的 stride，并传递给 kernel 侧进行跨步读取。

**任务均分**：`coreNum` 根据输入总长度（或Broadcast后的总长度）和块大小动态调整，确保每个核心处理的数据块数均匀。

**批量搬运**：计算单次搬运的数据量（`tileLength`）。通过小核/大核的搬运次数，将多次搬运合并为批量操作。尾块的处理逻辑确保不完整块也能被合并到计算流程中，避免数据越界。

**分核策略**：
优先使用满核的原则。
如果核间能均分，可视作无大小核区分，大核小核数据块一致；如果核间不能均分，需要将余出的数据块分配到前几个核上（大核）。

**数据分块和内存优化策略**：
充分使用UB（Unified Buffer）空间的原则。

- **UB内存分配**：需要为 `features_local`, `gradients_local`, `zeros_local`, `threshold_local` 以及 `mask_local` (存储比较结果) 划分 UB 内存。
- **Tile块计算**：根据可用 UB 内存大小、参与计算的张量个数、以及是否开启 double buffer，计算出单次 `Process` 处理的数据量（`BLOCK_SIZE`）。

#### kernel侧设计：

Kernel 侧执行分为 `Init` 和 `Process` 两个阶段。`Process` 采用流水线设计，包含数据搬入（`CopyIn`）、计算（`Compute`）、搬出（`CopyOut`）三个步骤。

1. 核心计算逻辑：
   - 使用 `Duplicate` 接口生成一个与输入 shape 相同的 `0` 张量（`zeros_local`）。
   - 使用 `Duplicate` 接口将标量属性 `threshold` 复制为张量（`threshold_local`）。
   - 使用 `Compare` 接口，以 `CMPMODE::GT` 模式比较 `features_local` 和 `threshold_local`，生成布尔类型的掩码结果（`mask_local`）。
   - 使用 `Select` 接口，根据 `mask_local` 的真假，从 `gradients_local` 和 `zeros_local` 中挑选对应的数据输出到 `out_local`。
2. **API支持约束**：
   需要用到的 Ascend C API 有：`Compare`, `Select`, `Duplicate`。
   若硬件对某些数据类型（如 `int8`, `uint8`）的 `Compare/Select` 支持受限，可在计算前使用 `Cast` 接口临时向上转型为 `float16` 或 `float32`，计算完毕后再 `Cast` 回去。
3. TilingKey 规划：
   - `TilingKey = 0`：处理无广播（Element-wise）的通用场景。
   - `TilingKey = 1`：处理需要广播（Broadcast）的场景。

**Ascend C ThresholdGradV2D算子流程见下图：**

Ascend C 版本分为 Host 侧的 Tiling（数据切分）计算和 Kernel 侧的 Device 执行代码。Kernel 侧采用空间换时间的流水线（Pipeline）设计，包含 `CopyIn` -> `Compute` -> `CopyOut`。

**Ascend C 版本流程图**

```mermaid
graph TD
    Start(("Ascend C 算子执行"))
    
    subgraph Host["Host端逻辑"]
        Tiling["计算 Tiling 参数<br/>根据数据总量和UB大小计算 Core 数与 Block 大小"]
        SetTiling["配置并下发 TilingKey 与 TilingData"]
    end

    subgraph Kernel["Kernel端逻辑"]
        Init["Init 阶段<br/>初始化 TPIPE, 分配 UB 内存 (Queues/Buffers)"]
        ProcessLoop{"Process 循环<br/>遍历每个 Data Block"}
        
        subgraph Pipeline["Pipeline流水线"]
            CopyIn["CopyIn 阶段<br/>GM -> UB: 搬入 features 和 gradients"]
            
            subgraph Compute["Compute阶段逻辑"]
                DupZero["Duplicate<br/>生成与输入同Shape的全0张量 zeros_local"]
                DupThresh["Duplicate<br/>将标量 threshold 广播为张量 threshold_local"]
                CompareLogic["Compare (CMPMODE::GT)<br/>mask_local = features_local > threshold_local"]
                SelectLogic["Select<br/>out_local = mask_local ? gradients_local : zeros_local"]
            end
            
            CopyOut["CopyOut 阶段<br/>UB -> GM: 搬出结果到 output_backprops"]
        end
    end
    
    End(("结束"))

    Start --> Tiling
    Tiling --> SetTiling
    SetTiling --> Init
    Init --> ProcessLoop
    ProcessLoop -- "存在待处理数据块" --> CopyIn
    CopyIn --> DupZero
    CopyIn --> DupThresh
    DupZero --> CompareLogic
    DupThresh --> CompareLogic
    CompareLogic --> SelectLogic
    SelectLogic --> CopyOut
    CopyOut -- "下一个数据块" --> ProcessLoop
    ProcessLoop -- "全部处理完毕" --> End

    classDef hostGroup fill:#f3e5f5,stroke:#8e24aa,stroke-width:2px;
    classDef kernelGroup fill:#e1f5fe,stroke:#01579b,stroke-width:2px;
    class Host hostGroup;
    class Compute kernelGroup;
```

### 支持硬件

| **支持的芯片版本**        | **涉及勾选** |
| ------------------------- | ------------ |
| 香橙派OrangePi AIpro      |              |
| Atlas 200I/500 A2推理产品 |              |
| Atlas 800I/T A2           | √            |

### 算子约束限制

若基于极简实现策略，首个版本可声明**不支持广播**（即要求 `input_gradients` 和 `input_features` 的 shape 完全一致）。后续迭代再通过 BcastTiling 加入广播支持。

------

## 特性交叉分析与可维可测分析

### 精度标准/性能标准

| **验收标准** | **描述(不涉及说明原因)**                                  | **标准来源** |
| ------------ | --------------------------------------------------------- | ------------ |
| 精度标准     | 精度误差符合Ascend C算子验收规范，计算结果严格对齐TBE版本 | TBE原始实现  |
| 性能标准     | 算子执行耗时及内存占用不劣于TBE版本                       | TBE基线数据  |

### 兼容性分析

新算子重构，不涉及兼容性问题。

