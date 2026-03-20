# ThresholdGradV2D

## 一、需求背景

### 1.1 需求来源

基于`ThresholdGradV2D`算子历史 TBE 版本使用 Ascend C 编程语言进行优化，提升算子性能并统一代码架构。

### 1.2 背景介绍

本 AscendC ThresholdGradV2D 算子在逻辑功能上对标 TBE ThresholdGradV2D 算子

#### 1.2.1 ThresholdGradV2D 算子实现优化

基于 ThresholdGradV2D 算子历史 TBE 版本使用 Ascend C 编程语言进行优化。

ThresholdGradV2D 算子实现路径为：

```
/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/threshold_grad_v2_d.py
```

算子信息库路径为：

```
/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info-legacy.json
```

#### 1.2.2 ThresholdGradV2D 算子现状分析

##### 1.2.2.1 TBE 算子支持的数据类型和数据格式

**数据类型支持：**

输入 input_gradients：float16、float32、int32、int8、uint8

输入 input_features：float16、float32、int32、int8、uint8

属性 threshold：fp32 / 与输入一致（标量）

输出 output_backprops：float16、float32、int32、int8、uint8（与输入一致）

**格式与约束：**

支持格式：ND

约束：支持输入参数之间的广播（Broadcast）操作；输出 shape 为 broadcast 后的输入 shape；支持 Atlas A2 训练系列产品 / Atlas 800I A2 推理产品。

##### 1.2.2.2 TBE 算子实现描述

- 算子功能：阈值梯度计算，将特征输入与阈值比较，特征值大于阈值则输出对应梯度值，否则输出 0。
- 计算公式：

\text{output_backprops} = \begin{cases} input\_gradients, & input\_features > threshold \\ 0, & input\_features \le threshold \end{cases}

##### 1.2.2.3 TBE 算子实现流程图

```mermaid
graph TD
    Start(("开始"))

    %% 输入
    Input["输入<br/>input_gradients (dy)<br/>input_features (x)<br/>threshold"]

    %% dtype检查
    CheckDtype["检查输入dtype<br/>float16/float32/int32/int8/uint8"]

    %% placeholder
    Placeholder["创建占位符<br/>tvm.placeholder"]

    %% broadcast处理
    Broadcast["Broadcast处理<br/>produce_shapes + refine_shapes"]

    %% 进入compute
    EnterCompute["进入Compute阶段"]

    %% dtype分支
    DtypeBranch{"dtype是否为int8/uint8？"}

    %% cast路径
    CastUp["Cast提升精度<br/>→ float16/float32"]

    %% 原始路径
    DirectPath["保持原始dtype"]

    %% compare
    Compare["向量比较<br/>mask = (features > threshold)"]

    %% mask生成
    MaskGen["生成mask<br/>0/1向量"]

    %% select逻辑
    Select["向量选择<br/>res = mask ? gradients : 0"]

    %% int8特殊处理
    Int8Branch{"是否为int8输出？"}

    %% int8处理链路
    CastInt32["cast → int32"]
    BitAnd["vand操作<br/>& 255"]
    CastFp32["cast → float32"]

    %% 量化还原
    Add128["vadds(+128)"]
    Scale["vmuls(*1/256)"]
    Floor["floor取整"]

    %% 高精度判断
    PrecisionBranch{"是否需要高精度？"}

    Mul256["vmuls(*256)"]
    CastBack["cast回原dtype"]
    Sub128["vadds(-128)"]

    %% 普通路径
    DirectCastBack["直接cast回原dtype"]

    %% merge
    Merge["合并输出result"]

    %% schedule
    Schedule["auto_schedule"]

    %% build
    Build["build生成kernel"]

    End(("结束"))

    %% 主流程
    Start --> Input
    Input --> CheckDtype
    CheckDtype --> Placeholder
    Placeholder --> Broadcast
    Broadcast --> EnterCompute

    EnterCompute --> DtypeBranch

    %% dtype分支
    DtypeBranch -->|是| CastUp
    DtypeBranch -->|否| DirectPath

    CastUp --> Compare
    DirectPath --> Compare

    %% compute核心
    Compare --> MaskGen
    MaskGen --> Select

    %% 后处理
    Select --> Int8Branch

    %% int8路径
    Int8Branch -->|是| CastInt32
    CastInt32 --> BitAnd
    BitAnd --> CastFp32
    CastFp32 --> Add128
    Add128 --> Scale
    Scale --> Floor
    Floor --> PrecisionBranch

    PrecisionBranch -->|是| Mul256
    Mul256 --> CastBack
    CastBack --> Sub128
    Sub128 --> Merge

    PrecisionBranch -->|否| DirectCastBack
    DirectCastBack --> Merge

    %% 非int8路径
    Int8Branch -->|否| Merge

    %% 收尾
    Merge --> Schedule
    Schedule --> Build
    Build --> End

    %% 样式
    classDef compute fill:#e3f2fd,stroke:#1e88e5,stroke-width:2px;
    class Compare,MaskGen,Select compute;

    classDef branch fill:#fff3e0,stroke:#ef6c00,stroke-width:2px;
    class DtypeBranch,Int8Branch,PrecisionBranch branch;
```

---

## 

## 二、需求分析

### 2.1 外部组件依赖

不涉及外部组件依赖。

### 2.2 内部适配模块

适配 Aclnn 接口调用。

### 2.3 需求模块设计

#### 2.3.1 AscendC 算子原型

|       名称       | 类别 |                  dtype                   | format |         shape         |             介绍             |
| :--------------: | :--: | :--------------------------------------: | :----: | :-------------------: | :--------------------------: |
| input_gradients  | 输入 | bf16、float16、float、int32、int8、uint8 |   ND   |          all          |         梯度输入张量         |
|  input_features  | 输入 | bf16、float16、float、int32、int8、uint8 |   ND   |          all          |         特征输入张量         |
|    threshold     | 属性 |                  float                   |   1    |           1           | 必传属性，用于比较的阈值标量 |
| output_backprops | 输出 | bf16、float16、float、int32、int8、uint8 |   ND   | 同 broadcast 后的输入 |     输出计算后的梯度张量     |

#### 2.3.2 AscendC 算子相关约束

支持 Atlas A2 训练系列产品 / Atlas 800I A2 推理产品；若基于极简实现策略，首个版本可声明不支持广播（即要求 input_gradients 和 input_features 的 shape 完全一致），后续迭代再通过 BcastTiling 加入广播支持。

## 三、需求详细设计

### 3.1 使能方式

|    **上层框架**     | **涉及的框架勾选** |
| :-----------------: | :----------------: |
|   TF 训练 / 推理    |                    |
| Pytorch 训练 / 推理 |                    |
|      ATC 推理       |         √          |
|     Aclnn 直调      |         √          |
|      OPAT 调优      |                    |
|    SGAT 子图切分    |                    |

### 3.2 需求总体设计

#### 3.2.1 host 侧设计

##### 3.2.1.1 分核策略

采用 **均匀分配（大核 / 小核双池）** 策略将数据块分摊到各核，任意两核间处理的数据块数差至多为 1。优先使用满核的原则：如果核间能均分，可视作无大小核区分，大核小核数据块一致；如果核间不能均分，需要将余出的数据块分配到前几个核上（大核）。

##### 3.2.1.2 数据分块和内存优化策略

**数据块切分方案及理由**

输入张量（考虑广播后）被展平为长度为 N=∏ishape[i] 的一维序列（不涉及广播时直接取输入数据个数；涉及广播时调用`BcastTiling`接口计算广播后 shape）。采用**均匀分配（大核 / 小核双池）** 策略：

设 `blockLen` 由 UB 容量、向量指令对齐及广播约束共同决定，将 N 个元素以 `blockLen` 为粒度划分为若干块：

$totalBlocks=\left\lfloor \frac{\text{N}}{\text{blockNum}} \right\rfloor$

实际启用的核心数不超过物理核数且不多于实际块数：

$blockNum=min(C, totalBlocks)$

将 totalBlocks 均匀分配给 blockNum 个核，商余分别确定 "大核" 和 "小核" 的迭代次数：

$loopCount = \left\lfloor \frac{\text{totalBlocks}}{\text{blockNum}} \right\rfloor, \quad \text{bigCoreCount} = \text{totalBlocks} \bmod \text{blockNum}$

- **大核**（前 `bigCoreCount` 个核）：每核执行 `loopCount + 1` 次迭代，处理 `(loopCount + 1) * blockLen` 个元素

- 小核（后 blockNum - bigCoreCount个核）：每核执行 loopCount+1 次迭代，处理 (loopCount+1) * blockLen 个元素

  最后一次迭代若不足 blockLen 个元素（即 N mod blockLen\\=0），框架自动处理尾部边界，实际搬运与计算量相应减少。

**LocalMemory（UB）使用分析**

充分使用 UB（Unified Buffer）空间的原则。UB 大小由 tiling 阶段通过 `GetCoreMemSize(CoreMemType::UB)` 从平台获取，不同芯片规格不同。

kernel 侧通过 `TPipe` 管理 UB，使用深度为 `BUFFER_NUM = 2` 的队列实现**双缓冲（Double Buffer）**：当前 tile 执行向量计算时，另一个 buffer 异步预取下一批数据，DMA 搬运与向量计算完全并行，有效隐藏访存延迟。

每个核处理 `tileDataNum` 个元素为一个 tile，UB 中同时持有以下缓冲区：

|        缓冲区         | 队列类型 | 深度 |       单槽大小        |                             说明                             |
| :-------------------: | :------: | :--: | :-------------------: | :----------------------------------------------------------: |
| `featuresLocalQueue`  |  VECIN   |  2   | tileDataNum×sizeof(U) |       搬入输入 input_features，CopyIn 与 Compute 共享        |
| `gradientsLocalQueue` |  VECIN   |  2   | tileDataNum×sizeof(U) |       搬入输入 input_gradients，CopyIn 与 Compute 共享       |
|  `outputLocalQueue`   |  VECOUT  |  2   | tileDataNum×sizeof(U) |             计算结果 output_backprops 的输出缓冲             |
|    `maskLocalBuf`     | VECCALC  |  1   |  tileDataNum×1 字节   |                存储比较结果（mask）的临时缓冲                |
|       `tmpBuf0`       | VECCALC  |  1   |  tileDataNum×4 字节   | 仅在数据类型需要转换时使用（如 int8/uint8 向上转型为 float16/float32） |

UB 总用量为：

UBtotal=BUFFERNUM×tileDataNum×(2×sizeof(U))+BUFFERNUM×tileDataNum×sizeof(U)+tileDataNum×1+tmpBuf0

tiling 阶段按下式估算 `tileBlockNum`（每 tile 占用的基础块数），其中 `ubDataNumber = 4`（对应 features/gradients/output/mask 四个核心缓冲）：

tileBlockNum=⌊BLOCKSIZE×BUFFERNUM×ubDataNumberUBSIZE⌋

`tileDataNum` 由 `tileBlockNum` 与元素字节数推导，并需满足向量指令对齐要求，host 侧另为系统 workspace 预留固定空间，不占用 UB。

**批量搬运策略**：计算单次搬运的数据量（`tileLength`）。通过小核 / 大核的搬运次数，将多次搬运合并为批量操作。尾块的处理逻辑确保不完整块也能被合并到计算流程中，避免数据越界。

##### 3.2.1.3 tilingKey 规划策略

|            tilingKey             |            调度模式            |                             说明                             |
| :------------------------------: | :----------------------------: | :----------------------------------------------------------: |
|                0                 | 无广播（Element-wise）通用场景 | 处理 input_gradients 和 input_features shape 完全一致的场景  |
|                1                 |  需要广播（Broadcast）的场景   | 调用 BcastTiling 接口处理广播场景，计算广播后 shape 和 stride 传递给 kernel 侧 |
| `ELEMENTWISE_TPL_SCH_MODE_0` (0) |         空输入快速退出         |         输入元素数为 0 时直接返回，不启动 tile 循环          |
| `ELEMENTWISE_TPL_SCH_MODE_1` (1) |        正常逐 tile 处理        |            按大核 / 小核双池策略循环处理所有 tile            |

#### 3.2.2 kernel 侧设计

##### 3.2.2.1 kernel 侧实现描述

kernel 侧采用 `TPipe` + `TQue` 手动管理 UB 的方式实现，分为 `Init` 和 `Process` 两个阶段，`Process` 采用流水线设计，包含数据搬入（`CopyIn`）、计算（`Compute`）、搬出（`CopyOut`）三个步骤。dtype 由编译时注入的 `DTYPE_INPUT` 宏决定，kernel 入口实例化 `ThresholdGradV2D<DTYPE_INPUT>` 模板类；`TILING_KEY_IS` 宏用于调度模式分发（空输入快速退出 vs 正常 tile 循环、广播 vs 非广播场景）。

每个 `ThresholdGradV2D<T>` 模板类包含多个 UB 队列（`featuresLocalQueue`、`gradientsLocalQueue`、`outputLocalQueue`），以及用于比较结果存储的 `maskLocalBuf`、类型转换的 `tmpBuf0`，通过 `Process()` 方法驱动 tile 循环：

**输出 output_backprops 数据流：**

兼容类型

核心计算逻辑分支：

1. 基础分支（float16/float32/int32）：直接对原始类型执行 Compare（CMPMODE::GT）和 Select 操作；
2. 类型转换分支（int8/uint8）：若硬件对该类型的 Compare/Select 支持受限，先 Cast 为 float16/float32，计算后再 Cast 回原类型。

双缓冲通过队列深度 `BUFFER_NUM = 2` 实现，DMA 搬运与向量计算交替进行；涉及广播时，根据 host 侧传递的广播后 shape 和 stride 进行跨步读取。

##### 3.2.2.2 AscendC 实现流程图

```mermaid
graph TD
    Start(("Ascend C 算子执行"))
    
    subgraph Host["Host端逻辑"]
        Tiling["GET_TILING_DATA 获取 tilingData"]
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

##### 3.2.2.3 AscendC 实现流程图与 TBE 流程图存在的差异点和原因

|      差异点      |                       TBE 实现                       |                         AscendC 实现                         |                             原因                             |
| :--------------: | :--------------------------------------------------: | :----------------------------------------------------------: | :----------------------------------------------------------: |
|   **调度方式**   |      `tbe.auto_schedule` 自动生成分块、调度策略      | 手动 `CopyIn → Compute → CopyOut` + `TQue`（深度 2）显式双缓冲；按大核 / 小核双池策略手动分核 | AscendC 将调度控制权交给开发者，可精确控制 UB 分配、分核策略与流水节拍，适配广播场景的精细控制 |
| **数据类型处理** |         运行时判断数据类型，按需执行类型转换         | `DTYPE_INPUT` 宏编译期注入，`if constexpr` 零运行时开销静态选路 | 各 dtype 单独编译 binary，运行时无类型判断开销，提升执行效率 |
|   **广播处理**   | 调用`shape_util.refine_shapes_for_broadcast`自动处理 | host 侧调用`BcastTiling`计算广播后 shape/stride，kernel 侧按跨步读取实现；极简版本可关闭广播支持 | AscendC 需显式处理广播的维度和跨步，兼顾灵活性与极简实现需求 |

### 3.3 支持硬件

|     **支持的芯片版本**     | **涉及勾选** |
| :------------------------: | :----------: |
|   香橙派 OrangePi AIpro    |              |
| Atlas 200I/500 A2 推理产品 |              |
|      Atlas 800I/T A2       |      √       |

### 3.4 算子约束限制

若基于极简实现策略，首个版本可声明**不支持广播**（即要求 `input_gradients` 和 `input_features` 的 shape 完全一致）。后续迭代再通过 BcastTiling 加入广播支持。

## 四、特性交叉分析

## 五、可维可测分析

### 5.1 精度标准 / 性能标准

| 验收标准 |                    描述（不涉及说明原因）                    |   标准来源   |
| :------: | :----------------------------------------------------------: | :----------: |
| 精度标准 | 精度误差符合 Ascend C 算子验收规范，计算结果严格对齐 TBE 版本 | TBE 原始实现 |
| 性能标准 |            算子执行耗时及内存占用不劣于 TBE 版本             | TBE 基线数据 |

### 5.2 兼容性分析

新算子重构，不涉及兼容性问题。
