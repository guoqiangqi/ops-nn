# 【社区任务】Softshrink算子设计文档

## 一、需求背景

### 1.1 需求来源

参考当前版本内置算子Softshrink的TBE实现，在昇腾NPU上使用AscendC编程语言实现等价功能的Softshrink算子，实现算子在新编程模型下的统一和性能优化需求。

### 1.2 背景介绍

#### 1.2.1 Softshrink算子实现优化

目标：基于Softshrink算子历史TBE版本，在AscendC语言下完成功能等价实现，同时在保持TBE版本功能/精度不回退的前提下，充分利用AscendC及硬件特性，优化性能与资源占用。
主要工作:

- 分析Softshrink算子的TBE实现，梳理出算子所支持的数据类型、数据排布格式、核心分配逻辑、精度对齐等实现细节
- 实现kernel侧
- 实现host侧

#### 1.2.2 Softshrink算子（TBE）实现路径和相关 API 路径

- kernel实现：/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/
- 算子原型：/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/
- 算子信息库：/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b

#### 1.2.3 Softshrink 算子 TBE 现状分析

- 计算表达式：$$\text{Softshrink}(x) =  \begin{cases}  x - \lambda, & \text{if } x > \lambda \\  x + \lambda, & \text{if } x < -\lambda \\  0, & \text{otherwise}  \end{cases}$$
- **输入方面**：`input_x` 仅支持 `float16` 和 `float32` 两种格式的输入（注：TBE 历史版本暂不支持 `bfloat16`）。
- **输出方面**：算子要求输入和输出形状相同，不支持广播。
- **计算精度与流程**：在 Kernel 侧计算时，严格遵循输入张量的数据类型进行运算。计算过程中**不存在** `float16` 向 `float32` 提升精度的强制类型转换（Cast）逻辑，完全依靠底层硬件直接对原数据类型进行数学运算。
-  **API 使用**：通过解析其 DSL 源码，底层核心调用了 `vabs`、`vcmpsel`、`vsub`、`vadd`、`vmuls` 以及 `broadcast` 等接口实现掩码的判断与数值的计算。

#### 1.2.4 TBE算子实现流程图

```mermaid
graph TD
    Start(["开始计算 Softshrink"]) --> Input["输入张量 input_x, 阈值 lambd"]

    Input --> T1["tbe.vabs: 计算绝对值 input_x_abs"]
    T1 --> T2["tbe.broadcast: 广播生成 lambd_tensor 与 zero_tensor"]

    T2 --> T3["tbe.vcmpsel (处理死区):<br/>判断 input_x_abs <= lambd_tensor<br/>满足则取 0，否则取 input_x (记为 res1)"]

    T3 --> T4["tbe.vsub (正区间预计算):<br/>计算 res1 - lambd_tensor (记为 sub_res)"]

    T4 --> T5["tbe.vcmpsel (处理正区间):<br/>判断 res1 > lambd_tensor<br/>满足则取 sub_res，否则保持 res1 (记为 res2)"]

    T5 --> T6["tbe.vmuls:<br/>计算 lambd_tensor * -1 (记为 muls_res)"]

    T6 --> T7["tbe.vadd (负区间预计算):<br/>计算 res2 + lambd_tensor (记为 add_res)"]

    T7 --> T8["tbe.vcmpsel (处理负区间):<br/>判断 res2 < muls_res<br/>满足则取 add_res，否则保持 res2"]

    T8 --> End(["返回最终 result，计算结束"])

    %% 节点样式美化
    classDef default fill:#f9f9f9,stroke:#333,stroke-width:2px;
    classDef compute fill:#fffde7,stroke:#fbc02d,stroke-width:2px;
    class T1,T2,T3,T4,T5,T6,T7,T8 compute;
```

## 二、需求分析

### 2.1 外部组件依赖

不涉及外部组件依赖

### 2.2 内部适配模块

不涉及内部适配模块

### 2.3 需求模块设计

#### 2.3.1 算子原型设计

| **名称** | **类别**          | **dtype**       | **format** | **shape**                      | **介绍**                         |
| -------- | ----------------- | --------------- | ---------- | ------------------------------ | -------------------------------- |
| x        | 输入              | float16/float32 | ND         | 任意合法形状（最大维度数为 8） | 输入张量 $x$                     |
| lambd    | 算子属性,可选参数 | float           | -          | -                              | 收缩阈值 $\lambda$，默认值为 0.5 |
| y        | 输出              | float16/float32 | ND         | 同输入一致                     | 输出张量，Softshrink 计算结果    |

#### 2.3.1 相关约束

见上表

## 三、需求详细设计

### 3.1 host端设计

#### 3.1.1 分核策略

由于 Softshrink 算子要求输入和输出形状相同，且不支持广播操作，因此在 Host 侧可忽略数据的多维形状属性，将输入数据在物理内存上视为连续的**一维向量**进行处理。

- **优先满核原则**：通过 GetCoreNum获取当前硬件平台的可用核心数。通过 GetInputShape和 GetDataTypeLength获取总字节数。将总数据量按核心数进行均分。
- **大小核分配策略**：如果数据块无法被核心数整除（即核间不能均分），则采用大小核策略。将余出的数据块均匀分配到前面的几个核心（大核）上，确保所有核心的负载尽可能均衡，避免部分核心闲置。

#### 3.1.2 数据分块和内存优化策略

遵循**充分使用 UB（Unified Buffer，局部内存）空间**的原则，结合双缓冲（Double Buffer）技术隐藏搬运耗时。

- **32 字节对齐**：NPU 底层 DMA 搬运以 32 Bytes 为单位。在计算每次搬运的数据量（Tile Block）时，严格向下取整对齐到 32 字节，避免非对齐带来的总线错误或性能惩罚。
- **单核内切分（优化版）**：通过 `GetCoreMemSize` 获取 UB 大小。由于本算子充分利用 Atlas A2 硬件的原生计算能力，**无需进行精度提升的强制类型转换（Cast）**，因此无需在 UB 中为 `float32` 中间变量预留翻倍的空间。仅需综合评估 `BUFFER_NUM`（双缓冲）以及 `Sub`、`Add` 等操作必需的原类型临时计算空间，动态计算出单次搬运的最大数据量（`tileDataNum`），从而实现极致的 UB 利用率。
- **尾块处理**：对于不满足一次完整 32 字节对齐的极少量剩余数据（尾块），在 Tiling 阶段单独计算其长度，并在 Kernel 侧最后一轮循环中进行单独的边界安全搬运，防止内存越界。

#### 3.1.3 tilingKey规划策略

- **固定 TilingKey**：为了简化 Host 侧的控制流，`tilingKey` 固定为 0，不做分支感知。不同数据类型和计算模式的分支判断下放至 Kernel 侧在运行时解决。
- **数据校验拦截**：在 Tiling 阶段加入异常拦截逻辑，例如当输入 Tensor 的 Shape 为空或包含 0 维度时，按零张量（0-Tensor）安全退出，避免下发无效任务到 NPU 导致运行时崩溃。

### 3.2 kernel侧设计

#### 3.2.1 kernel侧实现描述

Kernel 侧采用 Ascend C 标准的面向对象编程范式，核心逻辑拆分为 `Init`（初始化）和 `Process`（数据处理）两个阶段，其中 `Process` 包含典型的流水线任务：数据搬入（`CopyIn`）、计算（`Compute`）、搬出（`CopyOut`）。

**计算数据类型一致性**：

- 对于 `float16`、`float32` 以及新增支持的 `bfloat16` 数据类型，充分利用 Atlas A2 硬件的原生向量计算能力，在 `Compute` 阶段**直接使用原数据类型进行计算**，全程无强制类型转换（Cast）开销，以最大化逼近甚至超越原 TBE 算子的性能。

**核心计算逻辑**：

- 无广播填充需求，在 `Compute` 阶段执行元素级运算。严格对齐原 TBE 源码的执行顺序：
  1. 调用 `Abs` 获取绝对值；
  2. 调用 `Cmp` 与阈值 $\lambda$ 比较，并通过 `Select` 将死区范围内（$\le \lambda$）的元素置为 0；
  3. 调用 `Sub` 和 `Add` 分别预计算正向偏移 ($x - \lambda$) 和负向偏移 ($x + \lambda$)；
  4. 再次调用 `Cmp` 和 `Select` 将大于 $\lambda$ 和小于 $-\lambda$ 的部分替换为对应的偏移结果，最终写入输出队列。

#### 3.2.2 AscendC实现流程图

```mermaid
graph TD
    Start([Kernel 启动]) --> Init["Init: 初始化队列与内存"]
    Init --> Process["Process: 进入数据块处理循环<br>利用 Double Buffer 隐藏搬运"]
    
    Process --> CopyIn["CopyIn: 数据从 Global 搬至 Local"]
    
    CopyIn --> Compute
    
    subgraph Compute ["Compute: 核心计算逻辑 (对齐 TBE 原生计算)"]
        direction TB
        DoAbs["(1) Abs: 计算绝对值 |x|"]
        DoMask1["(2) Cmp + Select: 处理死区，将 |x| <= λ 的值置 0"]
        DoSubAdd["(3) Sub / Add: 预计算 x - λ 和 x + λ"]
        DoMask2["(4) Cmp + Select: 替换 > λ 和 < -λ 的区间值"]
        
        DoAbs --> DoMask1 --> DoSubAdd --> DoMask2
    end
    
    Compute --> CopyOut["CopyOut: 结果从 Local 搬回 Global"]
    
    CopyOut --> HasNext{"还有未处理的 Tile 吗?"}
    HasNext -- 是 --> Process
    HasNext -- 否 --> End([结束执行])
    
    classDef default fill:#f9f9f9,stroke:#333,stroke-width:2px;
    classDef compute fill:#fffde7,stroke:#fbc02d,stroke-width:2px;
    class DoAbs,DoMask1,DoSubAdd,DoMask2 compute;
```



#### 3.2.3 AscendC实现流程图与TBE流程图存在的差异点和原因

| **差异点**       | **Ascend C 实现**                                            | **TBE 历史实现**                             | **差异原因分析**                                             |
| ---------------- | ------------------------------------------------------------ | -------------------------------------------- | :----------------------------------------------------------- |
| **流水线控制**   | 显式定义 `CopyIn` -> `Compute` -> `CopyOut` 循环，强依赖切分（Tiling）。 | 将 Tensor 视为整体操作，抽象了搬运过程。     | **底层控制力不同：** Ascend C 将内存搬运与计算的流水线控制权交给了开发者，通过配合 Double Buffer 能最大化榨干 NPU 硬件性能；TBE 依靠 TVM 编译器黑盒生成，灵活性较差。 |
| **精度转换时机** | 在 UB (局部内存) 的单次小块循环中边转换边计算。              | 往往在整个大 Tensor 层面做全局 Cast 转换。   | **内存优化：** NPU 的局部内存极小。Ascend C 按小块 Cast，能极大节省局部内存占用，防止溢出。 |
| **指令映射**     | 明确拆分为原生的 `Cmp`、`Add`、`Select` 硬件指令级 API 组合。 | 使用高级 DSL 接口（如 `vcmpsel` 复合操作）。 | **指令对齐硬件：** Ascend C 的 Vector API 更贴近底层 A2 硬件架构的标量/矢量运算器实际执行逻辑，避免了编译器中间转换的开销。 |

