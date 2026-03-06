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
- 输入方面：input_x支持float16，float32和bfloat16三种格式的输入。
- 输出方面：算子要求输入和输出形状相同，不支持广播。
- 在 Kernel 侧计算时，对于 bfloat16 数据类型，统一转换为 float32 进行计算，计算完成后再转换回 bfloat16。对于 float16，如果是高精度模式，也是转成 float32 算完再转回来。
- API使用：vcmp、vabs、vsel、vadd、vsub、vmuls等。

#### 1.2.4 TBE算子实现流程图

```mermaid
graph TD
    Start([开始计算 Softshrink]) --> Input[输入张量 x 和 标量 lambd]
    Input --> Cast{需要高精度模式?}
    
    Cast -- float16 -> float32 --> CalcAbs[计算绝对值: vabs]
    Cast -- 保持原数据类型 --> CalcAbs
    
    CalcAbs --> Mask1["生成死区掩码: |x| <= lambd"]
    Mask1 --> Vsel1[依据掩码替换: 将死区内的值置为0]
    
    Vsel1 --> SubRes[全量减去阈值: x - lambd]
    SubRes --> Mask2[生成正区间掩码: x > lambd]
    Mask2 --> Vsel2[依据掩码替换: 大于部分替换为 x - lambd]
    
    Vsel2 --> AddRes[全量加上阈值: x + lambd]
    AddRes --> Mask3[生成负区间掩码: x < -lambd]
    Mask3 --> Vsel3[依据掩码替换: 小于部分替换为 x + lambd]
    
    Vsel3 --> CastBack{之前提升过精度吗?}
    CastBack -- float32 -> float16 --> Output[输出最终张量 y]
    CastBack -- 否 --> Output
    Output --> End([结束])
    
    classDef default fill:#f9f9f9,stroke:#333,stroke-width:2px;
    classDef highlight fill:#e1f5fe,stroke:#03a9f4,stroke-width:2px;
    class Mask1,Mask2,Mask3 highlight;
    
```

## 二、需求分析

### 2.1 外部组件依赖

不涉及外部组件依赖

### 2.2 内部适配模块

不涉及内部适配模块

### 2.3 需求模块设计

#### 2.3.1 算子原型设计

| **名称** | **类别**          | **dtype**                | **format** | **shape**                      | **介绍**                         |
| -------- | ----------------- | ------------------------ | ---------- | ------------------------------ | -------------------------------- |
| x        | 输入              | float16/float32/bfloat16 | ND         | 任意合法形状（最大维度数为 8） | 输入张量 $x$                     |
| lambd    | 算子属性,可选参数 | float                    | -          | -                              | 收缩阈值 $\lambda$，默认值为 0.5 |
| y        | 输出              | float16/float32/bfloat16 | ND         | 同输入一致                     | 输出张量，Softshrink 计算结果    |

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
- **单核内切分**：通过 GetCoreMemSize获取 UB 大小。考虑到部分高精度场景（如 bfloat16需转换为 float32）需要在 UB 中额外开辟临时计算空间，需综合评估 BUFFER_NUM（双缓冲）和中间变量所需的内存，动态计算出单次搬运的最大数据量（tileDataNum）。
- **尾块处理**：对于不满足一次完整 32 字节对齐的极少量剩余数据（尾块），在 Tiling 阶段单独计算其长度，并在 Kernel 侧最后一轮循环中进行单独的边界安全搬运，防止内存越界。

#### 3.1.3 tilingKey规划策略

- **固定 TilingKey**：为了简化 Host 侧的控制流，tilingKey固定为 0，不做分支感知。不同数据类型和计算模式的分支判断下放至 Kernel 侧在运行时解决。
- **异常拦截**：在 Tiling 阶段加入硬件支持能力校验。例如，对于不支持 bfloat16硬件级转换为 float32的旧型号设备，直接在 Host 侧拦截并返回 Get Operator Workspace failed报错信息，避免下发到 NPU 后引发运行时崩溃。

### 3.2 kernel侧设计

#### 3.2.1 kernel侧实现描述

Kernel 侧采用 Ascend C 标准的面向对象编程范式，核心逻辑拆分为 `Init`（初始化）和 `Process`（数据处理）两个阶段，其中 `Process` 包含典型的流水线任务：数据搬入（`CopyIn`）、计算（`Compute`）、搬出（`CopyOut`）。

- **精度管理**：
  - 对于 `bfloat16` 数据类型，统一转换为 `float32` 进行计算，计算完成后再转换回 `bfloat16`。
  - 对于 `float16`，如果是 `high_precision`（高精度模式），转换为 `float32` 计算后再转回；如果是 `high_performance`（高性能模式），则直接使用 `float16` 计算。
  - 对于 `float32`，直接计算。
- **核心计算逻辑**：无广播填充需求，在 `Compute` 阶段执行元素级运算。依次调用 Ascend C 的 Vector API：先利用 `Cmp` 生成阈值掩码（判定大于 $\lambda$、小于 $-\lambda$、以及中间死区），然后结合 `Add` 和 `Sub` 计算结果，最后使用 `Select` 根据掩码选取正确的数值写入输出队列。

#### 3.2.2 AscendC实现流程图

```mermaid
graph TD
    Start([开始]) --> H1
    
    %% --- Host 侧处理流程 ---
    subgraph Host ["Host侧处理流程"]
        H1["读取张量属性 (dtype, shape) 及硬件核心数"] --> H2["获取输入 shape，计算总元素个数 total_elems"]
        H2 --> H3{"是否存在维度为 0"}
        
        H3 -- 是 --> H4_Zero["处理零张量，设置异常/空 tilingkey"]
        H3 -- 否 --> H4_Normal["设置 tilingkey (固定为 0)"]
        
        H4_Normal --> H5["执行动态分核策略：<br/>计算大小核切片长度、tile 块数等"]
        H4_Zero --> H6
        H5 --> H6["保存 Tiling 信息到结构体"]
    end
    
    H6 --> K1
    
    %% --- Kernel 侧处理流程 ---
    subgraph Kernel ["Kernel侧处理流程"]
        K1["Kernel Init: 获取 Tiling 信息，初始化 GM 和 Queue"] --> K2{"根据信息判断<br/>是否为 0 张量"}
        
        K2 -- 是 --> K_Zero["0 张量处理模式，直接结束"]
        K2 -- 否 --> P1
        
        %% --- Process 循环处理数据切片 ---
        subgraph Process ["Process: 循环处理数据切片"]
            P1["CopyIn: 从 GM 读取数据到 LocalTensor"] --> P2["数据类型转换 (升精度):<br/>例: bfloat16 -> float32"]
            
            P2 --> P3["核心计算:<br/>调用 Cmp、Sub/Add、Select<br/>执行 Softshrink 数学公式"]
            
            P3 --> P4["数据类型转换 (降精度):<br/>例: float32 -> bfloat16"]
            
            P4 --> P5["CopyOut: 将计算结果写入 GM"]
        end
        
        P5 -. "循环处理下一块 Tile" .-> P1
    end
    
    K_Zero --> End([结束])
    P5 --> End
    
    %% === 样式定义区 (还原参考图配色) ===
    style Host fill:#fdf6e3,stroke:#f3c96b,stroke-width:2px,color:#333
    style Kernel fill:#eaf4ea,stroke:#95c795,stroke-width:2px,color:#333
    style Process fill:#f1edf5,stroke:#c4b4d6,stroke-width:2px,color:#333
    
    classDef default fill:#fff,stroke:#333,stroke-width:1px;
```



#### 3.2.3 AscendC实现流程图与TBE流程图存在的差异点和原因

| **差异点**       | **Ascend C 实现**                                            | **TBE 历史实现**                             | **差异原因分析**                                             |
| ---------------- | ------------------------------------------------------------ | -------------------------------------------- | :----------------------------------------------------------- |
| **流水线控制**   | 显式定义 `CopyIn` -> `Compute` -> `CopyOut` 循环，强依赖切分（Tiling）。 | 将 Tensor 视为整体操作，抽象了搬运过程。     | **底层控制力不同：** Ascend C 将内存搬运与计算的流水线控制权交给了开发者，通过配合 Double Buffer 能最大化榨干 NPU 硬件性能；TBE 依靠 TVM 编译器黑盒生成，灵活性较差。 |
| **精度转换时机** | 在 UB (局部内存) 的单次小块循环中边转换边计算。              | 往往在整个大 Tensor 层面做全局 Cast 转换。   | **内存优化：** NPU 的局部内存极小。Ascend C 按小块 Cast，能极大节省局部内存占用，防止溢出。 |
| **指令映射**     | 明确拆分为原生的 `Cmp`、`Add`、`Select` 硬件指令级 API 组合。 | 使用高级 DSL 接口（如 `vcmpsel` 复合操作）。 | **指令对齐硬件：** Ascend C 的 Vector API 更贴近底层 A2 硬件架构的标量/矢量运算器实际执行逻辑，避免了编译器中间转换的开销。 |

