### 背景信息

基于MaxPool3D算子历史TBE版本使用Ascend C编程语言进行优化。MaxPool3D算子用于对三维体数据（如视频、3D医学影像等）执行最大池化操作，在D、H、W三个空间维度上滑动窗口并取最大值。

### TBE源码分析

通过对MaxPool3D算子TBE版本的功能分析，当前支持的能力如下：

①**输入输出支持**

1. 输入x：支持float16、float32两种数据类型
2. 输出y：与输入x相同的数据类型
3. 属性ksize：池化窗口大小，支持长度为1、3或5的列表，分别对应(D,H,W)统一值、(D,H,W)独立值、(N,D,H,W,C)完整值
4. 属性strides：池化窗口步长，格式与ksize一致
5. 属性padding：填充模式，支持SAME、VALID、CALCULATED三种
6. 属性pads：显式填充大小，长度为6的列表，格式为(d_front, d_back, h_front, h_back, w_front, w_back)
7. 属性dilation：空洞率，支持长度为1、3或5的列表
8. 属性ceil_mode：取整模式，0表示floor（默认），1表示ceil
9. 属性data_format：数据排布格式，支持NDHWC和NCDHW

②**主要计算流程**

1. 参数解析：从ksize/strides/dilation中提取D、H、W三个维度的窗口大小、步长和空洞率
2. Shape分类：通过classify按POOLING模式对输入shape进行分类，确定窗口轴（D、H、W对应的轴索引）
3. 池化计算：调用tbe.reduce_window，以MAX归约模式在窗口内取最大值
4. 取整处理：根据ceil_mode选择FLOOR或CEIL模式确定输出边界

MaxPool3D算子TBE版本的整体流程图如下图所示：

```mermaid
graph TD
    A[开始] --> B["参数检查（dtype, ksize, strides, padding合法性）"]
    B --> C["解析窗口参数：从ksize/strides/dilation提取D,H,W维度的值"]
    C --> D["Shape分类（POOLING模式，窗口轴为D,H,W）"]
    D --> E{ceil_mode?}
    E -->|0| F[rounding_mode = FLOOR]
    E -->|1| G[rounding_mode = CEIL]
    F --> H["tbe.reduce_window MAX归约"]
    G --> H
    H --> I[输出y]
    I --> J[结束]

    style A fill:#f9f,stroke:#333,stroke-width:2px
    style J fill:#bbf,stroke:#333,stroke-width:2px
    style B fill:#dfd,stroke:#333,stroke-width:1px
    style C fill:#dfd,stroke:#333,stroke-width:1px
```



### 算子原型

| 名称        | 类别 | dtype       | format   | shape                   | 介绍                                     | 默认值        |
| ----------- | ---- | ----------- | -------- | ----------------------- | ---------------------------------------- | ------------- |
| x           | 输入 | fp16 / fp32 | NDC1HWC0 | (N, D, C1, H, W, C0)    | 待池化的3D特征输入                       | -             |
| y           | 输出 | fp16 / fp32 | NDC1HWC0 | (N, Do, C1, Ho, Wo, C0) | 池化后的3D特征输出                       | -             |
| ksize       | 属性 | int列表     | -        | 长度1/3/5               | 池化窗口大小                             | -             |
| strides     | 属性 | int列表     | -        | 长度1/3/5               | 池化窗口步长                             | -             |
| padding     | 属性 | str         | -        | -                       | 填充模式：SAME/VALID/CALCULATED          | SAME          |
| pads        | 属性 | int列表     | -        | 长度6                   | 显式填充：(d_f, d_b, h_f, h_b, w_f, w_b) | (0,0,0,0,0,0) |
| dilation    | 属性 | int列表     | -        | 长度1/3/5               | 空洞率                                   | (1,1,1,1,1)   |
| ceil_mode   | 属性 | int         | -        | 0或1                    | 取整模式：0=floor, 1=ceil                | 0             |
| data_format | 属性 | str         | -        | -                       | 数据排布：NDHWC或NCDHW                   | NDHWC         |

### 算子支持型号

Atlas A2 训练系列产品/Atlas 800I A2推理产品

### host侧设计方案

MaxPool3D为3D空间池化算子，计算涉及D、H、W三个空间维度的窗口滑动和归约。host侧需根据输入shape、窗口参数进行分核和分块策略规划。

#### 1) 分核策略
优先使用满核的原则。

沿D维度（NDHWC格式下axis=1，NCDHW格式下axis=2）进行核间切分。每个核处理一段连续的D维度数据，各核独立完成所分配D片段内全部H、W维度的池化计算。

如果核间能均分D维度，可视作无大小核区分，大核小核数据块一致；

如果核间不能均分，需要将余出的D维度数据分配到前几个核上。

#### 2) 数据分块和内存优化策略
充分使用UB空间的原则。

单核内在H维度上进行分块（tiling），每次处理一段H维度的数据。分块大小由UB可用空间、输入数据类型大小和窗口参数共同决定：

- UB内存需容纳输入窗口数据（包含padding区域）和输出结果
- 分块大小计算：从最大可能的H分块开始递减搜索，直到输入数据量×2（pingpong）不超过UB可用空间的一半

W和C0维度因数据量较小，通常整块搬入UB处理，不做二次切分。

#### 3) tilingkey规划策略
暂不划分tilingkey。

### kernel侧设计方案

进行Init和Process两个阶段，其中Process包括数据搬入（CopyIn）、计算（Compute）、搬出（CopyOut）三个阶段。

**步骤1：数据搬入（CopyIn）**

- 根据当前核的block_idx和H维度分块索引，计算输入数据在GM中的偏移
- 考虑padding区域，搬入窗口覆盖的完整输入数据（包含前后padding行）
- 将数据从GM拷贝到UB

**步骤2：池化计算（Compute）**

按W→H→D的顺序逐维度执行Max归约：

- W维度池化：对W维度上窗口内元素取最大值，输出Wo = (W + pad_w_front + pad_w_back - (ksize_w - 1) * dilation_w - 1) / stride_w + 1
- H维度池化：对H维度上窗口内元素取最大值，输出Ho同理计算
- W维度池化：对W维度上窗口内元素取最大值，输出Wo（ceil_mode=0时）：Wo = (W + pad_w_front + pad_w_back - (ksize_w - 1) * dilation_w - 1) / stride_w + 1；ceil_mode=1时：Wo = (W + pad_w_front + pad_w_back - (ksize_w - 1) * dilation_w - 1 + stride_w - 1) / stride_w + 1
- H维度池化：对H维度上窗口内元素取最大值，输出Ho同理计算（ceil_mode分支同上）
- D维度池化：对D维度上窗口内元素取最大值，输出Do同理计算（ceil_mode分支同上）

**步骤3：数据搬出（CopyOut）**

- 将池化结果从UB拷贝回GM对应位置

Ascend C的MaxPool3D算子流程见下图:

```mermaid
graph TD
    Start((开始)) --> Init["Init: 获取tiling参数<br>计算GM偏移和UB地址"]
    Init --> CopyIn["CopyIn: 从GM搬入<br>窗口覆盖的输入数据到UB"]
    CopyIn --> ComputeW["Compute-W: W维度 Max 归约<br>输出宽度Wo"]
    ComputeW --> ComputeH["Compute-H: H维度 Max 归约<br>输出高度Ho"]
    ComputeH --> ComputeD["Compute-D: D维度 Max 归约<br>输出深度Do"]
    ComputeD --> CopyOut["CopyOut: 从UB搬出<br>池化结果到GM"]
    CopyOut --> HasMoreH{还有未处理的<br>H分块?}
    HasMoreH -- 是 --> CopyIn
    HasMoreH -- 否 --> End((结束))

    style Start fill:#f9f,stroke:#333,stroke-width:2px
    style End fill:#bbf,stroke:#333,stroke-width:2px
    style Init fill:#dfd,stroke:#333,stroke-width:1px
```
