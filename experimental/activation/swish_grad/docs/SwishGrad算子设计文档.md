# 【社区任务】SwishGrad 算子设计文档

## 一、需求背景

### 1.1 需求来源

通过社区任务完成开源仓算子贡献的需求

### 1.2 背景介绍

#### 1.2.1 SwishGrad算子实现优化

基于SwishGrad算子历史TBE版本使用Ascend C编程语言进行优化。

SwishGrad算子（TBE）实现路径和相关API路径

- SwishGrad算子实现路径为：/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/swish_grad.py
- SwishGrad算子实现中的API路径：/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/tbe/dsl/api.py

#### 1.2.2 SwishGrad算子现状分析

Swish算子计算公式为：

$$
Swish(x) = x\sigma(\beta x)
$$

SwishGrad算子计算公式为：

$$
SwishGrad(x) = \beta Swish(x)(1-\sigma(\beta x))+\sigma (\beta x)
$$

$$
gradInput = gradOutput * SwishGrad(x)
$$

$$


$$

其中，

$$
\sigma(x) = \frac{1}{1+e^{-x}}
$$

##### 1.2.2.1 TBE算子支持的数据类型和数据格式

通过对SwishGrad算子TBE版本的功能分析，当前支持的能力如下：

1. 数据类型：input_data，x0，x1，output_y支持float16，float32，bfloat16三种类型的输入，scale支持float32类型
2. 数据格式：input_data，x0，x1，output_y支持FRACTAL_NZ，NC1HWC0，ND三种格式的输入，scale是标量

##### 1.2.2.2 TBE算子实现描述

SwishGrad算子TBE版本实现如下所示：

1. 数据类型转换如果x0是float16类型，input_data，x0，x1转换为float32类型
2. 计算
   1. 计算 $\beta x$ 和 $\beta Swish(x)$
   2. 计算 $\sigma(\beta x)=\frac{1}{1+e^{-\beta x}}$
      $$
      \beta x \rightarrow -\beta x \rightarrow e^{-\beta x} \rightarrow 1+e^{-\beta x} \rightarrow \frac{1}{1+e^{-\beta x}}
      $$
   3. 计算 $SwishGrad(x)=\beta Swish(x)(1-\sigma(\beta x))+\sigma(\beta x)$
      $$
      \sigma(\beta x) \rightarrow 1-\sigma(\beta x) \rightarrow \beta Swish(x)(1-\sigma(\beta x)) \rightarrow \beta Swish(x)(1-\sigma(\beta x))+\sigma(\beta x)
      $$
3. 数据类型转换
   如果x0是float16类型，res转换为float16类型

##### 1.2.2.3 TBE算子实现流程图

SwishGrad算子TBE版本的整体流程图如下所示：

```mermaid
graph TD
    A[开始] --> B{x0是float16类型?}
  
    B -->|是| C["<span>input_data, x0, x1<span/><br>转换为float32<br/><code>tbe.cast_to<code/>"]
    B -->|否| D["<span>计算$$βx、βSwish(x)$$<span/><br/><code>tbe.vmuls<code/>"]
  
    C --> D
    D --> E["<span>计算$$-βx$$<span/><br/><code>tbe.vmuls<code//>"]
    E --> F["<span>计算$$e^{-βx}$$<span/><code>tbe.vexp<code/>"]
    F --> G["<span>计算$$1+e^{-βx}$$<span/><code>tbe.vadds<code/>"]
    G --> H["<span>计算$$σ(βx)=\frac{1}{1+e^{-βx}}$$<span/><code>tbe.vdiv<code/>"]
  
    H --> I["<span>计算$$1-σ(βx)$$<span/><code>tbe.vsub<code/>"]
    I --> J["<span>计算$$βSwish(x)(1-σ(βx))$$<span/><code>tbe.vmul<code/>"]
    J --> K["<span>计算$$SwishGrad(x)=βSwish(x)(1-σ(βx))+σ(βx)$$<span/><br/><code>tbe.vadd<code/>"]
  
    K --> L{x0是float16类型?}
    L -->|是| M[res转换为float16]
    L -->|否| N[输出结果]
  
    M --> N
    N --> O[结束]
  
    %% 样式定义
    classDef process fill:#e1f5fe,stroke:#01579b,stroke-width:2px
    classDef decision fill:#fff3e0,stroke:#ef6c00,stroke-width:2px
    classDef startend fill:#c8e6c9,stroke:#2e7d32,stroke-width:2px
  
    class A,O startend
    class B,L decision
    class C,D,E,F,G,H,I,J,K,M,N process
```

## 二、需求分析

### 2.1 外部组件依赖

依赖组件均为 CANN 既有组件，不新增新的外部组件依赖。

### 2.2 内部适配模块

适配Aclnn接口和图模式调用。

### 2.3 需求模块设计

#### 2.3.1 AscendC 算子原型

|    名称    | 类别 |     dtype     |        format        | shape | 介绍 |
| :--------: | :--: | :------------: | :-------------------: | :----: | :--: |
| input_data | 输入 | fp16/fp32/bf16 | FRACTAL_NZ,NC1HWC0,ND |  all  | 输入 |
|     x0     | 输入 | fp16/fp32/bf16 | FRACTAL_NZ,NC1HWC0,ND |  all  | 输入 |
|     x1     | 输入 | fp16/fp32/bf16 | FRACTAL_NZ,NC1HWC0,ND |  all  | 输入 |
|  output_y  | 输出 | fp16/fp32/bf16 | FRACTAL_NZ,NC1HWC0,ND |  all  | 输出 |
|   scale   | 输入 |      fp32      |                      | scalar | 输入 |

#### 2.3.2 AscendC 算子相关约束

不支持广播

## 三、需求详细设计

### 3.1 使能方式

| **上层框架** | **涉及的框架勾选** |
| :----------------: | :----------------------: |
|    TF训练/推理    |                          |
|  Pytorch训练/推理  |                          |
|      ATC推理      |                          |
|     Aclnn直调     |      $\checkmark$      |
|      OPAT调优      |                          |
|    SGAT子图切分    |                          |

### 3.2 需求总体设计

#### 3.2.1 host侧设计

##### 3.2.1.1 tiling策略

1. 当不需要广播的情况下，算子计算过程不涉及数据的维度信息，故在host侧将数据视为一维向量，仅考虑数据个数，不考虑数据维度信息。
2. coreNum 根据输入长度和块大小动态调整，确保每个核心处理的数据块数均匀。优先使用满核的原则。如果核间能均分，可视作无大小核区分，大核小核数据块一致；如果核间不能均分，需要将余出的数据块分配到前几个核上。
3. 需要考虑不同硬件的UB大小不同、是否开启double buffer、kernel侧API实现过程中是否需要临时数据的储存，综合考虑单核内切分的大小。

`即通过GetInputShape和GetDataTypeLength函数获取输入数据的大小和类型长度，计算出输入数据的总字节数。tileBlockNum 和 tileDataNum 计算单次搬运的数据量，通过 finalSmallTileNum 和 finalBigTileNum 确定小核/大核的搬运次数，将多次搬运合并为批量操作，减少冗余开销。尾块的处理逻辑确保不完整块也能被合并到计算流程中，避免数据碎片。通过GetCoreMemSize函数获取UB内存的大小，用于后续的数据切分计算。根据UB内存大小和预定义的BLOCK_SIZE及BUFFER_NUM，计算出每个Tile块的数据数量。将输入数据按照计算出的Tile块大小进行切分，计算出每个core需要处理的数据块数量和最后一个block的剩余数据量。将计算出的切分参数（如每个core的数据量、Tile块大小等）设置到SwishGradTilingData对象中。`

##### 3.2.1.2 数据分块和内存优化策略

1. 将输入Tensor转为连续布局，避免在Ascend C内核中处理复杂的stride逻辑，降低访存开销，具体参考 `l0op::Contiguous`
2. 中间Tensor进行统一分配和回收，尽量复用已有 buffer，避免多次分配释放造成的额外开销

##### 3.2.1.3 tilingkey规划策略

Host侧在调用时根据dtype选择对应的模板实例，如 `SwishGrad<half>`、`SwishGrad<float>`和 `SwishGrad<bfloat16_t>`

#### 3.2.2 kernel侧设计

##### 3.2.2.1 kernel侧设计

1. 每个AICore根据SwishGradTilingData读取该核负责data区间，再按tileSize从GM加载至UB，如果dtype是float16或bfloat16，还要将数据提升为float32
2. 根据如下公式按TBE实现中的计算流程逐元素计算

SwishGrad算子计算公式为：

$$
SwishGrad(x) = \beta Swish(x)(1-\sigma(\beta x))+\sigma (\beta x)
$$

Swish算子计算公式为：

$$
Swish(x) = x\sigma(\beta x)
$$

其中，

$$
\sigma(x) = \frac{1}{1+e^{-x}}
$$

3. 将计算结果写回GM，如果dtype是float16或bfloat16，则在写回前还要转换成float32
4. 值得注意的是，当存在尾块时，需要通过向量掩码或标量路径处理最后一个不足一块的尾部，确保不会访问越界，同时保证每个元素都参与计算。

##### 3.2.2.2 AscendC实现流程图

```mermaid
graph TD
    A[开始] --> B[每个AICore根据SwishGradTilingData<br/>读取负责的data区间]
  
    B --> C[按tileSize从GM加载数据至UB]
  
    C --> D{x0是float16/bfloat16类型?}
  
    D -->|是| E["<span>input_data, x0, x1<span/><br/><span>转换为float32<span/><br/><code>Cast<code/>"]
    D -->|否| F["<span>$$βx、βSwish(x)$$<span/><br/><code>Muls<code/>"]
  
    E --> F
    F --> G["<span>$$-βx$$<span/><br/><code>Muls<code/>"]
    G --> H["<span>$$e^{-βx}$$<span/><br/><code>Exp<code/>"]
    H --> I["<span>$$1+e^{-βx}$$<span/><br/><code>Adds<code/>"]
    I --> J["<span>$$σ(βx)=\frac{1}{1+e^{-βx}}$$<span/><br/><code>Reciprocal<code/>"]
  
    J --> K["<span>$$1-σ(βx)$$<span/><br/><code>Muls+Adds<code/>"]
    K --> L["<span>$$βSwish(x)(1-σ(βx))$$<span/><br/><code>Mul<code/>"]
    L --> M["<span>$$SwishGrad(x)=βSwish(x)(1-σ(βx))+σ(βx)$$<span/><br/><code>Add<code/>"]

    M --> N{"x0是float16/bfloat16类型?"}
    N -->|是| O["res转换为float16/bfloat16<br/><code>Cast<code/>"]
    N -->|否| P["将计算结果写回GM"]
  
    O --> P
  
    P --> R["结束"]
  
    %% 样式定义
    classDef process fill:#e1f5fe,stroke:#01579b,stroke-width:2px
    classDef decision fill:#fff3e0,stroke:#ef6c00,stroke-width:2px
    classDef startend fill:#c8e6c9,stroke:#2e7d32,stroke-width:2px
    classDef io fill:#fce4ec,stroke:#c2185b,stroke-width:2px
  
    class A,R startend
    class D,N decision
    class E,F,G,H,I,J,K,L,M,O process
    class B,C,P io
```

##### 3.2.2.3 AscendC实现流程图与TBE流程图存在的差异点和原因

与TBE流程图相比，Ascend C实现主要存在的差异是，一是不支持广播运算，避免了对输入进行广播操作，同时也应该加入参数检查提示不支持广播，二是Ascend C还需要考虑tiling、数据分块和内存优化、以及tilingkey等访存相关操作

### 3.3 支持硬件

SwishGrad 算子计划支持如下 Ascend 硬件平台（以算子任务书为准）：

- Ascend 910 系列（910、910A 等）：支持 FP16 / FP32 计算路径；
- Ascend 910B~910E 系列：在 FP16 / FP32 的基础上新增 BF16 计算路径；
- 其他支持 Ascend C 的 SoC 平台，可在后续验证通过后补充到支持列表中。

### 3.4 算子约束限制

不支持广播。

## 四、特性交叉分析

## 五、可维可测分析

### 5.1 精度标准/性能标准

| **验收标准** | **描述(不涉及说明原因)** | **标准来源** |
| :----------------: | :----------------------------: | :----------------: |
|      精度标准      |         不低于TBE版本         |                    |
|      性能标准      |         不低于TBE版本         |                    |

精度

- FP32：最大绝对误差 `max_abs_err ≤ 1e-4`；
- FP16 / BF16：最大绝对误差 `max_abs_err ≤ 1e-3`。

性能

all-core 场景下，单次调用耗时不高于 TBE 版本的 105%（误差范围内）

### 5.2 兼容性分析

确保 SwishGrad 算子在不同框架、不同硬件平台和不同训练策略下均能稳定运行。
