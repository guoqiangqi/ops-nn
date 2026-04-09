# SoftmaxCrossEntropyWithLogits 算子设计方案

## 一、需求背景

### 1.1 需求来源

通过社区任务完成开源仓算子贡献的需求。

### 1.2 背景介绍

SoftmaxCrossEntropyWithLogits 算子是深度学习框架中广泛使用的损失函数算子，核心语义为：计算 input_features 和 input_labels 之间的 softmax 交叉熵损失值，同时输出反向传播所需的梯度。

数学公式如下：
- **Softmax**: $\text{softmax}(x_i) = \frac{e^{x_i - \text{max}(x)}}{\sum_j e^{x_j - \text{max}(x)}}$
- **Log Softmax**: $\text{logsoftmax}(x_i) = x_i - \text{max}(x) - \log\left(\sum_j e^{x_j - \text{max}(x)}\right)$
- **Cross Entropy**: $\text{loss} = -\sum_i y_i \cdot \text{logsoftmax}(x_i)$
- **Backprop**: $\text{backprop} = \text{softmax} - y$

该算子广泛应用于多分类任务的损失计算场景，是分类神经网络训练的核心组件。

#### TBE 实现路径

SoftmaxCrossEntropyWithLogits 算子实现路径为：

- **kernel 实现**：`~/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/softmax_cross_entropy_with_logits.py`
- **算子原型**：`~/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/nn_loss_ops.h`
- **算子信息库**：`~/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info.json`

### 1.3 算子现状分析

#### 1.3.1 TBE 算子输入参数

通过对 SoftmaxCrossEntropyWithLogits 算子 TBE 版本的功能分析，当前支持的输入参数如下：

<h4>算子输入（必填）</h4>
<table>
    <thead>
        <tr><th>参数名</th><th>形状</th><th>支持的数据类型</th><th>说明</th></tr>
    </thead>
    <tbody>
        <!-- features -->
        <tr>
            <td rowspan="2" style="vertical-align: middle; text-align: center;"><strong>features</strong> (输入1)</td>
            <td>ND</td>
            <td>float16, float32, <del>double</del><sup>2</sup></td>
            <td rowspan="2" style="vertical-align: middle;">模型输出的未归一化分数</td>
        </tr>
        <tr>
            <td>NCHW</td>
            <td>bfloat16<sup>1</sup></td>
        </tr>
        <!-- labels -->
        <tr>
            <td rowspan="2" style="vertical-align: middle; text-align: center;"><strong>labels</strong> (输入2)</td>
            <td>ND</td>
            <td>float16, float32, <del>double</del><sup>2</sup></td>
            <td rowspan="2" style="vertical-align: middle;">样本的真实标签</td>
        </tr>
        <tr>
            <td>NCHW</td>
            <td>bfloat16<sup>1</sup></td>
        </tr>
        <!-- loss -->
        <tr>
            <td rowspan="2" style="vertical-align: middle; text-align: center;"><strong>loss</strong> (输出1)</td>
            <td>ND</td>
            <td>float16, float32, <del>double</del><sup>2</sup></td>
            <td rowspan="2" style="vertical-align: middle;">每个样本的损失值</td>
        </tr>
        <tr>
            <td>NCHW</td>
            <td>bfloat16<sup>1</sup></td>
        </tr>
        <!-- backprop -->
        <tr>
            <td rowspan="2" style="vertical-align: middle; text-align: center;"><strong>backprop</strong> (输出2)</td>
            <td>ND</td>
            <td>float16, float32, <del>double</del><sup>2</sup></td>
            <td rowspan="2" style="vertical-align: middle;">反向传播梯度</td>
        </tr>
        <tr>
            <td>NCHW</td>
            <td>bfloat16<sup>1</sup></td>
        </tr>
    </tbody>
</table>

> 注1：4D NCHW格式仅支持 bfloat16  
> 注2：double仅原型定义，实际并未实现

<h4>算子属性（非必填）</h4>
<table>
    <thead>
        <tr><th>参数名</th><th>类型</th><th>是否必填</th><th>默认值</th><th>说明</th></tr>
    </thead>
    <tbody>
        <tr><td>kernel_name</td><td>str</td><td>否</td><td>"softmax_cross_entropy_with_logits"</td><td>-</td></tr>
        <tr><td>impl_mode</td><td>str</td><td>否</td><td>"high_performance"</td><td>"high_performance"(默认) / "high_precision"</td></tr>
    </tbody>
</table>

- **shape约束**：ND 输入的情况下，仅支持 1D 和 2D，且 features 和 labels 不能同时为 1D，必须能需广播至 2D 后计算
- **广播支持**：支持 input_features 和 input_labels 的广播操作
- **精度提升**：float16输入提升到float32计算

#### 1.3.2 TBE 实现使用的 API

SoftmaxCrossEntropyWithLogits 算子 TBE 实现中主要使用以下 API：

| API 名称 | 功能说明 | 使用场景 |
|----------|----------|----------|
| `tvm.compute` | 定义计算逻辑 | 定义 softmax 和 cross entropy 的核心计算 |
| `tbe.reduce_max` | 沿轴求最大值 | 计算 softmax 所需的 max 值，用于数值稳定 |
| `tbe.reduce_sum` | 沿轴求和 | 计算 softmax 的分母和 cross entropy 的求和 |
| `tbe.broadcast` | 广播操作 | 将 max/sum 结果广播到输入 shape |
| `tbe.vsub` | 向量减法 | 减 max 值、减 log 值 |
| `tbe.vexp` | 向量指数 | 计算 exp |
| `tbe.vdiv` | 向量除法 | softmax 的归一化 |
| `tbe.vlog` | 向量对数 | 计算 log(sum) |
| `tbe.vmul` | 向量乘法 | 标签与 log_softmax 相乘 |
| `tbe.vmuls` | 向量标量乘法 | 乘以 -1 |
| `tbe.cast_to` | 类型转换 | float16 与 float32 之间转换提升精度 |
| `tbe.common.utils.broadcast_shapes` | 广播 shape | 处理输入 shape 兼容的广播逻辑 |

#### 1.3.3 **核心计算逻辑**：
```python
# TBE 实现的核心计算流程
# Step 1: 计算 max 值
data_max = tbe.reduce_max(input_features, axis=-1, keepdims=True)
data_max_broadcast = tbe.broadcast(data_max, shape_broadcast)

# Step 2: 精度提升处理（float16 场景下若硬件支持则转为 float32 计算）
has_improve_precision = False
if dtype == "float16" and tbe_platform.api_check_support("te.lang.cce.vexp", "float32"):
    input_labels = tbe.cast_to(input_labels, "float32")
    input_features = tbe.cast_to(input_features, "float32")
    data_max_broadcast = tbe.cast_to(data_max_broadcast, "float32")
    has_improve_precision = True

# Step 3: 减去 max
data_sub = tbe.vsub(input_features, data_max_broadcast)

# Step 4: 计算 exp
data_exp = tbe.vexp(data_sub)

# Step 5: 计算 sum（softmax 分母）
data_sum = tbe.reduce_sum(data_exp, axis=-1, keepdims=True)
data_sum_broadcast = tbe.broadcast(data_sum, shape_broadcast)

# Step 6: 计算 softmax
data_div = tbe.vdiv(data_exp, data_sum_broadcast)

# Step 7: 计算 log(sum) 和 log_softmax
data_log_tmp = tbe.vlog(data_sum_broadcast)
data_log = tbe.vsub(data_sub, data_log_tmp)

# Step 8: 计算 cross entropy loss
data_mul = tbe.vmul(data_log, input_labels)
data_muls = tbe.vmuls(data_mul, -1)  # 等价于 -∑(y * log_softmax)
loss = tbe.reduce_sum(data_muls, axis=-1, keepdims=True)

# Step 9: 计算 backprop
backprop = tbe.vsub(data_div, input_labels)

# Step 10: 若启用了精度提升，将结果转回 float16
if has_improve_precision:
    loss = tbe.cast_to(loss, "float16")
    backprop = tbe.cast_to(backprop, "float16")
```

#### 1.3.4 算子语义约束

- input_features 与 input_labels 的 dtype 必须一致
- input_features 和 input_labels 的 shape 必须兼容（支持广播）
- 输出 loss 的 shape 为 [N,1] 或 [N,1,H,W]（沿通道维求和后的结果）
- 输出 backprop 与 input_features 的 shape 相同
- 沿最后一个轴（axis=-1）进行 softmax 计算
- float16 类型可选择使用 float32 中间计算提升精度

### 1.4 TBE 版本整体执行流程

#### 1.4.1 算子整体流程

```mermaid
flowchart TD
    Start([开始]) --> Entry[softmax_cross_entropy_with_logits<br/>入口函数]

    Entry --> InputCheck[输入检查与预处理<br/>check_supported]
    InputCheck --> InputBroadcast{输入广播处理<br/>input_broadcast}

    InputBroadcast --> RankCheck{秩检查}
    RankCheck -->|rank=1 & rank=1| Error1["❌ 错误:<br/>两输入不能同时为 1D"]
    RankCheck -->|"rank>2 & dtype≠bfloat16"| Error2["❌ 错误:<br/>维度超限"]
    RankCheck -->|通过| DtypeCheck[数据类型检查]

    DtypeCheck --> ShapeFlag{Shape Len}
    ShapeFlag -->|len=4| NCHW_Path[4D NCHW 路径]
    ShapeFlag -->|len<=2| ND_Path[ND 标准路径]

    DtypeCheck --> PrecisionMode{精度模式检查}
    PrecisionMode -->|float16 +<br/>支持 vexp float32| HighPrecision[高精度模式<br/>转 float32 计算]
    PrecisionMode -->|其他| NormalPrecision[标准精度模式]

    NCHW_Path --> Compute_NCHW[调用 nchw_compute]
    ND_Path --> Compute_ND[调用 compute]
    HighPrecision --> Compute_ND
    NormalPrecision --> Compute_ND

    Compute_NCHW --> Build[tvm.build 编译]
    Compute_ND --> Build

    Build --> Output([输出 loss + backprop])

    Error1 --> End([结束])
    Error2 --> End
    Output --> End

    style Start fill:#90EE90
    style Output fill:#87CEEB
    style Error1 fill:#FF6B6B
    style Error2 fill:#FF6B6B
    style End fill:#DDDDDD
    style HighPrecision fill:#FFD700
    style NormalPrecision fill:#E0E0E0
```

#### 子图1: softmax_cross_entropy_with_logits_compute (float16/float32)

```mermaid
flowchart TB
    subgraph INPUT1["输入"]
        A1[input_features]
        A2[input_labels]
    end

    subgraph PRECISION["精度提升判断"]
        A1 --> B1{dtype==float16<br/>&<br/>vexp float32<br/>supported?}
        B1 -->|Yes| C3[has_improve_precision<br/>= True]
        B1 -->|No| C4[has_improve_precision<br/>= False]
        C3 --> C1["tbe.cast_to(float32)"]
        C1 --> D1
        C4 --> D1
    end

    subgraph SOFTMAX["Softmax计算核心"]

        D1["data_max<br/>tbe.reduce_max(input_features, axis=-1, keepdims=True)"] 
        D1 --> D2[data_max_broadcast<br/>tbe.broadcast]
        
        D2 --> D3{data_max_broadcast<br/>needs float32?}
        D3 -->|Yes<br/>has_improve| D4[cast to float32]
        D3 -->|No| D5[keep original]
        
        D4 --> E1["计算x-max(x)<br/>data_sub = tbe.vsub(input_features, data_max_broadcast)"]
        D5 --> E1
        
        E1 --> E2["data_exp = tbe.vexp(data_sub)"]
        E2 --> E3["data_sum = tbe.reduce_sum(data_exp, axis=-1, keepdims=True)"]
        E3 --> E4[data_sum_broadcast<br/>= tbe.broadcast]
        E4 --> E5["data_div<br/> tbe.vdiv(data_exp, data_sum_broadcast)"]
    end

    subgraph CROSS_ENTROPY["交叉熵损失计算"]
        E5 --> F1["计算log(sum)<br/>data_log_tmp = tbe.vlog(data_sum_broadcast)"]
        F1 --> F2["计算log(softmax)<br/>data_log = tbe.vsub(data_sub, data_log_tmp)"]
        F2 --> F3["data_mul = tbe.vmul(data_log, input_labels)"]
        F3 --> F4["计算 -∑(y * log_softmax)<br/>data_muls = tbe.vmuls(data_mul, Constant.SCALAR_MINUS_ONE)"]
        F4 --> F5["计算 loss<br/>loss = tbe.reduce_sum(data_muls, axis=-1, keepdims=True)"]
    end

    subgraph BACKPROP["反向传播梯度"]
        E5 --> G3["backprop = tbe.vsub(data_div, input_labels1)"]
        A2 --> G3
    end

    subgraph OUTPUT1["输出处理"]
        F5 --> H1{has_improve<br/>precision?}
        H1 -->|Yes| H2[cast loss to float16]
        H1 -->|No| H3[保持精度]
        G3 --> H1{has_improve<br/>precision?}
        
        H2 --> I1[return<br/>loss, backprop]
        H3 --> I1
    end
```

---

#### 子图2: softmax_cross_entropy_with_logits_nchw_compute (bfloat16 4D)

```mermaid
flowchart TB
    subgraph INPUT2["输入"]
        B1[input_features<br/>dtype: bfloat16<br/>shape: 4D NCHW]
        B2[input_labels<br/>dtype: bfloat16<br/>shape: 4D NCHW]
    end

    subgraph BROADCAST2["广播处理"]
        B1 --> BC1{shape_features == shape_labels ?}
        B2 --> BC1
        BC1 -->|不相等| BC3["input_features/input_labels = tbe.broadcast(..., shape_broadcast)"]
        BC1 -->|相等| BC4[shape_broadcast = shape_features]
    end

    subgraph REDUCE_AXIS1["softmax计算"]
        BC4 --> R1["data_max = tbe.reduce_max(input_features, axis=1, keepdims=True)"]
        BC3 --> R1
        R1 --> R2["data_max_broadcast = tbe.broadcast(data_max, shape_broadcast)"]

        R2 --> E1["计算x-max(x)<br/>data_sub = tbe.vsub(input_features, data_max_broadcast)"]
        E1 --> E2["data_exp = tbe.vexp(data_sub)"]
        E2 --> E3["data_sum = tbe.reduce_sum(data_exp, axis=1, keepdims=True)"]
        E3 --> E4["data_sum_broadcast = tbe.broadcast(data_sum, shape_broadcast)"]
        E4 --> E5["softmax = tbe.vdiv(data_exp, data_sum_broadcast)"]
    end

    subgraph ELEMENTWISE["计算 -∑(y * log_softmax)"]
        E5 --> E6["data_log_tmp = tbe.vlog(data_sum_broadcast)"]
        E6 --> E7["data_log = tbe.vsub(data_sub, data_log_tmp)"]
        E7 --> E8["data_mul = tbe.vmul(data_log, input_labels)"]
        E8 --> E9["data_muls = tbe.vmuls(data_mul, -1)"]
    end

    subgraph FINAL["最终输出"]
        E9 --> L1["交叉熵损失<br/>loss = tbe.reduce_sum(data_muls, axis=1, keepdims=True)"]
        E5 --> BP1["反向传播梯度<br/>backprop = tbe.vsub(softmax, input_labels)"]
        L1 --> OUT1[return<br/>loss, backprop]
        BP1 --> OUT1
    end
```

#### 1.4.2 TBE 分支说明

根据数据类型和输入 shape，TBE 实现分为以下分支：

| 分支 | 条件 | 核心处理逻辑 |
|------|------|-------------|
| **分支0** | 4D 输入 且 dtype=bfloat16 | 使用 NCHW 格式，axis=1 计算 |
| **分支1** | 2D 输入 且 dtype=float16/float32/bfloat16 | 使用 axis=-1 计算，支持精度提升 |

**精度提升机制**：
- 当 dtype=float16 且平台支持 vexp float32 时
- 将输入 cast 到 float32 进行中间计算
- 最终结果 cast 回 float16

**广播处理**：
- input_features 和 input_labels 的 shape 可不同
- 自动广播至兼容的 shape 进行计算
- 支持 1D 与 2D、2D 与 2D 组合


---

## 二、需求分析

### 2.1 外部组件依赖

不涉及外部组件依赖。

### 2.2 内部适配模块

适配 Aclnn 接口和图模式调用，与原 TBE 算子接口完全对齐。

---

## 三、需求模块设计

### 3.1 Ascend算子原型

| 参数名 | 类别 | dtype | format | shape | 说明 |
|--------|------|-------|--------|-------|------|
| input_features | 输入 | float16, float32, bfloat16 | ND, NCHW | [N,C], [N,C,H,W] | 输入特征 |
| input_labels | 输入 | float16, float32, bfloat16 | ND, NCHW | [N,C], [N,C,H,W] | 输入标签，shape 与 input_features 相同|
| output_loss | 输出 | float16, float32, bfloat16 | ND, NCHW | [N,1], [N,1,H,W]  | 交叉熵损失，通道维按 keepdims=True 规约为1 |
| output_backprop | 输出 | float16, float32, bfloat16 | ND, NCHW |  [N,C], [N,C,H,W] | 反向传播梯度，shape 与 input_features 相同 |

### 3.2 Ascend算子相关约束

**广播约束**：
相对于tbe版本，暂无需支持输入广播操作

**归约轴约束**：
- ND 格式输入，softmax 和 cross entropy 沿最后一维（axis=-1）规约
- 对于 NCHW 格式 + bfloat16 输入，使用 axis=1 规约

**数据类型和shape约束**：

- 与tbe算子约束一致，NCHW 输入仅支持 bfloat16 数据类型
- 由于不支持输入广播，ND 输入仅支持 2D
- 与tbe算子约束一致，input_features 与 input_labels 的 dtype 必须一致

---

## 四、需求详细设计

### 4.1 使能方式

| 框架 | 是否支持 |
|------|:--------:|
| TF训练/推理 | - |
| PyTorch训练/推理 | - |
| ATC推理 | - |
| **Aclnn直调** | **√** |
| OPAT调优 | - |
| SGAT子图切分 | - |

### 4.2 需求总体设计

#### 4.2.1 Host 侧设计

#### 4.2.1.1 Tiling 原则

遵循泛化Tiling设计的三大原则：

1. **内存对齐原则**：32字节对齐，所有计算以32B为最小粒度
2. **访存优化原则**：最大化UB利用率，减少数据搬移次数
3. **多核均衡原则**：均衡分配计算任务到各AI Core

#### 4.2.1.2 分核策略

算子中包含沿通道维进行规约，适合按非通道维度进行多核并行，避免跨核归约开销。

1. 总batch数：

  - 记总 batch 数为$S$，当输入shape为 [N, C] 时：
  
$$S = N$$

  - 当输入shape为 [N, C, H, W] 时：

$$S = N * H * W$$

2. 核间分配：

  - 设 AI core 数量为 coreNum，则计算核心数

$$\text{coreUsed} = \min(S, \text{coreNum})$$

  - 每核处理 batch 数：

$$\text{coreBatchNum} = \left\lceil \frac{S}{\text{coreUsed}}\right\rceil$$

  - 尾核处理 batch 数：

$$\text{tailBatchNum} = S-\text{coreBatchNum}*(\text{coreUsed}-1)$$

#### 4.2.1.3 Tile 策略


根据C轴数据量与UB容量的关系，自动选择Tile策略：

| Tile分支 | 触发条件 | 特点 |
|----------|----------|------|
| 全量计算 | C轴数据量 ≤ UB可容纳量 | 一次加载多行C轴数据到 UB 计算 |
| 分块计算 | C轴数据量 > UB可容纳量 | C轴数据切分循环计算 |

#### 4.2.1.4 全量计算：

当C轴数据量较小，可以一次性完整加载到UB进行计算时使用。

- 单核可用UB容量：$\text{ubSize}$

- C轴数据占用UB大小：$\text{cAlignSize}$

- 单次UB可容纳batch量：  
  $\text{tileBatchSize} = \text{ubSize} \bmod \text{cAlignSize}$

- Tile 循环次数：  
  $\text{tileNum} = \lceil \frac{\text{coreBatchNum}}{\text{tileBatchSize}} \rceil$

- 尾块数据：  
  $\text{tailBatchSize} = \text{coreBatchNum} \bmod \text{tileBatchSize}$

#### 4.2.1.5 分块计算：

当C轴数据量较大，无法一次性加载到UB时需要对C轴数据进行切分处理。

- 单次UB可容纳数据量：$\text{tileSizeAlign}$

- Tile 循环次数：  
  $\text{tileNum} = \lceil \frac{C}{\text{tileSizeAlign}} \rceil$

- 尾块数据：  
  $\text{tailSizeAlign} = \lceil \frac{(C \bmod \text{tileSizeAlign})}{\text{Align}} \rceil \times \text{Align}$

#### 4.2.1.6 tilingKey规划策略

根据不同的tilingKey，调用不同 kernel 完成计算。

计划tilingKey包括的分支：

**format格式**：
- **ND**：普通拷贝 GM->UB
- **NCHW**：通过 DataCopy + 切片搬运实现数据拷贝

**精度模式**：
- **高精度模式 (high_precision)**：float16 类型始终使用 float32 中间计算
- **高性能模式 (high_performance)**：根据平台能力自动决定是否使用 float32 中间计算

**数据规模**：
- **小通道长度**：全量计算模式，一次处理多个batch，减少GM访问次数
- **大通道长度**：分块计算模式，对C轴进行切分以适应不同的输入shape

#### 4.2.2 Kernel 侧设计

Kernel 采用 Init + Process 两阶段设计，其中 Process 包括数据搬入（CopyIn）、计算（Compute）、搬出（CopyOut）三个阶段，语义与 TBE dynamic 实现保持一致

**Ascend C 实现使用的 API**：

| API 类别 | API 名称 | 功能说明 | 使用场景 |
|----------|----------|----------|----------|
| **内存管理** | `AllocTensor` | 分配 UB 片上内存 | CopyIn/Compute 阶段分配输入/输出缓冲区 |
| | `FreeTensor` | 释放 UB 内存 | Compute/CopyOut 阶段释放已使用的缓冲区 |
| **数据搬运** | `DataCopy` | GM 与 UB 之间数据搬运 | CopyIn 阶段 GM→UB，CopyOut 阶段 UB→GM |
| | `DataCopyPad` | 带填充的数据搬运 | 处理非对齐数据，保证 32 字节对齐 |
| **流水队列** | `EnQue` | 数据入队 | CopyIn 后将数据压入输入队列，Compute 后将结果压入输出队列 |
| | `DeQue` | 数据出队 | Compute 前从输入队列取数据，CopyOut 前从输出队列取结果 |
| **队列初始化** | `pipe.InitBuffer` | 初始化流水队列 | Init 阶段配置输入/输出队列的 Buffer 数量和大小 |
| **张量操作** | `GetValue` | 获取张量元素值 | Compute 阶段读取 features、labels 的元素 |
| | `SetValue` | 设置张量元素值 | Compute 阶段写入 loss、backprop 的元素 |
| | `SetGlobalBuffer` | 设置全局内存缓冲区 | Init 阶段绑定 GM 地址到 GlobalTensor |
| **并行控制** | `GetBlockIdx` | 获取当前核心编号 | Init 阶段获取多核并行参数 |
| | `GetBlockNum` | 获取总核心数 | Init 阶段计算任务均分 |
| **数学计算** | `ReduceMax` | 最大值计算 | 沿C轴计算 max |
| | `ReduceSum` | 求和运算 | 计算 softmax 分母 和 loss |
|| `Exp` | 指数运算 | 计算 softmax 的 exp |
| | `Ln` | 对数运算 | 计算 log(sum) |
| | `Sub` | 减法运算 | 计算梯度 |
| | `Mul` | 乘法运算 | 乘以 labels |
| | `Adds` | 矢量与标量加法运算 | 减 max |
| | `Muls` | 矢量与标量乘法运算 | 乘以 -1、softmax 归一化 |

**Init 阶段**：
1. 获取多核并行参数：blockIdx、blockNum
2. 计算 Tiling 分块参数：coreBatchNum、tileNum、tailBatchNum 等
3. 从 TilingData 读取信息（维度、数据类型、format格式、dtype类型、精度模式等）
4. 初始化 GlobalTensor（全局内存 GM 的输入/输出张量）
5. 初始化流水队列 pipe.InitBuffer，配置输入/输出队列
6. 根据 tilingKey 选择对应 kernel 分支

**Process 阶段（核心循环）**：
```mermaid
flowchart TD
    ComputeStart([Compute 阶段开始]) --> B1[DeQue<br/>取出输入数据]
    B1 --> B2[AllocTensor<br/>分配 loss / backprop<br/>UB 内存]
    B2 --> B3{高精度模式？<br/>float16 → float32}
    B3 -- 是 --> B4[Cast 输入至 float32]
    B3 -- 否 --> B5[保持原精度]
    B4 --> B6
    B5 --> B6

    subgraph CoreMath ["（沿 C 轴规约）"]
        B6[ReduceMax<br/>求 max] --> B7[Adds<br/>减 max（数值稳定）]
        B7 --> B8[Exp<br/>计算 exp]
        B8 --> B9["ReduceSum<br/>求 sum(exp)"]
        B9 --> B10["Muls<br/>softmax = exp × (1/sum)"]
        B10 --> B11["Log<br/>计算 log(sum)"]
        B11 --> B12[Sub<br/>log_softmax = sub - log_sum]
        B12 --> B13[Mul<br/>log_softmax × labels]
        B13 --> B14[Muls<br/>乘以 -1]
        B14 --> B15[ReduceSum<br/>得到 loss]
        B10 --> B16[Sub<br/>backprop = softmax - labels]
    end

    B15 --> B17
    B16 --> B17{高精度模式？<br/>需要转回 float16}
    B17 -- 是 --> B18[Cast loss / backprop<br/>至 float16]
    B17 -- 否 --> B19[保持结果精度]
    B18 --> B20[EnQue<br/>压入输出队列]
    B19 --> B20
    B20 --> B21[FreeTensor<br/>释放输入 UB 内存]
    B21 --> ComputeEnd([Compute 阶段结束])

    %% 低饱和配色
    classDef startEnd fill:#E2E8F0,stroke:#9AAEB9,stroke-width:1.2px,color:#2D3E50
    classDef decision fill:#F3F5F7,stroke:#9AAEB9,stroke-width:1.2px,color:#2D3E50
    classDef coremath fill:#F8FAFC,stroke:#B0BEC5,stroke-width:1px,color:#2D3E50
    classDef normal fill:#E6F4EA,stroke:#9AAEB9,stroke-width:1.2px,color:#2D3E50

    class ComputeStart,ComputeEnd startEnd
    class B3,B17 decision
    class CoreMath coremath
    class B1,B2,B4,B5,B6,B20,B21 normal
```

**CopyIn 阶段**：
1. 计算当前 Tile 的 GM 内存偏移索引
2. AllocTensor 分配 UB 片上内存（features 和 labels）
3. DataCopy 将输入张量从 GM 搬运到 UB
4. EnQueue 将数据压入输入流水队列

**Compute 阶段**：
1. DeQueue 从输入队列取出待计算数据
2. AllocTensor 分配输出张量的 UB 内存（loss 和 backprop）
3. 精度处理：根据精度模式决定是否使用 float32 中间计算
4. 核心算子逻辑：
   - **ReduceMax**：沿 C 轴计算 max 值
   - **Adds**：减去 max 值（数值稳定）
   - **Exp**：计算 exp
   - **ReduceSum**：沿 C 轴计算 sum(exp)
   - **Muls**：计算 softmax
   - **Log**：计算 log(sum)
   - **Sub**：计算 log_softmax
   - **Mul (log_softmax, labels)**：乘以 labels
   - **Muls (-1)**：乘以 -1
   - **ReduceSum**：规约计算 loss
   - **Sub (softmax, labels)**：计算 backprop
5. 精度处理：根据精度模式决定是否需要将计算结果转回原精度
6. EnQueue 将计算结果压入输出流水队列
7. FreeTensor 释放输入张量的 UB 内存

**CopyOut 阶段**：
1. DeQueue 从输出队列取出计算结果（loss 和 backprop）
2. DataCopy 将结果从 UB 搬运到 GM 全局内存
3. FreeTensor 释放输出张量的 UB 内存

---

## 五、支持硬件

| 芯片版本 | 是否支持 |
|----------|:--------:|
| Atlas A2 训练系列产品 | **√** |

---

## 六、算子约束

- **数据类型约束**：所有输入输出必须为同一数据类型，支持 float16、float32、bfloat16
- **Shape 兼容性**：input_features 和 input_labels 的 shape 必须一致（不支持广播）
- **维度约束**：支持 ND（仅2D）, NCHW（仅bfloat16）
- **计算轴约束**：沿 C 维（axis=1）进行 softmax 计算
- **输出一致性**：output_loss 与 output_backprop 的 dtype 与 input_features 一致
- **泛化支持**：支持所有合法输入场景，适配泛化数据验收要求
- **精度模式**：支持 high_precision 和 high_performance 两种精度模式

---

## 七、特性交叉分析

### 7.1 可维可测分析

- 提供完整的单元测试用例，覆盖常规场景、边界场景、泛化输入场景等所有功能场景
- 支持所有指定数据类型、合法 shape 的测试验证
- 提供配套的性能测试工具与精度验证脚本

### 7.2 精度标准/性能标准

| 验收标准 | 描述 |
|----------|------|
| 精度标准 | 严格符合 AscendOpTest 工具默认阈值，具体为：float32 最大绝对误差 ≤ 1e-5，float16 最大绝对误差 ≤ 1e-3，bfloat16 最大绝对误差 ≤ 1e-2 |
| 性能标准 | 1. 所有核参与计算场景下，性能不低于原 TBE 算子的 95%；<br>2. 针对 10us 以下的小 shape 场景，若存在 3us 以内的差值，将提供性能仿真图和分析结论 |

### 7.3 兼容性分析

新算子实现，与原 TBE 算子接口、功能完全对齐，不涉及兼容性问题。

---

## 八、版本信息

| 项目 | 版本 |
|------|------|
| 算子版本 | v1.0 |
| CANN 版本 | 算子开源仓指定版本 |
| 目标硬件 | Atlas A2 训练系列产品 |
| 开发语言 | Ascend C |

---

## 九、代码仓库

**上游开源仓地址**：https://gitcode.com/cann/ops-nn

**个人开发仓地址（fork 自上游开源仓）**：https://gitcode.com/bitwize/ops-nn/tree/feature/experimental/activation/softmax_cross_entropy_with_logits

---

## 十、交付件说明

本设计文档为验收交付件之一，配套交付件包含：

- 算子工程完整代码
- 多组 aclnn 调用测试代码
- 全场景测试用例文档
- 测试自验证报告（含测试执行日志、精度/性能验证截图）
- 算子 README 使用文档
