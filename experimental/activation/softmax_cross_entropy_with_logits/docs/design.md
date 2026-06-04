# SoftmaxCrossEntropyWithLogits算子设计方案

## 1 需求分析

### 1.1 XXX算子现状分析

通过对昇腾CANN内置TBE算子的分析，当前SoftmaxCrossEntropyWithLogits算子支持的能力如下：

**当前实现分析**：
- 内置TBE算子已实现SoftmaxCrossEntropyWithLogits的完整功能，支持动态Shape。
- 支持数据类型：logits为fp16/fp32/bf16；labels为int32（稀疏索引）或fp16/fp32（概率分布）。
- 支持reduction属性：none/mean/sum。
- 支持Atlas 800I/T A2（ascend910b）及Atlas 300I A3（ascend910_93）平台。

**算子整体流程**：

```mermaid
graph TD
    A["输入logits"] --> B["计算max_trick: x_max = max(logits)"]
    B --> C["计算exp(x - x_max)"]
    C --> D["计算sum_exp"]
    D --> E["计算log_sum_exp = log(sum_exp) + x_max"]
    E --> F{"labels类型"}
    F --"稀疏int32"--> G["取logits[label]值"]
    F --"密集fp"--> H["计算dot(labels, logits)"]
    G --> I["loss = -logit_label + log_sum_exp"]
    H --> I
    I --> J{"reduction"}
    J --"none"--> K["输出每样本loss"]
    J --"mean"--> L["求和后除以batchSize"]
    J --"sum"--> M["求和"]
    L --> N["输出标量"]
    M --> N
    K --> O["返回结果"]
    N --> O
```

### 1.2 算子原型

1) 原型设计

| 名称 | 类别 | dtype | format | shape | 介绍 |
|------|------|-------|--------|-------|------|
| logits | 输入 | fp16/fp32/bf16 | ND | [..., num_classes] | 未归一化的预测分数 |
| labels | 输入 | int32/fp16/fp32 | ND | [...] 或 [..., num_classes] | 真实标签。int32为稀疏索引；浮点为概率分布 |
| reduction | 属性 | string | - | - | 规约模式：none/mean/sum，默认none |
| loss | 输出 | 同logits | ND | 同labels（none）或标量（mean/sum） | 交叉熵损失 |

2) 相关约束

- Atlas 800I/T A2、Atlas 300I A3训练/推理产品支持fp16、fp32、bf16数据类型。
- logits最后一维为num_classes，labels为稀疏索引时shape等于logits去掉最后一维。
- 暂不支持广播操作、int64和double数据类型。
- 空Tensor处理：reduction=none返回空Tensor；reduction=mean/sum返回标量0。

## 2 需求详细设计

### 2.1 需求总体设计

#### 2.1.1 整体流程图

```mermaid
graph TD
    A[Host Side 参数校验] --> B{空Tensor?}
    B -- 是 --> C[空Tensor边界处理]
    B -- 否 --> D[非连续转Contiguous]
    D --> E{reduction=none?}
    E -- 是 --> F[输出shape = labels shape]
    E -- 否 --> G[输出shape = 标量]
    F --> H[Host Tiling计算]
    G --> H
    H --> I[Kernel Launch]
    I --> J{reduction=none?}
    J -- 是 --> K[Kernel输出每样本loss]
    J -- 否 --> L[Kernel输出每样本loss + 跨核Reduce]
    K --> M{输出非连续?}
    L --> M
    M -- 是 --> N[l0op::ViewCopy]
    M -- 否 --> O[直接输出]
    N --> P[返回结果]
    O --> P
```

#### 2.1.2 Host侧设计

Host侧负责**参数校验、空Tensor处理、非连续内存转连续、Tiling参数计算、输出Shape校验**及**Kernel启动**。核心计算通过Ascend C单算子Kernel完成。

**1) 参数校验（CheckParams）**
- **空指针检查**：logits、labels、loss不得为null。
- **数据类型检查**：
  - logits支持DT_FLOAT16、DT_FLOAT、DT_BF16。
  - labels支持DT_INT32（稀疏索引）、DT_FLOAT16、DT_FLOAT（概率分布）。
  - loss必须与logits同dtype。
- **Shape维度检查**：logits最后一维为num_classes；labels为稀疏时shape等于logits去掉最后一维；labels为密集时shape与logits一致。
- **reduction合法性**：仅支持"none"、"mean"、"sum"。

**2) 空Tensor处理**
- 若logits或labels为空Tensor：reduction="none"输出空Tensor；reduction="mean"/"sum"输出标量0。

**3) 数据预处理**
- **Contiguous**：若输入内存非连续，调用l0op::Contiguous转为连续Tensor。

**4) Tiling参数计算**
Host侧通过TilingFunc向Kernel传递结构体：

```cpp
struct SoftmaxCrossEntropyWithLogitsTilingData {
    uint32_t batchSize;      // 外层样本数
    uint32_t numClasses;     // 类别数
    uint32_t blockBatchLen;  // 每个核处理的样本数
    uint32_t dtypeSize;      // 2=fp16, 4=fp32
    uint32_t labelsType;     // 0=sparse, 1=dense
    uint32_t reductionMode;  // 0=none, 1=mean, 2=sum
    uint32_t tileLen;        // UB分块大小
    uint32_t needTile;       // 是否需要分块
};
```

Tiling切分策略：
- **按batch维度切分**：batchSize均匀分配到所有AI Core。
- **UB分块**：若numClasses * dtypeSize超过UB安全空间（224KB），在Kernel内对numClasses维度做循环分块。

**5) 输出Shape校验**
- reduction="none"：loss shape等于labels shape。
- reduction="mean"/"sum"：loss shape为标量[]或[1]。

#### 2.1.3 Kernel侧设计

本算子采用**Ascend C单算子Kernel方案**实现，通过精细控制数据搬入、向量计算、数据搬出流程，达到与TBE实现一致或更优的性能。

**核函数计算流程**：

```mermaid
graph TD
    A["Kernel入口"] --> B["解析Tiling参数"]
    B --> C["计算当前核负责样本范围"]
    C --> D["申请UB内存"]
    D --> E["循环遍历每个样本"]
    E --> F["CopyIn: logits[i,:] from GM to UB"]
    F --> G["UB内求max: x_max"]
    G --> H["UB内逐元素: exp(x - x_max)"]
    H --> I["UB内求和: sum_exp"]
    I --> J["计算 log_sum = logsumexp + x_max"]
    J --> K{"labels类型?"}
    K --"稀疏int32"--> L["从GM读取label[i] 取logits[i,label[i]]值"]
    K --"密集fp"--> M["CopyIn labels[i,:] 计算dot(labels, logits)"]
    L --> N["计算样本loss = -logit_label + log_sum"]
    M --> N
    N --> O{"reduction=none?"}
    O --"是"--> P["CopyOut loss[i] to GM"]
    O --"否"--> Q["累加到本地累加器acc"]
    P --> E
    Q --> E
    E --"循环结束"--> R{"reduction=mean/sum?"}
    R --"是"--> S["当前核acc写入GM workspace"]
    R --"否"--> T["结束"]
    S --> T
```

**关键步骤说明**：

1. **UB内存分配**：使用TPipe管理UB内存，分配logitsBuf、expBuf、maxBuf、sumBuf、labelsBuf（dense模式）。

2. **CopyIn**：使用DataCopy将当前样本logits从GM搬入UB。若numClasses > tileLen，分多次搬入。

3. **求max**：在UB内计算该样本logits的最大值x_max，用于max-trick数值稳定。

4. **exp与求和**：
   - 调用AscendC::Sub做x - x_max。
   - 调用AscendC::Exp计算指数。
   - 调用AscendC::Add累加求和得到sum_exp。
   - 调用AscendC::Ln计算log(sum_exp)，最终log_sum_exp = log(sum_exp) + x_max。

5. **Labels处理**：
   - **稀疏模式（int32）**：直接GM标量读取label[i]，通过索引取logits[i, label]。
   - **密集模式（fp）**：labels概率分布搬入UB，与logits做Mul + ReduceSum计算dot积。

6. **Loss计算**：
   - 稀疏：loss = -logit_label + log_sum_exp
   - 密集：loss = -dot(labels, logits) + log_sum_exp

7. **Reduction处理**：
   - none：直接CopyOut每样本loss。
   - mean/sum：本地累加所有样本loss，写入GM workspace。核0做最终reduce，mean模式除以batchSize。

#### 2.1.4 优化思路与策略

**1) 向量化计算**
对numClasses维度的Sub、Exp、Add操作使用AscendC向量指令，保证32B对齐。向量指令一次处理16个fp16或8个fp32元素，充分利用AI Core SIMD能力。

**2) 双缓冲（Double Buffer）**
在numClasses分块场景下，使用PingPong机制隐藏数据搬运延迟。当前块计算时，异步预取下一块到UB另一缓冲区。

**3) Log-Sum-Exp融合**
在UB内完成max → sub → exp → sum → log → add(max)全流水线，避免中间结果回写GM。相比小算子拼接方案，减少至少3次GM读写。

**4) 稀疏Labels优化**
稀疏模式下避免将全量labels搬入UB，直接通过标量索引访问GM。相比密集模式，节省50%内存带宽和UB空间。

**5) 跨核Reduce优化**
mean/sum模式下，每个核写局部累加和到GM workspace，使用原子加或分块归约。避免全局同步，减少核间等待。

**6) TilingKey设计**
| TilingKey | 场景 | 说明 |
|-----------|------|------|
| 0 | numClasses * dtypeSize <= UB_SAFE_SIZE | 单样本完整加载到UB |
| 1 | numClasses * dtypeSize > UB_SAFE_SIZE | 对numClasses维度做UB内循环分块 |

### 2.2 算子约束限制

- **空Tensor**：reduction=none返回空Tensor；reduction=mean/sum返回标量0。
- **数据类型**：logits与loss必须同dtype；labels为int32时按稀疏索引处理，为浮点时按概率分布处理。
- **Shape约束**：logits最后一维为num_classes；稀疏labels shape等于logits去掉最后一维；密集labels shape与logits完全一致。
- **广播机制**：第一阶段暂不支持广播操作。
- **reduction**：mean模式下，空Tensor（batchSize=0）返回标量0。
- **数据连续性**：内部通过Contiguous保证计算连续性，对外不强制要求输入连续。
- **num_classes上限**：受UB大小限制，若numClasses过大，Kernel内自动分块。

## 3 可维可测分析

### 3.1 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
|----------|------|----------|
| 精度标准 | 与TBE内置算子或PyTorch F.cross_entropy结果对比，fp32绝对误差≤1e-6，fp16相对误差≤1e-3 | AscendOpTest默认阈值 |
| 性能标准 | 所有核参与计算场景下，性能不低于原TBE算子95% | 任务书要求 |
| 小shape豁免 | 10us以下场景相差3us内，提供性能仿真图证明Ascend C实现与TBE等价 | 任务书要求 |

### 3.2 兼容性分析
新算子，不涉及兼容性分析。

### 3.3 测试用例设计

**功能测试用例**：
1. 2D基础测试：logits=[32,10], labels=[32]（int32稀疏）, reduction=none/mean/sum
2. 高维测试：logits=[2,4,8,16], labels=[2,4,8]（int32）, reduction=none
3. 概率标签测试：logits=[64,100], labels=[64,100]（fp32 one-hot）, reduction=mean
4. 数据类型覆盖：fp16, fp32, bf16 logits × int32, fp16, fp32 labels
5. 边界测试：num_classes=1, num_classes=2, batchSize=1
6. 大类别测试：num_classes=32000, 验证UB分块逻辑
7. 空Tensor测试：batchSize=0

**精度测试用例**：
- 随机生成100组不同shape、dtype输入
- 与PyTorch F.cross_entropy或NumPy参考实现对比
- 重点验证：数值稳定性（大数值logits）、边界值（全0 logits）、随机分布

**性能测试用例**：
- 典型CV场景：[256,1000], [1024,1000], reduction=mean
- 典型NLP场景：[8192,32000], reduction=none
- 与TBE内置算子端到端性能对比
