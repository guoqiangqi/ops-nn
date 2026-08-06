# TopKTopPSampleV2 算子交接文档

## 一、概述

TopKTopPSampleV2 是华为 CANN 算子库中的一个 NPU Kernel 算子，用于对输入词频 logits 进行 **TopK → TopP → MinP → Sample** 四级级联采样计算。该算子广泛用于大模型推理中的 token 采样生成阶段（如 LLM 解码器）。

算子目录：`ops-nn/index/top_k_top_p_sample_v2/`

---

## 二、算子功能

### 2.1 核心功能

根据输入词频 `logits [batch, voc_size]` 以及对应的采样参数（topK、topP、minP、q），对每个 batch 行执行级联采样：

| 采样阶段 | 说明 | 开启条件 |
|:---|:---|:---|
| **TopK 采样** | 取每行前 k 个最大值 | `1 <= topK <= min(ksMax, vocSize)` |
| **TopP 采样** | 对排序后的 Softmax 概率累积求和，截断至累积和 >= topP | `0 < topP < 1` |
| **MinP 采样** | 以最大概率值 × minP 为阈值，过滤低于阈值的 token | `0 < minP < 1` |
| **Q-Sample** | 对 TopK-TopP-MinP 采样后的结果除以 q 分布并取 ArgMax | `q != nullptr` |

四级采样可按需任意组合，支持 **12 种计算场景**（详见 README 中的场景表）。

### 2.2 输出模式

| 模式 | 条件 | 输出内容 |
|:---|:---|:---|
| 标准输出 | `isNeedSampleResult=false` | `logitsSelectIdx [batch]`：每个 batch 最终选中 token 的原始索引；`logitsTopKPSelect [batch, voc_size]`（可选） |
| 中间结果 | `isNeedSampleResult=true` | `logitsSortMasked [batch, voc_size]`：采样后的中间值；`logitsIdx [batch, voc_size]`：对应的原始索引 |

---

## 三、接口定义

### 3.1 输入张量

| 参数名 | 类型 | Shape | 说明 |
|:---|:---|:---|:---|
| `logits` | fp16/bf16/fp32 | [batch, voc_size] | 待采样的词频矩阵 |
| `topK` | int32 | [batch] | 每行 TopK 的 k 值 |
| `topP` | fp16/bf16/fp32 | [batch] | 每行 TopP 的 p 值 |
| `q`（可选） | fp32 | [batch, voc_size] | Q-Sample 的随机采样权重 |
| `minPs`（可选） | fp16/bf16/fp32 | [batch] | 每行 MinP 的阈值 |

### 3.2 输出张量

| 参数名 | 类型 | Shape |
|:---|:---|:---|
| `logitsSelectIdx` | int64 | [batch] |
| `logitsTopKPSelect` | float32 | [batch, voc_size] |
| `logitsIdx` | float32 | [batch, voc_size] |
| `logitsSortMasked` | int64 | [batch, voc_size] |

### 3.3 属性参数

| 属性 | 类型 | 默认值 | 说明 |
|:---|:---|:---|:---|
| `eps` | float | 1e-8 | 防止除零 |
| `isNeedLogits` | bool | false | 是否输出 logitsTopKPSelect |
| `topKGuess` | int32 | 32 | TopP 采样时的候选 logits 大小 |
| `ksMax` | int32 | 1024 | TopK 最大 k 值限制 |
| `inputIsLogits` | bool | true | 输入 logits 是否未经归一化 |
| `isNeedSampleResult` | bool | false | 是否输出中间结果 |

### 3.4 调用方式

两段式接口（与 CANN 标准一致）：
1. `aclnnTopKTopPSampleV2GetWorkspaceSize(...)` — 获取 workspace 大小和 executor
2. `aclnnTopKTopPSampleV2(workspace, ...)` — 执行计算

---

## 四、算法流程

### 4.1 整体处理流程

```
输入 logits [B, S]
    │
    ├──[TopK 使能?]──→ 分段归并 TopK 排序 → 取前 k 个最大值
    │       │
    │       └── 存于 localValueRs（值）/ localIndexRs（索引）
    │
    ├──[inputIsLogits?]──→ Softmax 归一化 → 存于 sampleLogitsLocal
    │
    ├──[TopP 使能?]──→ 累积概率求和 → 截断至累积和 >= topP
    │       │
    │       ├── 有前序 TopK → 在 local 上直接累积
    │       └── 无前序 TopK → GuessK 策略：
    │               ├── 先取 topKGuess 个最大 → 累积
    │               ├── 猜中则结束
    │               └── 未猜中 → 全排序 + Softmax + 累积
    │
    ├──[MinP 使能?]──→ maxValue × minP = 阈值
    │       │
    │       ├── minP >= 1 → 仅保留最大 token
    │       ├── 数据在 local → minPComputeLocal（标量比较）
    │       └── 数据在 GM → minPComputeGlobal（GatherMask 过滤）
    │
    ├──[isNeedLogits?]──→ 回填过滤后的 logits 到 dstLogitsGlobal
    │       │
    │       ├── 高占比(>70%) → CopyOutLogitsLocalOptimized（连续段批量搬运）
    │       └── 低占比 → CopyOutLogits（逐元素散点搬运）
    │
    └──[输出阶段]
            │
            ├── isNeedSampleResult → CopyOutMiddle（输出中间结果）
            ├── Q-Sample → probs / (q + eps) → ArgMax
            └── 普通模式 → ArgMax → CopyOutIndex
```

### 4.2 核心算法详解

#### 4.2.1 TopK 采样（分段归并 TopK）

为避免一次性对大行做全排序，采用 **分段归并策略**：

1. 将每行按 `INNER_LOOP_ELE = 8192` 分段
2. 第一段：全量排序（Sort32Block），取前 k 个
3. 后续段：以当前已知第 k 大值（firstTopk）为阈值，GatherMask 过滤出大于该值的数据，仅对过滤后的数据排序（Sort32BlockNext）
4. 多段结果通过 MergeSort 归并，最终取前 k 个

```
第一段 → Sort32Block → topK[0:k]
第二段 → GatherMask(> firstTopk) → Sort32BlockNext → MergeSort
第三段 → ...（同上）
```

#### 4.2.2 TopP 采样

在 Softmax 归一化后的概率分布上做累积求和，截断至累计概率 >= topP：

```
cumSum = 0
for i in range(kCount):
    cumSum += softmaxProb[i]
    if cumSum >= topP:
        topPNum = i + 1
        break
```

#### 4.2.3 MinP 采样

以最大值 × minP 为阈值，过滤低于阈值的 token：

```
minPThd = maxValue × minP
// 保留 >= minPThd 的 token，丢弃 < minPThd 的 token
```

- 本地路径：标量循环比较
- 全局路径：CompareScalar + GatherMask 密集排列

#### 4.2.4 Q-Sample

```
probsOpt = probs / (q + eps)
logitsSelectIdx = Index[ArgMax(probsOpt)]
```

---

## 五、实现架构

### 5.1 代码结构

```
top_k_top_p_sample_v2/
├── CMakeLists.txt                          # 顶层构建文件
├── README.md                               # 产品说明文档
├── docs/
│   └── aclnnTopKTopPSampleV2.md            # ACLNN 接口文档
├── examples/
│   └── test_aclnn_top_k_top_p_sample_v2.cpp # 调用示例
├── op_graph/
│   ├── CMakeLists.txt
│   ├── top_k_top_p_sample_v2_proto.h        # IR 图定义
│   └── fusion_pass/.gitkeep
├── op_host/
│   ├── CMakeLists.txt
│   ├── top_k_top_p_sample_v2_def.cpp        # 算子注册 + IR 定义
│   ├── top_k_top_p_sample_v2_tiling.cpp     # Tiling 计算逻辑（Host 侧）
│   ├── top_k_top_p_sample_v2_tiling.h       # Tiling 数据结构定义
│   └── config/
│       ├── ascend910_93/top_k_top_p_sample_v2_binary.json
│       ├── ascend910b/top_k_top_p_sample_v2_binary.json
│       └── ascend950/top_k_top_p_sample_v2_binary.json
├── op_kernel/
│   ├── top_k_top_p_sample_v2.cpp             # Kernel 入口（Device 侧）
│   ├── top_k_top_p_sample_v2.h               # 主 Kernel 类（Process + 所有计算逻辑）
│   ├── top_k_top_p_sample_v2_comm.h          # 公共定义（常量、工具函数、参数结构体）
│   └── top_k_top_p_sample_v2_sort_cumsum.h   # 全排序 + 累积求和子模块
└── tests/
    ├── st/aclnnTopKTopPSampleV2/             # 系统测试
    └── ut/                                    # 单元测试
```

### 5.2 三层架构

| 层级 | 文件 | 职责 |
|:---|:---|:---|
| **op_graph（图定义层）** | `top_k_top_p_sample_v2_proto.h` | 使用 `REG_OP` 宏注册 IR 算子，定义输入/输出/属性 |
| **op_host（Host 侧）** | `top_k_top_p_sample_v2_def.cpp` + `tiling.cpp/.h` | 算子注册、入参校验、Tiling 计算（确定分核策略、循环分块、workspace 大小） |
| **op_kernel（Device 侧）** | `top_k_top_p_sample_v2.cpp/.h` + `*_comm.h` + `*_sort_cumsum.h` | NPU Kernel 实现，在 AIV 核心上执行 |

---

## 六、核心模块实现

### 6.1 op_host 层

#### 6.1.1 算子注册（def.cpp）

在 `top_k_top_p_sample_v2_def.cpp` 中：
- 定义 5 个输入（3 必选 + 2 可选）、4 个输出、6 个属性
- 注册到 `ascend910b`、`ascend910_93`、`ascend950` 三款平台
- 支持动态 Shape、非连续 Tensor

#### 6.1.2 Tiling 模块（tiling.cpp）

`TopKTopPSampleV2Tiling::RunKernelTiling()` 流程：

1. **GetCompileInfo**：获取平台编译信息（VectorCore 数量、UB 大小、系统 workspace）
2. **GetAttr**：读取属性参数（eps、isNeedLogits、topKGuess、ksMax、inputIsLogits、isNeedSampleResult）
3. **校验**：CheckOpInputShape / CheckOpInputDtype / CheckOpOutputShape / CheckOpOutputDtype
4. **分核计算**：
   - `numCore = min(rowNum, vectorCoreNum)`
   - Head Core: `perHeadCoreRowNum = ceil(rowNum / numCore)`，分配较多行
   - Tail Core: `tailCoreRowNum = rowNum / numCore`，分配较少行
5. **循环分块**：
   - `innerLoopTime`：按 `INNER_LOOP_ELE = 8192` 对 voc_size 分块
   - `softmaxLoopTime`：按 `SOFTMAX_INNER_LOOP_ELE = 8192` 分块
   - `eightKPartNum`：按 `SORT_PER_MAX = 1024` 分块（全排序场景）
6. **Workspace 计算**：`rowNum × rowLen × sizeof(float) × 6`（6 倍中间缓冲区）
7. **调度模式**：isNeedSampleResult 或 isNeedLogits 时设为 BATCH_MODE

#### 6.1.3 Tiling 数据结构（tiling.h）

```cpp
BEGIN_TILING_DATA_DEF(TopKTopPSampleV2TilingData)
    // 分核参数: numCore, rowNum, rowLen, headCoreNum, perHeadCoreRowNum, tailCoreRowNum
    // 循环参数: innerLoopEle/Time/Tail/TailPad, softmaxLoopTime/Tail/TailPad
    // 排序参数: eightKPartNum/Tail/TailPad, mrgMode
    // 属性参数: eps, isNeedLogits, topKGuess, ksMAX, inputIsLogits, isNeedSampleResult
END_TILING_DATA_DEF;
```

### 6.2 op_kernel 层

#### 6.2.1 Kernel 入口（top_k_top_p_sample_v2.cpp）

`top_k_top_p_sample_v2` 入口函数：
1. 读取 Tiling 数据
2. 根据 TilingKey 选择数据类型模板（fp16 → key 1001 / bf16 → key 1027 / fp32 → key 1000）
3. 构造 `TopKTopPSampleV2Kernel<T>` → `Init()` → `Process()`

#### 6.2.2 主 Kernel 类（top_k_top_p_sample_v2.h）

`TopKTopPSampleV2Kernel<T>` 核心成员和方法：

**成员变量**：
- 6 个 UB Buffer（buf0~buf5），各 32KB
- 输入 GlobalTensor：`logitsGlobal`, `topKGlobal`, `topPGlobal`, `qGlobal`, `minPGlobal`
- 输出 GlobalTensor：`dstLogitsGlobal`, `dstIndexGlobal`, `dstLogitsSortMaskedGlobal`, `dstLogitsIdxGlobal`
- 中间 Workspace GlobalTensor：`logitsGlobalUser`, `sortPartGlobalUser`, `sortAllGlobalUser`, `srcIndexGlobalUser`
- 关键 LocalTensor：`localValueRs`（值）, `localIndexRs`（索引）, `sampleLogitsLocal`（Softmax 结果）
- 分核参数：`startTaskId`, `rtCoreRowNum`, `rowNum`, `rowLen`

**Process() 主循环**（逐行处理）：
```
for rowId in [0, rtCoreRowNum):
    1. 读取 topP[rowId], topK[rowId], minP[rowId]
    2. 判断 doTopKSample / doTopPSample / hasMinP
    3. if doTopK → TopKLoopProcess(rowId, kCount, logitsGlobal)
    4. if inputIsLogits → SoftMaxCompute / SoftMaxFullCompute
    5. if doTopK && doTopP → TopPCompute (local 累积)
    6. if !doTopK && doTopP → GuessK 策略 (SortAll 兜底)
    7. if hasMinP → minPComputeLocal / minPComputeGlobal
    8. if isNeedLogits → CopyOutLogits / CopyOutLogitsOptimized
    9. 输出阶段: CopyOutIndex / QSampleCompute / CopyOutMiddle
```

**关键子方法**：

| 方法 | 功能 |
|:---|:---|
| `TopKLoopProcess()` | 分段 TopK 采样（Sort32Block + Sort32BlockNext） |
| `SoftMaxCompute()` | Local 路径 Softmax（exp(x-max) / sum(exp)） |
| `SoftMaxFullCompute()` | 全行 Softmax + 可选 Q-Sample |
| `TopPCompute()` | 累积概率截断 |
| `minPComputeLocal()` | 片上 MinP 过滤（标量循环） |
| `minPComputeGlobal()` | GM 路径 MinP 过滤（GatherMask） |
| `CopyOutLogits()` | 逐元素回填 logits |
| `CopyOutLogitsOptimized()` | 连续段批量回填（>60% 占比） |
| `CopyOutLogitsLocalOptimized()` | 片上连续段批量回填（>70% 占比） |
| `QSampleCompute()` | Q-Sample 采样 |
| `CopyOutIndex()` | 输出选中索引 |
| `CopyOutMiddle()` | 输出中间结果 |

#### 6.2.3 排序子模块（sort_cumsum.h）

`TopKTopPSampleV2SortKernel<T>` 负责全排序 + 累积求和场景（GuessK 失败兜底 + CopyOutLogitsOptimized）：

| 方法 | 功能 |
|:---|:---|
| `SortSPartAll()` | 将每行按 1024 分段，每段独立排序 |
| `MrgSort4Que()` | 4 路归并排序（支持带回 Cumsum 的 TopP 截断和纯排序两种模式） |
| `MrgSortMQue()` | 多路归并（>4 路时递归归并） |
| `MrgSPartAll()` | 合拢所有分段归并结果 |
| `CumsumAndOut()` | 归并过程中做累积求和处理 TopP 截断 |
| `SortAll()` | 对外入口：SortSPartAll → MrgSPartAll |

#### 6.2.4 公共定义（comm.h）

- 常量：`INNER_LOOP_ELE = 8192`, `SOFTMAX_PER_LEN = 8192`, `S_PART_MIN_LEN = 1024`, `TOPK_MAX = 1024`
- 工具函数：`SafeCeil()`, `Align()`（片内版本）
- 参数结构体 `TOPKPParams`：传递排序/累积所需的行级参数

---

## 七、约束与注意事项

### 7.1 输入约束

| 约束项 | 说明 |
|:---|:---|
| logits 维度 | 仅支持 2 维 `[batch, voc_size]` |
| voc_size | 0 < vocSize <= 2^20 (1048576) |
| topK 有效范围 | 1 <= topK <= min(ksMax, 1024, vocSize) |
| ksMax | [1, 1024]，需 8 字节对齐 |
| 跳过 TopK | 传入 topK <= 0 或 topK > min(ksMaxAligned, 1024) |
| 跳过 TopP | topP >= 1 或 topP <= 0（保留 1 个 token） |
| 跳过 MinP | minPs = nullptr 或 minPs <= 0 |
| Q-Sample 互斥 | q 和 isNeedSampleResult 不能同时启用 |

### 7.2 数据类型限制

- `logits` / `topP` / `minPs`：必须数据类型一致（fp16 / bf16 / fp32）
- `topK`：仅 int32
- `q`：仅 float32
- 输出 logitsTopKPSelect / logitsSortMasked：固定 float32
- 输出 logitsSelectIdx / logitsIdx：固定 int64

### 7.3 workspace 大小

```
workspace = rowNum × rowLen × sizeof(float) × 6 + sysWorkspace
           ≈ B × S × 4 × 6 = 24 × B × S 字节
```
6 个 region 分别为：logitsGlobalUser、sortPartGlobalUser × 2、sortAllGlobalUser × 2、srcIndexGlobalUser。

### 7.4 性能优化要点

1. **分段 TopK**：避免全行排序，通过 GatherMask 过滤减少排序数据量
2. **GuessK 策略**：先取 topKGuess 个最大值判断是否满足 TopP，命中则跳过全排序
3. **占比自适应回填**：选中占比 > 70%（local）/ > 60%（global）时走连续段批量搬运，否则走逐元素散点
4. **CopyOutLogitsOptimized**：复用 SortAll 对列索引降序排序，识别连续段整段搬运，减少 MTE3 小包开销

---

## 八、产品支持

| 平台 | 支持 |
|:---|:---:|
| Ascend 950PR / 950DT | √ |
| Atlas A3 训练/推理系列 | √ |
| Atlas A2 训练/推理系列（Ascend 910B） | √ |
| Atlas 200I/500 A2 推理 | × |
| Atlas 推理系列 | × |
| Atlas 训练系列 | × |

---

## 九、测试

| 测试类型 | 目录 |
|:---|:---|
| 系统测试（ST） | `tests/st/aclnnTopKTopPSampleV2/` |
| 单元测试 - op_host | `tests/ut/op_host/test_top_k_top_p_sample_v2_tiling.cpp` |
| 单元测试 - op_kernel | `tests/ut/op_kernel/test_top_k_top_p_sample_v2.cpp` |
| 测试数据生成 | `tests/ut/op_kernel/top_k_top_p_sample_v2_data/gen_data.py` |

ST 测试通过 `executor_aclnnTopKTopPSampleV2.py` 和 `atk_aclnnTopKTopPSampleV2.json` 配置化执行。
