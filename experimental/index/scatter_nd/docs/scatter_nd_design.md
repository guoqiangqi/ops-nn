# **需求背景**

## **需求来源**

基于 CANN TBE 内置 ScatterNd 算子历史实现，使用 Ascend C 编程语言进行改造与优化，在 Atlas A2 / ascend910b 场景下补齐 experimental index 目录的算子能力，并与 TBE 的输入输出语义、类型、format、shape 校验和 scatter 累加流程保持对齐。

ScatterNd 算子用于将 `updates` 中的数据按 `indices` 指定的多维索引位置累加到输出 Tensor 上。该算子常用于稀疏更新、嵌入表查找更新、梯度累积等网络结构。

## **TBE 源码分析**

通过对 TBE 内置 ScatterNd 算子源码（`scatter_nd.py` 中 `check_input_params()`、`scatter_nd_compute_tiling()`、`scatter_nd_operator()` 函数）进行逐行分析，当前支持的能力与核心逻辑如下。

TBE算子源码路径：`${ASCEND_INSTALL_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/dynamic/scatter_nd.py`

算子原型路径：`${ASCEND_INSTALL_PATH}/opp/built-in/op_proto/inc/matrix_calculation_ops.h`

算子信息库路径：`${ASCEND_INSTALL_PATH}/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info-legacy.json`

910B kernel config路径：`${ASCEND_INSTALL_PATH}/opp/built-in/op_impl/ai_core/tbe/kernel/config/ascend910b/ops_legacy/scatter_nd.json`

### **1. 算子原型**

TBE 原型中 ScatterNd 定义如下：

```cpp
REG_OP(ScatterNd)
    .INPUT(indices, TensorType::IndexNumberType())
    .INPUT(x, TensorType::NumberType())
    .INPUT(shape, TensorType::IndexNumberType())
    .OUTPUT(y, TensorType::NumberType())
    .OP_END_FACTORY_REG(ScatterNd)
```

原型语义：

| **名称** | **类别** | **说明** |
| -------- | -------- | -------- |
| indices | 输入 | ND 索引 Tensor，IndexNumberType，最后一维为 indexDepth。 |
| x | 输入 | updates Tensor，NumberType，待累加的数据。 |
| shape | 输入 | 1-D 形状 Tensor，IndexNumberType，描述输出 y 的 shape。 |
| y | 输出 | 输出 Tensor，shape 由 `shape` 参数决定，dtype 与 x 一致。 |

计算公式：

```text
out = zeros(shape)
index_depth = indices.shape[-1]
for i in range(product(indices.shape[:-1])):
    out[indices[i, 0], ..., indices[i, index_depth - 1], ...] += updates[i, ...]
```

### **2. 支持的数据类型**

TBE 内置 ScatterNd 的 `check_input_params()` 中校验的数据类型为：

| **数据类型** | **字节大小** | **说明** |
| ------------ | ------------ | -------- |
| float16 | 2 | TBE 支持，910B 支持。 |
| float32 | 4 | TBE 支持，910B 支持。 |
| int32 | 4 | TBE 支持，910B 支持。 |
| int64 (indices) | 8 | TBE 支持 indices 为 int64，910B 支持。 |

910B kernel config 中预编译 bin 覆盖的 dtype / format 组合如下：

| **x dtype** | **indices dtype** | **shape dtype** | **x/y format** | **其他 format** |
| ----------- | ----------------- | --------------- | -------------- | --------------- |
| float16 | int32 / int64 | int32 / int64 | ND | ND |
| float32 | int32 / int64 | int32 / int64 | ND | ND |
| int32 | int32 / int64 | int32 / int64 | ND | ND |

说明：910B op info 中 `dynamicFormat.flag=true`，kernel config 只列出 ND 静态 bin，TBE 实现为纯 TIK 算子，不支持特殊 format 选择。

### **3. 支持的数据格式**

TBE ScatterNd 仅支持 ND 格式，不支持 NC1HWC0 等特殊 format。

| **场景** | **x/y format** | **indices/shape format** | **触发条件** |
| -------- | -------------- | ------------------------ | ------------ |
| 普通路径 | ND | ND | 所有场景 |

### **4. Shape 与属性约束**

TBE `check_input_params()` 和 `scatter_nd_dsl()` 中的 shape 校验规则如下：

| **约束项** | **规则** |
| ---------- | -------- |
| indices 维度 | 至少 1-D，最后一维为 `indexDepth`。 |
| indexDepth | `0 <= indexDepth <= rank(y)`。 |
| updates rank | `rank(x) == rank(indices) - 1 + rank(y) - indexDepth`。 |
| updates 前缀 | `x.shape[:rank(indices)-1] == indices.shape[:-1]`。 |
| updates 后缀 | `x.shape[rank(indices)-1:] == y.shape[indexDepth:]`。 |
| shape 维度 | 必须为 1-D，长度为 `rank(y)`。 |

TBE 使用 `check_equal(a, b)` 处理动态 shape：当 a 或 b 为 -1 时认为可通过；否则必须相等。

### **5. TBE 计算流程**

TBE ScatterNd 提供 TIK 和 DSL 两条实现路径，入口 `scatter_nd()` 根据平台能力自动选择：

1. 入口 `scatter_nd()` 判断 `api_check_support("tbe.dsl.vexp", "float32")`：
   - 不支持 → 走 `scatter_nd_tik()`（纯 TIK 实现，当前 Ascend C 对标路径）。
   - 支持 → 走 `scatter_nd_dsl()`（DSL 实现，`tbe.scatter_nd` + `auto_schedule`）。

2. TIK 路径 `ScatterNd.__init__()`：
   - `check_input_params()` 校验 dtype（indices=int32/int64, x=float16/float32/int32, shape=int32/int64）。
   - 校验 x 与 y dtype 一致，或 float16 x → float32 y（cast 场景）。
   - 读取 platform info（core_num, ub_size）。
   - 判断 `support_atomic`：`api_check_support("tik.set_atomic_add", updates_dtype)`。
   - 判断 `need_cast`：float16 updates + float32 out + atomic 支持。
   - 按 dtype 和 atomic 能力分配 UB buffer（updates_ub, indices_ub, var_ub 等）。
   - 初始化 GM Tensor（out_gm, tiling_gm, shape_gm, indices_gm, updates_gm）。

3. `scatter_nd_operator()` 调用 `scatter_nd_compute_tiling()`：
   - 从 tiling_gm 读取 35 个 int64 tiling 参数到 tiling_ub。
   - `tiling_args()` 解析参数（tiling_mode, indice_step, core_num, update_data_num 等）。
   - `for_range(0, core_num_var, block_num=core_num_var)` 启动多核并行。
   - 根据 `tiling_mode` 选择执行路径：mode 1-5 为 atomic，mode 6-15 为 non-atomic，mode 16 为 deepfm。

4. **Atomic 路径（mode 1-5）**：
   - `traversing_indices(mode)` 分批将 indices 从 GM 搬入 UB。
   - `move_indices()` 根据 mode 分发到不同分支：
     - mode 1：全部 updates 预读入 UB，每个 index 直接 `set_atomic_add` + `data_move`。
     - mode 2/5：`circulate_indices()` 循环每个 index，`get_var_read_index()` 计算行偏移，分核范围检查（`core_loop_index * indice_step <= var_read_index < (core_loop_index + 1) * indice_step`），`traversing_updates()` 内 `set_atomic_add` + `data_move`。
     - mode 3/4：单核特殊处理（UB 足够 / UB 不足）。
   - 核心操作：`set_atomic_add(set_atomic_add_value)` → `data_move(out_gm, updates_ub)` → `set_atomic_add(0)`。
   - cast 场景（float16→float32）：先 `vconv` 转换，再 atomic data_move。

5. **Non-atomic 路径（mode 6-15）**：
   - `traversing_indices(mode)` 分批将 indices 从 GM 搬入 UB。
   - `move_indices()` 根据 mode 分发到不同分支：
     - mode 6/7/8：32B 对齐场景，UB 缓存 var 和/或 updates，读-改-写。
     - mode 9/14/15：`circulate_indices_not_atomic()` 循环每个 index，分核范围检查，`traversing_var_mode9/14/15()` 读 var → add → 写回。
     - mode 10-13：less than one block 特殊处理。
   - 核心操作：`data_move(var_ub, out_gm)` → `vadd(var_ub, var_ub, updates_ub)` → `data_move(out_gm, var_ub)`。

6. **DeepFM 路径（mode 16）**：
   - `traversing_indices_deepfm()` 针对 deepfm 场景的特化优化。
   - 按 core 分配 indices 范围，循环读取并 `atomic_datamove()`。

7. 顶层 `scatter_nd_operator()` 使用 `BuildCCE` 编译 TIK kernel。

### **TBE 整体流程图**

```mermaid
flowchart TD
    A["scatter_nd(indices, x, shape, y, kernel_name, impl_mode)"] --> B{"api_check_support<br/>tbe.dsl.vexp float32?"}
    B -- 否 --> C["scatter_nd_tik()"]
    B -- 是 --> D["scatter_nd_dsl()<br/>tbe.scatter_nd + auto_schedule + build"]
    C --> E["ScatterNd.__init__()"]
    E --> F["check_input_params()<br/>dtype 校验"]
    F --> G["读取 platform info<br/>core_num / ub_size"]
    G --> H{"api_check_support<br/>tik.set_atomic_add?"}
    H -- 是 --> I["support_atomic = True<br/>need_cast 判断<br/>分配 atomic UB"]
    H -- 否 --> J["support_atomic = False<br/>分配 var_ub / updates_ub / indices_ub"]
    I --> K["scatter_nd_operator()"]
    J --> K
    K --> L["scatter_nd_compute_tiling()"]
    L --> M["tiling_gm -> tiling_ub<br/>tiling_args() 解析 35 个参数"]
    M --> N["for_range(0, core_num_var)<br/>多核并行"]
    N --> O{"tiling_mode"}
    O -- "1-5 atomic" --> P["traversing_indices(mode)"]
    P --> P1["move_indices()"]
    P1 --> P2{"mode"}
    P2 -- "1" --> P3["全部 updates 预读 UB<br/>每个 index 直接 atomic data_move"]
    P2 -- "2/5" --> P4["circulate_indices()<br/>get_var_read_index()<br/>分核范围检查<br/>traversing_updates() atomic"]
    P2 -- "3/4" --> P5["单核 atomic<br/>UB 足够/不足"]
    O -- "6-15 non-atomic" --> Q["traversing_indices(mode)"]
    Q --> Q1["move_indices()"]
    Q1 --> Q2{"mode"}
    Q2 -- "6/7/8" --> Q3["32B 对齐<br/>UB 存 var/update<br/>读-改-写"]
    Q2 -- "9/14/15" --> Q4["circulate_indices_not_atomic()<br/>分核范围检查<br/>traversing_var_mode9/14/15"]
    Q2 -- "10-13" --> Q5["less than one block<br/>特殊处理"]
    O -- "16 deepfm" --> R["traversing_indices_deepfm()<br/>deepfm 特化优化"]
    P3 --> S["BuildCCE 编译 TIK kernel"]
    P4 --> S
    P5 --> S
    Q3 --> S
    Q4 --> S
    Q5 --> S
    R --> S
```

# **需求分析**

## **外部组件依赖**

不涉及额外外部组件依赖。算子实现依赖 CANN / Ascend C 基础组件、ACLNN 调用框架、op_host tiling 框架和 kernel_operator。

## **内部适配模块**

适配 ACLNN 接口调用，补充 ScatterNd 在 experimental index 目录下的 Ascend C 设计。设计包含：

- op graph / op def 中声明 ScatterNd 输入、输出、dtype、format。
- op host 中完成 shape 推导、dtype / format / shape 校验、tiling 和分核策略。
- op kernel 中根据 tiling 信息完成 ND 索引展平、updates 分块搬运、atomic / row-partition / row-cache 累加。
- docs 中记录 TBE 来源、910B 能力、TBE 流程和 Ascend C 设计流程。

## **需求模块设计**

### **算子原型**

| **名称** | **类别** | **dtype** | **format** | **shape** | **介绍** |
| -------- | -------- | --------- | ---------- | --------- | -------- |
| indices | 输入 | int32 / int64 | ND | 1-8 维，最后一维为 indexDepth | ND 索引 Tensor。 |
| x | 输入 | float16 / float32 / int32 | ND | 1-8 维 | updates Tensor，待累加数据。 |
| shape | 输入 | int32 / int64 | ND | 1-D，长度为 rank(y) | 描述输出 y 的 shape。 |
| y | 输出 | 与 x 一致 | ND | 与 shape 参数描述一致 | 输出 Tensor。 |

说明：

- TBE / 910B 支持 `int64` 作为 indices 和 shape 的 dtype，当前 Ascend C 设计保留该支持。
- 当前设计不支持 float16 x -> float32 y 的 cast 场景（TBE 支持但当前 Ascend C 设计不覆盖）。

**属性**：无。

## **算子支持型号**

Atlas A2 训练系列产品 / Atlas 800I A2 推理产品（ascend910b）。

# **需求详细设计**

## **使能方式**

| **上层框架**     | **涉及的框架勾选** |
| ---------------- | ------------------ |
| TF训练/推理      |                    |
| Pytorch训练/推理 |                    |
| ATC推理          |                    |
| Aclnn直调        | √                  |
| OPAT调优         |                    |
| SGAT子图切分     |                    |

## **需求总体设计**

### **host侧设计方案**

ScatterNd host 侧负责完成输出 shape 推导、输入合法性校验、format 语义归一、tiling 计算和分核策略。

#### **1) InferShape**

ScatterNd 输出 shape 由 `shape` 输入参数决定：

```text
y.shape = shape (当 shape 为 const Tensor 时)
y.shape = [-1] (当 shape 非 const 时)
```

输出 y 的 dtype 与输入 x 保持一致。

#### **2) dtype 校验**

host tiling 阶段校验：

- x、y dtype 必须一致。
- indices、shape dtype 必须为 int32 或 int64。
- 首批 Ascend C 支持 `float16`、`float32`、`int32`。

#### **3) format 和 shape 语义**

当前设计仅支持 ND 格式，所有输入输出均为 ND。

shape 校验规则（`CheckScatterNdShape`）：

| **约束项** | **校验逻辑** |
| ---------- | ------------ |
| var / indices 空 | var 和 indices 必须至少 1-D。 |
| indexDepth | `0 <= indexDepth <= rank(var)`。 |
| updates rank | `rank(updates) == rank(indices) - 1 + rank(var) - indexDepth`。 |
| updates 前缀 | `updates.shape[:rank(indices)-1] == indices.shape[:-1]`。 |
| updates 后缀 | `updates.shape[rank(indices)-1:] == var.shape[indexDepth:]`。 |

#### **4) 分核策略**

分核策略根据 mode 选择不同的并行单元：

| **mode** | **并行单元** | **分核对象** |
| -------- | ------------ | ------------ |
| MODE_ATOMIC_BATCH (1) | updateRows | 按 updates 行分核，atomic add。 |
| MODE_ROW_CACHE (2) | varRows | 按 var 行分核，UB 缓存本地行。 |
| MODE_ROW_PARTITION (0) | varRows | 按 var 行分核，读改写。 |

- `atomicCoreNum = min(coreNum, updateRows)`（atomic batch 模式）。
- `coreNum = min(coreNum, varRows)`（row cache / row partition 模式）。
- 每核处理量由 `ceilDiv(parallelUnitNum, coreNum)` 计算。

#### **5) UB 容量计算**

UB 切分以 `usableUb = ubSize - RESERVED_UB_BYTES` 为可用容量。

```text
tileElems = AlignUp(usableUb / dtypeSize / 4, elemsPerBlock)
tileElems = min(tileElems, sliceSize)
```

Atomic batch 模式：

- `indexBytes = INDEX_TILE_NUM * indicesDtypeSize`
- `updateBytes = AlignUp(tileElems, elemsPerBlock) * dtypeSize`
- `batchBudgetElems = (usableUb - indexBytes - updateBytes) / dtypeSize`
- `batchRows = min(batchBudgetElems / rowStrideElems, maxIndexRowsPerTile, indicesPerAtomicCore)`
- 当 UB 能容纳双份 batch buffer 时启用 ping-pong 双缓冲（bufferNum = 2）。

Row cache 模式：

- `cacheElems = rowsPerCore * sliceSize`
- 当 `cacheBytes + indexBytes + updateBytes <= usableUb` 且 `sliceSize % elemsPerBlock == 0` 时启用。

### **kernel侧设计方案**

Kernel 侧执行 `Init` 和 `Process` 两个阶段，支持三种执行模式。

1. **初始化阶段（Init）**：
   - 读取 `ScatterNdTilingData`。
   - 初始化 varGM、indicesGM、updatesGM 的 `GlobalTensor`。
   - 分配 varBuf、updateBuf、indicesBuf 的 UB buffer。
   - 计算 `tileElemsAligned`、`cacheElemsAligned`、`elemsPerBlock`。

2. **ProcessRowPartition 模式**：
   - 每核负责一段连续的 var 行范围 `[rowStart, rowEnd)`。
   - 按 `maxRowsPerTile` 分批读入 indices。
   - 对每个 index，计算 `outputRow`，若在当前核范围内则执行 `AddUpdateSlice`。
   - `AddUpdateSlice` 将 var 行读入 UB，与 updates 逐元素相加，再写回 GM。

3. **ProcessAtomicByIndices 模式**：
   - 每核负责一段连续的 updates 行范围 `[idxStart, idxEnd)`。
   - 启用 `SetAtomicAdd<T>()`。
   - 对每个 index，计算 `outputRow`，直接将 updates slice atomic add 到 GM。

4. **ProcessAtomicBatchByIndices 模式（默认）**：
   - 每核负责一段连续的 updates 行范围。
   - 将一批 updates 行和对应的 indices 读入 UB。
   - 对每个 index，计算 `outputRow`，将 updates slice atomic add 到 GM。
   - 支持 ping-pong 双缓冲：当前批 atomic add 的同时，预读下一批 indices/updates。

5. **ProcessRowCache 模式**：
   - 每核负责一段连续的 var 行范围。
   - 将该范围内的所有 var 行一次性读入 UB 缓存。
   - 遍历所有 indices，对落在当前范围内的 var 行，在 UB 内直接累加 updates。
   - 最后将 UB 缓存一次性写回 GM。

6. **GetOutputRow 索引计算**：
   - `indexDepth == 0`：outputRow = 0。
   - `indexDepth == 1`：outputRow = indices[localRow]。
   - `indexDepth == 2`：outputRow = indices[base] * dataStrides[0] + indices[base+1]。
   - `indexDepth > 2`：循环计算 `sum(indices[base+dim] * dataStrides[dim])`。

### **Ascend C Kernel 流程图**

#### **1. Kernel 入口流程图**

```mermaid
flowchart TD
    A["ScatterNd kernel entry"] --> B{"tiling key"}
    B -- FP32_INT32 --> C["ScatterNd<float, int32_t>"]
    B -- FP32_INT64 --> D["ScatterNd<float, int64_t>"]
    B -- FP16_INT32 --> E["ScatterNd<half, int32_t>"]
    B -- FP16_INT64 --> F["ScatterNd<half, int64_t>"]
    B -- INT32_INT32 --> G["ScatterNd<int32_t, int32_t>"]
    B -- INT32_INT64 --> H["ScatterNd<int32_t, int64_t>"]
    C --> I["Init"]
    D --> I
    E --> I
    F --> I
    G --> I
    H --> I
    I --> J["Process"]
```

#### **2. Host Tiling 流程图**

```mermaid
flowchart TD
    A["ScatterNdTilingFunc"] --> B["CheckScatterNdShape"]
    B --> C["GetPlatformInfo<br/>coreNum / ubSize"]
    C --> D["计算 varRows / sliceSize / updateRows / indexDepth"]
    D --> E["计算 dataStrides"]
    E --> F["计算 tileElems 并 32B 对齐"]
    F --> G{"dtype == FLOAT/FLOAT16/INT32?"}
    G -- 是 --> H["计算 atomic batch 参数"]
    H --> I{"batchRows > 0?"}
    I -- 是 --> J["mode = MODE_ATOMIC_BATCH<br/>cacheElems = atomicBatchElems"]
    I -- 否 --> K["mode = MODE_ROW_PARTITION"]
    G -- 否 --> L{"sliceSize % elemsPerBlock == 0<br/>且 cache 能放入 UB?"}
    L -- 是 --> M["mode = MODE_ROW_CACHE<br/>cacheElems = rowsPerCore * sliceSize"]
    L -- 否 --> K
    J --> N["计算 usedCoreNum"]
    K --> N
    M --> N
    N --> O["SetBlockDim + SetTilingKey"]
```

#### **3. Init 流程图**

```mermaid
flowchart TD
    A["Init(indices, x, shape, y, tilingData)"] --> B["设置 varGM / indicesGM / updatesGM"]
    B --> C["读取 tilingData 参数"]
    C --> D["计算 tileElemsAligned / cacheElemsAligned / elemsPerBlock"]
    D --> E["coreId = GetBlockIdx()<br/>coreNum = tilingData.usedCoreNum"]
    E --> F["mode = tilingData.mode<br/>bufferNum = tilingData.bufferNum"]
    F --> G["初始化 pipe / varBuf / updateBuf / indicesBuf"]
```

#### **4. Process 主流程图**

```mermaid
flowchart TD
    A["Process"] --> B{"varNum == 0 或 updateRows == 0?"}
    B -- 是 --> C["直接返回"]
    B -- 否 --> D{"mode"}
    D -- "MODE_ROW_CACHE" --> E["ProcessRowCache"]
    D -- "MODE_ATOMIC_BATCH" --> F["ProcessAtomicBatchByIndices"]
    D -- "MODE_ROW_PARTITION" --> G["ProcessRowPartition"]
```

#### **5. Atomic Batch 流程图**

```mermaid
flowchart TD
    A["ProcessAtomicBatchByIndices"] --> B["计算 idxStart / idxEnd"]
    B --> C{"batchRows == 0?"}
    C -- 是 --> D["降级到 ProcessAtomicByIndices"]
    C -- 否 --> E{"bufferNum > 1?"}
    E -- 是 --> F["ProcessAtomicBatchDoubleBuffer"]
    E -- 否 --> G["SetAtomicAdd<T>"]
    G --> H["按 batchRows 分批处理"]
    H --> I["CopyInIndices"]
    I --> J["CopyInUpdateBatch"]
    J --> K["对每个 localIdx 计算 outputRow"]
    K --> L["AtomicAddUpdateSliceFromLocal"]
    L --> M["SetAtomicNone"]
```

#### **6. Double Buffer 流程图**

```mermaid
flowchart TD
    A["ProcessAtomicBatchDoubleBuffer"] --> B["SetAtomicAdd<T>"]
    B --> C["预读第一批 indices + updates"]
    C --> D{"当前批处理中"}
    D --> E["计算 outputRow"]
    E --> F["AtomicAddUpdateSliceFromLocal"]
    F --> G{"有下一批?"}
    G -- 是 --> H["异步预读下一批 indices + updates"]
    G -- 否 --> I["结束"]
    H --> D
    I --> J["SetAtomicNone"]
```

#### **7. Row Cache 流程图**

```mermaid
flowchart TD
    A["ProcessRowCache"] --> B["计算 rowStart / rowEnd"]
    B --> C["CopyInData: 将本地 var 行读入 UB"]
    C --> D["按 maxRowsPerTile 分批读 indices"]
    D --> E["对每个 index 计算 outputRow"]
    E --> F{"outputRow 在本地范围内?"}
    F -- 是 --> G["CopyIn updates slice"]
    G --> H["Add: varLocal += updatesLocal"]
    F -- 否 --> I["跳过"]
    H --> D
    I --> D
    D -- 无更多 --> J["CopyOutData: 将 UB 缓存写回 GM"]
```

#### **8. GetOutputRow 流程图**

```mermaid
flowchart TD
    A["GetOutputRow(localRow)"] --> B{"indexDepth"}
    B -- "0" --> C["return 0"]
    B -- "1" --> D["return indices[localRow]"]
    B -- "2" --> E["base = localRow * 2<br/>return indices[base]*dataStrides[0] + indices[base+1]"]
    B -- ">2" --> F["循环: sum(indices[base+dim] * dataStrides[dim])"]
```

## **支持硬件**

| **支持的芯片版本** | **涉及勾选** |
| ------------------ | ------------ |
| 香橙派OrangePi AIpro | |
| Atlas 200I/500 A2推理产品 | |
| Atlas 800I/T A2 | √ |

## **算子约束限制**

* 支持 ND 格式，暂不支持特殊 format。
* `indices` dtype 必须为 `int32` 或 `int64`。
* `x/updates` dtype 必须为 `float16`、`float32` 或 `int32`。
* `shape` dtype 必须为 `int32` 或 `int64`。
* `x` 与 `y` dtype 必须一致（暂不支持 float16 x -> float32 y cast）。
* `indexDepth` 必须在 `[0, rank(y)]` 范围内。
* `updates` rank 必须等于 `rank(indices) - 1 + rank(y) - indexDepth`。
* `updates` 前缀 shape 必须等于 `indices.shape[:-1]`。
* `updates` 后缀 shape 必须等于 `y.shape[indexDepth:]`。
* 当前任务不要求广播。
* 输出 y 的 shape 由 `shape` 输入参数决定。

# **特性交叉分析可维可测分析**

## **精度标准/性能标准**

| **验收标准** | **描述(不涉及说明原因)** | **标准来源** |
| ------------ | ------------------------ | ------------ |
| 精度标准 | 与 TBE 版本逐元素比对一致。 | 历史 TBE 对标 |
| 性能标准 | 不低于 TBE 版本 95%；TBE 10us 以内时 custom 与 TBE 差值不超过 3us。 | 历史 TBE 对标 |

## **关联的 Issue**

暂无。

## **文档更新**

本文档。

## **类型标签**

* [ ] Bug修复
* [ ] 新特性
* [ ] 性能优化
* [ ] 文档更新
* [x] 其他，请描述：社区任务算子设计文档
