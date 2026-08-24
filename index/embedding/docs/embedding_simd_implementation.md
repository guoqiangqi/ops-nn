# Embedding 算子 SIMD 模板实现方案说明书

## 1. 算子功能详细介绍

### 1.1 功能概述

Embedding 算子是深度学习中常用的基础算子，用于将离散的索引（如 token id）映射为连续的向量表示。其本质是一个**按索引查表**操作，等价于 `Gather(axis=0)`。

### 1.2 数学公式

给定权重表 `weight`（shape `[num_embeddings, embedding_dim]`）和索引张量 `indices`（任意维度），输出 `y`：

```
y[i, ..., k] = weight[indices[i, ...], k]
```

即对于 `indices` 中的每个索引值 `idx`，从 `weight` 的第 `idx` 行取出 `embedding_dim` 个元素，拼成 `y`。

**参数说明：**

| 符号 | 含义 | 对应代码/Tiling 字段 | 说明 |
|------|------|---------------------|------|
| `weight` | 权重表（查找表） | 输入 `x` | 2D 张量，每行代表一个 embedding 向量 |
| `num_embeddings` | 权重表行数（词表大小） | `gatherDimSize` | 决定合法索引范围 `[0, num_embeddings)` |
| `embedding_dim` | 每个向量的维度 | `innerSize` | 权重表列数，即一行包含的元素个数 |
| `indices` | 索引张量 | 输入 `indices` | 任意维度，元素值为指向 `weight` 行的索引 |
| `i, ...` | `indices` 的多维下标 | — | 遍历 `indices` 的每一个元素位置 |
| `indices[i, ...]` | 取出的索引值 | `idx` / `index` | 一个标量，决定从 `weight` 取哪一行 |
| `k` | 向量内元素下标 | — | 取值范围 `[0, embedding_dim)` |
| `y` | 输出张量 | 输出 `y` | shape = `indices.shape + [embedding_dim]` |

**示例：** 若 `weight` shape 为 `[10, 4]`（10 个词，每个词 4 维向量），`indices` shape 为 `[3]`（3 个 token id），则输出 `y` shape 为 `[3, 4]`：`y[i]` 即 `weight[indices[i]]`，取索引指向的第 `indices[i]` 行共 4 个元素。

### 1.3 输入输出

| 参数 | 名称 | 类型 | 约束 |
|------|------|------|------|
| 输入0 | weight (x) | Tensor | 支持 fp32/fp16/bf16/int8/uint8/int16/uint16/int32/uint32/int64/uint64/bool/complex64/complex32/double |
| 输入1 | indices | Tensor | 仅支持 int32/int64 |
| 输出0 | y | Tensor | 与 weight 相同 dtype |

**Shape 约束：**
- `weight`: 2D `[gatherDimSize, innerSize]`
- `indices`: 任意维度，元素值为 `[0, gatherDimSize)` 范围内的索引
- `y`: `indices.shape + [innerSize]`

### 1.4 连续与非连续场景

| 场景 | 条件 | 说明 |
|------|------|------|
| 连续 | weight 和 indices 在内存中物理连续 | 最常见场景，性能最优 |
| 非连续 | weight 或 indices 为 view tensor，stride 非连续 | 如 slice/transpose 产生的非连续张量 |

### 1.5 与 GatherV2 的区别

| 维度 | Embedding | GatherV2 |
|------|-----------|----------|
| axis | 固定 axis=0 | 可指定任意 axis |
| batch_dims | 不支持 | 支持 |
| negative_index_support | 不支持 | 支持 |
| weight 维度 | 固定 2D | 任意维度 |
| padding_idx / max_norm | CANN 未实现 | N/A |

---

## 2. 实现架构

### 2.1 整体架构

```
┌─────────────────────────────────────────────────────────────┐
│                    Embedding 算子模板体系                     │
├──────────────────────┬──────────────────────────────────────┤
│   非连续模板 (优先级0) │         连续模板 (优先级1)            │
│  EmbeddingNoContiguous│       EmbeddingTilingBase            │
│    Tiling             │                                      │
│                      │                                      │
│  ┌─────┬──────────┐  │  ┌──────────┬────────────┐          │
│  │SIMD │   SIMT   │  │  │   SIMD   │    SIMT    │          │
│  │     │          │  │  │ two_dim  │  two_dim   │          │
│  │151~ │ 101~118  │  │  │1000000299│2000000001~8│          │
│  │168  │          │  │  │          │            │          │
│  └─────┴──────────┘  │  └──────────┴────────────┘          │
└──────────────────────┴──────────────────────────────────────┘
```

### 2.2 模板选择优先级

模板调度器按优先级从低到高依次匹配 `IsCapable()`：

1. **优先级 0：`EmbeddingNoContiguousTiling`**
   - `IsCapable()`: weight 或 indices 非连续 && 均为 2D
   - 内部 dispatch：`IsSimdNoContiguous()` → SIMD（tilingKey 151~168）/ SIMT（tilingKey 101~118）

2. **优先级 1：`EmbeddingTilingBase`**
   - `IsCapable()`: true（兜底）
   - 内部 dispatch：`IsSimdTwoDim()` → SIMD（tilingKey 1000000299）/ SIMT（tilingKey 2000000001~8）

### 2.3 文件结构

```
index/embedding/
├── op_host/arch35/
│   ├── embedding_tiling.cpp              ← 连续场景 base dispatch + 入口注册
│   ├── embedding_tiling_simt.h           ← 类声明 + SIMT/SIMD tiling data 结构
│   ├── embedding_tiling_simt.cpp         ← 纯 SIMT: SimtTwoDimTiling / IsSimtTwoDim
│   ├── embedding_tiling_simd.h           ← 连续 SIMD tiling data 结构
│   ├── embedding_tiling_simd.cpp         ← 连续 SIMD: IsSimdTwoDim / SimdTwoDimTiling
│   ├── embedding_no_contiguous_tiling.h  ← 非连续 tiling 类声明
│   ├── embedding_no_contiguous_tiling.cpp← 非连续 tiling: SIMT + SIMD dispatch
│   └── embedding_no_contiguous_simd_tiling.h ← 非连续 SIMD tiling data 结构
├── op_kernel/
│   ├── embedding.cpp                     ← kernel 入口 dispatch
│   └── arch35/
│       ├── embedding_simt_two_dim.h      ← 连续 SIMT kernel
│       ├── embedding_simd_two_dim.h      ← 连续 SIMD kernel (新增)
│       ├── embedding_simt_no_contiguous.h← 非连续 SIMT kernel
│       └── embedding_simd_no_contiguous.h← 非连续 SIMD kernel (新增)
├── op_host/
│   ├── embedding_def.cpp                 ← 算子定义
│   └── embedding_infershape.cpp          ← shape 推导
├── op_api/
│   ├── aclnn_embedding.cpp/.h            ← ACL API
│   └── embedding.cpp/.h                  ← 高级 API
└── op_graph/
    └── embedding_proto.h                 ← 算子原型注册
```

---

## 3. TilingKey 编码

### 3.1 连续场景

| 模板 | TilingKey | 编码规则 |
|------|-----------|----------|
| 连续 SIMD two_dim | 1000000299 | 固定值 |
| 连续 SIMT two_dim | 2000000001~2000000008 | 2000000000 + improveDtypeSize |

### 3.2 非连续场景

| 模板 | TilingKey | 编码规则 |
|------|-----------|----------|
| 非连续 SIMD | 151~168 | 150 + enableInt64×10 + dtypeSize |
| 非连续 SIMT | 101~118 | 100 + enableInt64×10 + dtypeSize |

**dtypeSize 映射：**
- B8 (int8/uint8/bool): 1
- B16 (fp16/bf16/int16/uint16): 2
- B32 (fp32/int32/uint32): 4
- B64 (fp64/int64/uint64/complex64): 8

**enableInt64：** 当 weight/indices/y 的 `shape×stride` 超过 INT32_MAX 时为 1（使用 int64 地址），否则为 0。

---

## 4. SIMD 模板实现详解

### 4.1 连续 SIMD Two Dim（`embedding_simd_two_dim.h`）

#### 4.1.1 适用条件

- `batchSize == 1 && outerSize == 1`（weight 为 2D）
- `innerSize × improveDtypeSize >= SIMD_TWO_DIM_THRES`
- `gatherSize >= RATIO_THRES`

#### 4.1.2 核心逻辑

**数据搬运：** 使用 `int8_t` 类型 + `dtypeSize` 字节级操作，统一处理所有 dtype。`XDtypeImprove` 会将小 dtype 提升以减少搬运次数。

**index 计算：**
```
xIndex = indices[gatherIdx] × innerSize
offset = xIndex × dtypeSize  （字节偏移）
```

**UB 切分策略：**
- `NoSplitColProcess`：当一行数据（`colsAlign`）能放入 UB 时，一次处理多行
- `SplitColProcess`：当一行数据放不下 UB 时，按 `maxElement` 切列处理

**行内复用优化：** 维护 3 级历史缓存（preIdx0/1/2 + backOffset0/1/2），当当前行 xIndex 与最近 3 行某行相同时，直接从 UB 内 Copy，避免重复 GM 读取。

**indices 懒加载：** `GetIndex` 采用滑动窗口策略，将 indices 批量 `DataCopyPad` 加载到 `indexBuf_` UB 缓存，再用 scalar `GetValue` 逐元素读取。`indiceFactor` 控制 UB 缓存大小。

**事件同步：**
- `MTE3_V`：上一轮 MTE3 搬出完成后，本轮 Vector 计算才能开始
- `MTE2_V`：GM→UB 搬入完成后，UB 内 Copy 才能执行
- `V_MTE3`：Vector 计算完成后，MTE3 才能搬出
- `MTE2_S`：indices 从 GM 加载到 UB 后，Scalar 才能 GetValue

#### 4.1.3 分核策略

```
blockFactor = gatherSize / aivNum
tailBlockFactor = gatherSize % aivNum
needCoreNum = blockFactor > 0 ? aivNum : tailBlockFactor
```

前 `tailBlockFactor` 个核各处理 `blockFactor + 1` 个元素，其余核处理 `blockFactor` 个。

#### 4.1.4 UB 空间计算

```
ubAvailable = (ubSize - INDICES_SIZE) / ubBlockSize × ubBlockSize / improveDtypeSize / BUFFER_NUM
indiceFactor = INDICES_SIZE / indicesDtypeSize
```

- `INDICES_SIZE = 8192`（固定 indices UB 缓存大小）
- `BUFFER_NUM = 2`（双 buffer）

### 4.2 非连续 SIMD No Contiguous（`embedding_simd_no_contiguous.h`）

#### 4.2.1 适用条件

- weight 或 indices 为 view tensor（stride 非连续）
- weight 和 indices 均为 2D
- `innerSize × xDtypeSize >= SIMD_TWO_DIM_THRES`

#### 4.2.2 与连续版的核心区别

| 维度 | 连续 SIMD | 非连续 SIMD |
|------|-----------|-------------|
| xIndex 计算 | `index × innerSize` | `index × xDim0Stride`（stride 可能 ≠ innerSize） |
| indices 读取 | 批量 DataCopyPad（连续） | 3 级策略（见下） |
| x 数据搬运 | DataCopyPad（srcStride=0） | 分 xDim1Stride==1 / !=1 两种路径 |
| UB 缓存 | indexBuf_ + 滑动窗口 | indexBuf_ + 3 级加载策略 |

#### 4.2.3 indices 读取 3 级策略

**第 1 级**（`indicesDim0Stride == indicesDim1Size && indicesDim1Stride == 1`）：
- indices 完全连续，直接批量 `DataCopyPad`

**第 2 级**（`indicesDim1Stride == 1`，dim0 stride 非连续）：
- indices 内维连续，逐行 `DataCopyPad`，每行起始偏移 = `dim0Idx × indicesDim0Stride`

**第 3 级**（`indicesDim1Stride != 1`，全非连续）：
- fallback 到 scalar `GetValue` 逐元素从 GM 读取

加载完成后统一做 `MTE2_S` 同步，再用 `GetValue` 从 UB 读取。

#### 4.2.4 x 数据搬运策略

**`xDim1Stride == 1`（内维连续）：**
```
CopyInContiguous(xLocal, xGm_, xBaseOffset, 1, innerSize × dtypeSize)
```
等价于连续版的整行 DataCopyPad。

**`xDim1Stride != 1`（内维非连续）：**
```
CopyInNoContiguous<int8_t>(xLocal, xGm_, xBaseOffset,
                            innerSize,           // blockCount = 元素数
                            dtypeSize,           // blockLen = 每元素字节数
                            (xDim1Stride-1) × dtypeSize)  // srcStride = 间隔字节数
```
使用 `DataCopyPad` 的 `srcStride` 参数，每个 block 搬 `dtypeSize` 字节（一个元素），block 间隔 `(xDim1Stride-1) × dtypeSize` 字节。参照 `inplace_index_add` 算子的 `CopyInNoContiguous` 实现。

#### 4.2.5 index 计算公式

```
gatherIdx → 分解为 indices 的二维坐标：
  dim0Idx = gatherIdx / indicesDim1Size
  dim1Idx = gatherIdx % indicesDim1Size

查 indices 表：
  indicesIdx = dim0Idx × indicesDim0Stride + dim1Idx × indicesDim1Stride
  indexValue = indices[indicesIdx]

计算 x 偏移：
  xBaseOffset = indexValue × xDim0Stride × dtypeSize  （字节偏移）
```

#### 4.2.6 分核策略

与非连续 SIMT 一致，按 `gatherSize`（indices 元素总数）分核：
```
blockFactor = gatherSize / aivNum
tailBlockFactor = gatherSize % aivNum
```

---

## 5. TilingData 结构定义

### 5.1 连续 SIMD（`EmbeddingTilingDataSimdTwoDim`）

| 字段 | 类型 | 说明 |
|------|------|------|
| needCoreNum | int16_t | 实际使用的核数 |
| indiceFactor | int32_t | indices UB 缓存容量（元素数） |
| dtypeSize | int32_t | 提升后的 dtype 字节数（XDtypeImprove） |
| gatherDimSize | int64_t | weight 第 0 维大小（词表大小） |
| gatherSize | int64_t | indices 元素总数 |
| innerSize | int64_t | weight 第 1 维大小（embedding_dim） |
| blockFactor | int64_t | 每核处理的元素数 |
| tailBlockFactor | int64_t | 尾核处理的元素数 |
| maxElement | int64_t | UB 单 buffer 最大元素数 |

### 5.2 非连续 SIMD（`EmbeddingNoContiguousSimdTilingData`）

| 字段 | 类型 | 说明 |
|------|------|------|
| needCoreNum | int16_t | 实际使用的核数 |
| indiceFactor | int32_t | indices UB 缓存容量 |
| dtypeSize | int32_t | 原始 dtype 字节数（非连续不做 XDtypeImprove） |
| gatherDimSize | int64_t | weight 第 0 维大小 |
| gatherSize | int64_t | indices 元素总数 |
| innerSize | int64_t | weight 第 1 维大小 |
| indicesDim1Size | int64_t | indices 第 1 维大小 |
| xDim0Stride | int64_t | weight 第 0 维 stride（元素数） |
| xDim1Stride | int64_t | weight 第 1 维 stride（元素数） |
| indicesDim0Stride | int64_t | indices 第 0 维 stride |
| indicesDim1Stride | int64_t | indices 第 1 维 stride |
| blockFactor | int64_t | 每核处理的元素数 |
| tailBlockFactor | int64_t | 尾核处理的元素数 |
| maxElement | int64_t | UB 单 buffer 最大元素数 |

---

## 6. 越界处理

当 `index < 0 || index >= gatherDimSize` 时，输出对应位置填 0：
```
Duplicate<int8_t>(xLocal[...], 0, innerSize × dtypeSize)
```

---

## 7. XDtypeImprove 机制

当 weight 尾维字节数能被更大 dtype 整除时，提升 dtype 以减少搬运次数：

| 原始 dtype | 原始 size | 提升条件 | 提升后 size |
|------------|-----------|----------|-------------|
| int8/uint8/bool | 1 | lastAxisBytes % 8 == 0 | 8 (B64) |
| int8/uint8/bool | 1 | lastAxisBytes % 4 == 0 | 4 (B32) |
| int8/uint8/bool | 1 | lastAxisBytes % 2 == 0 | 2 (B16) |
| fp16/bf16/int16 | 2 | lastAxisBytes % 8 == 0 | 8 (B64) |
| fp16/bf16/int16 | 2 | lastAxisBytes % 4 == 0 | 4 (B32) |
| fp32/int32 | 4 | lastAxisBytes % 8 == 0 | 8 (B64) |

提升后 `innerSize` 按比例缩小：`innerSize = innerSize / (improveDtypeSize / originalDtypeSize)`

**注意：** 非连续场景不做 XDtypeImprove，`dtypeSize` 使用原始值。

---

## 8. 参考实现对照

| 参考算子 | 参考文件 | 参考内容 |
|----------|----------|----------|
| GatherV2 | `gather_v2_simd_two_dim.h` | 连续 SIMD kernel 框架（NoSplitCol/SplitCol/行复用/indices 懒加载） |
| GatherV2 | `gather_v2_tiling.cpp` | SIMD tiling 计算（blockFactor/ubAviable/indiceFactor） |
| GatherND | `gather_nd_simd.h` | indices UB 缓存 + MTE2_S 同步模式 |
| InplaceIndexAdd | `inplace_index_add_common.h` | `CopyInNoContiguous`（DataCopyPad 带 srcStride）非连续搬运方式 |
| Index | `index_simd.h` | indices 批量加载到 UB + scalar GetValue 读取模式 |

---

## 9. 性能考量

### 9.1 SIMD vs SIMT 选择

| 场景 | SIMD 优势 | SIMT 优势 |
|------|-----------|-----------|
| innerSize 大 | DataCopyPad 批量搬运效率高 | - |
| innerSize 小 | - | 逐元素并行更灵活，无行级开销 |
| 重复 index 多 | 3 级行复用 cache | - |
| 非连续 x | DataCopyPad srcStride | SIMT 逐元素 scalar 更简单 |

### 9.2 阈值设置

当前测试阈值（低阈值，用于精度验证）：
- `SIMD_TWO_DIM_THRES = 16`
- `RATIO_THRES = 1`

建议合入阈值（性能不退化）：
- `SIMD_TWO_DIM_THRES = 256`（或 `512`）
- `RATIO_THRES = 32`

GatherV2 原始阈值为 `2048`，embedding 可适当激进但不应低于 `256`。

---

## 10. 精度验证

### 10.1 已验证

- 连续 SIMD two_dim：36 个 ST 用例精度全通过
- 覆盖 dtype：fp32/fp16/bf16/int8/int16/int32/int64/uint8/bool
- 覆盖 indices dtype：int32/int64

### 10.2 待验证

- 非连续 SIMD no_contiguous：需构造 view tensor（stride 非连续）的测试用例
- 构造方式：`no_contiguous_type` 设为非 0 值，使 weight/indices 成为 view tensor

### 10.3 精度保障措施

1. **字节级统一处理**：所有 dtype 用 `int8_t` + `dtypeSize` 操作，避免类型转换精度损失
2. **越界填零**：index 超出 `[0, gatherDimSize)` 范围时输出填 0
3. **srcStride 正确性**：非连续搬运的 `srcStride = (xDim1Stride - 1) × dtypeSize`，确保多字节 dtype 偏移正确
4. **事件同步完备**：MTE2_S/MTE2_V/MTE3_V/V_MTE3 四类同步覆盖所有数据依赖

---

## 11. 后续优化方向

1. **阈值调优**：根据 perf 数据确定最优 SIMD/SIMT 切分阈值
2. **非连续 indices 全非连续场景优化**：当前第 3 级 fallback 到 scalar GetValue，可考虑逐行 DataCopyPad + UB 内 gather
3. **非连续 XDtypeImprove 支持**：当前非连续场景不做 dtype 提升，可扩展支持
4. **MicroAPI vgather**：参照 `gather_v2_simd_last_gather.h`，使用 `MicroAPI::DataCopyGather` 指令进一步加速
5. **多核负载均衡**：当前按 gatherSize 均匀分核，可考虑按实际数据量动态调整
