# ScatterNdUpdateV2 算子设计文档

## 核心功能

将 `updates` 数据按 `indices` 指定的多维坐标写入 `var` 的对应位置。

```
var[indices[i, 0], indices[i, 1], ..., indices[i, k-1]] = updates[i]
```

---

## 关键限制

> 以下限制由硬件特性和数据类型决定，是理解本算子的核心。

| 限制 | 阈值 | 原因 |
|------|------|------|
| **LinearIndex 可用** | `totalLength <= 2^31-1` | 线性索引结果用 int32 存储 |
| **Sort 可用** | `totalLength <= 2^24-1` | Sort 使用 float32，只能精确表示 24 位整数 |

**totalLength 计算**：`totalLength = var.shape[0] * var.shape[1] * ... * var.shape[indexDim-1]`

---

## 执行模式（tilingKey）

| tilingKey | indices 类型 | LinearIndex | Sort | 场景说明 |
|-----------|-------------|-------------|------|----------|
| 10 | int32 | Y | N | 常规场景，线性索引 |
| 11 | int32 | Y | **Y（降序）** | 常规场景，线性索引 + 排序 |

---

## 两阶段处理流程

```
┌─────────────────┐     SyncAll     ┌─────────────────┐
│  LinearIndex    │ ──────────────► │    Scatter      │
│    Kernel       │                 │    Kernel       │
└─────────────────┘                 └─────────────────┘
    indices ──► linearIndices          updates ──► output
                + posIndices            (按 linearIndices 写入)
```

### 阶段一：LinearIndexKernel

**输入**：indices（多维坐标，形状 `[indexRow, indexDim]`）

**输出**：写入 workspace
- `linearIndices`：线性索引，int32，形状 `[indexRow]`
- `posIndices`：原始位置映射，int32，形状 `[indexRow]`

**线性索引计算**：
```
linearIndex = indices[i,0] * stride[0] + indices[i,1] * stride[1] + ... + indices[i,k-1] * stride[k-1]
stride[j] = var.shape[j+1] * var.shape[j+2] * ... * var.shape[k-1]
```

> **Sort 特性**：当 `isSort=true` 时，对 `linearIndices` 进行**降序稳定排序**，同时保持 `posIndices` 对应关系。

### 阶段二：Scatter Kernel

**输入**：updates、linearIndices、posIndices

**输出**：output

**确定性保证**：当 indices 重复时，保留**最后一次**对应索引的更新结果。

| 模式 | 实现方式 |
|------|----------|
| isSort=true | 二分查找定位 + 倒序遍历去重 |
| isSort=false | 直接遍历，后处理覆盖前处理 |

---

## 核心实现细节

### 1. Gather 操作的字节偏移

> **重要**：`Gather` API 使用的是**字节偏移**，不是元素偏移！

```cpp
// 正确：字节偏移
int32_t byteOffset = indexDim * sizeof(int);  // sizeof(int) = 4
Muls(rangeLocal, rangeLocal, byteOffset, computeRow);
// rangeLocal 现在存储的是字节偏移

// Gather 根据 rangeLocal 中的字节偏移从 indicesOriginLocal 读取数据
Gather(addTmpLocal, indicesOriginLocal, rangeLocalCasted, 0, computeRow);
```

### 2. Sort 降序特性

```cpp
// Sort API 默认是降序排序
Sort<float, true>(resLocal, indicesLocalFp32, posIdxULocal, sortTmpLocal, repeatTimes);
// 结果：indicesLocalFp32 中大的值排在前面
```

**降序的意义**：Scatter 阶段倒序遍历时，相同索引先处理原始位置靠后的更新，实现"保留最后一次更新"。

### 3. LinearIndexKernel 的 UB 布局

```
| indices(4K) | indicesOrigin(4K*indexDim) | addTmp(4K) | range(4K) | posIdx(4K) |
```

> **对齐要求**：所有 LocalTensor 起始地址需 32 字节对齐（8 个 int32）。

### 4. Scatter Kernel 的尾轴分块

当 `scatterLength > ubLengthForUpdates` 时，需要分块处理：

```
scatterTileLength = min(scatterLength, ubLengthForUpdates)
scatterTileNum = ceil(scatterLength / scatterTileLength)
```

分块时 `copyRow=1`，防止 UB 溢出。

---

## 文件结构

```
op_host/
├── scatter_nd_update_v2_tiling.cpp    # Tiling 逻辑
├── scatter_nd_update_v2_tiling.h      # Tiling 数据结构定义
└── scatter_nd_update_v2_def.cpp       # 算子定义

op_kernel/
├── scatter_nd_update_v2.cpp           # 入口，根据 tilingKey 分发
├── scatter_nd_update_v2_linear_index.h # LinearIndexKernel
├── scatter_nd_update_v2_no_sort.h     # ScatterNdUpdateV2KernelNoSort
└── scatter_nd_update_v2.h             # ScatterNdUpdateV2Kernel（排序模式）
```

---

## 快速参考

| 场景 | tilingKey | 关键点 |
|------|-----------|--------|
| 常规 int32 | 10/11 | LinearIndex 可用；Sort 仅当 `totalLength <= 2^24-1` |

**常见问题排查**：
- 结果错误 + indices 重复 → 检查确定性逻辑
