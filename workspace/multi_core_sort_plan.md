# 确定性 Sort 多核 Segment-Merge 优化计划

## 一、目标

将确定性排序从单核升级为多核 Segment-Merge（参照 sort_design_pattern §4），利用全部 AI Core 并行排序。

| 指标 | 当前（单核） | 目标（4核） | 目标（所有核） |
|------|-----------|-----------|-------------|
| 131K 确定性耗时 | 149 ms | ~40 ms | ~10-15 ms |
| 12.6M 确定性耗时 | — | — | ~200-400 ms |
| 确定性精度 | 100%/100% | 100%/100% | 100%/100% |
| Workspace | 3 MB | 12 MB (×4) | needCoreNum × perCore |

---

## 二、Segment-Merge 算法

### 2.1 原理

```python
# Phase 1: 所有核并行排序自己的 segment
for core in range(needCoreNum):
    segStart = core * perCoreElements
    segSize = min(perCoreElements, N - segStart)
    sort(segStart, segSize)  # 本核 segment 排序

SyncAll() + dcci flush

# Phase 2: core 0 做 log₂(needCoreNum) 轮 merge
blockSize = perCoreElements
while blockSize < N:
    for pair in merge_pairs(blockSize):
        merge adjacent sorted blocks (2 × blockSize)
    blockSize *= 2
```

### 2.2 为什么正确

每个 element 的 sortKey 是最终排序键。Phase 1 将每个 segment 内部分排序。Phase 2 用 merge sort 的自底向上合并保证全局有序。

---

## 三、VF 架构变更

### 3.1 当前架构

```
VF1: InitMarker        — 所有核并行，各写不同 argOut 区域
SyncAll + dcci
VF2: ComputeSortKeys    — 所有核并行，写入同一个 workspace (竞态！)
SyncAll
VF3: SortByKey          — 仅 core 0 (blockIdx.x != 0 return)
SyncAll + dcci
VF4: OrderedReduce      — 仅 core 0 thread 0
```

### 3.2 优化后架构

```
VF1: InitMarker         — 所有核并行
SyncAll

VF2: ComputeSortKeys    — 所有核并行，写入 workspace（各核不同偏移，无竞态）
SyncAll

VF3: PerCoreSort        — 所有核并行，各核排序自己的 workspace segment
                         (dcci flush 自己的 segment 末尾)
SyncAll

VF4: MergeSegments      — 仅 core 0，合并所有 segments 到全局有序
SyncAll + dcci

VF5: OrderedReduce      — 仅 core 0 thread 0，顺序扫描
```

**5 VF + 4 SyncAll**（当前 4VF+3SyncAll → 多 1 个 VF + SyncAll）

---

## 四、Workspace 布局

### 4.1 Per-Core 分区（Phase 1-3 使用）

```
Core 0: [keysA_0][valsA_0][keysB_0][valsB_0]
Core 1: [keysA_1][valsA_1][keysB_1][valsB_1]
...
Core N: [keysA_N][valsA_N][keysB_N][valsB_N]
```

每核有独立 4 buffer 用于排序，互不干扰。

### 4.2 全局 Merge Workspace（Phase 4 使用）

Core 0 做全局 merge，需要额外的全局 ping-pong 缓冲：

```
[Global Keys A]  (N elements)
[Global Vals A]  (N elements)
[Global Keys B]  (N elements)
[Global Vals B]  (N elements)
```

或者直接复用 per-core workspace 中 core 0 的区域（排序后 core 0 的数据不完整，需要重新合并）。

**推荐方案：Phase 3 完成后，所有 sorted segment 的数据即为 merge 的输入，Phase 4 在原位（per-core workspace）上进行 merge。Merge 阶段只需要 core 0 的工作空间，其他 core 不再使用。**

```
Phase 4 布局（core 0）:
  输入: perCore sorted segments (分散在各核 workspace 中)
  输出: global sorted in core 0 workspace + merge 临时空间
  
  具体方案:
  1. core 0 将各核 sorted segment 视为独立有序块
  2. 自底向上 merge:
     - 第一轮: 在 per-core workspace 内做 adjacent merge
     - 后续轮: 跨 segment merge
     - 输出到 global merge buffer (需要额外 buffer)
```

### 4.3 总 Workspace 大小

```
perCoreBuffer = 2 × AlignUp(perCoreElems × keySize, 128) + 2 × AlignUp(perCoreElems × 8, 128)
perCoreWorkspace = perCoreBuffer

# Phase 4 global merge workspace (额外): 2 × AlignUp(N × keySize, 128) + 2 × AlignUp(N × 8, 128)
# 与 core 0 per-core buffer 可复用

total = needCoreNum × perCoreWorkspace + mergeBuffer
      ≈ needCoreNum × perCoreBuffer + 2_align(N×keySize) + 2_align(N×8)
```

131K 元素, 4 核时：
```
perCoreElems = 32768, int32 keys
perCoreKeyBuf = AlignUp(32768 × 4, 128) = 128 KB
perCoreValBuf = AlignUp(32768 × 8, 128) = 256 KB
perCoreWorkspace = 2 × 128 + 2 × 256 = 768 KB
4 cores = 3 MB

mergeBuffer = 2 × AlignUp(131072×4, 128) + 2 × AlignUp(131072×8, 128) = 3 MB

total = 3 MB + 3 MB = 6 MB (可优化: merge 复用 core 0 workspace, 降至 3 MB)
```

---

## 五、VF 详细设计

### 5.1 VF3: PerCoreSort

```cpp
template <typename KeyType>
__simt_vf__ inline void PerCoreSort(
    int64_t n, int64_t perCoreSortSize, int64_t perCoreWsStride,
    __gm__ KeyType* globalKeysA, __gm__ int64_t* globalValsA,
    __gm__ KeyType* globalKeysB, __gm__ int64_t* globalValsB,
    __ubuf__ KeyType* ubK, __ubuf__ int64_t* ubV,
    int64_t ubSortMax)
{
    int64_t coreIdx = static_cast<int64_t>(blockIdx.x);  // 直接获取核索引
    if (coreIdx * perCoreSortSize >= n) return;

    __gm__ KeyType* keysA = reinterpret_cast<__gm__ KeyType*>(
        reinterpret_cast<__gm__ uint8_t*>(globalKeysA) + coreIdx * perCoreWsStride);
    __gm__ int64_t* valsA = reinterpret_cast<__gm__ int64_t*>(
        reinterpret_cast<__gm__ uint8_t*>(globalValsA) + coreIdx * perCoreWsStride);
    __gm__ KeyType* keysB = reinterpret_cast<__gm__ KeyType*>(
        reinterpret_cast<__gm__ uint8_t*>(globalKeysB) + coreIdx * perCoreWsStride);
    __gm__ int64_t* valsB = reinterpret_cast<__gm__ int64_t*>(
        reinterpret_cast<__gm__ uint8_t*>(globalValsB) + coreIdx * perCoreWsStride);
    
    dcci(keysA, 1);
    
    // 只排序本核 segment 元素（已在 ComputeSortKeys 阶段写入）
    SimtSort::SortByKeyAscending<KeyType>(
        segSize, keysA, valsA, keysB, valsB, ubK, ubV, ubSortMax,
        threadIdx.x, blockDim.x);
    
    // DCCI flush 本核 workspace, 确保其他核可见
    asc_syncthreads();
    if (threadIdx.x == 0) {
        dcci(keysA, 1);
        dcci(valsA, 1);
    }
}
```

### 5.2 VF4: MergeSegments

```cpp
template <typename KeyType>
__simt_vf__ inline void MergeSegments(
    int64_t n, int64_t needCoreNum, int64_t perCoreSize,
    __gm__ KeyType* globalKeys, __gm__ int64_t* globalVals,
    __gm__ KeyType* mergeKeys, __gm__ int64_t* mergeVals,
    __ubuf__ KeyType* ubK, __ubuf__ int64_t* ubV,
    int64_t ubSortMax)
{
    dcci(globalKeys, 1);
    if (blockIdx.x != 0) return;  // blockIdx.x 就是核索引，仅 core 0 执行
    
    // 将所有 per-core sorted segments 视为有序块序列
    // 对每块做自底向上 merge (类似 MergeSortGM Phase 2)
    // 使用 mergeKeys/mergeVals 作为额外 ping-pong buffer
    
    int64_t blockSize = perCoreSize;
    __gm__ KeyType* srcK = globalKeys;
    __gm__ int64_t* srcV = globalVals;
    __gm__ KeyType* dstK = mergeKeys;
    __gm__ int64_t* dstV = mergeVals;
    
    while (blockSize < n) {
        // ... ParallelMergeSorted 合并相邻块
        asc_syncthreads();
        blockSize *= 2;
        swap(src, dst);
    }
    
    // 确保最终结果在 globalKeys/Vals 中
}
```

---

## 六、Tiling 变更

### 6.1 tiling_data.h 新增

```cpp
int64_t perCoreSortSize;     // 每核排序元素数 (n / needCoreNum)
int64_t perCoreWsStride;     // 每核 workspace stride (4 buffer 总大小)
```

### 6.2 tiling.cpp

```cpp
// 确定性多核: 每核独立排序 split
int64_t perCoreElementsSort = totalElements / needCoreNum;
int64_t perCoreKeyBuf = AlignUp(perCoreElementsSort * keySize, 128);
int64_t perCoreValBuf = AlignUp(perCoreElementsSort * 8, 128);
int64_t perCoreWsStride = 2 * perCoreKeyBuf + 2 * perCoreValBuf;

// workspace: per-core sort 区域 + merge 区域
int64_t sortWs = needCoreNum * perCoreWsStride;          // 每核 sort
int64_t mergeKeyBuf = AlignUp(totalElements * keySize, 128);  // 全局 merge
int64_t mergeValBuf = AlignUp(totalElements * 8, 128);
int64_t mergeWs = 2 * mergeKeyBuf + 2 * mergeValBuf;

userWorkspaceSize = sortWs + mergeWs;
```

---

## 七、实施步骤

| 步骤 | 内容 | 产出 |
|------|------|------|
| 1 | 新增 `PerCoreSort` VF 到 `deterministic.h` | VF3 |
| 2 | 新增 `MergeSegments` VF 到 `deterministic.h` | VF4 |
| 3 | 更新 Process 函数：5 VF 调度 + workspace 偏移计算 | Process |
| 4 | 更新 tiling: perCoreSortSize + perCoreWsStride | tiling |
| 5 | 编译验证 + perf 测试 | — |

## 八、预期性能

| N | 核数 | Phase 1 (Sort) | Phase 2 (Merge) | 总耗时 |
|---|------|---------------|----------------|--------|
| 131K | 4 | 5ms × parallel | 10ms | ~**15ms** |
| 131K | 8 | 3ms × parallel | 5ms | ~**8ms** |
| 12.6M | 8 | 50ms × parallel | 100ms | ~**150ms** |

## 九、注意事项

1. **`blockIdx.x` 直接用作核索引**：VF 内的 `blockIdx.x` = 全局 AI Core 编号，无需从 `__global__` 或 Process 层传递
2. **VF 参数无上限**：编译器自动将超出 24×128bit 的参数通过预留 8KB buffer 传递，无需手工 UB 打包
3. **DCache flush**：PerCoreSort 末尾需 dcci 自己的 workspace，确保 core 0 的 MergeSegments 能读到
4. **Workspace 复用**：MergeSegments 的 ping-pong buffer 可复用 per-core workspace 中 core 0 的区域
5. **稳定性**：Merge 阶段保持排序稳定性（ParallelMergeSorted 是稳定合并）
6. **ComputeSortKeys 竞态**：所有核写同一个 workspace → 需要改为 per-core 写入（VF2 中根据 `blockIdx.x` 计算 per-core workspace 偏移）

## 十、简化方案（先验证正确性）

为防止复杂度风险，可先实施以下简化版本验证：

1. **Phase 1 多核**：各核 ComputeSortKeys（per-core 偏移）→ PerCoreSort → dcci flush → SyncAll
2. **Phase 2 单核**：MergeSegments（core 0 合并）→ OrderedReduce（core 0 扫描）

与当前架构相比，仅多 1 个 VF（PerCoreSort 替代 SortByKey），且 ComputeSortKeys 改为 per-core 写入，消除了当前竞态。
