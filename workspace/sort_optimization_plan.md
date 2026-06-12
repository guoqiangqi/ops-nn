# 确定性排序优化实施计划

## 一、目标

将确定性 scatter_max 的排序从 O(N²) 插入排序升级为 O(N log²N) 并行 Bitonic+Merge Sort。

| 指标 | 当前 | 目标 |
|------|------|------|
| 131K 元素耗时 | 3,400 ms | < 20 ms |
| 精度 | 24/24 = 100% | 保持 100% |
| Sort 模块独立性 | 无 | `simt_sort.h` 不含算子语义 |

## 二、文件结构

```
op_kernel/arch35/
├── simt_sort.h                                     ← 新增：独立排序模块
├── custom_scatter_max_with_argmax_base.h            (不变)
├── custom_scatter_max_with_argmax_simt.h            (不变)
├── custom_scatter_max_with_argmax_deterministic.h   ← 重写：4 VF 调度
├── custom_scatter_max_with_argmax_tiling_data.h     ← 新增 useInt32Key 字段
└── custom_scatter_max_with_argmax_tiling_key.h      (不变)
```

## 三、VF 架构

```
VF1: InitMarker        — argOut[j] = dimSize（512 线程并行）
     SyncAll + dcci

VF2: ComputeSortKeys   — keys[i] = outOffset * dimSize + e; vals[i] = i（512 线程并行）
     SyncAll

VF3: SortByKey         — 独立排序模块，Bitonic+Merge（512 线程并行，单核）
     SyncAll + dcci

VF4: OrderedReduce     — 遍历排序后的 keys/vals → 确定性 scatter max（thread 0 串行）
```

**4 VF + 3 SyncAll**

## 四、Workspace 全局布局

### 跨 Phase 使用分析

| Phase | 读 workspace | 写 workspace | 占用段 |
|-------|-------------|-------------|--------|
| VF1 InitMarker | 无 | 无 | 无 |
| VF2 ComputeSortKeys | 无 | keysA, valsA | 段 0, 1 |
| VF3 SortByKey | keysA, valsA | keysA↔keysB, valsA↔valsB (ping-pong) | 段 0, 1, 2, 3 |
| VF4 OrderedReduce | 最终排序结果(A或B) | 无 | 段 0(或2), 1(或3) |

### 共享关系

- VF2 的输出 = VF3 的输入（keysA/valsA，同一段内存）
- VF3 的输出 = VF4 的输入（最终排序结果）
- 各 Phase 通过 SyncAll 顺序执行，不存在同时占用

### Workspace 总大小

```
总 workspace = sort 需要的 4 buffer（sort 是最重占用者，涵盖所有 phase 需求）
            = 2 × keysBuffer + 2 × valsBuffer
            = 2 × AlignUp(N × keySize, 128) + 2 × AlignUp(N × 8, 128)

int32 路径: 2 × AlignUp(N×4, 128) + 2 × AlignUp(N×8, 128)
int64 路径: 4 × AlignUp(N×8, 128)
```

### 注意事项

1. Sort 内部保证最终排序结果在 buffer A（必要时做 copy），使 VF4 固定从 A 读取
2. 非确定性路径不使用 workspace，但 tiling 按确定性需求分配（两个 tiling key 共用 workspace allocation）
3. 后续多核 segment-merge 需要 per-core 分区时，在末尾追加段即可

## 五、simt_sort.h 详细设计

### 5.1 公共接口

```cpp
template <typename KeyType>  // int32_t 或 int64_t
__simt_callee__ inline void SortByKeyAscending(
    int64_t n,
    __gm__ KeyType* keys, __gm__ int64_t* vals,           // 主缓冲 A (in/out)
    __gm__ KeyType* keysTemp, __gm__ int64_t* valsTemp,   // 临时缓冲 B (ping-pong)
    __ubuf__ KeyType* ubKeys, __ubuf__ int64_t* ubVals,    // UB 排序区
    uint32_t tid, uint32_t nt);
```

### 5.2 常量

```cpp
constexpr int32_t UB_SORT_MAX = 2048;  // UB 内最大排序元素数（2 的幂）
```

### 5.3 分派逻辑

```
if (n <= UB_SORT_MAX):
    load keys/vals → UB
    ParallelBitonicSortUB(n, ubKeys, ubVals, tid, nt)
    write UB → keys/vals
else:
    ParallelMergeSortGM(n, keys, vals, keysTemp, valsTemp, ubKeys, ubVals, tid, nt)
```

### 5.4 ParallelBitonicSortUB

来源：general_topk_sort.h，适配为 2-buffer。

```
输入: ubKeys[0..n-1], ubVals[0..n-1] 在 UB 中
算法:
  1. Pad n → nPow2（下一个 2 的幂），sentinel = KeyType_MAX
  2. Bitonic sort network:
     for stage = 1 to log2(nPow2):
         for step = stage down to 1:
             并行 compare-swap:
                 for idx = tid; idx < nPow2/2; idx += nt:
                     partner = idx XOR (1 << (step-1))
                     方向 = bitonic_direction(idx, stage)
                     if should_swap(keys[idx], keys[partner], 方向):
                         swap(keys[idx], keys[partner])
                         swap(vals[idx], vals[partner])
             asc_syncthreads()
输出: ubKeys/ubVals 升序排列
```

关键参数:
- 线程并行度: 512（所有线程参与 compare-swap）
- Barriers: log₂(nPow2) × (log₂(nPow2)+1) / 2 ≈ 66 次（n=2048）
- 比较方式: signed KeyType（int32/int64 有符号比较）
- Sentinel: INT32_MAX 或 INT64_MAX（padding 到 nPow2 用）

### 5.5 ParallelMergeSortGM

来源：general_topk_sort.h，适配为 2-buffer。

```
Phase 1: 分块 Bitonic Sort
    numBlocks = ceil(n / UB_SORT_MAX)
    for blockId (grid-stride, 512 线程并行):
        blockStart = blockId * UB_SORT_MAX
        blockSize = min(UB_SORT_MAX, n - blockStart)
        load keys[blockStart..] → ubKeys
        load vals[blockStart..] → ubVals
        ParallelBitonicSortUB(blockSize, ubKeys, ubVals, tid, nt)
        write ubKeys → keysTemp[blockStart..]
        write ubVals → valsTemp[blockStart..]
    asc_syncthreads()

Phase 2: 自底向上 Merge
    src = (keysTemp, valsTemp)
    dst = (keys, vals)
    for mergeWidth = UB_SORT_MAX; mergeWidth < n; mergeWidth *= 2:
        numPairs = ceil(n / (2 * mergeWidth))
        for pairId (grid-stride, 512 线程并行 merge):
            left = pairId * 2 * mergeWidth
            mid = min(left + mergeWidth, n)
            right = min(left + 2 * mergeWidth, n)
            if (mid < right):
                ParallelMergeSorted(src, dst, left, mid, right, tid, nt)
        asc_syncthreads()
        swap(src, dst)  // ping-pong

    // 确保最终结果在主缓冲 A (keys, vals)
    if 结果在 temp:
        并行 copy temp → keys/vals
        asc_syncthreads()
```

### 5.6 ParallelMergeSorted

```
输入: 两段有序序列 srcKeys[left..mid-1] 和 srcKeys[mid..right-1]
输出: 合并后写入 dstKeys[left..right-1], dstVals[left..right-1]

并行策略 (Co-Rank):
    lenA = mid - left
    lenB = right - mid
    totalLen = right - left
    chunkSize = ceil(totalLen / nt)

    每线程负责输出 dst[left + tid*chunkSize .. left + (tid+1)*chunkSize - 1]:
        1. rankLo = tid * chunkSize
        2. rankHi = min((tid+1) * chunkSize, totalLen)
        3. (iA_lo, iB_lo) = MergeCoRank(rankLo, srcA, lenA, srcB, lenB)
        4. (iA_hi, iB_hi) = MergeCoRank(rankHi, srcA, lenA, srcB, lenB)
        5. 串行 merge srcA[iA_lo..iA_hi-1] 和 srcB[iB_lo..iB_hi-1] → dst[left+rankLo..]
    asc_syncthreads()
```

### 5.7 MergeCoRank

```
给定 rank（输出位置偏移），找 (iA, iB) 使得 iA + iB = rank
且 A[iA-1] <= B[iB] 且 B[iB-1] <= A[iA]

实现: 对 iA 在 [max(0, rank-lenB), min(rank, lenA)] 做二分搜索
    int64_t lo = max(0, rank - lenB);
    int64_t hi = min(rank, lenA);
    while (lo < hi):
        int64_t iA = (lo + hi) / 2;
        int64_t iB = rank - iA;
        if (srcA[iA] < srcB[iB - 1]):
            lo = iA + 1
        else:
            hi = iA
    return lo  // iA = lo, iB = rank - lo
```

### 5.8 适配要点（相对 general_topk）

| 项目 | general_topk | 我们的适配 |
|------|-------------|-----------|
| Buffer 数 | 3 (keys + values + indices) | **2** (keys + vals) |
| KeyType | TopKTypeTrait\<T\>::SortType | **模板参数** int32_t/int64_t |
| Largest | 模板参数控制方向 | **去掉**，固定 ascending |
| TypeTrait | float→unsigned 映射 | **不需要**（键本身是整数） |
| Sentinel | ~SortType(0) (unsigned max) | **INT32_MAX / INT64_MAX** |
| asc_dcci_entire | topk cache flush | 替换为 **dcci(ptr, 1)** |

### 5.9 Sort 内部同步

全部在单个 VF 内完成，使用 `asc_syncthreads()`（block 级 barrier）：
- Bitonic sort: 每轮 compare-swap 后同步
- MergeSort Phase 1→2 过渡: 同步
- MergeSort 每轮 merge pass 后: 同步
- **不需要 SyncAll**（单核单 block）

### 5.10 Sort 模块不包含的内容

- 不含 TypeTrait（无 float→unsigned 映射）
- 不含 descending 方向
- 不含 RadixSelect / Gather（topk 路径）
- 不含任何算子语义（不知道 scatter/max/argmax）
- 不含多核逻辑（当前单核，接口预留）

## 六、deterministic.h 重写

### 6.1 VF 函数签名

```cpp
// VF1: InitMarker
__simt_vf__ inline void InitMarker(
    int64_t outElements, int64_t dimSize, __gm__ int64_t* argOut);

// VF2: ComputeSortKeys
template <typename T, typename KeyType>
__simt_vf__ inline void ComputeSortKeys(
    int64_t totalElements, __gm__ int64_t* index,
    __gm__ KeyType* wsKeys, __gm__ int64_t* wsVals,
    __ubuf__ int64_t* ub);

// VF3: SortByKey
template <typename KeyType>
__simt_vf__ inline void SortByKey(
    int64_t n,
    __gm__ KeyType* keysA, __gm__ int64_t* valsA,
    __gm__ KeyType* keysB, __gm__ int64_t* valsB);

// VF4: OrderedReduce
template <typename T, typename KeyType>
__simt_vf__ inline void OrderedReduce(
    int64_t totalElements,
    __gm__ T* src, __gm__ int64_t* index,
    __gm__ T* out, __gm__ int64_t* argOut,
    __gm__ KeyType* wsKeys, __gm__ int64_t* wsVals,
    __ubuf__ int64_t* ub);
```

### 6.2 Process 函数（运行时 int32/int64 分派）

```cpp
template <typename T>
__aicore__ inline void ProcessScatterMaxWithArgmaxDeterministic(...) {
    // workspace 布局计算
    constexpr int64_t WS_ALIGN = 128;
    GM_ADDR userWs = AscendC::GetUserWorkspace(workspace);

    // 根据 td->useInt32Key 确定 buffer offset 和指针类型
    // ... (计算 keysA, valsA, keysB, valsB 指针)

    // UB
    PrepareUbParams<T>(paramUb, td);
    DataSyncBarrier<MemDsbT::UB>();
    __ubuf__ int64_t* ubPtr = ...;

    // VF1: InitMarker
    asc_vf_call<InitMarker>(dim3(THREAD_NUM), td->outElements, td->dimSize, argPtr);
    SyncAll();

    // VF2-VF4: 运行时分派 int32/int64
    if (td->useInt32Key) {
        // int32 路径
        asc_vf_call<ComputeSortKeys<T, int32_t>>(dim3(THREAD_NUM), ...);
        SyncAll();
        asc_vf_call<SortByKey<int32_t>>(dim3(THREAD_NUM), ...);
        SyncAll();
        asc_vf_call<OrderedReduce<T, int32_t>>(dim3(THREAD_NUM), ...);
    } else {
        // int64 路径
        asc_vf_call<ComputeSortKeys<T, int64_t>>(dim3(THREAD_NUM), ...);
        SyncAll();
        asc_vf_call<SortByKey<int64_t>>(dim3(THREAD_NUM), ...);
        SyncAll();
        asc_vf_call<OrderedReduce<T, int64_t>>(dim3(THREAD_NUM), ...);
    }
}
```

## 七、Tiling 变更

### 7.1 tiling_data.h 新增字段

```cpp
int64_t useInt32Key;  // 0=int64, 1=int32
```

### 7.2 tiling.cpp

```cpp
// 决定 key 类型
int64_t maxSortKey = (outElements - 1) * tc.E_idx + (tc.E_idx - 1);
tiling->useInt32Key = (maxSortKey <= INT32_MAX) ? 1 : 0;

// workspace 大小（按确定性需求分配，非确定性不使用但不影响）
constexpr int64_t WS_ALIGN = 128;
int64_t keySize = tiling->useInt32Key ? 4 : 8;
int64_t perKeyBuf = ((totalElements * keySize + WS_ALIGN - 1) / WS_ALIGN) * WS_ALIGN;
int64_t perValBuf = ((totalElements * 8 + WS_ALIGN - 1) / WS_ALIGN) * WS_ALIGN;
uint64_t userWorkspaceSize = static_cast<uint64_t>(2 * perKeyBuf + 2 * perValBuf);
```

## 八、实施步骤

| 步骤 | 内容 | 产出 |
|------|------|------|
| 1 | 从 general_topk_sort.h 复制 `ParallelBitonicSortUB`，适配 2-buffer、去 Largest、signed 比较 | simt_sort.h 核心 |
| 2 | 从 general_topk_sort.h 复制 `MergeCoRank` + `ParallelMergeSorted`，适配 2-buffer | simt_sort.h merge |
| 3 | 从 general_topk_sort.h 复制 `ParallelMergeSortGM`，适配 2-buffer ping-pong | simt_sort.h 完整 |
| 4 | 编写 `SortByKeyAscending<KeyType>` 入口 | simt_sort.h 接口 |
| 5 | 重写 deterministic.h（4 VF + int32/int64 分派） | 确定性路径 |
| 6 | 更新 tiling_data.h（新增 useInt32Key） | tiling |
| 7 | 更新 tiling.cpp（maxSortKey 决策 + workspace 4-buffer） | tiling |
| 8 | 编译验证 | — |
| 9 | 运行精度 case（27 条确定性用例） | 验证正确性 |
| 10 | 运行 perf case（131K 元素） | 验证加速效果 |

## 九、注意事项

1. **dcci 替代**: topk 中 `asc_dcci_entire(ptr)` 替换为 `dcci(ptr, 1)`
2. **单核限制**: SortByKey VF 内 `if (blockIdx.x != 0) return;`（后续多核升级时删除）
3. **Sentinel 值**: int32 用 `INT32_MAX`，int64 用 `INT64_MAX`
4. **Merge 最终结果位置**: Sort 内部保证最终结果在 buffer A，VF4 固定从 A 读取
5. **UB 分配对齐**: 每个 Alloc 满足 32B 对齐（`AlignAllocN(UB_SORT_MAX, sizeof(KeyType))`）
6. **排序稳定性**: Bitonic sort 不稳定，但 sortKey = outOffset*dimSize+e 唯一标识每个元素，不影响正确性
7. **signed 比较**: 保留有符号比较（不做 unsigned 转换），sortKey 非负时等价于 unsigned

## 十、验收标准

| 指标 | 目标 |
|------|------|
| 131K 确定性耗时 | < 20 ms（对比当前 3400 ms） |
| 确定性精度 | 24/24 = 100%（value + argmax） |
| 非确定性不受影响 | 80/80 value = 100% |
| Sort 模块独立 | simt_sort.h 不含 scatter/max/argmax 语义 |
| int32/int64 分派 | 小 shape 自动用 int32，大 shape 用 int64 |

## 十一、多核升级路径（后续，不在本次实施范围）

```
当前（单核）:
  VF3 SortByKey: blockIdx.x==0 的核排序全部 N 个元素

未来（多核 Segment-Merge）:
  VF3a SortByKey:
    每核排序自己的 N/cores 个元素（并行, workspace 按核分区）
    dcci flush
  SyncAll
  VF3b MergeSegments:
    core 0 merge 所有 sorted segments（ParallelMergeSorted 复用）
```

多核时 workspace 需按核分区（每核独立 sort 区域 + 共享 merge 区域），总量增加为 `needCoreNum × perCoreSort + merge`。

## 十二、性能预期

| N | 当前 (插入排序) | 优化后 (Bitonic+Merge) | 加速比 |
|---|---|---|---|
| 131K | 3,400 ms | ~5-10 ms | 340-680× |
| 12.6M | 327,000 ms | ~100-200 ms | 1600-3200× |

## 十三、执行命令

性能验证脚本已存在：`/workspace/workspace/run_perf_cases.sh`
