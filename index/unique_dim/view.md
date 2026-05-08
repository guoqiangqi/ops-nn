# unique_dim 多核多线程场景检视报告

## 一、架构概述

```
Phase 0: InitIndices         → 初始化索引 [0, 1, ..., N-1]
Phase 1: BlockSort           → 每核分成 tile 排序 → 核内 merge
Phase 2: CrossCoreMerge      → 跨核合并排序结果
Phase 3: AdjacentDiff        → 相邻标记（检测 unique 边界）
Phase 4: PrefixSum           → 前缀和（局部+全局）
Phase 5: ScatterInverse      → 输出 inverse 索引
Phase 6: UniqueDetect+Gather → 检测 unique + gather 结果行
Phase 7: ComputeCounts       → 计算 counts 输出
Phase 8: OutputShape         → 输出 shape 张量
```

---

## 二、已正确处理的场景

| 场景 | 处理方式 |
|------|----------|
| **numInp = 0（空输入）** | `Process()` 中早期返回 `OutputEmptyShape()`，避免所有 phase 执行 |
| **numInp = 1（单行）** | `Phase1_BlockSort` 中 `coreLen_ <= 1` 直接返回，跳过排序 |
| **numInp < TILE_SIZE(1024)（少量行）** | `numTiles_ = 1` → `usedCoreNum_ = 1`，只用单核 |
| **尾核元素数不同（tailCore）** | `tailCoreElements_` 单独计算，`coreLen_ = isFinalCore_ ? tailCoreElements_ : elementsPerCore_` |
| **Phase2 cross-core merge 奇数轮** | 最后统一 copy `sortBuf` → `indices`，保证结果在 `indicesGm_` 中 |
| **RETURN_COUNTS = false** | `OutputShape` 中 SHAPE2 正确设为 `[1]` |
| **Phase6 positions 越界保护** | workspace 分配 `(N+1) * sizeof(uint32_t)` 字节，`positions[N]` 存储总元素数 |
| **partialSum 页对齐隔离** | 每核写位置间隔 `MAGIC_GM_PAGE_SIZE(128)`，避免 cache line false sharing |

---

## 三、发现的问题

### 问题1：RETURN_INVERSE=false 时 SHAPE1 输出维度错误（🔴）

**位置**：[unique_dim_kernel.h Phase8_OutputShape](unique_dim_kernel.h#L975-L977)

```cpp
shapeTensor.SetValue(SHAPE1_SIZE_IDX, UINT64_SHAPE_DIM_ONE);
shapeTensor.SetValue(SHAPE1_DIM0_IDX, numInp_);  // ❌ 无条件设为 numInp_
```

**问题**：当 `RETURN_INVERSE=false` 时，Phase5 被跳过，`inverseOutGm_` 从未被写入任何数据，但 shape 却声称有 `numInp_` 个元素。下游算子读到的是未初始化的内存。

**修复建议**：参考 SHAPE2 的做法加上 `if constexpr`：

```cpp
if constexpr (RETURN_INVERSE) {
    shapeTensor.SetValue(SHAPE1_DIM0_IDX, numInp_);
} else {
    shapeTensor.SetValue(SHAPE1_DIM0_IDX, 1);
}
```

---

### 问题2：长行场景（rowLen 很大）性能瓶颈（🟡）

**位置**：[unique_dim_kernel.h SimtRowCompare](unique_dim_kernel.h#L24-L47)

```cpp
// SimtRowCompare - 每次比较 O(rowLen) 次 GM 随机读取
for (int64_t j = 0; j < rowLen; ++j) {
    T lhs = inputFlat[a * rowLen + j];
    T rhs = inputFlat[b * rowLen + j];
}
```

该函数被大量调用：SimtBlockSort、SimtGMMerge（Phase1 Step2）、MergePathPartition（Phase2 tiled merge）。

当 `rowLen = 10000` 时，每次索引比较需要读取 20000 个元素。排序阶段总体复杂度约为 `O(N * log(N) * rowLen)`，在长行大数据量时可能极慢。代码中已有一个 TODO 注释在 Phase1 Step2 处，提及后续可改为 tiled merge 来缓存 row data 到 UB。**功能正确，性能有优化空间**。

---

### 问题3：SimtBlockSort 中 UB 缓冲区大小假设（🟡）

**位置**：[unique_dim_kernel.h Init](unique_dim_kernel.h#L511)

```cpp
int64_t sortBufUbSize = CeilAlign(tileSize_ * sizeof(int64_t), blockSize);
```

UB 缓冲区固定为 `tileSize_ * 8` 字节（默认 8KB）。当前 tiling 固定为 `TILE_SIZE=1024`，若未来 tileSize 增大需确保 UB 空间足够。

---

## 四、场景验证矩阵

| 场景分类 | numInp | rowLen | usedCore | 每核 tile 数 | 预期结果 | 状态 |
|----------|--------|--------|----------|-------------|----------|------|
| 空输入 | 0 | 0 | 1 | 0 | 输出空 shape, 维度 [0,0,0] | ✅ |
| 单元素 | 1 | 1 | 1 | 1 | 跳过排序，直接输出 | ✅ |
| 单元素长行 | 1 | 4096 | 1 | 1 | 跳过排序，直接输出 | ✅ |
| 少行短行 | 100 | 1 | 1 | 1 | 单核单 tile，正确排序+unique | ✅ |
| 少行长行 | 100 | 4096 | 1 | 1 | 单核单 tile，正确但偏慢 | 🟡 |
| 中量行 | 5000 | 10 | 2 | 3 | 多核分块，正确 | ✅ |
| 大量行 | 1000000 | 1 | 全核 | 每核多个 tile | 满负载多核，正确 | ✅ |
| 大量行长行 | 100000 | 256 | 全核 | 每核多个 tile | 正确但极慢 | 🟡 |
| 尾核特例 | 2050 | 10 | 2 | 2 | 核0=1024, 核1=1026，边界正确 | ✅ |
| 单核场景 | 500 | 10 | 1 | 1 | usedCoreNum=1，单核处理 | ✅ |

---

## 五、tiling 层验证

| 检查项 | 实现 | 状态 |
|--------|------|------|
| 空输入 tiling key=0 | `numInp_ <= 0` → `TILING_KEY_EMPTY` | ✅ |
| 非空输入 tiling key=1 | `numInp_ > 0` → `TILING_KEY_BASE` | ✅ |
| usedCoreNum 上限 | `min(numTiles_, aivCoreNum_)` | ✅ |
| elementsPerCore 上取整 | `CeilDiv(numInp_, usedCoreNum_)` | ✅ |
| tailCore 正确性 | `numInp_ - (usedCoreNum_-1) * elementsPerCore_` | ✅ |
| workspace 分配对齐 | 每段 128 字节对齐 + `N * sizeof(uint32_t)` 空间 | ✅ |
| partialSum 页隔离 | 每核占 `MAGIC_GM_PAGE_SIZE` 空间 | ✅ |

---

## 六、kernel 层多线程安全性

| 检查项 | 实现 | 状态 |
|--------|------|------|
| Simt 线程模型 | 256 线程 `LAUNCH_BOUND(SIMT_BLOCK_DIM)` | ✅ |
| sort UB 双缓冲区 | `ubBufA` / `ubBufB` 乒乓切换 | ✅ |
| 核间 GM 屏障 | `PipeBarrier<PIPE_ALL>()` + `SyncAll()` 每 phase 后 | ✅ |
| 哨兵处理 | `-1` 在 `int64_t` 范围（GM 存 `uint32_t` 无法表示哨兵，只在 UB 阶段用） | ✅ |
| tile 边界 | `Min64(tileSize_, coreLen_ - tileOff)` 处理最后一块 | ✅ |
| merge pair 边界 | `mergeMid < mergeEnd` 避免无效合并 | ✅ |
| positions 写回 | `positions[numOut] = numInp_` 由 core 0 统一写入，有 barrier | ✅ |

---

## 七、总结

| 级别 | 问题 | 建议 |
|------|------|------|
| 🔴 严重 | RETURN_INVERSE=false 时 SHAPE1 维度错误 | 已修复 |
| 🟡 性能 | 长行场景 GM 随机读性能瓶颈 | 后续优化（代码已标 TODO） |
| 🟢 低危 | UB 缓冲区固定大小假设 | 监控 tileSize 变化 |

---

## 八、性能优化方案

> 以下优化按预期收益排序。GPU 参考实现 (unique_cuda/Unique.cu) 存在完全相同的 O(rowLen) 比较问题，
> 因此这些优化对 Ascend 实现具有独立价值。

### 优化 A：行哈希指纹预计算（预期收益：最大 ⭐⭐⭐）

**问题**：`SimtRowCompare` 每次比较读 2×rowLen 个 GM 元素，排序阶段总复杂度 O(N·log(N)·rowLen)。

**方案**：在 Phase0 同时为每行计算一个轻量哈希（如逐元素 XOR），存入 workspace `hashBuf[N]`（与 indices 同类型 uint32_t）。所有比较路径先比哈希：
- 哈希不同 → 直接返回，O(1)
- 哈希相同 → 再做完整行比较（极少发生，仅重复行碰撞）

**改动点**：
1. tiling: workspace 新增 `hashBufOffset`（N × 4 字节）
2. 新增 `SimtComputeHash` Simt 函数，Phase0 后紧跟执行
3. `SimtRowCompare` 入口加 `hashBuf[a] == hashBuf[b]` 快速路径
4. `ScalarRowCompare` 同理加哈希快速路径

**可行性**：高。纯算术运算，无硬件依赖，workspace 开销仅增加 N×4 字节。
**局限**：对全重复行（所有行相同）无加速效果，但该场景本身 rare。

---

### 优化 B：Phase1 Step2 SimtGMMerge 替换为 Tiled Merge（预期收益：中 ⭐⭐）

**问题**：`SimtGMMerge`（Phase1 Step2，kernel.h:208-253）对每次输出做二分搜索，每次搜索直接读 GM。当 `numLocalTiles` 多（coreLen_ 大）时，merge 轮数多，GM 随机读密集。

**方案**：将 SimtGMMerge 替换为与 Phase2 相同的 tiled merge 模式：
1. `merge_path_partition`（scalar）计算 tile 边界
2. 将 index 段加载到 UB
3. 核内 256 线程协作从 UB merge 到 GM

当前代码中 Phase2 已实现 `TiledMergePair` + `SimtTileMerge`，可直接复用。

**改动点**：
1. `Phase1_BlockSort` Step 2 循环体：将 `Simt::VF_CALL<SimtGMMerge>` 替换为 `TiledMergePair` 调用
2. 删除 `SimtGMMerge` 函数

**可行性**：高。已有 `TiledMergePair` 基础设施，改动量小。
**与优化 A 的关系**：两者独立，可叠加。优化 A 减少比较开销，优化 B 减少 GM 随机访问次数。

---

### 优化 C：SimtGatherRows 使用 DataCopy 批量搬运（预期收益：中 ⭐⭐）

**问题**：`SimtGatherRows`（kernel.h:433-449）逐元素 scatter-gather，每个元素一次独立 GM 读写。当 rowLen 大时，每行需 rowLen 次独立访问。

**方案**：改为按行搬运：每行用一次连续读 + 连续写（Ascend DataCopy 指令）：
1. 读 `inputFlat[srcIdx * rowLen ... (srcIdx+1) * rowLen)` 到临时 UB
2. 从 UB 写到 `valueOut[outIdx * rowLen ... (outIdx+1) * rowLen)`

当行间不连续时（scatter-gather），仍需逐行搬运，但每行内部变成一次连续传输，利用 GM 带宽。

**可行性**：中。需要额外 UB buffer 存一行数据（rowLen × sizeof(T)），当 rowLen 特别大时可能超出 UB 限制，需 tiling 层判断是否启用。可在 tiling 中增加 `rowLen * dtSize < UB_THRESHOLD` 的判断，仅短行/中行启用。

---

### 优化 D：Phase4 PrefixSum 多线程并行化（预期收益：低 ⭐）

**问题**：`SimtLocalScan`（kernel.h:355-369）仅 tid==0 串行扫描，256 线程中只有 1 个工作。

**方案**：改为 256 线程协作 Blelloch scan：
1. 每线程读若干 flags 到 UB
2. Up-sweep 阶段：log2(256) 轮 reduce
3. Down-sweep 阶段：log2(256) 轮 distribute
4. 写回 GM

**可行性**：高但收益低。每个 core 的 `coreLen_` 通常 ≤ 1024（单个 tile），串行扫描 1024 个 uint32_t 耗时很短，并行化收益有限。当 `elementsPerCore_` 增大到数千时才有意义。

---

### 优化 E：MergePathPartition 批量行比较（预期收益：低 ⭐）

**问题**：`MergePathPartition`（kernel.h:606-631）是 scalar 函数，每次 `ScalarRowCompare` 通过 `GetValue()` 逐元素读 GM，无法利用 DMA 带宽。

**方案**：与优化 A 联动——加哈希快速路径后，大部分 `ScalarRowCompare` 调用可在 O(1) 完成，`MergePathPartition` 自然加速，无需额外改动。

**可行性**：依赖优化 A 完成后自动获得收益。

---

### 优化实施优先级建议

| 优先级 | 优化 | 预期收益 | 改动量 | 依赖 |
|--------|------|----------|--------|------|
| P0 | A. 行哈希指纹 | 最大 | 中（tiling+kernel） | 无 |
| P1 | B. SimtGMMerge→TiledMerge | 中 | 小（复用现有代码） | 无 |
| P2 | C. GatherRows DataCopy | 中 | 中（需 UB 阈值判断） | 无 |
| P3 | D. PrefixSum 并行化 | 低 | 中 | 无 |
| P4 | E. MergePathPartition | 自动获得 | 无（依赖 A） | A |
