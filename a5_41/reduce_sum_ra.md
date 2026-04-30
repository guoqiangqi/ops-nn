# ReduceSum RA 场景设计方案（2D）

> **场景**: 2D 输入 `shape = [R, C]`，沿 `axis=0` 归约，输出 `shape = [C]`。
> **核心特征**: 归约轴（R）在前，保留轴（C）在后，且 C > 1。

---

## 一、问题定义

### 1.1 数学公式

```
输入:  x ∈ R^{R × C}
输出:  y ∈ R^C

y[j] = Σ_{i=0}^{R-1} x[i][j],   j = 0, 1, ..., C-1
```

### 1.2 接口

```cpp
// aclnn 接口
void reduce_sum(const Tensor& x, int64_t axis, Tensor& y);

// Kernel
template <REDUCE_TPL_PARAM>
__global__ __aicore__ void reduce_sum_ra_kernel(
    GM_ADDR x,        // [R, C]
    GM_ADDR y,        // [C]
    GM_ADDR workspace,
    GM_ADDR tiling
);
```

### 1.3 内存布局

```
GM 中 x 按行优先存储: [row0 | row1 | row2 | ... | row_{R-1}]
  每行 C 个元素连续
  每列 R 个元素不连续（间隔 C 个元素）

归约方向: 沿列方向（axis=0），对每列的 R 个值求和
```

---

## 二、场景判定

### 2.1 判定流程

```
shape = [R, C], axis = 0

Step 1: C > 1 ?
  ├─ C = 1 → AR 场景（尾轴归约），用 Level 2 ReduceSum
  └─ C > 1 → RA 场景（非尾轴归约），用 Pattern::Reduce::RA

Step 2: R 能否一次放入 UB？
  ├─ R ≤ R_max → FullLoad（全载），一次 CopyIn 后直接归约
  └─ R > R_max → RowSplit（分载），分 chunk 搬运 + UB 间二分累加
```

### 2.2 分支总览

```
                    shape=[R,C], axis=0
                           │
                   ┌───────┴───────┐
                   │               │
                C = 1           C > 1
              (AR场景)        (RA场景)
                   │               │
              Level 2       ┌──────┴──────┐
              ReduceSum     │             │
                         R ≤ R_max    R > R_max
                        (FullLoad)   (RowSplit)
                            │             │
                      Pattern::RA   Pattern::RA
                      一次归约       分chunk + UB间二分累加
```

---

## 三、FullLoad 分支（R ≤ R_max）

### 3.1 适用条件

全部 R 行数据可一次放入 UB 双缓冲：

```
2 × R × tileCLen × sizeof(T) + 2 × tileCLen × sizeof(T) + tmpBufSize ≤ UB_SIZE
```

### 3.2 数据流

```
GM [R, C]
  │ 多核切分 C 轴: 每核处理 R × tileCLen
  ▼
DataCopyPad: blockCount=R, blockLen=tileCLen×sizeof(T), srcStride=(C-tileCLen)×sizeof(T)
  │
  ▼
UB: (R, alignedCols) 矩阵
  │
  ▼
ReduceSum<float, Pattern::Reduce::RA>  (srcShape={R, alignedCols})
  │  沿第一维归约，输出 (alignedCols) 向量
  ▼
DataCopyPad → GM [C] 对应位置
```

### 3.3 Buffer 规划

```cpp
constexpr uint32_t cTileBase = 64;  // FP32: 256/4
uint32_t alignedCols = Ceil(tileCLen * sizeof(float), 32) / sizeof(float);

// Double Buffer 模式
pipe->InitBuffer(inQueueX, 2, R * alignedCols * sizeof(float));
pipe->InitBuffer(outQueueY, 2, alignedCols * sizeof(float));
pipe->InitBuffer(tmpBuf, tmpBufSize);

// UB = 2×R×alignedCols×4 + 2×alignedCols×4 + tmpBufSize
```

### 3.4 R_max 计算

```cpp
constexpr uint32_t cTileBase = 64;
uint32_t tmpBufSize = 4096;
uint32_t overhead = 2 * cTileBase * sizeof(float) + tmpBufSize;
uint32_t R_max = (UB_SIZE - overhead) / (2 * cTileBase * sizeof(float));
R_max = std::min(R_max, 255u);   // API repeatTimes ≤ 255
R_max = std::max(R_max, 1u);
// 实际 R_max ≈ 255 (受 API 限制)
```

### 3.5 Kernel 实现

```cpp
void ProcessFullLoad(uint32_t cStart, uint32_t tileCLen,
                     uint32_t R, uint32_t C, GM_ADDR x, GM_ADDR y)
{
    uint32_t alignedCols = Ceil(tileCLen * sizeof(float), 32) / sizeof(float);

    // 1. GM → UB (跨步拷贝)
    LocalTensor<float> xLocal = inQueueX.AllocTensor<float>();
    DataCopyExtParams cp;
    cp.blockCount = R;
    cp.blockLen   = tileCLen * sizeof(float);
    cp.srcStride  = (C - tileCLen) * sizeof(float);
    cp.dstStride  = 0;
    DataCopyPad(xLocal, xGm[cStart], cp, DataCopyPadExtParams<float>{false,0,0,0});
    inQueueX.EnQue(xLocal);

    // 2. ReduceSum<Pattern::RA>
    LocalTensor<float> xC = inQueueX.DeQue<float>();
    LocalTensor<float> yC = outQueueY.AllocTensor<float>();
    LocalTensor<uint8_t> t = tmpBuf.Get<uint8_t>();
    uint32_t srcShape[] = {R, alignedCols};
    ReduceSum<float, Pattern::Reduce::RA>(yC, xC, t, srcShape, true);
    outQueueY.EnQue(yC);
    inQueueX.FreeTensor(xC);

    // 3. UB → GM
    LocalTensor<float> yL = outQueueY.DeQue<float>();
    DataCopyPad(yGm[cStart], yL, DataCopyExtParams{1, tileCLen*sizeof(float), 0, 0});
    outQueueY.FreeTensor(yL);
}
```

---

## 四、RowSplit + UB 间二分累加（R > R_max）

### 4.1 问题分析

当 R > R_max 时，需要分多次将数据搬入 UB，每次处理 `R_chunk` 行。

```
R 很大时的归约过程:
  Chunk 0: 搬入 R[0:R_chunk]    → UB 内 ReduceSum → partial_0[tileCLen]
  Chunk 1: 搬入 R[R_chunk:2*R_chunk] → UB 内 ReduceSum → partial_1[tileCLen]
  ...
  Chunk K-1: 搬入尾chunk          → UB 内 ReduceSum → partial_{K-1}[tileCLen]

  最终: y[j] = partial_0[j] + partial_1[j] + ... + partial_{K-1}[j]
```

如果直接用顺序累加 `y = y + partial_k`，当 R 很大、chunk 很多时：
- 浮点误差按 O(K) 累积
- 先累加的 chunk 贡献被后续大数"吃掉"

### 4.2 二分累加核心思想

将 K 个部分结果组织成**二叉树**进行合并，深度 log₂(K)，误差按 O(log K) 增长。

```
顺序累加:  partial_0 + partial_1 + partial_2 + ... + partial_{K-1}
           误差 O(K)，单条串行依赖链

二分累加:
            partial_0  partial_1  partial_2  partial_3  partial_4  partial_5  partial_6  partial_7
               │          │          │          │          │          │          │          │
               └─Add──────┘          └─Add──────┘          └─Add──────┘          └─Add──────┘
                    │                     │                     │                     │
                    └──────Add────────────┘                     └──────Add────────────┘
                           │                                              │
                           └──────────────────Add─────────────────────────┘
                                                   │
                                              最终结果
           误差 O(log K)，同层并行无依赖
```

### 4.3 三级二分架构

| 层次 | 位置 | 数据粒度 | 机制 |
|------|------|---------|------|
| **L1: UB 内 Pattern 归约** | Kernel | R_chunk 行 → tileCLen 向量 | `ReduceSum<Pattern::RA>` 在 UB 内完成单 chunk 的列方向归约 |
| **L2: UB 间缓存树累加** | Kernel | 多个 chunk 结果向量 → 1 个向量 | `DoCaching()` 将各 chunk 结果按二叉树逐层合并 |
| **L3: 二分调度** | Kernel 主循环 | 控制 chunk 处理顺序 | `LinearComputeR()` 将 chunk 按二分点配对，配对结果送入缓存树 |

### 4.4 二分调度（L3）

```
输入: K = R_chunks（总 chunk 数）

Step 1: 找二分点
  bisectionPos  = 不大于 K 的最大 2 的幂 (如 K=13 → 8)
  bisectionTail = K - bisectionPos                (如 13-8=5)

Step 2: 分两阶段处理

Phase A (尾段配对): chunk_i, i ∈ [0, bisectionTail)
  配对: chunk_i ←→ chunk_{i + bisectionPos}
  两组数据各自搬入 UB → 各自 ReduceSum<Pattern::RA> → 两个向量 Add → 送入缓存树

Phase B (主段独立): chunk_i, i ∈ [bisectionTail, bisectionPos)
  单 chunk 搬入 UB → ReduceSum<Pattern::RA> → 送入缓存树
```

**示例**: K=13 (13 个 chunk)

```
bisectionPos=8, bisectionTail=5

Phase A (i=0..4):                    Phase B (i=5..7):
  chunk[0] + chunk[8]  → cache        chunk[5] → cache
  chunk[1] + chunk[9]  → cache        chunk[6] → cache
  chunk[2] + chunk[10] → cache        chunk[7] → cache
  chunk[3] + chunk[11] → cache
  chunk[4] + chunk[12] → cache

所有结果经缓存树逐层合并后，从树根读出最终结果
```

> **为什么配对比单独累加精度更好？** chunk_i 与 chunk_{i+bisectionPos} 在 R 轴上距离远（量级分布更均匀），配对相加后量级相近，再进入缓存树与同样经过配对的结果合并，每层操作数都具有相近量级。

### 4.5 缓存树累加（L2）

#### 4.5.1 节点映射

缓存树是一个完全二叉树，节点编号由 `GetCacheID()` 位运算确定：

```cpp
int64_t GetCacheID(int64_t idx) {
    return __builtin_popcount(idx ^ (idx + 1)) - 1;
}
```

| 迭代 idx | 二进制 | idx^(idx+1) | popcount | cacheID | 行为 |
|----------|--------|-------------|----------|---------|------|
| 0 | 0000 | 0001 | 1 | 0 | 写入 level 0（叶子） |
| 1 | 0001 | 0011 | 2 | 1 | 合并 level 0 → 写入 level 1 |
| 2 | 0010 | 0001 | 1 | 0 | 写入 level 0（新叶子） |
| 3 | 0011 | 0111 | 3 | 2 | 合并 level 0,1 → 写入 level 2 |
| 4 | 0100 | 0001 | 1 | 0 | 写入 level 0（新叶子） |
| 5 | 0101 | 0011 | 2 | 1 | 合并 level 0 → 写入 level 1 |
| 6 | 0110 | 0001 | 1 | 0 | 写入 level 0（新叶子） |
| 7 | 0111 | 1111 | 4 | 3 | 合并 level 0,1,2 → 写入 level 3（根） |

**规律**: 当 idx 到达 2 的幂次 − 1 时（1, 3, 7, 15...），触发一次高层级合并。

#### 4.5.2 缓存结构

每个缓存节点存储一个**向量**（长度 = tileCLen），因为 2D RA 场景下每列独立归约：

```cpp
// 缓存树: cacheDepth 层, 每层存 tileCLen 个 float
// cacheDepth = log2(bisectionPos) + 1
// 总缓存空间 = cacheDepth × tileCLen × sizeof(float)

// 示例: bisectionPos=8, cacheDepth=4, tileCLen=64
//   总缓存 = 4 × 64 × 4 = 1024 bytes
```

#### 4.5.3 DoCaching 流程

```cpp
// 对每个 chunk 的归约结果 chunkResult[tileCLen]，送入缓存树
void DoCaching(int64_t cacheID, LocalTensor<float>& chunkResult,
               LocalTensor<float>* cacheLevels, uint32_t vecLen,
               int64_t cacheCount)
{
    LocalTensor<float> merged = chunkResult;

    // 逐层向上合并
    for (int64_t level = 0; level < cacheID; level++) {
        // merged = merged + cacheLevels[level]
        Add<float>(merged, merged, cacheLevels[level], vecLen);
    }

    // 写入当前层
    DataCopy(cacheLevels[cacheID], merged, vecLen);
}

// 所有 chunk 处理完后，从最高层读出最终结果
// rootLevel = cacheCount - 1 (但不一定是最高的非空层)
// 实际: 找到最高的非空层，或从 cache 根节点读取
```

> 注意：在 `bisectionPos` 是 2 的幂时，最后一轮的 cacheID = cacheCount − 1，直接落在根节点。否则需要额外合并。

### 4.6 完整数据流

```
GM [R, C]
  │
  ├─ 多核切分 C 轴: 每核处理 R × tileCLen
  │
  ├─ 二分调度: K chunk → bisectionPos + bisectionTail
  │
  ▼ 循环处理
┌──────────────────────────────────────────────────────┐
│                                                      │
│  Phase A (i < bisectionTail):                        │
│    ┌─ 搬入 chunk[i] (R_chunk 行) → Pattern::RA → p1 │
│    ├─ 搬入 chunk[i+bisectionPos] (R_chunk 行) → p2   │
│    └─ p = Add(p1, p2) → DoCaching(cache)             │
│                                                      │
│  Phase B (i >= bisectionTail):                       │
│    └─ 搬入 chunk[i] (R_chunk 行) → Pattern::RA → p  │
│       → DoCaching(cache)                             │
│                                                      │
└──────────────────────────────────────────────────────┘
  │
  ▼
从缓存树根节点读取最终结果 → GM [C]
```

### 4.7 Buffer 规划

```cpp
constexpr uint32_t cTileBase = 64;
uint32_t alignedCols = Ceil(tileCLen * sizeof(float), 32) / sizeof(float);

int64_t cacheDepth = log2(bisectionPos) + 1;
uint32_t cacheBufSize = cacheDepth * alignedCols * sizeof(float);

// Phase A 需要同时存两个 chunk 的输入（或 ping/pong 交替）
// 如果 UB 够: Double Buffer for X
// 如果 UB 紧: Single Buffer, 分两次搬入

// 输入 Buffer (一个 chunk)
pipe->InitBuffer(inQueueX, 1, R_chunk_size * alignedCols * sizeof(float));

// 中间结果 Buffer (Phase A 需要存 p1 等待 p2)
pipe->InitBuffer(tmpResult, 1, alignedCols * sizeof(float));

// 缓存树 Buffer
pipe->InitBuffer(cacheBuf, 1, cacheBufSize);

// 临时 Buffer (Pattern::RA 的 sharedTmpBuffer)
pipe->InitBuffer(tmpBuf, 1, tmpBufSize);

// 总 UB ≈ R_chunk×alignedCols×4 + alignedCols×4 + cacheDepth×alignedCols×4 + tmpBufSize
```

### 4.8 R_max 计算（含缓存树开销）

```cpp
constexpr uint32_t cTileBase = 64;
uint32_t tmpBufSize = 4096;
uint32_t alignedCols = cTileBase;  // 保守用 cTileBase 估算

// 估算 cacheDepth: 最坏情况 R_chunks ≈ R/1 = R, bisectionPos = 2^floor(log2(R))
// 实际 tiling 时已知 R_chunks，可精确算
int64_t maxRChunks = (R + 1 - 1) / 1;  // 占位, 实际在 tiling 时迭代
// 简化为用 R_max 自身迭代求解（详见 Host Tiling 流程）

// overhead = input_buf + tmpResult + cacheBuf + tmpBuf
uint32_t cacheDepth = 12;  // 保守: log2(2048)+1
uint32_t overhead = cTileBase * sizeof(float)                     // input (单 chunk)
                  + cTileBase * sizeof(float)                     // tmpResult
                  + cacheDepth * cTileBase * sizeof(float)        // cacheBuf
                  + tmpBufSize;                                   // tmpBuf
// overhead ≈ 64×4 + 64×4 + 12×64×4 + 4096 = 256 + 256 + 3072 + 4096 = 7680

uint32_t R_max = (UB_SIZE - overhead) / (cTileBase * sizeof(float));
R_max = std::min(R_max, 255u);
R_max = std::max(R_max, 32u);
```

### 4.9 Kernel 实现

```cpp
struct DichotomyState {
    int64_t bisectionPos;     // 不大于 K 的最大 2 的幂
    int64_t bisectionTail;    // K - bisectionPos
    int64_t cacheCount;       // log2(bisectionPos) + 1
    int64_t iteration;        // 当前迭代计数 (0, 1, 2, ...)
};

void InitDichotomy(int64_t totalChunks, DichotomyState* state) {
    state->bisectionPos  = FindNearestPower2(totalChunks);
    state->bisectionTail = totalChunks - state->bisectionPos;
    state->cacheCount    = CalLog2(state->bisectionPos) + 1;
    state->iteration     = 0;
}

void ProcessRowSplitDichotomy(uint32_t cStart, uint32_t tileCLen,
                              uint32_t R, uint32_t C,
                              uint32_t R_chunk_size, uint32_t R_last_chunk,
                              DichotomyState& ds,
                              GM_ADDR x, GM_ADDR y)
{
    uint32_t alignedCols = Ceil(tileCLen * sizeof(float), 32) / sizeof(float);

    // Phase A: 尾段配对
    for (int64_t i = 0; i < ds.bisectionTail; i++) {
        // 搬入并归约 chunk[i]
        LocalTensor<float> p1 = LoadAndReduce(cStart, i * R_chunk_size,
                                              R_chunk_size, tileCLen, C, alignedCols, x);
        // 搬入并归约 chunk[i + bisectionPos]
        int64_t j = i + ds.bisectionPos;
        uint32_t jCount = (j == R_chunks - 1) ? R_last_chunk : R_chunk_size;
        LocalTensor<float> p2 = LoadAndReduce(cStart, j * R_chunk_size,
                                              jCount, tileCLen, C, alignedCols, x);
        // 配对累加
        Add<float>(p1, p1, p2, alignedCols);

        // 送入缓存树
        int64_t cid = GetCacheID(ds.iteration++);
        DoCaching(cid, p1, cacheLevels, alignedCols, ds.cacheCount);
    }

    // Phase B: 主段独立
    for (int64_t i = ds.bisectionTail; i < ds.bisectionPos; i++) {
        uint32_t rStart = i * R_chunk_size;
        uint32_t rCount = (i == R_chunks - 1) ? R_last_chunk : R_chunk_size;
        LocalTensor<float> p = LoadAndReduce(cStart, rStart, rCount,
                                              tileCLen, C, alignedCols, x);
        int64_t cid = GetCacheID(ds.iteration++);
        DoCaching(cid, p, cacheLevels, alignedCols, ds.cacheCount);
    }

    // 从缓存树读取最终结果
    // 根节点位于 cacheLevels[ds.cacheCount - 1]
    LocalTensor<float> finalResult = cacheLevels[ds.cacheCount - 1];

    // 输出
    DataCopyExtParams outParams;
    outParams.blockCount = 1;
    outParams.blockLen   = tileCLen * sizeof(float);
    DataCopyPad(yGm[cStart], finalResult, outParams);
}

// 辅助: 搬入一个 chunk 并完成 UB 内归约
LocalTensor<float> LoadAndReduce(uint32_t cStart, uint32_t rStart,
                                  uint32_t rCount, uint32_t tileCLen,
                                  uint32_t C, uint32_t alignedCols,
                                  GM_ADDR x)
{
    LocalTensor<float> xLocal = inQueueX.AllocTensor<float>();
    DataCopyExtParams cp;
    cp.blockCount = rCount;
    cp.blockLen   = tileCLen * sizeof(float);
    cp.srcStride  = (C - tileCLen) * sizeof(float);
    cp.dstStride  = 0;
    DataCopyPad(xLocal, xGm[cStart + rStart * C], cp,
                DataCopyPadExtParams<float>{false, 0, 0, 0});
    inQueueX.EnQue(xLocal);

    LocalTensor<float> xC = inQueueX.DeQue<float>();
    LocalTensor<float> result = tmpResultBuf.Get<float>();
    LocalTensor<uint8_t> t = tmpBuf.Get<uint8_t>();
    uint32_t srcShape[] = {rCount, alignedCols};
    ReduceSum<float, Pattern::Reduce::RA>(result, xC, t, srcShape, true);
    inQueueX.FreeTensor(xC);
    return result;
}
```

### 4.10 缓存树空间精确计算

```cpp
// Host 侧计算
uint64_t CalcCacheBufSize(uint32_t R, uint32_t R_chunk_size, uint32_t tileCLen,
                          uint32_t typeSize) {
    uint32_t R_chunks = (R + R_chunk_size - 1) / R_chunk_size;
    uint32_t bisectionPos = 1;
    while (bisectionPos * 2 <= R_chunks) bisectionPos <<= 1;
    // 修正: FindNearestPower2 是不大于 R_chunks 的最大 2 的幂
    // bisectionPos = 1 << floor(log2(R_chunks))

    uint32_t cacheDepth = 0;
    uint32_t tmp = bisectionPos;
    while (tmp > 0) { cacheDepth++; tmp >>= 1; }
    // cacheDepth = log2(bisectionPos) + 1

    uint32_t alignedCols = Ceil(tileCLen * typeSize, 32) / typeSize;
    return cacheDepth * alignedCols * typeSize;
}
```

---

## 五、多核切分（C 轴）

### 5.1 切分策略

```
C 轴是多核并行的唯一维度。

最小切分单位: cTileBase = VECTOR_REG_WIDTH / sizeof(T)
  FP32: 64
  FP16: 128
```

### 5.2 三约束计算 tileCLen

```cpp
constexpr uint32_t cTileBase = 64;  // FP32

// 约束1: UB 容量限制
// FullLoad: 2×R×cTileBase×4 + 2×cTileBase×4 + tmpBufSize
// RowSplit: R_chunk×cTileBase×4 + cTileBase×4 + cacheBufSize + tmpBufSize

uint64_t perUnitUB;
uint64_t fixedUB;
if (isFullLoad) {
    perUnitUB = 2 * R * cTileBase * sizeof(float);
    fixedUB   = 2 * cTileBase * sizeof(float) + tmpBufSize;
} else {
    perUnitUB = R_chunk_size * cTileBase * sizeof(float) + cacheBufSize;
    fixedUB   = cTileBase * sizeof(float) + tmpBufSize;
}
int64_t ubMax = (UB_SIZE - fixedUB) / perUnitUB;
if (ubMax < 1) ubMax = 1;

// 约束2: C 轴维度限制
int64_t cMax = (C + cTileBase - 1) / cTileBase;

// 约束3: 多核负载均衡
int64_t lbMax = (cMax + blockDim - 1) / blockDim;

int64_t factor = std::min({ubMax, cMax, lbMax});
factor = std::max(factor, 1L);

uint32_t tileCLen = factor * cTileBase;
```

### 5.3 Tile 分配

```cpp
uint32_t cTiles      = (C + tileCLen - 1) / tileCLen;
uint32_t tilesPerCore = (cTiles + blockDim - 1) / blockDim;

uint32_t tStart = blockIdx * tilesPerCore;
uint32_t tEnd   = std::min(tStart + tilesPerCore, cTiles);

for (uint32_t t = tStart; t < tEnd; t++) {
    uint32_t cStart  = t * tileCLen;
    uint32_t curCLen = std::min(tileCLen, C - cStart);
    // FullLoad or RowSplit with curCLen
}
```

---

## 六、精度设计

### 6.1 类型提升

| 输入 | 中间计算 | 输出 | 原因 |
|------|---------|------|------|
| FP16 | FP32 | FP16 | 累加易溢出，FP16 尾数仅 10bit |
| BF16 | FP32 | BF16 | 同上 |
| FP32 | FP32 | FP32 | 无需提升 |

### 6.2 二分累加的精度收益

| 方式 | 误差增长 | 累加轮数 R=4096 | 适用 |
|------|---------|---------------|------|
| 顺序累加 | O(R) | 4096 次串行 Add | R ≤ 255 |
| UB 间二分累加 | O(log K) | ~12 层缓存树合并 | R > 255 |

**理论依据**: 二分累加保证每层合并的操作数量级相近，避免"大数吃小数"。对于 FP32，4096 次顺序累加可能损失 2-3 位有效数字；二分累加仅损失约 log₂(4096)/log₂(2) ≈ 0.5 位。

### 6.3 精度基准

| 输出 dtype | atol | rtol |
|-----------|------|------|
| FP32 | 1e-6 | 1e-5 |
| FP16 | 1e-2 | 1e-3 |
| BF16 | 1e-2 | 1e-3 |

---

## 七、Tiling 数据结构

### 7.1 TilingKey

```cpp
struct ReduceSumRATilingKey {
    uint32_t loadMode : 1;   // 0=FullLoad, 1=RowSplit+二分累加
    uint32_t dtype    : 2;   // 0=FP16, 1=FP32, 2=BF16
    uint32_t reserved : 29;
};
```

### 7.2 TilingData

```cpp
struct ReduceSumRATilingData {
    // 输入维度
    uint32_t R;
    uint32_t C;

    // UB 切分
    uint32_t tileCLen;
    uint32_t alignedCols;
    uint32_t cTileBase;
    uint32_t cTiles;

    // 负载模式
    uint32_t loadMode;         // 0=FullLoad, 1=RowSplit

    // FullLoad 参数
    uint32_t rMax;

    // RowSplit + 二分累加参数
    uint32_t rChunks;          // R 轴总 chunk 数
    uint32_t rChunkSize;       // 每 chunk 行数
    uint32_t rLastChunk;       // 尾 chunk 行数
    uint32_t bisectionPos;     // 不大于 rChunks 的最大 2 的幂
    uint32_t bisectionTail;    // rChunks - bisectionPos
    uint32_t cacheDepth;       // log2(bisectionPos) + 1
    uint32_t cacheBufSize;     // 缓存树空间 (字节)

    // 多核
    uint32_t tilesPerCore;
    uint32_t usedCoreNum;
    uint32_t tailCoreTiles;

    // Buffer
    uint32_t tmpBufSize;

    // 精度
    uint32_t inputDtype;
    uint32_t computeDtype;
};
```

### 7.3 tmpBufSize 公式

```cpp
uint32_t ComputeTmpBufSize(uint32_t rLen, uint32_t alignedC, uint32_t typeSize) {
    constexpr uint32_t VEC = 256;
    uint32_t perRepeat = VEC / typeSize;       // FP32: 64
    uint32_t perBlock  = 32 / typeSize;         // FP32: 8
    uint32_t repeats = (rLen * alignedC + perRepeat - 1) / perRepeat;
    uint32_t size = ((repeats + perBlock - 1) / perBlock) * perBlock * typeSize;
    return std::max(size, 4096u);
}
```

---

## 八、Host 侧 Tiling 计算流程

```cpp
void ComputeTiling(uint32_t R, uint32_t C, uint32_t dtype,
                   uint32_t blockDim, ReduceSumRATilingData* td)
{
    uint32_t tSize = (dtype == 1) ? 4 : 2;  // FP32=4, FP16/BF16=2
    uint32_t cTileBase = 256 / tSize;

    // Step 1: 判定 FullLoad vs RowSplit
    uint32_t tmpBufSize = 4096;
    uint32_t overheadFL = 2 * cTileBase * tSize + tmpBufSize;
    uint32_t R_max = (UB_SIZE - overheadFL) / (2 * cTileBase * tSize);
    R_max = std::min(R_max, 255u);
    R_max = std::max(R_max, 1u);

    uint32_t loadMode = (R > R_max) ? LOAD_SPLIT : LOAD_FULL;
    uint32_t rChunks = 1, rChunkSize = R, rLastChunk = R;
    uint32_t bisectionPos = 1, bisectionTail = 0, cacheDepth = 1;
    uint32_t cacheBufSize = 0;

    // Step 2: RowSplit 时的二分参数计算
    if (loadMode == LOAD_SPLIT) {
        // 迭代求解 R_max (含缓存树开销)
        // 初始估算 cacheDepth
        uint32_t estChunks = (R + R_max - 1) / R_max;
        uint32_t estBisect = 1;
        while (estBisect * 2 <= estChunks) estBisect <<= 1;
        uint32_t estCacheDepth = 0;
        { uint32_t t = estBisect; while (t) { estCacheDepth++; t >>= 1; } }
        uint32_t estCache = estCacheDepth * cTileBase * tSize;

        uint32_t overheadSP = cTileBase * tSize               // input
                            + cTileBase * tSize               // tmpResult
                            + estCache                        // cacheBuf
                            + tmpBufSize;
        R_max = (UB_SIZE - overheadSP) / (cTileBase * tSize);
        R_max = std::min(R_max, 255u);
        R_max = std::max(R_max, 32u);

        // 重新精确计算
        rChunks     = (R + R_max - 1) / R_max;
        rChunkSize  = R_max;
        rLastChunk  = R - (rChunks - 1) * rChunkSize;

        bisectionPos = 1;
        while (bisectionPos * 2 <= rChunks) bisectionPos <<= 1;
        bisectionTail = rChunks - bisectionPos;
        cacheDepth = 0;
        { uint32_t t = bisectionPos; while (t) { cacheDepth++; t >>= 1; } }
    }

    // Step 3: 计算 tileCLen (三约束)
    uint32_t alignedColsEst = Ceil(cTileBase * tSize, 32) / tSize;
    tmpBufSize = ComputeTmpBufSize(loadMode == LOAD_SPLIT ? rChunkSize : R,
                                   alignedColsEst, tSize);
    cacheBufSize = cacheDepth * alignedColsEst * tSize;

    uint64_t ubPerTile = (loadMode == LOAD_SPLIT)
        ? rChunkSize * cTileBase * tSize + cacheBufSize + cTileBase * tSize + tmpBufSize
        : 2 * R * cTileBase * tSize + 2 * cTileBase * tSize + tmpBufSize;
    uint64_t fixedUB = (loadMode == LOAD_SPLIT)
        ? cTileBase * tSize + tmpBufSize
        : 2 * cTileBase * tSize + tmpBufSize;

    int64_t ubMax = (UB_SIZE - fixedUB) / ubPerTile;
    if (ubMax < 1) ubMax = 1;
    int64_t cMax  = (C + cTileBase - 1) / cTileBase;
    int64_t lbMax = (cMax + blockDim - 1) / blockDim;
    int64_t factor = std::max(std::min({ubMax, cMax, lbMax}), 1L);

    uint32_t tileCLen    = factor * cTileBase;
    uint32_t alignedCols = Ceil(tileCLen * tSize, 32) / tSize;
    tmpBufSize = ComputeTmpBufSize(loadMode == LOAD_SPLIT ? rChunkSize : R,
                                   alignedCols, tSize);
    cacheBufSize = cacheDepth * alignedCols * tSize;

    // Step 4: 填写 TilingData
    uint32_t cTiles = (C + tileCLen - 1) / tileCLen;
    uint32_t tilesPerCore = (cTiles + blockDim - 1) / blockDim;

    td->R             = R;
    td->C             = C;
    td->tileCLen      = tileCLen;
    td->alignedCols   = alignedCols;
    td->cTileBase     = cTileBase;
    td->cTiles        = cTiles;
    td->loadMode      = loadMode;
    td->rMax          = R_max;
    td->rChunks       = rChunks;
    td->rChunkSize    = rChunkSize;
    td->rLastChunk    = rLastChunk;
    td->bisectionPos  = bisectionPos;
    td->bisectionTail = bisectionTail;
    td->cacheDepth    = cacheDepth;
    td->cacheBufSize  = cacheBufSize;
    td->tilesPerCore  = tilesPerCore;
    td->tmpBufSize    = tmpBufSize;
}
```

---

## 九、rLength vs rLengthAlign 对照

| 参数位置 | 用 rLength（有效数据） | 用 rLengthAlign（对齐后） |
|---------|:---:|:---:|
| DataCopyPad blockLen | ✅ | ❌ |
| ReduceSum count（srcShape[0]） | ✅ | ❌ |
| UB 内 rowOffset 计算 | ❌ | ✅ |
| Buffer 大小分配 | ❌ | ✅ |
| 缓存树向量长度 | ❌ | ✅ |

---

## 十、测试用例

### 10.1 L0 用例

| 编号 | R | C | dtype | R_max 判定 | 预期分支 |
|------|---|---|-------|-----------|---------|
| L0-1 | 64 | 32 | FP32 | R ≤ 255 | FullLoad |
| L0-2 | 64 | 128 | FP32 | R ≤ 255 | FullLoad |
| L0-3 | 128 | 64 | FP32 | R ≤ 255 | FullLoad |
| L0-4 | 255 | 64 | FP32 | R = R_max 边界 | FullLoad |
| L0-5 | 256 | 64 | FP32 | R > 255 | RowSplit + 二分累加 |
| L0-6 | 512 | 64 | FP32 | R > 255 | RowSplit + 二分累加 |
| L0-7 | 64 | 32 | FP16 | R ≤ 255 | FullLoad + 混合精度 |

### 10.2 L1 用例（大 R，重点验证二分累加精度）

| 编号 | R | C | dtype | K (chunks) | 说明 |
|------|---|---|-------|-----------|------|
| L1-1 | 1024 | 256 | FP32 | 4 | 二分累加，bisectionPos=4 |
| L1-2 | 2047 | 256 | FP32 | 8 | 非 2 的幂，bisectionPos=8, tail=0 |
| L1-3 | 4096 | 256 | FP32 | 16 | bisectionPos=16 |
| L1-4 | 5000 | 256 | FP32 | 20 | bisectionPos=16, tail=4，验证 Phase A 配对 |
| L1-5 | 8192 | 512 | FP32 | 32 | 大 R × 大 C，二分累加 + 多核 |
| L1-6 | 4096 | 256 | FP16 | 16 | FP16 输入 + FP32 中间 + 二分累加 |

### 10.3 边界用例

| 编号 | R | C | dtype | 说明 |
|------|---|---|-------|------|
| B-1 | 1 | 1024 | FP32 | R=1，单元素归约 |
| B-2 | 256 | 1 | FP32 | C=1，走 AR 分支 |
| B-3 | 256 | 255 | FP32 | 非对齐列数 |
| B-4 | 256 | 4096 | FP32 | 大 C，多核切分，尾 tile |
| B-5 | 257 | 64 | FP32 | R 刚超 R_max，chunks=2, bisectionPos=2 |

### 10.4 精度判定

| dtype | atol | rtol |
|-------|------|------|
| FP32 | 1e-6 | 1e-5 |
| FP16 | 1e-2 | 1e-3 |
| BF16 | 1e-2 | 1e-3 |

### 10.5 精度对比测试（二分累加 vs 顺序累加）

对 L1 用例，额外对比二分累加与简单顺序累加的精度差异：

```
golden = numpy.sum(x, axis=0)                   # FP64 参考值
result_seq  = 顺序累加结果                       # RowSplit 用顺序 Add
result_tree = 二分累加结果                       # RowSplit 用缓存树

验证: |result_tree - golden| ≤ |result_seq - golden|  (二分累加精度不低于顺序累加)
```

---

## 十一、常见问题

| 问题 | 原因 | 解决 |
|------|------|------|
| 编译: no matching ReduceSum | 接口不匹配 | 用 `Pattern::Reduce::RA` 四参数版本 |
| 精度差于预期 | srcShape[1] 用了 C 而非 alignedCols | 用对齐后列数 |
| 输出数据错误 | DataCopy srcStride 算错 | stride = (C - tileCLen) × sizeof(T) |
| FP16 精度不够 | 累加精度不足 | 走 FP32 中间计算 + 二分累加 |
| 二分累加结果错误 | DoCaching 层级合并遗漏 | 检查 `for(level=0; level<cacheID; level++)` |
| 缓存树空间不够 | cacheDepth 低估 | 用实际 bisectionPos 计算 log2 |
| 尾 chunk 大小错误 | 最后一个 chunk 与其他不一致 | 区分 rChunkSize 和 rLastChunk |
| R_max 迭代不收敛 | 初次估算的 cacheDepth 偏差大 | 两遍计算: 粗估 → 精算 |
| Phase A 配对 chunk 数量不一致 | 配对的两个 chunk 大小不同（尾 chunk） | 配对的两个 chunk 分别用对应的 rCount |
