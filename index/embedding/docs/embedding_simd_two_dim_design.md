# Embedding SIMD TwoDim 算子详细设计文档

## 1. 算子功能定义

### 1.1 语义

Embedding 算子实现 `nn.Embedding` 的前向查表操作。给定一个 2D 权重矩阵 `x`（词表）和索引张量 `indices`，按 `indices` 中的值从 `x` 的第 0 维取出对应行。

**数学表达：**

```
y[i] = x[indices[i]]    对于所有 i ∈ [0, indicesNum)
```

**输入输出规格：**

| 张量 | 类型 | 形状 | 说明 |
|------|------|------|------|
| `x` | BF16/FP16/FP32/INT8~64/UINT8~64/BOOL/DOUBLE/COMPLEX | `[numWeights, embeddingDim]` | 严格 2D 权重矩阵 |
| `indices` | INT32/INT64 | 任意形状（展开为 1D 处理） | 索引张量 |
| `y` | 同 `x` | `indices.shape + [embeddingDim]` | 输出 |

**约束：**
- `axis` 固定为 0
- `batchDims` 固定为 0
- 不支持负索引
- 越界索引输出填零

### 1.2 逻辑视图展开

将多维 `indices` 展平为 1D 后，算子等价于：

```
对于每个输出行 i ∈ [0, gatherSize):
    rowIdx = indices[i]
    if rowIdx >= 0 && rowIdx < numWeights:
        y[i, :] = x[rowIdx, :]
    else:
        y[i, :] = 0
```

其中 `gatherSize = indices 的总元素数`，`numWeights = x.shape[0]`，`embeddingDim = x.shape[1]`。

---

## 2. 硬件架构背景

### 2.1 Ascend 950 (arch35) 计算单元

| 单元 | 职责 | 关键特性 |
|------|------|---------|
| AIC (AI Core) | 调度入口 | 管理 Cube/Vector/MTE 三个执行单元 |
| Vector Unit | 向量计算 | 单指令多数据 (SIMD)，一次处理 256B 数据 |
| MTE2 | GM → UB 搬运 | 支持 DataCopyPad，按 burst/blockLen 批量搬运 |
| MTE3 | UB → GM 搬运 | 同上 |
| Scalar Unit | 标量计算 | 处理索引、地址计算等 |

### 2.2 存储层次

```
GM (Global Memory) ──MTE2──> UB (Unified Buffer) ──Vector──> UB ──MTE3──> GM
                              ↑
                         indexBuf (VECCALC 区域，Scalar 可读写)
```

- **UB 大小**：通常 256KB ~ 512KB（平台相关）
- **UB Block Size**：32B（搬运和计算的最小对齐单位）
- **Vector Register Size**：256B（一次向量指令处理的数据量）

### 2.3 SIMT vs SIMD 执行模型

| 特性 | SIMT (现有) | SIMD (本设计) |
|------|------------|--------------|
| 执行单元 | Vector Unit 以线程粒度执行 | Vector Unit 以向量指令执行 |
| 数据搬运 | 每个线程独立 GM 读写 1 个元素 | MTE2/MTE3 批量搬运整行到 UB |
| 索引访问 | 每个线程独立 GM 读 index | Scalar 批量加载 index 到 UB，缓存复用 |
| 重复索引优化 | 无 | 检测最近 3 个 index，UB 内 Copy 替代 GM 读 |
| 适用场景 | embeddingDim 小，总元素少 | embeddingDim 大，每行数据量可观 |

---

## 3. 性能分析与 SIMD 动机

### 3.1 现有 SIMT 方案的瓶颈

当 `embeddingDim` 较大时（如 1024、2048、4096），SIMT 方案的问题：

```
SIMT: 每个线程处理 1 个输出元素
      → 1 行输出 = embeddingDim 个线程协作
      → 每个线程独立执行 y[yIndex] = x[xIndex]
      → GM 读写粒度为 dtypeSize 字节（2B/4B/8B）
      → 大量小粒度随机 GM 访问，带宽利用率低
```

**示例**：`x=[30000, 4096]`，`indices=[8192]`，`dtype=FP32`
- 输出总元素 = 8192 × 4096 = 33,554,432
- SIMT 产生 33M 次 GM 读 + 33M 次 GM 写，每次 4B
- 实际 GM 带宽被大量小事务耗尽

### 3.2 SIMD 方案的优化思路

```
SIMD: 以行为单位处理
      → 1 行输出 = 1 次 MTE2 批量搬运（整行从 GM 到 UB）
      → 1 次 MTE3 批量搬运（整行从 UB 到 GM）
      → 利用 MTE 的 burst 模式，单次搬运 4096×4=16KB
      → 重复索引用 UB 内 Copy 替代 GM 读（零 GM 开销）
```

**同一示例**：
- 8192 行 × 2 次 MTE（读+写）= 16384 次批量搬运，每次 16KB
- 若索引重复率 50%，GM 读减少到 ~8192 次
- GM 带宽利用率提升数倍

---

## 4. Tiling 数据结构设计

### 4.1 结构体定义

```cpp
BEGIN_TILING_DATA_DEF(EmbeddingTilingDataSimdTwoDim)
    TILING_DATA_FIELD_DEF(int16_t, needCoreNum);       // 实际使用的 AI Core 数
    TILING_DATA_FIELD_DEF(int32_t, indiceFactor);      // indexBuf 可缓存的 indices 最大数量
    TILING_DATA_FIELD_DEF(int32_t, dtypeSize);         // 每个数据元素的字节数（经 dtype 提升后）
    TILING_DATA_FIELD_DEF(int64_t, gatherDimSize);     // x.shape[0]，词表行数
    TILING_DATA_FIELD_DEF(int64_t, innerSize);         // x.shape[1]，embedding 维度（元素数）
    TILING_DATA_FIELD_DEF(int64_t, blockFactor);       // 每个普通核处理的 indices 行数
    TILING_DATA_FIELD_DEF(int64_t, tailBlockFactor);   // 多处理 1 行的核数量
    TILING_DATA_FIELD_DEF(int64_t, maxElement);        // UB 单个 buffer slot 可容纳的元素数
END_TILING_DATA_DEF
```

### 4.2 各字段语义详解

| 字段 | 类型 | 计算方式 | 用途 |
|------|------|---------|------|
| `needCoreNum` | int16 | `blockFactor > 0 ? aivNum : tailBlockFactor` | 控制 kernel 中 `blockIdx >= needCoreNum` 的核直接返回 |
| `indiceFactor` | int32 | `INDICES_BUF_SIZE / sizeof(INDICES_T)` | 决定 `GetIndex()` 中每次从 GM 加载 indices 的批量大小 |
| `dtypeSize` | int32 | `improveDtypeSize_`（经 dtype 提升后的字节数） | 所有地址偏移计算的基础单位 |
| `gatherDimSize` | int64 | `x.shape[0]` | 越界判断：`index >= 0 && index < gatherDimSize` |
| `innerSize` | int64 | `x.shape[1] / (improveDtypeSize / originDtypeSize)` | 每行的元素数（dtype 提升后） |
| `blockFactor` | int64 | `gatherSize / aivNum` | 每个核处理的基础行数 |
| `tailBlockFactor` | int64 | `gatherSize % aivNum` | 前 `tailBlockFactor` 个核各多处理 1 行 |
| `maxElement` | int64 | `(ubAvail / ubBlockSize * ubBlockSize) / dtypeSize / BUFFER_NUM` | 单个 UB buffer 能放的元素数，决定 NoSplit/Split 分支 |

### 4.3 Tiling Key 注册

```cpp
REGISTER_TILING_DATA_CLASS(Embedding_1000000299, EmbeddingTilingDataSimdTwoDim)
```

Tiling Key 值：`1000000299UL`（与 GatherV2 SIMD TwoDim 的 key 体系一致，避免冲突）。

---

## 5. Tiling 计算逻辑

### 5.1 路由判断：IsSimdTwoDim()

```cpp
bool EmbeddingTilingBase::IsSimdTwoDim()
{
    // 条件 1：必须是 2D 场景（batchSize=1, outerSize=1）
    bool isTwoDim = batchSize_ == 1 && outerSize_ == 1;

    // 条件 2：每行数据量足够大，值得用 SIMD 批量搬运
    //   - 通用阈值：innerSize * dtypeSize >= 2048 字节
    //   - 小 dtype 特殊阈值：B8 >= 512B, B16 >= 1024B, B32 >= 1024B
    bool isSimd = (innerSize_ * improveDtypeSize_ >= SIMD_TWO_DIM_THRES ||
                   (improveDtypeSize_ == INPUT_DTYPE_B8  && innerSize_ * improveDtypeSize_ >= SIMD_B8_THRES) ||
                   (improveDtypeSize_ == INPUT_DTYPE_B16 && innerSize_ * improveDtypeSize_ >= SIMD_B16_THRES) ||
                   (improveDtypeSize_ == INPUT_DTYPE_B32 && innerSize_ * improveDtypeSize_ >= SIMD_B32_THRES))
                  && gatherSize_ >= aivNum_ / 2;

    return isTwoDim && isSimd;
}
```

**阈值说明：**

| 常量 | 值 | 含义 |
|------|----|------|
| `SIMD_TWO_DIM_THRES` | 2048 | 每行 >= 2KB 时 SIMD 收益明显 |
| `SIMD_B8_THRES` | 512 | INT8 场景降低阈值（512B = 512 个 INT8 元素） |
| `SIMD_B16_THRES` | 1024 | FP16/BF16 场景 |
| `SIMD_B32_THRES` | 1024 | FP32/INT32 场景 |
| `aivNum_ / 2` | 核数的一半 | 保证每个核至少分到 2 行，避免核利用率过低 |

### 5.2 Tiling 计算：SimdTwoDimTiling()

```cpp
ge::graphStatus EmbeddingTilingBase::SimdTwoDimTiling()
{
    // Step 1: 计算核间分配
    // gatherSize 行 indices 均匀分配到 aivNum 个核
    int64_t blockFactor     = gatherSize_ / aivNum_;        // 每核基础行数
    int64_t tailBlockFactor = gatherSize_ % aivNum_;        // 前 tailBlockFactor 个核各多 1 行
    needCoreNum_ = blockFactor > 0 ? aivNum_ : tailBlockFactor;

    // Step 2: 计算 UB 资源分配
    int64_t ubBlockSize = Ops::Base::GetUbBlockSize(context_);

    // UB 空间划分：
    // +------------------------------------------------------+
    // | indexBuf (INDICES_BUF_SIZE = 8KB)                     |
    // +------------------------------------------------------+
    // | inQueue buffer[0] (maxElement * dtypeSize)            |
    // | inQueue buffer[1] (maxElement * dtypeSize)            |
    // +------------------------------------------------------+
    //
    // maxElement = floor((ubAvail - INDICES_BUF_SIZE) / ubBlockSize * ubBlockSize
    //                    / dtypeSize / BUFFER_NUM)

    int64_t ubAvail = (ubSize_ - INDICES_BUF_SIZE) / ubBlockSize * ubBlockSize
                      / improveDtypeSize_ / BUFFER_NUM;

    // indexBuf 容量：能缓存多少个 indices
    int32_t indiceFactor = INDICES_BUF_SIZE / indicesDtypeSize_;

    // Step 3: 填充 TilingData
    simdTwoDimTilingData_.set_needCoreNum(needCoreNum_);
    simdTwoDimTilingData_.set_indiceFactor(indiceFactor);
    simdTwoDimTilingData_.set_dtypeSize(improveDtypeSize_);
    simdTwoDimTilingData_.set_gatherDimSize(gatherDimSize_);
    simdTwoDimTilingData_.set_innerSize(innerSize_);
    simdTwoDimTilingData_.set_blockFactor(blockFactor);
    simdTwoDimTilingData_.set_tailBlockFactor(tailBlockFactor);
    simdTwoDimTilingData_.set_maxElement(ubAvail);

    return ge::GRAPH_SUCCESS;
}
```

### 5.3 核间分配示意

以 `gatherSize=100, aivNum=24` 为例：

```
blockFactor     = 100 / 24 = 4
tailBlockFactor = 100 % 24 = 4

Core 0:  rows [0,  5)   -> 5 行 (blockFactor+1, 因为 0 < tailBlockFactor)
Core 1:  rows [5,  10)  -> 5 行
Core 2:  rows [10, 15)  -> 5 行
Core 3:  rows [15, 20)  -> 5 行
Core 4:  rows [20, 24)  -> 4 行 (blockFactor, 因为 4 >= tailBlockFactor)
Core 5:  rows [24, 28)  -> 4 行
...
Core 23: rows [96, 100) -> 4 行

needCoreNum = 24
```

### 5.4 UB 空间分配示意

以 `ubSize=256KB, dtypeSize=4(FP32), indicesDtypeSize=4(INT32)` 为例：

```
INDICES_BUF_SIZE = 8KB
ubAvail = (256KB - 8KB) = 248KB
         -> 对齐到 ubBlockSize(32B): 248KB (已对齐)
         -> / dtypeSize(4) = 62K 元素
         -> / BUFFER_NUM(2) = 31K 元素/buffer

maxElement = 31K 元素
           -> 每 buffer = 31K x 4B = 124KB

indiceFactor = 8KB / 4B = 2048 个 indices
```

### 5.5 DoOpTiling 路由修改

```cpp
ge::graphStatus EmbeddingTilingBase::DoOpTiling()
{
    ubBlockSize_ = Ops::Base::GetUbBlockSize(context_);
    vRegSize_    = Ops::Base::GetVRegSize(context_);

    if (MargeAxis() != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;

    if (IsSimdTwoDim()) {                          // 新增：优先判断 SIMD
        tilingMode_ = TILING_SIMD_TWO_DIM;
        return SimdTwoDimTiling();
    }
    if (IsSimtTwoDim()) {                          // 现有 SIMT 作为 fallback
        tilingMode_ = TILING_SIMT_TWO_DIM;
        return SimtTwoDimTiling();
    }
    // 其他情况报错
    return ge::GRAPH_FAILED;
}
```

### 5.6 GetTilingKey 修改

```cpp
uint64_t EmbeddingTilingBase::GetTilingKey() const
{
    if (tilingMode_ == TILING_SIMD_TWO_DIM) {
        return SIMD_TWO_DIM_TILING_KEY;            // 1000000299UL
    }
    if (tilingMode_ == TILING_SIMT_TWO_DIM) {
        return SIMT_TWO_DIM_BASE_KEY + improveDtypeSize_;
    }
    return 0UL;
}
```

---

## 6. Kernel 实现设计

### 6.1 类定义

```cpp
namespace Embedding {

template <typename INDICES_T>
class EmbeddingSimdTwoDim {
public:
    __aicore__ inline EmbeddingSimdTwoDim(TPipe* pipe);
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR indices, GM_ADDR y,
                                const EmbeddingTilingDataSimdTwoDim* tilingData);
    __aicore__ inline void Process();

private:
    // 数据搬运
    template <typename T>
    __aicore__ inline void CopyIn(LocalTensor<T> xLocal, GlobalTensor<T> xGm,
                                  int64_t offset, uint32_t nBurst, uint32_t copyLen);
    __aicore__ inline void CopyOut(int64_t offset, uint32_t nBurst, uint32_t copyLen);

    // 索引管理
    __aicore__ inline INDICES_T GetIndex(int64_t idx, int64_t endIdx);

    // 两种处理模式
    __aicore__ inline void NoSplitColProcess(int64_t colsAlign);
    __aicore__ inline void SplitColProcess(int64_t colsAlign);

    // 成员变量
    GlobalTensor<int8_t> xGm_;          // 权重矩阵（按字节寻址）
    GlobalTensor<INDICES_T> indicesGm_; // 索引张量
    GlobalTensor<int8_t> yGm_;          // 输出张量（按字节寻址）

    TPipe* pipe_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 2> inQueue_;  // 双 buffer 流水线队列
    TBuf<QuePosition::VECCALC> indexBuf_;                            // 索引缓存区

    const EmbeddingTilingDataSimdTwoDim* tilingData_;
    int64_t indicesOffsetBase_ = 0;     // 当前 indexBuf 中第一个 index 的全局偏移
    int64_t curIndexSize_ = 0;          // 当前 indexBuf 中有效 index 数量
};

} // namespace Embedding
```

### 6.2 Init：资源初始化

```cpp
template <typename INDICES_T>
__aicore__ inline void EmbeddingSimdTwoDim<INDICES_T>::Init(
    GM_ADDR x, GM_ADDR indices, GM_ADDR y,
    const EmbeddingTilingDataSimdTwoDim* tilingData)
{
    tilingData_ = tilingData;

    // GM 地址绑定（x/y 按 int8_t 寻址，便于按字节偏移）
    xGm_.SetGlobalBuffer((__gm__ int8_t*)x);
    indicesGm_.SetGlobalBuffer((__gm__ INDICES_T*)indices);
    yGm_.SetGlobalBuffer((__gm__ int8_t*)y);

    // UB 资源分配
    // inQueue: 2 个 buffer，每个 maxElement x dtypeSize 字节
    pipe_->InitBuffer(inQueue_, BUFFER_NUM, tilingData_->maxElement * tilingData_->dtypeSize);

    // indexBuf: indiceFactor x sizeof(INDICES_T) 字节
    pipe_->InitBuffer(indexBuf_, tilingData_->indiceFactor * sizeof(INDICES_T));
}
```

**UB 内存布局：**

```
+-------------------------------------------------------------+
| UB (Unified Buffer)                                          |
|                                                              |
|  +-----------------------------------------------------+    |
|  | inQueue buffer[0]                                    |    |
|  | size = maxElement x dtypeSize                        |    |
|  | 用途: MTE2 搬入数据 / Vector 处理 / MTE3 搬出       |    |
|  +-----------------------------------------------------+    |
|  | inQueue buffer[1]                                    |    |
|  | size = maxElement x dtypeSize                        |    |
|  | 用途: 双缓冲，与 buffer[0] 交替使用                  |    |
|  +-----------------------------------------------------+    |
|  | indexBuf (VECCALC 区域)                              |    |
|  | size = indiceFactor x sizeof(INDICES_T)              |    |
|  | 用途: Scalar 单元读写，缓存 indices                  |    |
|  +-----------------------------------------------------+    |
+-------------------------------------------------------------+
```

### 6.3 Process：入口分发

```cpp
template <typename INDICES_T>
__aicore__ inline void EmbeddingSimdTwoDim<INDICES_T>::Process()
{
    if (GetBlockIdx() >= tilingData_->needCoreNum) return;

    // colsAlign: 一行数据按 ubBlockSize 对齐后的字节数
    int64_t ubBlockSize = Ops::Base::GetUbBlockSize();
    int64_t colsAlign = (innerSize * dtypeSize + ubBlockSize - 1) / ubBlockSize * ubBlockSize;

    if (colsAlign <= maxElement * dtypeSize) {
        // 一行数据能放进单个 buffer slot -> 批量行处理
        NoSplitColProcess(colsAlign);
    } else {
        // 一行数据太大，需要按列切分 -> 逐行分列处理
        SplitColProcess(colsAlign);
    }
}
```

**分支判断示意：**

```
colsAlign = ceil(innerSize * dtypeSize / 32) * 32

例 1: innerSize=1024, dtypeSize=4(FP32)
  -> colsAlign = 4096B (已对齐)
  -> maxElement * dtypeSize = 31K * 4 = 124KB
  -> 4096 <= 124KB -> NoSplitColProcess
  -> onceMaxRows = 124KB / 4096 = 31 行/batch

例 2: innerSize=32768, dtypeSize=4(FP32)
  -> colsAlign = 131072B (128KB)
  -> maxElement * dtypeSize = 124KB
  -> 128KB > 124KB -> SplitColProcess
  -> loopSize = ceil(32768 / 31K) = 2 列切片
```

### 6.4 GetIndex：索引缓存管理

```cpp
template <typename INDICES_T>
__aicore__ inline INDICES_T EmbeddingSimdTwoDim<INDICES_T>::GetIndex(int64_t idx, int64_t endIdx)
{
    // 如果 idx 超出当前缓存范围，从 GM 批量加载
    if (idx >= indicesOffsetBase_ + curIndexSize_) {
        int64_t copyLen = min(endIdx - idx, indiceFactor);
        indicesOffsetBase_ = idx;
        curIndexSize_ = copyLen;

        LocalTensor<INDICES_T> tmpLocal = indexBuf_.Get<INDICES_T>();
        CopyIn(tmpLocal, indicesGm_, indicesOffsetBase_, 1, copyLen);

        // 同步：MTE2 搬运完成后 Scalar 才能读
        event_t eid = GetTPipePtr()->FetchEventID(HardEvent::MTE2_S);
        SetFlag<HardEvent::MTE2_S>(eid);
        WaitFlag<HardEvent::MTE2_S>(eid);
    }

    LocalTensor<INDICES_T> indexLocal = indexBuf_.Get<INDICES_T>();
    return indexLocal.GetValue(idx - indicesOffsetBase_);
}
```

**缓存行为示意：**

```
indiceFactor = 2048 (假设)
indices = [3, 7, 1, 9, 3, 7, ...]  (共 10000 个)

第一次调用 GetIndex(0, 10000):
  -> 加载 indices[0..2047] 到 indexBuf
  -> indicesOffsetBase_ = 0, curIndexSize_ = 2048

后续调用 GetIndex(1, 10000), GetIndex(2, 10000), ...:
  -> idx < 0 + 2048，直接读缓存，无 GM 访问

调用 GetIndex(2048, 10000):
  -> idx >= 0 + 2048，触发新一轮加载
  -> 加载 indices[2048..4095] 到 indexBuf
```

### 6.5 NoSplitColProcess：行不切列模式

**核心思想**：一个 UB buffer slot 能放下多行数据，批量处理。

```cpp
template <typename INDICES_T>
__aicore__ inline void EmbeddingSimdTwoDim<INDICES_T>::NoSplitColProcess(int64_t colsAlign)
{
    // Step 1: 确定本核负责的 indices 范围
    int64_t yStart, yEnd;
    if (GetBlockIdx() < tailBlockFactor) {
        yStart = (blockFactor + 1) * GetBlockIdx();
        yEnd   = yStart + blockFactor + 1;
    } else {
        yStart = blockFactor * GetBlockIdx() + tailBlockFactor;
        yEnd   = yStart + blockFactor;
    }
    int64_t currentCoreElements = yEnd - yStart;

    // Step 2: 计算每批处理行数
    int64_t onceMaxRows = maxElement * dtypeSize / colsAlign;
    int64_t loopNum = ceil(currentCoreElements / onceMaxRows);

    // Step 3: 分批处理
    for (int64_t i = 0; i < loopNum; i++) {
        int64_t rows = (i == loopNum - 1) ? remainder : onceMaxRows;

        // 分配 UB tensor（双缓冲，与上一批的 CopyOut 并行）
        LocalTensor<int8_t> xLocal = inQueue_.AllocTensor<int8_t>();

        // 同步：等待上一批 CopyOut 完成，释放 buffer
        WaitFlag(MTE3_V);

        // 重复索引检测窗口（最近 3 个不同的 xIndex）
        int64_t preIdx0 = -1, preIdx1 = -1, preIdx2 = -1;
        int32_t backOffset0 = 0, backOffset1 = 0, backOffset2 = 0;

        for (int64_t j = 0; j < rows; j++) {
            int64_t yIdx = yStart + i * onceMaxRows + j;
            INDICES_T index = GetIndex(yIdx, yEnd);
            int64_t xIndex = index * innerSize;
            int64_t offset = xIndex * dtypeSize;

            if (index >= 0 && index < gatherDimSize) {
                if (xIndex == preIdx0 || xIndex == preIdx1 || xIndex == preIdx2) {
                    // 重复索引：UB 内 Copy，零 GM 开销
                    WaitFlag(MTE2_V);
                    int32_t backStep = (xIndex == preIdx0) ? backOffset0 :
                                       (xIndex == preIdx1) ? backOffset1 : backOffset2;
                    Copy(xLocal[j * colsAlign], xLocal[backStep], innerSize * dtypeSize);
                } else {
                    // 新索引：MTE2 从 GM 搬运整行
                    CopyIn(xLocal[j * colsAlign], xGm_, offset, 1, innerSize * dtypeSize);
                    // 更新检测窗口（FIFO 滑动）
                    preIdx2 = preIdx1;  backOffset2 = backOffset1;
                    preIdx1 = preIdx0;  backOffset1 = backOffset0;
                    preIdx0 = xIndex;   backOffset0 = j * colsAlign;
                }
            } else {
                // 越界索引：填零
                Duplicate<int8_t>(xLocal[j * colsAlign], 0, innerSize * dtypeSize);
            }
        }

        // 入队 -> 触发 MTE3 写回 GM
        inQueue_.EnQue<int8_t>(xLocal);
        int64_t yOffset = (yStart + i * onceMaxRows) * innerSize * dtypeSize;
        CopyOut(yOffset, rows, innerSize * dtypeSize);
    }
}
```

**数据流时序（双缓冲流水线）：**

```
时间 ->
Buffer[0]:  [MTE2 搬入 batch0] [Vector处理] -------------------------------- [MTE2 搬入 batch2] ...
Buffer[1]:  ------------------ [MTE2 搬入 batch1] [Vector处理] -------------- ...
MTE3:       ---------------------------------- [写回 batch0] [写回 batch1] [写回 batch2] ...

关键：batch N 的 MTE2 与 batch N-1 的 MTE3 并行执行
```

**重复索引检测示意：**

```
indices = [5, 3, 5, 7, 3, 5, ...]

j=0: index=5, xIndex=5*1024=5120  -> GM CopyIn, preIdx0=5120
j=1: index=3, xIndex=3*1024=3072  -> GM CopyIn, preIdx0=3072, preIdx1=5120
j=2: index=5, xIndex=5120         -> 命中 preIdx1! -> UB Copy from backOffset1
j=3: index=7, xIndex=7*1024=7168  -> GM CopyIn, preIdx0=7168, preIdx1=3072, preIdx2=5120
j=4: index=3, xIndex=3072         -> 命中 preIdx1! -> UB Copy
j=5: index=5, xIndex=5120         -> 命中 preIdx2! -> UB Copy
```

### 6.6 SplitColProcess：列切分模式

**核心思想**：一行数据太大，单个 buffer 放不下，按列切片逐块搬运。

```cpp
template <typename INDICES_T>
__aicore__ inline void EmbeddingSimdTwoDim<INDICES_T>::SplitColProcess(int64_t colsAlign)
{
    // 确定本核范围（同 NoSplitCol）
    int64_t yStart, yEnd;
    // ... (同上)

    int64_t loopSize = ceil(innerSize / maxElement);

    for (int64_t i = yStart; i < yEnd; i++) {
        INDICES_T index = GetIndex(i, yEnd);
        int64_t xIndex = index * innerSize;
        int64_t yIndex = i * innerSize;

        for (int64_t j = 0; j < loopSize; j++) {
            int64_t cols = (j == loopSize - 1) ? (innerSize - j * maxElement) : maxElement;

            LocalTensor<int8_t> xLocal = inQueue_.AllocTensor<int8_t>();
            int64_t offset = (xIndex + j * maxElement) * dtypeSize;

            if (index >= 0 && index < gatherDimSize) {
                CopyIn(xLocal[0], xGm_, offset, 1, cols * dtypeSize);
            } else {
                WaitFlag(MTE3_V);
                Duplicate<int8_t>(xLocal[0], 0, cols * dtypeSize);
            }

            inQueue_.EnQue<int8_t>(xLocal);
            int64_t yOffset = (yIndex + j * maxElement) * dtypeSize;
            CopyOut(yOffset, 1, cols * dtypeSize);
        }
    }
}
```

**列切分示意：**

```
innerSize = 32768, maxElement = 31K (约)

每行分 2 列切片:
  slice 0: elements [0, 31K)      -> 1 次 MTE2 + 1 次 MTE3
  slice 1: elements [31K, 32768)  -> 1 次 MTE2 + 1 次 MTE3

注意：SplitCol 模式下无重复索引检测（每行独立处理，无法跨行复用）
```

### 6.7 CopyIn / CopyOut 实现

```cpp
// GM -> UB 搬运
template <typename T>
__aicore__ inline void EmbeddingSimdTwoDim<INDICES_T>::CopyIn(
    LocalTensor<T> xLocal, GlobalTensor<T> xGm,
    int64_t offset, uint32_t nBurst, uint32_t copyLen)
{
    DataCopyPadExtParams<T> padExt;
    padExt.isPad = false;

    DataCopyExtParams copyExt;
    copyExt.blockCount = nBurst;
    copyExt.blockLen   = copyLen * sizeof(T);
    copyExt.srcStride  = 0;
    copyExt.dstStride  = 0;

    DataCopyPad(xLocal, xGm[offset], copyExt, padExt);
}

// UB -> GM 搬运
__aicore__ inline void EmbeddingSimdTwoDim<INDICES_T>::CopyOut(
    int64_t offset, uint32_t nBurst, uint32_t copyLen)
{
    DataCopyExtParams copyExt;
    copyExt.blockCount = nBurst;
    copyExt.blockLen   = copyLen;
    copyExt.srcStride  = 0;
    copyExt.dstStride  = 0;

    LocalTensor<int8_t> yLocal = inQueue_.DeQue<int8_t>();

    // 同步：Vector 处理完成后才能 MTE3 搬出
    event_t eid = GetTPipePtr()->FetchEventID(HardEvent::V_MTE3);
    SetFlag<HardEvent::V_MTE3>(eid);
    WaitFlag<HardEvent::V_MTE3>(eid);

    DataCopyPad(yGm_[offset], yLocal, copyExt);
    inQueue_.FreeTensor(yLocal);
}
```

---

## 7. Kernel 入口分发

### 7.1 embedding.cpp 修改

```cpp
#include "arch35/embedding_simt_two_dim.h"
#include "arch35/embedding_simt_no_contiguous.h"
#include "arch35/embedding_simd_two_dim.h"       // 新增

#define SIMD_TWO_DIM_TILING_KEY 1000000299UL     // 新增

extern "C" __global__ __aicore__ void embedding(
    GM_ADDR x, GM_ADDR indices, GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tiling)
{
    TPipe pipe;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    // 现有 SIMT 分支（保持不变）
    // ...

    // 新增 SIMD TwoDim 分支
    else if (TILING_KEY_IS(SIMD_TWO_DIM_TILING_KEY)) {
        GET_TILING_DATA_WITH_STRUCT(EmbeddingTilingDataSimdTwoDim, tilingData, tiling);
        EmbeddingSimdTwoDim<DTYPE_INDICES> embeddingOp(&pipe);
        embeddingOp.Init(x, indices, y, &tilingData);
        embeddingOp.Process();
    }
}
```

---

## 8. 同步机制详解

### 8.1 事件类型与用途

| 事件 | 方向 | 用途 |
|------|------|------|
| `HardEvent::MTE3_V` | MTE3 -> Vector | 上一批 CopyOut 完成后，当前 buffer 可被 MTE2 写入 |
| `HardEvent::MTE2_V` | MTE2 -> Vector | 当前行 CopyIn 完成后，才能对该行做 UB Copy（重复索引） |
| `HardEvent::MTE2_S` | MTE2 -> Scalar | indices 从 GM 搬到 indexBuf 完成后，Scalar 才能读 |
| `HardEvent::V_MTE3` | Vector -> MTE3 | 当前批 Vector 处理完成后，才能 CopyOut 到 GM |

### 8.2 NoSplitCol 中的同步时序

```
对于每一批 (batch i):

1. AllocTensor -> 获取 buffer
2. WaitFlag(MTE3_V)     <- 确保上一批 CopyOut 已完成，buffer 可复用
3. 对每行 j:
   a. GetIndex()         <- 内部有 MTE2_S 同步
   b. if 重复:
        WaitFlag(MTE2_V) <- 确保前一行 CopyIn 完成
        Copy (UB->UB)
      else:
        CopyIn (GM->UB)   <- MTE2 异步发起
4. EnQue
5. WaitFlag(V_MTE3)      <- 确保 Vector 处理完成
6. CopyOut (UB->GM)       <- MTE3 异步发起
```

---

## 9. 完整文件改动清单

| 文件 | 操作 | 改动内容 |
|------|------|---------|
| `op_kernel/arch35/embedding_simd_two_dim.h` | **新增** | SIMD TwoDim kernel 完整实现（约 250 行） |
| `op_kernel/embedding.cpp` | 修改 | 新增 `#include`、tiling key 宏定义、分发分支 |
| `op_host/arch35/embedding_tiling_simt.h` | 修改 | 新增 `EmbeddingTilingDataSimdTwoDim` 结构体定义；新增 `SimdTwoDimTiling()`、`IsSimdTwoDim()` 声明；新增 `simdTwoDimTilingData_` 成员 |
| `op_host/arch35/embedding_tiling_simt.cpp` | 修改 | 新增 `IsSimdTwoDim()`、`SimdTwoDimTiling()` 实现；修改 `DoOpTiling()`、`GetTilingKey()`、`PostTiling()`、`DumpTilingInfo()` |

---

## 10. 适用场景与性能预期

### 10.1 路由条件总结

```
                    +- innerSize * dtypeSize < 阈值 --> SIMT TwoDim
                    |    (每行小，线程并行度高)
Embedding 2D ------+
                    |    innerSize * dtypeSize >= 阈值
                    +- && gatherSize >= aivNum/2 ----> SIMD TwoDim
                         (每行大，批量搬运收益高)
```

### 10.2 典型场景对比

| 场景 | x shape | indices | dtype | 每行字节 | 路由 |
|------|---------|---------|-------|---------|------|
| NLP 小模型 | [10000, 256] | [4096] | FP16 | 512B | SIMT |
| NLP 中模型 | [30000, 1024] | [8192] | FP32 | 4KB | **SIMD** |
| NLP 大模型 | [50000, 4096] | [16384] | BF16 | 8KB | **SIMD** |
| 推荐系统 | [1000000, 128] | [65536] | FP32 | 512B | SIMT |
| 推荐系统大 emb | [1000000, 2048] | [65536] | FP16 | 4KB | **SIMD** |

### 10.3 性能收益来源

| 优化点 | SIMT | SIMD | 收益 |
|--------|------|------|------|
| GM 读粒度 | dtypeSize 字节/次 | innerSize x dtypeSize 字节/次 | MTE burst 模式，带宽利用率提升 |
| GM 写粒度 | dtypeSize 字节/次 | rows x innerSize x dtypeSize 字节/次 | 批量写回 |
| 重复索引 | 每次读 GM | UB 内 Copy（约 0 GM 开销） | 高重复率场景 GM 访问量下降 50%+ |
| 索引读取 | 每线程 1 次 GM 读 | 批量加载 + 缓存复用 | GM 访问次数下降 indiceFactor 倍 |
