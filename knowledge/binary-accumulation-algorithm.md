---
name: reduce-bisection-algorithm
description: Comprehensive reference for the three-level binary accumulation (二分累加) algorithm in AscendC Reduce operators — dichotomy scheduling, tree cache, and hardware fold reduction. Reusable across any reduce-type operator.
type: reference
---

# Reduce 算子二分累加算法（完整参考）

## 一、整体架构

Reduce 算子的二分累加分为**三个层次**，自底向上依次为：

| 层次 | 作用 |
|------|------|
| **UB 内单次规约** | UB 内单次规约，由 AscendC 高阶 `ReduceSum` API 内部完成 |
| **缓存树累加** | 利用 `GetCacheID()` 将多轮计算结果在缓存中以完全二叉树方式逐层合并 |
| **二分调度** | 将 `rLoopCnt`（R轴UB 间循环次数）切分为 2 的幂的主段与尾段配对 |

关系：二分调度驱动整体迭代顺序 → 每轮结果进入缓存树累加 → 最底层单次规约由 `ReduceSum` 完成。

---

## 二、二分调度 (Dichotomy Schedule)

### 2.1 核心工具函数

```cpp
__aicore__ inline uint64_t FindNearestPower2(uint64_t value)
{
    if (value == 0) return 0;
    if (value <= 2) return 1;
    if (value <= 4) return 2;
    const uint64_t num = value - 1;
    const uint64_t pow = 63 - AscendC::ScalarCountLeadingZero(num);
    return static_cast<uint64_t>(1) << pow;
}

__aicore__ inline uint64_t CalLog2(uint64_t value)
{
    uint64_t res = 0;
    while (value > 1) {
        value >>= 1;
        res++;
    }
    return res;
}
```

### 2.2 核心变量

```cpp
bisectionPos  = FindNearestPower2(rLoopCnt);    // ≤ rLoopCnt 的最大 2 的幂
cacheCount    = CalLog2(bisectionPos) + 1;       // 缓存树深度
bisectionTail = rLoopCnt - bisectionPos;         // 尾段长度
```

示例 `rLoopCnt = 13`：`bisectionPos=8`, `bisectionTail=5`, `cacheCount=4`。

### 2.3 数据划分

```
UB 间迭代: [0 ............ rLoopCnt-1]
            0       bisectionTail      bisectionPos    rLoopCnt
            |<- 头段配对 ->|<-- 独立 -->|<-- 尾段配对 -->|
            |<----------- bisectionPos ----------->|<-tail->|
```

- `[0, bisectionTail)`：主段头部，**与尾段配对合并**（Phase A）
- `[bisectionTail, bisectionPos)`：主段剩余，**独立处理**（Phase B）
- `[bisectionPos, rLoopCnt)`：尾段，**与主段头部配对合并**（Phase A）

### 2.4 Phase A：头尾配对（共 bisectionTail 对）

对于 `i ∈ [0, bisectionTail)`，将第 `i` 轮与第 `i+bisectionPos` 轮配对：

```
iter[0]↔iter[8], iter[1]↔iter[9], ..., iter[4]↔iter[12]
```

每对流程：CopyIn(i) → Compute → CopyIn(i+bisectionPos) → Compute+Add → ReduceSum → UpdateCache。

> **Double Buffer**：两个 CopyIn 分属不同 TQue slot，乒乓交替使得 MTE 搬运与 VF 计算可以流水线并行。从数据依赖看两个 slot 不会同时存活（第一个 FreeTensor 后才填第二个），但 double buffer 的物理分配是流水线并行的前提。

### 2.5 Phase B：主段独立（共 bisectionPos - bisectionTail 轮）

对于 `i ∈ [bisectionTail, bisectionPos)`：CopyIn(i) → Compute → ReduceSum → UpdateCache。

### 2.6 完整调用链

```
主循环
  ├─ Phase A (i < bisectionTail)
  │    CopyIn(i) → Compute       → result 写入 tmpBuf
  │    CopyIn(i+P) → Compute+Add → 累加到 tmpBuf
  │    ReduceSum()               → UB 内规约
  │    UpdateCache(cacheID)      → 合并到缓存树
  │
  ├─ Phase B (bisectionTail ≤ i < bisectionPos)
  │    CopyIn(i) → Compute → ReduceSum → UpdateCache
  │
  └─ PostReduce
       └─ 读 cache[(cacheCount-1) * dimAAlign]     // 读树根
```

---

## 三、缓存树累加 (Tree-Structured Cache)

### 3.1 节点分配

```cpp
int64_t GetCacheID(const int64_t idx) {
    return count_ones(idx ^ (idx + 1)) - 1;
}
```

| idx | 二进制 | idx^(idx+1) | ones | cacheID | 说明 |
|-----|--------|-------------|------|---------|------|
| 0 | 000 | 001 | 1 | 0 | 叶子层 (L0) |
| 1 | 001 | 003 | 2 | 1 | L1, 合并 L0 |
| 2 | 010 | 001 | 1 | 0 | 新叶子 |
| 3 | 011 | 007 | 3 | 2 | L2, 合并 L0+1 |
| 4 | 100 | 001 | 1 | 0 | 新叶子 |
| 5 | 101 | 003 | 2 | 1 | L1 合并 |
| 6 | 110 | 001 | 1 | 0 | 新叶子 |
| 7 | 111 | 015 | 4 | 3 | L3, 合并 L0+1+2 |

规律：**每当迭代次数达到 2 的幂次倍时，触发一次高层级合并**——完全二叉树归纳法在位运算上的等价表达。

### 3.2 累加过程

```
UpdateCache(cacheID, 当前结果):
    for j = 0 to cacheID - 1:
        加载 cache[j] 中已存储的旧结果
        当前结果 = 当前结果 ⊕ cache[j]   // ⊕ 为对应规约操作 (Add/Max/Min)
    将当前结果写入 cache[cacheID]
```

### 3.3 树结构示意（8 个元素）

```
迭代:  0    1    2    3    4    5    6    7
       ↓    ↓    ↓    ↓    ↓    ↓    ↓    ↓
      L0   L0   L0   L0   L0   L0   L0   L0    叶子
       \   /     \   /     \   /     \   /
        L1        L1        L1        L1        合并1
          \      /           \       /
            L2                  L2               合并2
               \             /
                   L3 (树根)                     最终结果
```

### 3.4 最终读取

```cpp
// 树根节点
cache[(cacheCount - 1) * dimAAlign]
```

---

## 四、ReduceSum 高阶 API

AscendC 提供**两级** ReduceSum：

### Level 1：基础 API（`kernel_operator_vec_reduce_intf.h`）

```cpp
// 前n个连续元素→1个标量
template <typename T, bool isSetMask = true>
__aicore__ inline void ReduceSum(const LocalTensor<T>& dst, const LocalTensor<T>& src,
    const LocalTensor<T>& sharedTmpBuffer, const int32_t count);

// 高维切分：mask连续模式 → 1个标量
template <typename T>
__aicore__ inline void ReduceSum(const LocalTensor<T>& dst, const LocalTensor<T>& src,
    const LocalTensor<T>& sharedTmpBuffer, const int32_t mask,
    const int32_t repeatTime, const int32_t srcRepStride);
```

所有归约结果均为**单一标量**。

### Level 2：多维归约 API（`adv_api/reduce/reduce.h`）

两个重载（以 ReduceSum 为例，ReduceMean/Max/Min 同理）：

```cpp
// 重载1：调用者提供 sharedTmpBuffer
template <class T, class pattern, bool isReuseSource = false>
__aicore__ inline void ReduceSum(
    const LocalTensor<T>& dstTensor, const LocalTensor<T>& srcTensor,
    const LocalTensor<uint8_t>& sharedTmpBuffer,
    const uint32_t srcShape[], bool srcInnerPad);

// 重载2：内部通过 PopStackBuffer 自动分配 sharedTmpBuffer
template <class T, class pattern, bool isReuseSource = false>
__aicore__ inline void ReduceSum(
    const LocalTensor<T>& dstTensor, const LocalTensor<T>& srcTensor,
    const uint32_t srcShape[], bool srcInnerPad);
```

| 参数 | 说明 |
|------|------|
| `Pattern::Reduce::RA` | R轴归约，保留A轴。srcShape={R,A}，输出 (1,A) |
| `Pattern::Reduce::AR` | A轴归约，保留R轴。srcShape={R,A}，输出 (R,1) |
| `isReuseSource` | `true`=API可**修改src内存**作内部临时空间（性能更好），要求调用后不再依赖src数据；`false`=src数据需保留，API单独申请空间 |
| `srcShape` | `uint32_t[2] = {R, A}` |
| `srcInnerPad` | A维度是否有padding到32B对齐 |

### 用法建议

Reduce 之后不再需要 src 数据时，用 `isReuseSource=true` + 重载2：

```cpp
uint32_t shape[] = {R, A};
ReduceSum<float, Pattern::Reduce::RA, true>(dst, src, shape, true);
// API内部通过PopStackBuffer自动分配临时空间，且可复用src内存
```

Reduce 之后仍需保留 src 时，用 `isReuseSource=false` + 重载1（需提供足够的 sharedTmpBuffer）。

### 约束说明

- 操作数地址对齐要求请参见通用地址对齐约束。
- **不支持源操作数与目的操作数地址重叠。**
- 不支持sharedTmpBuffer与源操作数和目的操作数地址重叠。
- 内部算法不处理累加计算时的数据溢出，溢出场景不保证接口精度。

## 五、实现示例

以 SyncBatchNormGatherStatsWithCounts 为例——UB 内规约使用 AscendC 高阶 `ReduceSum` API（封装了UB 内单次规约），二分调度和缓存树自行实现：

```cpp
// === 二分调度（Process 主循环中） ===
int64_t bisectionPos  = FindNearestPower2(rLoopCnt);
int64_t bisectionTail = rLoopCnt - bisectionPos;
int64_t treeDepth     = CalLog2(bisectionPos) + 1;
int64_t tilingOff     = tmpBufUbSize / sizeof(float);

// Phase A: for ri in [0, bisectionTail) — 头尾配对
//   每对末尾:
//   uint32_t shape[] = {rUF, aUFA};
//   ReduceSum<float, Pattern::Reduce::RA, true>(
//       fullBuf[tilingOff], fullBuf, shape, true);  // src→dst, isReuseSource
//   UpdateCache(cacheID, aUFA, tilingOff);          // 从dst读取

// Phase B: for ri in [bisectionTail, bisectionPos) — 独立处理
//   ReduceSum then UpdateCache (bisection) or AccumulateReduce (non-bisection)

// === 缓存树更新（UpdateCache 中） ===
// 入参: cacheID = GetCacheID(ri), dimAlign = aUbFactorAlign
// 数据: srcBuf = tmpBuf_ 中的 reduce 结果
//       cacheBuf = binaryCacheBuf_ 中的缓存树

uint32_t remaining = static_cast<uint32_t>(dimAlign);
uint16_t repeatTime = static_cast<uint16_t>(
    (remaining + kRepF32U - 1) / kRepF32U);

__VEC_SCOPE__ {
    Reg::RegTensor<float> aReg, bReg;
    Reg::MaskReg maskReg;
    uint16_t cacheIdU16 = static_cast<uint16_t>(cacheID);

    for (uint16_t i = 0; i < repeatTime; ++i) {
        int32_t offset = static_cast<int32_t>(i) * kRepF32;
        maskReg = Reg::UpdateMask<float>(remaining);

        Reg::DataCopy(aReg, srcPtr + offset);                 // 加载 reduce 结果
        for (uint16_t j = 0; j < cacheIdU16; ++j) {
            int32_t jOff = offset + static_cast<int32_t>(j) * dimAlign;
            Reg::DataCopy(bReg, cachePtr + jOff);             // 加载旧缓存
            Reg::Add(aReg, aReg, bReg, maskReg);              // 累加
        }
        int32_t dstOff = offset + static_cast<int32_t>(cacheID) * dimAlign;
        Reg::DataCopy(cachePtr + dstOff, aReg, maskReg);      // 写入新位置
    }
}

// === 最终读取 ===
int64_t cacheOffset = (treeDepth - 1) * aUbFactorAlign;
// 读 cacheBuf[cacheOffset : cacheOffset + aUbFactorAlign]
```

---

## 六、关键设计要点

1. **二分点选 2 的幂**：保证树深 `log2(N)+1`，`GetCacheID()` 位运算无需显式维护树结构。
2. **Double Buffer**：TQue 双 slot 使 MTE 搬运与 VF 计算流水线并行；数据依赖上两 slot 不同时存活，但物理分配上需双份空间。
3. **分层降低误差**：`ReduceSum` 内部硬件折叠 → 缓存树合并多轮 → 二分调度配对远距离迭代。浮点累加误差从 O(N) 降至 O(log N)，关键路径延迟从 O(N) 降至 O(log N)。
4. **精度保护**：内部计算使用 float32，规约后再写回原始类型。

