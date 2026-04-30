# CACHE_BUF_SIZE = 16KB 设置分析

## 一、定义位置

CACHE_BUF_SIZE 在两处定义，值相同：

```cpp
// reduce_tiling.h:38 (tiling 层，用于 UB 空间划分)
constexpr uint64_t CACHE_BUF_SIZE = 16 * 1024UL;

// reduce_sch.h:52 (schedule 层，用于 UB buffer 分配)
constexpr static int32_t CACHE_BUF_SIZE = 16 * 1024;
```

## 二、用途

CACHE_BUF_SIZE 专用于**二分累加缓存树**（见 `二分累加.md` 第三章）。在 UB (Unified Buffer) 上分配 16KB 固定空间，存储 `cacheCount_` 层二叉树的部分规约结果：

```
UB 布局:
┌──────────────┬───────────────┬──────────┬──────────────┐
│  preBufSize_ │  postBufSize_ │ resBuf_  │  cache_      │
│  (输入搬运)   │  (后处理缓存)  │ (输出)   │  CACHE_BUF   │
│              │               │          │  = 16KB      │
└──────────────┴───────────────┴──────────┴──────────────┘
                                             ↑
                             二分累加缓存树 (cacheCount_ 层)
```

分配代码（`reduce_sch.h:208`）：

```cpp
pipeIn->InitBuffer(buf_, preBufSize_ + postBufSize_ + resBufSize_ + CACHE_BUF_SIZE);
cache_ = preBufPool_[preBufSize_ + postBufSize_ + resBufSize_];
```

每层缓存存储当前 A 轴元素的部分规约结果，通过 `DoCaching()` 和 `GetCacheID()` 逐层合并。

---

## 三、为什么是 16KB

### 3.1 核心公式

`reduce_tiling.cpp:23` 给出的关键公式：

```
CACHE_BUF_SIZE = MAX_INNER_A × log₂(Ro)
```

其中：
- `MAX_INNER_A = 512`（字节），即每次迭代处理的 A 轴数据量上限
- `log₂(Ro)` 即 R 轴对应的缓存树深度

代入验证：

```
16384 = 512 × 32  ✓
```

即当 innerA 取最大值 512B 时，最多支持 32 层缓存树，对应 R 轴大小约 2³¹~2³²。

### 3.2 设计权衡

| 因素 | 说明 |
|------|------|
| **上限够用** | R 轴 2³¹ 已远超实际训练场景（channel 维度通常 ≤ 10⁴） |
| **UB 余量** | 典型 UB 大小 192~256KB，16KB 仅占 6%~8%，剩余空间满足输入/输出/后处理的双缓冲需求 |
| **Cache Line 对齐** | 16KB = 64 × 256B（cache line），与硬件 Cache Line 对齐良好 |
| **A 轴弹性** | 若 innerA 小于 512B，则支持的 R 轴更大（反比关系），公式自动调节 |

### 3.3 16KB 与 512B 的耦合

`reduce_tiling.cpp` 中 `resultBlock_`（A 轴输出缓冲）也被钳位在 `[MAX_INNER_A, CACHE_BUF_SIZE]` 区间：

```cpp
// reduce_tiling.cpp:886-890
if (resultBlock_ < static_cast<uint64_t>(MAX_INNER_A)) {
    resultBlock_ = MAX_INNER_A;            // 下限 512B
} else if (resultBlock_ > CACHE_BUF_SIZE) {
    resultBlock_ = CACHE_BUF_SIZE;         // 上限 16KB
}
```

这是为了保证：
- A 轴输出不会太小（至少 512B 以利用向量效率）
- A 轴输出不会超过缓存空间（否则缓存树合并时越界）

两个常量 `512B` 和 `16KB` 通过 `log₂(R) = 32` 耦合，构成一个自洽的约束系统。

---

## 四、能支撑多大的 R 轴

### 4.1 通用公式

缓存树占用 = `innerA（字节） × cacheCount_`

```
innerA × (⌊log₂(Ro)⌋ + 1) ≤ 16384
```

即：

```
                   16384
⌊log₂(Ro)⌋ ≤ ────────────── − 1
                 innerA
```

### 4.2 典型场景

| 场景 | innerA（元素） | innerA（字节, float32） | 最大 log₂(Ro) | 最大 Ro |
|------|:------------:|:----------------------:|:-----------:|:-------:|
| 大 A 轴 | 128 (上限) | 512B | 31 | ≈ 2.1×10⁹ |
| 中等 A 轴 | 64 | 256B | 63 | ≈ 9.2×10¹⁸ |
| 小 A 轴 | 32 | 128B | 127 | ≈ 1.7×10³⁸ |
| 极小 A 轴 | 16 | 64B | 255 | 天文数字 |

> 注：`cacheCount_ = ⌊log₂(bisectionPos_)⌋ + 1`，`bisectionPos_` 为不超过 Ro 的最大 2 的幂，因此 `cacheCount_ ≈ log₂(Ro) + 1`。

### 4.3 实际约束

在多数实际场景中，**R 轴上限远超需求**：
- BatchNorm 的 C 维度：通常 64~2048
- Softmax 的 dim 维度：通常 ≤ 10⁵
- 即使是极端情况（R 轴 = 10⁷），log₂(10⁷) ≈ 24 < 31，16KB 完全足够

真正的瓶颈不在 16KB 缓存，而在于 **UB 总容量**对单次 basicBlock 大小的限制（`reduce_tiling.cpp:878`）：

```cpp
uint64_t ubAvilSize = compileInfo_->ubSize - (CACHE_BUF_SIZE + opInput_.reservedSize);
```

对 R 轴过大的输入，tiling 会在 R 轴上切分为多个 slice 分步处理，每个 slice 的 R 轴大小由缓存树容量（16KB）和 UB 总容量共同决定。

---

## 五、总结

16KB 是由 `MAX_INNER_A = 512B` 和 `max log₂(Ro) = 32` 反推的固定值，构成了二分累加缓存树的空间预算。这个值：

1. **足够大**：支持 R 轴最多 2³¹ 元素（float32, A 轴 128 元素满载），远超实际模型需求
2. **足够小**：在 192KB UB 中仅占 8%，为双缓冲、后处理、DAG 节点留足空间
3. **与 A 轴解耦**：innerA 减小时 R 轴自动扩展，无需调整缓存大小
4. **硬件友好**：16KB 对 Cache Line（256B/512B）对齐，便于按行地址访问
