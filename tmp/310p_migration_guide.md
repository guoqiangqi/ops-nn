# Ascend 310P 算子迁移经验总结

> 基于 `ApplyTopKTopPWithSorted` 算子迁移实战,适用于其他算子的 310P(AICORE 200)迁移。

## 1. 310P 平台约束速查

| 能力 | 310P 表现 | 替代方案 |
|---|---|---|
| `SetValue`(S 标量写 GM) | **不落盘**——只进核内 Data Cache,不自动回写 HBM | `DataCopy`(MTE3 块写,直写 HBM) |
| `DataCopyPad`(非对齐写) | **编译过但运行写 0** | `DataCopy`(对齐)+ `SetValue`+`DataCacheCleanAndInvalid`(残块) |
| `SyncAll` | **不刷 Data Cache**——只是核间屏障 | `DataCacheCleanAndInvalid<ENTIRE_DATA_CACHE>` 手动刷 |
| `DataCacheCleanAndInvalid` | 可刷 Data Cache,但**多核同 64B cache line 互踩** | 奇偶分组 / 单核串行 / per-core 读自己 save 的 |
| 跨核读 workspace | **不可靠**——A 核 MTE3 写 workspace,B 核 `GetValue` 读可能读到旧值(尤其最后写入的) | 每核读自己 save 的(同核可靠) |
| 原生 bf16 | **不支持** | `#define bfloat16_t int16_t`(仅 310P) |
| `__CCE_AICORE__` 值 | **200**(不是 220,220 是 910b) | `#if __CCE_AICORE__ == 200` |
| cache line 大小 | 64B = 16 个 float32 | 隔行(batch b 和 b+2)不共享的条件:`vocab >= 16` |

## 2. 平台判定

```c
// build.sh: SOC_TO_ARCH=(["ascend310p"]="2002")
// arch 2002 -> __CCE_AICORE__ == 200
#if __CCE_AICORE__ == 200
// 310P 专用代码
#endif
```

**注意**:handoff 文档里写的"AICORE 220"是错的,220 是 910b(arch 2201)。310P 是 200。

## 3. 目录结构(arch 目录分离)

```
op_kernel/
├── arch20/                              ← 310P 专用(__CCE_AICORE__==200 时 include)
│   ├── apply_top_k_top_p_with_sorted.h  (310P 迁移版)
│   └── apply_top_p_with_sorted.h
├── apply_top_k_top_p_with_sorted.h      ← 原始版(其他 NPU 用,DataCopyPad)
└── apply_top_k_top_p_with_sorted.cpp    ← #if 选 include
```

### .cpp 的 include 选择

```c
#if __CCE_AICORE__ == 200
#include "arch20/apply_top_k_top_p_with_sorted.h"
#else
#include "apply_top_k_top_p_with_sorted.h"
#endif
```

### config 目录

```
op_host/config/ascend310p/apply_top_k_top_p_with_sorted_binary.json
```

从 `ascend950` 拷贝,**去掉 bf16 条目**(310P 无原生 bf16,只保留 fp32 + fp16)。

### def.cpp

在 `AICore().AddConfig` 里加 `"ascend310p"`,bf16 不列入 310P 支持的 dtype。

## 4. 输出写 GM 的三种模式

### 模式 A:整行进 UB + DataCopy(vocab ≤ 8192)

outTensor(UB)大小 = `8 * dataNumInit_` = 8192。vocab ≤ 8192 时整行放得进。

```
1. Duplicate(outTensor, -inf, vocabSize_)          // 填 -inf
2. scatter 保留值到 outTensor[origIdx]              // UB SetValue(安全)
3. DataCopy(outTensor → GM)                        // MTE3 块写,分 1024 块
```

- 非 8 倍数 tail:对齐部分 `DataCopy` + 残块 ≤7 个元素 `SetValue`+`DataCacheCleanAndInvalid`
- 残块 per-core 回写:每核 save 自己 batch 的残块值到 workspace,SyncAll 后每核读自己的(同核可靠)

### 模式 B:奇偶分组 SetValue(vocab > 8192)

outTensor 装不下整行时,直接写 GM。

```
1. FillNegInf: DataCopy -inf 填整行(分 1024 块)
2. SyncAll
3. 偶数 batch: SetValue scatter 保留值 + flush
4. SyncAll
5. 奇数 batch: SetValue scatter 保留值 + flush
6. SyncAll
```

**为什么奇偶分组安全**:vocab ≥ 16 时,隔行(batch b 和 b+2)不共享 64B cache line(间隔 ≥ 2×vocab ≥ 32 > 16)。偶数行两两不共享,奇数行同理。奇偶组顺序执行(SyncAll 隔开),边界行(b 偶 + b+1 奇)的共享 line 先偶数写后奇数写,不并发。

**非 8 倍数残块**:scatter 前用 `SetValue` 填残块 -inf(奇偶分组下 cache 安全)。

### 模式 C:group-of-8(vocab ≤ 1024,多 batch)

8 个 batch 的输出组装进 outTensor(8×vocab ≤ 8192),一次 DataCopy 写 8 行。remBatches(batchSize%8)由 lastGroupCore 单核处理残块。

## 5. ScatterOne 统一接口

```c
__aicore__ inline void ScatterOne(int32_t gmIndex, outputT value) {
    if (vocabSize_ > LARGE_VOCAB_THRESHOLD) {
        mGmOut_.SetValue(baseGmIdx_ + gmIndex, value);  // 模式 B:直写 GM
    } else {
        outTensor.SetValue(outOffset_ + gmIndex, value); // 模式 A:写 UB
    }
}
```

所有 scatter 点统一调 `ScatterOne`,按 vocab 自动选 GM 或 UB。

## 6. 踩过的坑

### 坑 1:top-p 跨越点 break 漏 scatter

`ScatterFromFirstKLoop` 在 top-p cumsum 跨越点 `break`,导致跨越 chunk 之后的非 init chunk + init chunk 不被 scatter。

**修法**:去掉 break,后续 chunk 全 scatter(hadGreaterCumsumP=true 时 ScatterCumtomImpl 不过滤);ProcessRemain 始终 scatter init。

### 坑 2:跨核 workspace 读不可靠

A 核 MTE3 写 workspace,B 核 `GetValue` 跨核读,对最后写入的几条可能读到旧值(0.0),即使有 SyncAll。b0..b63 可见但 b64/b65(lastGroupCore 最后 save)不可见。

**修法**:每核只读自己 save 的(同核 MTE3 写→同核 GetValue 读,可靠)。不让单核读所有核的。

### 坑 3:`__CCE_AICORE__` 值错误

handoff 标"AICORE 220"是错的。build.sh: `SOC_TO_ARCH=(["ascend310p"]="2002")` → `__CCE_AICORE__ == 200`。220 是 910b。

**修法**:`#if __CCE_AICORE__ == 200`。

### 坑 4:after-crossing 路径缺 MTE2ToSSync

去掉 break 后,after-crossing chunk(已跨越)的 scatter 读 MTE2 加载的 UB 数据,但跳过了 cumsum(VToSSync),缺 MTE2→S 同步。

**修法**:after-crossing 路径加 `else { MTE2ToSSync(); }`。

### 坑 5:Ascend printf varargs

`printf("ot[%u]=%f ot[%u]=%f\n", ...)` 中 `%f`(double,8字节)后的 `%u`(uint,4字节)对齐错乱,读出垃圾值(如 `ot[4286578688]`)。

**修法**:所有 `%u` 放在 `%f` 之前,或拆成多个 printf。

### 坑 6:k > vocab 未处理

`kthValue = sortedValue[vocab - k]`,k > vocab 时下标为负。

**修法**:`kEff = clamp(k, 0, vocab)`。k>vocab→kEff=vocab→kthValue=最小值→全保留。k=0→kthValue=1e30f→全过滤。

### 坑 7:kthValue 过滤 vs keepStart=vocab-k 语义差异

`keepStart=vocab-k` 保留恰好 k 个。原始语义 `kthValue = sortedValue[vocab-k]`,保留所有 ≥ kthValue(ties 时 >k)。两者在有重复值时结果不同。

**修法**:用 kthValue 过滤(和原始语义一致)。

## 7. 三条 KEY 的迁移策略

| KEY | 语义 | 310P 策略 | 性能考量 |
|---|---|---|---|
| 0 | top-k+top-p | 全量迁移(Process/ProcessLargeVocab/Scatter) | — |
| 1 | top-k only | 独立 compute(keepStart/kthValue 过滤,无 softmax/cumsum) | 跳过 softmax/cumsum 有实质收益 |
| 2 | top-p only | 重定向到 KEY=0 Process(mode_=2, kthValue=-1e30f) | top-k 过滤是 no-op,无性能损失 |

### KEY=1 独立 compute

```c
// InitProcessTopK: 只读 k,设 kthValue(含 k>vocab clamp)
// ScatterTopKSuffix: 遍历 sorted,跳过 < kthValue,scatter >= kthValue
// 不算 softmax/cumsum(保留性能优势)
```

### KEY=2 重定向

```c
// .cpp KEY=2:
#if __CCE_AICORE__ == 200
    op.SetMode(2);  // kthValue=-1e30f(no-op top-k), 走 softmax+cumsum+top-p
    op.Process();
#else
    // 原始 ApplyTopPWithSorted
#endif
```

## 8. 测试框架

### 参数化测试

```c
const int mode = 0;  // 0=both, 1=top-k only(p=nullptr), 2=top-p only(k=nullptr)
```

- mode 1: `p = nullptr`(不 CreateAclTensor)
- mode 2: `k = nullptr`
- cleanup: `if (p != nullptr) aclDestroyTensor(p);`

### host 参考实现

按 README 公式:升序排序 → top-k 过滤(≥kthValue)→ softmax → cumsum → top-p 过滤(cs>1-p)→ scatter 还原。double 精度计算,容忍 1 元素 FP 边界差。

### PASS 标准

- 保留集合(非 -inf 位置)对称差 ≤ 1(top-p 边界 FP 容忍)
- 共同保留位置值差 < 1e-3

## 9. 管道同步要点

| 场景 | 同步 |
|---|---|
| Duplicate(V) → DataCopy(MTE3) | `VToMTE3Sync()` |
| DataCopy(MTE3) → Duplicate(V) | `MTE3ToVSync()` |
| SetValue(S) → DataCopy(MTE3) | `SToMTE3Sync()` |
| DataCopy(MTE3) → GetValue(S) | `MTE3ToSSync()` |
| V 计算 → GetValue(S) | `VToSSync()` |
| DataCopy(MTE2) → GetValue(S) | `MTE2ToSSync()` |
| DataCopy(MTE2) → Cast(V) | `MTE2ToVSync()` |
| Cast(V) → GetValue(S) | `VToSSync()` |
| SetValue scatter(S) → flush | 直接 `DataCacheCleanAndInvalid`(S in-order,无需额外 sync) |

## 10. bfloat16_t 处理

```c
// arch20/ .h(310P 专用,无需 #if):
#define bfloat16_t int16_t

// 根 .h(其他 NPU,不加 define,用原生 bf16)
```

310P 无原生 bf16,`bfloat16_t = int16_t`(位模式)。Cast(bf16→float)在 310P 上是 `Cast(int16_t→float)`,语义可能不对(int 转换 vs bf16 位转换)——目前 fp32 路径已验证,bf16 路径未测。
