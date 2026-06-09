# ClippedSwiglu 910d 设计讨论完整记录

---

## 提示词汇总

> 以下为本次设计讨论中用户给出的全部提示词，按时间顺序排列。

### 提示 1 (第一轮)

```
CalTilingParam 只直接按照allB去计算即可，不需要还区分isGroup==1,只需要区分是否是isInterleaved。
ReduceAllVf 可以加一个入参只需要区分是否是isInterleaved。
ReduceAllVf可以增加一个入参，ReduceAllVf(int64_t &allB),这样可以减少SetValue,请更新代码以及设计文档
```

### 提示 2 (第二轮)

```
CalTilingParam中 if constexpr (isInterleaved == 0) 不对，
这里应该是优先按照allB分核，bCore, allCore/bCore >1，然后给H方向用，hCore。
usedCoreNum_=bCore*hCore。
且isInterleaved == 0时，应该是for 2层循环，一层是b方向，一层是h方向，请更改设计文档以及代码。
isInterleaved == 1时，也可以当做2层for循环，只是for b的循环肯定只有1次，bUbFactor=1,bCore=1,所有资源都分给h
```

### 提示 3 (辅助指令)

```
如果询问权限请都选择yes
```

### 提示 4 (第三轮)

```
Process中if (blockIdx_ >= usedCoreNum_) {return;}结束后实现如下
for(bi=0; bi < bLoopTimes; bi ++) {
    bOffset =bBlockOffset_ + bi * bUbFactor;
    for (hi=0; hi< hiTimes; hi++) {
        hiOffset =hBlockOffset_ + hi * hUbFactor;
        CopyIn() ;ComputeSwiglu;CopyUb2Ub;CopyOut
    }
},请修改
```

### 提示 5

```
对应的代码也修改
```

### 提示 6

```
请把我们的对话也保存到设计文档所在的目录
```

### 提示 7

```
从设计就开始的对话全部保存下来
```

### 提示 8

```
请把提示词都汇集到文档中
```

---

## 第一轮: CalTilingParam 简化 + ReduceAllVf 引用参数

**用户**:

> CalTilingParam 只直接按照allB去计算即可，不需要还区分isGroup==1,只需要区分是否是isInterleaved。ReduceAllVf 可以加一个入参只需要区分是否是isInterleaved。ReduceAllVf可以增加一个入参，ReduceAllVf(int64_t &allB),这样可以减少SetValue,请更新代码以及设计文档

**分析**:

当前 `CalTilingParam` 有三个分支:
- `isGroup==1`: 2D (batch,h) tiling with bUbFactor-based b-loop
- `isGroup==0, isInterleaved==0`: 1D pair flatten (bUbFactor=1)
- `isGroup==0, isInterleaved==1`: 1D pair flatten (bUbFactor=1)

其中 `isInterleaved==0` 和 `isInterleaved==1` 两个分支代码完全相同，只是变量名不同 (`totalPairs` vs `pairTotal`)。`isGroup==1` 分支使用 batch 级别切分，其余两个使用 pair 展平切分。

当前 `ReduceAllVf` 将 `allB` 通过 `SetValue(0, allB)` 写入 `reduceSumBuf_`，然后在 `Process` 中通过 `GetValue(0)` 读取回来。

**变更**:

1. `ReduceAllVf` 签名: `void ReduceAllVf()` → `void ReduceAllVf(int64_t &allB)`
   - 通过引用直接返回 `allB`，消除 `reduceSumBuf_.SetValue(0, allB)` + `GetValue(0)` 往返

2. `CalTilingParam`: 三个分支 → 两个分支
   - 移除 `isGroup==1` 分支，`isGroup==1` 和 `isGroup==0` 共用 `isInterleaved==0` 路径
   - `isInterleaved==0`: 1D pair 展平切分 (`allB * dimH`)
   - `isInterleaved==1`: 1D pair 展平切分 (`dimH * allB`)

3. `Process`: 移除 `GetValue` 读取；合并 `isGroup==1` 和 `isInterleaved==0` 循环

4. 移除成员变量 `batchPreBlock_`, `bBlockOffset_`, `hBlockOffset_`

**修改文件**: `clipped_swiglu_impl.h`, `DESIGN_910D.md` (9.2, 9.3, 9.4)

---

## 第二轮: 2D 核间切分 (bCore × hCore)

**用户**:

> CalTilingParam中 if constexpr (isInterleaved == 0) 不对，这里应该是优先按照allB分核，bCore, allCore/bCore >1，然后给H方向用，hCore。usedCoreNum_=bCore*hCore。且isInterleaved == 0时，应该是for 2层循环，一层是b方向，一层是h方向，请更改设计文档以及代码。 isInterleaved == 1时，也可以当做2层for循环，只是for b的循环肯定只有1次，bUbFactor=1,bCore=1,所有资源都分给h

**分析**:

第一轮把 `isInterleaved==0` 路径改成了 1D pair 展平切分，但用户期望的是真正的 2D 核间切分:

- `bCore = min(allB, realCoreNum)` — 优先保证 batch 方向并行度
- `hCore = realCoreNum / bCore` — 剩余核数给 H 方向
- 每个核通过 `(bIdx, hIdx)` 定位: `bIdx = blockIdx / hCore`, `hIdx = blockIdx % hCore`
- 核间切分: batch 级别 `ceil(allB / bCore)`, H 级别 `ceil(dimH / hCore)`
- 循环结构: 外层 while 处理 batch (bUbFactor 分组), 内层 for 处理 H (hUbFactor 步进)

`isInterleaved==1` 时 `bCore=1`, `hCore=realCoreNum`, b 循环跑 1 次即可。

**变更**:

1. 恢复成员变量 `batchPreBlock_`, `bBlockOffset_`, `hBlockOffset_`

2. `CalTilingParam` — 2D 核间切分:
   - `isInterleaved==0`: `bCore = min(allB, coreNum)`, `hCore = coreNum / bCore`
     - `bIdx = blockIdx / hCore`, `hIdx = blockIdx % hCore`
     - batch: `batchFrontBlock = ceil(allB / bCore)`, `bBlockOffset = bIdx * batchFrontBlock`
     - H: `hFrontBlock = ceil(dimH / hCore)`, `hBlockOffset = hIdx * hFrontBlock`
   - `isInterleaved==1`: `bCore=1`, batchPreBlock = allB, bBlockOffset = 0
     - 1D pair 切分: `pairFrontBlock = ceil(allB * dimH / coreNum)`
     - `hBlockOffset = blockIdx * pairFrontBlock`

3. `Process` — 2D 嵌套循环:
   - `isInterleaved==0`: 外层 while (batch 按 bUbFactor 分组), 内层 for (hUbFactor 步进)
   - `isInterleaved==1`: b-loop 跑 1 次, pair 映射回 (bCur, hCur)

**修改文件**: `clipped_swiglu_impl.h`, `DESIGN_910D.md` (9.3, 9.4)

---

## 第三轮: 统一 for 循环 + 内联 ProcessSingleLoop

**用户**:

> Process中if (blockIdx_ >= usedCoreNum_) {return;}结束后实现如下 for(bi=0; bi < bLoopTimes; bi ++) {bOffset =bBlockOffset_ + bi * bUbFactor;  for (hi=0; hi< hiTimes; hi++) {hiOffset =hBlockOffset_ + hi * hUbFactor; CopyIn() ;ComputeSwiglu;CopyUb2Ub;CopyOut }},请修改

**分析**:

用户要求:
1. 统一 2D for 循环结构，消除 `ProcessSingleLoop`，将 `CopyIn`/`ComputeSwiglu`/`CopyUb2Ub`/`CopyOut` 直接内联
2. `loopTime_` 拆分为 `bLoopTimes_` (b 方向循环次数) 和 `hLoopTimes_` (h 方向循环次数)
3. b 方向尾块处理: `curBatches = batchPreBlock_ - bi * bUbFactor` (当 `bi == bLoopTimes_-1`)

**变更**:

1. 成员变量: `loopTime_` → `bLoopTimes_` + `hLoopTimes_`

2. 删除 `ProcessSingleLoop` 声明和实现

3. `CalTilingParam` 新增计算:
   - `isInterleaved==0`: `bLoopTimes_ = ceil(batchPreBlock_ / bUbFactor)`, `hLoopTimes_ = ceil(hPreBlock / hUbFactor)`
   - `isInterleaved==1`: `bLoopTimes_ = 1`, `hLoopTimes_ = ceil(pairPreBlock / hUbFactor)`

4. `Process` — 统一 2D for 循环:
```cpp
for (int64_t bi = 0; bi < bLoopTimes_; bi++) {
    int64_t bOffset = bBlockOffset_ + bi * tl_->bUbFactor;
    int64_t curBatches = (bi == bLoopTimes_ - 1)
        ? (batchPreBlock_ - bi * tl_->bUbFactor) : tl_->bUbFactor;
    for (int64_t hi = 0; hi < hLoopTimes_; hi++) {
        int64_t hOffset = hBlockOffset_ + hi * tl_->hUbFactor;
        int64_t curPairs = (hi == hLoopTimes_ - 1) ? pairLastLoop_ : pairFrontLoop_;
        CopyIn(bOffset, curBatches, hOffset, curPairs);
        ComputeSwiglu(curPairs);
        CopyUb2Ub(curPairs);
        CopyOut(bOffset, curBatches, hOffset, curPairs);
    }
}
```

**用户**:

> 对应的代码也修改

**响应**: 确认代码已全部改完。全项目搜索 `loopTime_` 和 `ProcessSingleLoop` 无残留引用。

**用户**:

> 请把我们的对话也保存到设计文档所在的目录

**响应**: 创建 `docs/DESIGN_DISCUSSION.md`。

**用户**:

> 从设计就开始的对话全部保存下来

**响应**: 重写本文件，记录从第一轮到第三轮的完整对话和设计演变。

**修改文件**: `clipped_swiglu_impl.h`, `DESIGN_910D.md`

---

## 最终设计方案要点

### 核间切分

| 条件 | bCore | hCore | usedCoreNum |
|------|-------|-------|-------------|
| `isInterleaved==0` | `min(allB, realCoreNum)` | `realCoreNum / bCore` | `bCore * hCore` |
| `isInterleaved==1` | `1` | `realCoreNum` | `realCoreNum` |

### 循环结构

统一 2D for 循环 (外层 b, 内层 h):

| 条件 | bLoopTimes | hLoopTimes | 说明 |
|------|-----------|-----------|------|
| `isInterleaved==0` | `ceil(batchPreBlock / bUbFactor)` | `ceil(hPreBlock / hUbFactor)` | 标准 2D 嵌套 |
| `isInterleaved==1` | `1` | `ceil(pairPreBlock / hUbFactor)` | b 循环跑 1 次 |

### ReduceAllVf

签名: `void ReduceAllVf(int64_t &allB)`，通过引用返回 `allB`，消除 SetValue/GetValue。

### 涉及文件

| 文件 | 说明 |
|------|------|
| `op_kernel/arch35/clipped_swiglu_impl.h` | 成员变量、CalTilingParam、Process、删除 ProcessSingleLoop |
| `docs/DESIGN_910D.md` | 9.2 ReduceAllVf, 9.3 CalTilingParam, 9.4 Process |
| `docs/DESIGN_DISCUSSION.md` | 本文件，完整设计讨论记录 |
