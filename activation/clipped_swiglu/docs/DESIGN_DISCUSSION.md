# ClippedSwiglu 910d 设计讨论记录

## 第一轮: CalTilingParam 简化 + ReduceAllVf 引用参数

**要求**:
- `CalTilingParam` 只按 `allB` 直接计算，不区分 `isGroup==1`，只区分 `isInterleaved`
- `ReduceAllVf` 增加 `int64_t &allB` 入参，减少 `SetValue`/`GetValue` 中转

**变更**:

1. `ReduceAllVf` 签名: `void ReduceAllVf()` → `void ReduceAllVf(int64_t &allB)`
   - 通过引用直接返回 `allB`，消除 `reduceSumBuf_.SetValue(0, allB)` + `GetValue(0)` 往返

2. `CalTilingParam`: 三个分支 → 两个分支
   - 移除 `isGroup==1` 分支，`isGroup==1` 和 `isGroup==0` 共用 `isInterleaved==0` 路径
   - `isInterleaved==0`: 1D pair 展平切分
   - `isInterleaved==1`: 1D pair 展平切分

3. `Process`: 合并 `isGroup==1` 和 `isInterleaved==0` 循环

4. 移除成员变量 `batchPreBlock_`, `bBlockOffset_`, `hBlockOffset_`

---

## 第二轮: 2D 核间切分 (bCore × hCore)

**要求**:
- `CalTilingParam` 中 `isInterleaved==0` 应优先按 `allB` 分核: `bCore = min(allB, realCoreNum)`, `hCore = realCoreNum / bCore`
- `usedCoreNum_ = bCore * hCore`
- `isInterleaved==0`: 2 层嵌套 for 循环 (外层 b, 内层 h)
- `isInterleaved==1`: 也可当做 2 层 for 循环, `bCore=1`, b 循环只跑 1 次, 所有资源分给 h

**变更**:

1. 恢复成员变量 `batchPreBlock_`, `bBlockOffset_`, `hBlockOffset_`

2. `CalTilingParam` — 2D 核间切分:
   - `isInterleaved==0`: `bCore = min(allB, coreNum)`, 2D (bIdx, hIdx) 定位每个核
   - `isInterleaved==1`: `bCore=1`, 1D pair 切分

3. `Process` — 2D 嵌套循环:
   - `isInterleaved==0`: 外层 while (batch 分 bUbFactor 组), 内层 for (hUbFactor 步进)
   - `isInterleaved==1`: b-loop 跑 1 次, pair 映射回 (bCur, hCur)

---

## 第三轮: 统一 for 循环 + 内联 ProcessSingleLoop

**要求**:
```
for (bi = 0; bi < bLoopTimes; bi++) {
    bOffset = bBlockOffset_ + bi * bUbFactor;
    for (hi = 0; hi < hiTimes; hi++) {
        hOffset = hBlockOffset_ + hi * hUbFactor;
        CopyIn(); ComputeSwiglu; CopyUb2Ub; CopyOut
    }
}
```

**变更**:

1. `loopTime_` → 拆分为 `bLoopTimes_` + `hLoopTimes_`

2. `ProcessSingleLoop` 消除, 声明和实现均删除, 调用处内联

3. `CalTilingParam` 新增计算:
   - `isInterleaved==0`: `bLoopTimes_ = ceil(batchPreBlock_ / bUbFactor)`, `hLoopTimes_ = ceil(hPreBlock / hUbFactor)`
   - `isInterleaved==1`: `bLoopTimes_ = 1`, `hLoopTimes_ = ceil(pairPreBlock / hUbFactor)`

4. `Process` 统一结构:
```cpp
for (int64_t bi = 0; bi < bLoopTimes_; bi++) {
    int64_t bOffset = bBlockOffset_ + bi * tl_->bUbFactor;
    int64_t curBatches = (bi == bLoopTimes_ - 1) ? (batchPreBlock_ - bi * tl_->bUbFactor) : tl_->bUbFactor;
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

---

## 涉及文件

| 文件 | 变更类型 |
|------|----------|
| `op_kernel/arch35/clipped_swiglu_impl.h` | 修改 (成员变量、CalTilingParam、Process、删除 ProcessSingleLoop) |
| `docs/DESIGN_910D.md` | 修改 (9.2 ReduceAllVf, 9.3 CalTilingParam, 9.4 Process) |
| `docs/DESIGN_DISCUSSION.md` | 新增 (本文件) |
