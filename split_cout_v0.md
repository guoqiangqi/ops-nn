# split Cout v0

## 目标

最近 5 个提交的主线是把 `Conv3DBackpropInputV2` 的 K 维贡献按 `Cout` 分段计算，避免单次累加链过长，从而缓解超大 `Cout` 场景下的精度损失。

当前实现已经具备基本框架：

- host 侧按 `Cout * Hk * Wk * k0 > 65536` 触发 split Cout。
- tiling 侧生成 `kSegment`、`kSegmentTail`、`kValueSegment`。
- kernel 侧在 `IterateAll` 中按段循环，首段正常写回，后续段尝试走累加。

## 已定位问题

### 1. 尾段地址偏移失效

原实现通过 `kSegment_ < singleShapeCout_` 判断是否需要把 `curCoutStartIdx_` 加到 A1/B1 的 GM 地址上。

这个条件在尾段会失效：

- 进入尾段后，`singleShapeCout_` 会被改成 `kSegmentTail_`。
- 常见场景下 `kSegment_ >= kSegmentTail_`。
- 结果是尾段不再叠加 `curCoutStartIdx_`，从 `Cout=0` 重新读数据，导致少加或加错段。

### 2. 段内索引与全局索引混用

原实现一部分逻辑按段内 `curCoutIdx` 计算尺寸，一部分逻辑按全局 `curCoutStartIdx_ + curCoutIdx` 计算地址，且两者之间没有统一约束。

这会导致：

- A1/B1 的 load 地址与当前分段不一致。
- 尾块和非整除场景下更容易出现少搬、少算。

### 3. 段上下文会被尾段污染

`IterateAll` 在进入尾段时会直接覆写：

- `singleShapeCout_`
- `kIter_`
- `tailK_`
- `kIterStepKaTail`
- `kIterStepKbTail`
- `stepKaTail`
- `stepKbTail`

如果不在段循环结束后恢复，后续逻辑会继续带着尾段状态运行，维护风险很高。

## 本次最小补丁

本次代码修改先解决确定性正确性问题，不扩大写回链路：

1. `IterateAll` 在进入每个 `Cout` 段前恢复原始 K 维上下文。
2. 只在尾段时重算该段自己的 `singleShapeCout_ / kIter_ / tailK_`。
3. 段循环结束后恢复原始状态，并清零 `curCoutStartIdx_`。
4. A1/B1 的 GM 地址偏移统一按 `enableSplitK_` 判定，而不是按 `kSegment_ < singleShapeCout_` 这种会在尾段失效的条件。
5. A1 的 `curCoutSize` 裁剪统一基于段内剩余量 `singleShapeCout_ - curCoutIdx`，不再混用全局偏移。

## 本次补丁的边界

这次补丁重点是先修正“少加”里最明确的一类问题：分段地址错位和尾段状态污染。

仍需继续优化的点：

- `half/bf16` 的跨段累加目前没有形成完整的 `fp32 workspace accumulation` 闭环。
- 当前 `enAtomic` 的行为对 `float` 路径更直接，对 `half/bf16` 的 split Cout 场景还不够理想。

## 下一步优化建议

### 方案 A：把 split Cout 的跨段累加统一切到 fp32 workspace

推荐程度最高。

做法：

1. 首段把结果写到 `fp32` workspace。
2. 后续每个 `Cout` 段都对 workspace 做 `float atomic add`。
3. 全部段完成后，再统一 cast/quant 到最终输出。

优点：

- 真正契合“降低大数吃小数”的目标。
- 不依赖 `DstT=half/bf16` 的原地累加精度。
- 与 split Dk 的思路一致，后续更容易统一维护。

代价：

- 需要补齐 workspace 生命周期和最终回写路径。
- 需要核对量化、bias、kernel split 的交互。

### 方案 B：在 host 侧临时限制 split Cout 的生效范围

如果短期内不能完成方案 A，可以先做保守兜底：

- 仅在 `DstT=float` 或已具备可靠累加通路的场景启用 split Cout。
- 其他场景先关闭 split Cout，优先保证数值正确。

优点：

- 风险低，能快速止血。

缺点：

- 会牺牲部分大 `Cout` 场景的精度优化收益。

### 方案 C：进一步优化 tiling

1. 优先让 `baseK` 取 `hkWkK0` 的整数倍，减少段内尾块。
2. 对 `kSegmentTail < c0`、`baseK` 非整倍数、`cout` 非整除分段做专项回归。
3. 给 split Cout 增加统一的 helper，明确区分：
   - segment-local cout idx
   - segment-global cout idx

## 建议补充用例

建议至少覆盖以下组合：

- `cout` 需要分成 2 段以上，且尾段非整除。
- `kSegmentTail < c0`。
- `baseK` 不是 `hkWkK0` 的整倍数。
- `DstT=float`、`half`、`bf16`。
- `enableVecTrans` 开关的两条路径。

## 小结

本次补丁先把 split Cout 当前最直接的 correctness 问题修掉，重点是：

- 尾段不会再丢 `curCoutStartIdx_`。
- A1/B1 的地址和尺寸语义重新一致。
- 段循环不会再把尾段状态泄漏到后续流程。

下一步如果要真正把“精度优化”做完整，建议尽快推进 `fp32 workspace accumulation` 方案。

## Scheme A Review 2026-04-09

### Conclusion

Scheme A is reasonable, but it should not be enabled unconditionally for every output type.

Phase 1 is safe and worthwhile only when all of the following are true:

- output format is `NCDHW`
- output dtype is `float16` or `bfloat16`
- split Cout is enabled

Reason:

- the codebase already has a mature `fp32 workspace -> cast -> final output` path for `splitDk`
- `l0cOutGm_` is already bound as a float workspace in the arch35 kernel wrapper
- the existing `CastToDstType` path naturally fits `f16/bf16`

### Required adjustments

To make scheme A workable for split Cout, these pieces must switch together:

1. writeback target:
   split Cout should write intermediate results to `l0cOutGm_` instead of writing directly to final output
2. accumulation mode:
   later Cout segments should use `float atomic add` on workspace
3. finalization point:
   only the last Cout segment should trigger `CastToDstType`
4. synchronization:
   the same cross-core sync path used by `splitDk` should also cover split Cout
5. workspace size:
   host tiling must request extra user workspace for the fp32 accumulation buffer

### Implemented plan

The current implementation applies scheme A in a conservative phase-1 form:

- introduce a unified kernel-side flag `enableFp32Accum_`
- enable it for `splitDk`, and for `splitCout` only in `NCDHW + f16/bf16`
- reuse the existing `fp32 workspace` writeback path in `LoadL0c2GmForNz2Dn`
- reuse the existing `CastToDstType` final writeback path
- detect the last accumulation iteration with:
  - `isLastDk_` for split Dk
  - `curCoutStartIdx_ + kSegment_ >= coutG` for split Cout
- add workspace size request in split-K tiling for the supported phase-1 cases

### Remaining optimization suggestions

- add a workspace size upper bound and fallback strategy for oversized split-Cout cases
- generalize scheme A to more output layouts only after a layout-correct cast/writeback path exists
- extract `enableFp32Accum_` and `IsLastFp32AccumIter()` into a small shared helper to keep split Dk and split Cout logic aligned
