# conv3d_v2 精度问题分析：commit 60f6804f764749912675d516dcb007f264aba49d

## 结论

`60f6804f764749912675d516dcb007f264aba49d` 的问题点在 host tiling 的分核优化，不在 `test_conv3d.py` 的随机输入，也不在 kernel 的 FP32 累加精度。

该 commit 引入 `numBlocksResOpt_`，并把最终 `convRunInfo.{batchDim,mDim,nDim,doDim,groupDim}` 改为使用优化后的分核。注释声称优化逻辑只调整 `doDim`，但实际代码在过滤 `doRange` 后重新调用完整的五轴搜索 `NumBlocksDecisionBackTrack()`，因此 `batchDim/mDim/nDim/groupDim` 也可能被重新选择。

对目标用例：

```text
x      = [7, 15, 8, 8, 9] fp32
weight = [17, 15, 7, 1, 6] fp32
bias   = [17] fp32
stride = (D,H,W) = (1, 8, 15)
pad    = (D,H,W) = (2, 1, 4)
dilate = (D,H,W) = (1, 17, 3)
groups = 1
y      = [7, 17, 6, 2, 1] fp32
```

独立复盘结果显示，`60f6804f` 的坏路径会把分核从 baseline：

```text
batchDim=6, mDim=1, nDim=1, doDim=4, groupDim=1, blocks=24
```

改成优化态：

```text
batchDim=6, mDim=1, nDim=2, doDim=2, groupDim=1, blocks=24
```

也就是说它不仅改变了 `doDim`，还把 `nDim` 从 `1` 改成 `2`。这会改变输出 C 轴的单核切分：原本每个有效 block 处理全部 17 个输出通道，坏路径变成两个 N 切片，分别处理 `[0..15]` 和 `[16]`。kernel 端会按 `convRunInfo.nDim` 重新计算 block 到输出切片的映射，因此这是 correctness 级别的 tiling contract 变化，不是单纯性能优化。

建议修复方向：不要在 do-only 优化里重新搜索五个维度。应先保留 baseline `numBlocksRes_`，然后只枚举过滤后的 `doDim` 候选，其他四轴固定为 baseline，并加保护条件：

1. `candidateBlocks <= aicoreNum`
2. `candidateBlocks >= baseBlocks`
3. `candidateCost <= baseCost`

当前工作树已有类似方向的修改：`OptimizeDoDimOnly()` 固定非 do 轴，只替换 `candidate.doDim`，并用 `CalcTotalBlocks()` 做保护；还把 `CalcTotalBlocks()` 返回值从 `uint32_t` 改为 `uint64_t`，避免大 shape 下乘法溢出导致保护失效。

## 复现与保存产物

本次保存了两类证据：

```text
conv/conv3d_v2/examples/precision_debug_60f6804f/current_installed_run_seed20260523.npz
conv/conv3d_v2/examples/precision_debug_60f6804f/current_installed_run_seed20260523_summary.json
conv/conv3d_v2/examples/precision_debug_60f6804f/tiling_replay_seed20260523.json
```

`current_installed_run_seed20260523.npz` 保存了当前安装态运行的 `inputs`、`filters`、`bias`、`output`、`golden`、`abs_diff`。`current_installed_run_seed20260523_summary.json` 保存了误差摘要和环境变量。

当前安装态不是重新构建的 `60f6804f` 坏二进制，运行结果已经通过：

```text
max_abs_diff = 3.62396240234375e-05
mean_abs_diff = 2.002599103434477e-06
mismatch_count_gt_1e_3 = 0
allclose(rtol=1e-3, atol=1e-3) = true
```

直接运行当前脚本也通过：

```bash
python3 conv/conv3d_v2/examples/test_conv3d.py
```

输出：

```text
Max absolute difference: 2.288818359375e-05
Mean absolute difference: 1.8038922462437768e-06
PASS: NPU output matches CPU golden (rtol=1e-3, atol=1e-3)
```

因此当前环境只能作为“已修复或非坏安装态”的对照，不能证明 `60f6804f` 本身正确。真正定位依据是 commit 源码差异和 `tiling_replay_seed20260523.json` 的分核复盘。

## commit 改动面

`60f6804f` 主要修改：

```text
conv/conv3d_v2/op_host/op_tiling/conv3d_api_tiling_base.cpp
conv/conv3d_v2/op_host/op_tiling/conv3d_api_tiling_base.h
conv/conv3d_v2/op_host/op_tiling/conv3d_tiling_engine.cpp
conv/conv3d_v2/op_host/op_tiling/conv3d_tiling_engine.h
```

关键行为变化有三处。

第一，`GetConv3DRunInfo()` 从原始分核改为优化分核。`60f6804f` 后：

```cpp
runInfo.batchDim = numBlocksResOpt_.batchDim;
runInfo.mDim = numBlocksResOpt_.mDim;
runInfo.nDim = numBlocksResOpt_.nDim;
runInfo.doDim = numBlocksResOpt_.doDim;
runInfo.groupDim = numBlocksResOpt_.groupDim;
```

也就是说 `numBlocksResOpt_` 不只是 host 内部性能估算结果，而会进入 kernel runtime tiling。

第二，`CoreNumBlocksDecision()` 做了两次搜索：

```cpp
NumBlocksDecisionBackTrack(numBlocksResTmp, allRanges, ...);
numBlocksRes_ = numBlocksResTmp;

InitNumBlocksRes(numBlocksResTmp);
NumBlocksRangesFilter(shapeInfo_.dOut, numBlocksRanges_.doRange);
allRanges[NUMBLOCKS_DO_IDX] = numBlocksRanges_.doRange;
NumBlocksDecisionBackTrack(numBlocksResTmp, allRanges, ...);

if (numBlocksRes_.doDim > DO_DIM_FILTER_THRESHOLD) {
    numBlocksResOpt_ = numBlocksRes_;
} else {
    numBlocksResOpt_ = numBlocksResTmp;
}
```

问题在于第二次仍然对 `allRanges` 做完整五轴搜索，只是替换了 `doRange`。所以它可能改变 `batchDim/mDim/nDim/groupDim`。

第三，`SetSingleOutputShapeByModeOpt()` 又根据 `numBlocksResOpt_` 重算 `singleCoreCo/singleCoreDo/singleCoreM/singleCoreGroupOpt`，并通过 `SetSingleOutputShapeOpt()` 覆盖最终 API tiling。这样 runInfo 分核和 API tiling 单核尺寸都会跟随错误的 `numBlocksResOpt_`。

## 目标 case 的 tiling 复盘

目标 case 是 fp32，因此 legacy tiling 的 cube 参数为：

```text
m0 = 16
k0 = 8
n0 = 16
ci1 = ceil(15 / 8) = 2
co1 = ceil(17 / 16) = 2
```

输出空间：

```text
batch = 7
cout = 17
dout = 6
hout = 2
wout = 1
M = hout * wout = 2
```

24 AICore、`l2Rate=110` 的复盘候选范围为：

```text
aicNumRange          = [1, 2, 3, 4, 6, 8, 12, 24]
batchRange_unfiltered = [1, 2, 3, 4, 6, 7]
batchRange_filtered   = [1, 2, 3, 4, 7]
mRange                = [1]
nRange                = [1, 2]
doRange_unfiltered    = [1, 2, 3, 4, 6]
doRange_filtered      = [1, 2, 3, 6]
groupRange            = [1]
```

其中 `doRange_filtered` 去掉了 `4`，因为 `NumBlocksRangesFilter(6, [1,2,3,4,6])` 中：

```text
numBlocks = 4
elemPerCore = ceil(6 / 4) = 2
realNumBlocks = ceil(6 / 2) = 3
realNumBlocks != numBlocks
```

也就是说 `doDim=4` 会产生无效空 core，过滤逻辑会认为它不是理想 do 轴切分。

但是 `60f6804f` 的第二次搜索不是“固定其他轴，仅把 doDim 从 4 换成候选”。它在过滤后的 doRange 上重新搜索所有五轴，因此：

```text
baseline_unfiltered_after_60f:
  batchDim=6, mDim=1, nDim=1, doDim=4, groupDim=1, blocks=24, cost=651

bad_60f_filtered_do_range_full_redesign:
  batchDim=6, mDim=1, nDim=2, doDim=2, groupDim=1, blocks=24, cost=665
```

坏路径为了避开 `doDim=4`，选择了 `nDim=2, doDim=2`，总 block 数仍然是 24，看起来没有降低并行度，但输出通道维度的切分方式已经变了。

当前工作树中的 guarded do-only 逻辑对同一 case 的枚举结果为：

```text
base = batchDim=6, mDim=1, nDim=1, doDim=4, groupDim=1, blocks=24, cost=651

doDim=1 -> blocks=6,  cost=1921, reject_blocks_lt_base
doDim=2 -> blocks=12, cost=1074, reject_blocks_lt_base
doDim=3 -> blocks=18, cost=792,  reject_blocks_lt_base
doDim=6 -> blocks=36, cost=510,  reject_blocks_gt_aicore

result = base
```

这符合“do-only 优化必须保守”的预期：这个 case 没有合法候选，所以保持 baseline。

## 为什么会表现为精度问题

kernel 侧会用 `convRunInfo` 计算 block 数和每个 block 的输出切片。以 legacy M mode kernel 为例：

```cpp
numBlocks = mDim * nDim * groupDim * doDim * batchDim;

dataPerBatchDim = mDim * nDim * doDim;
dataPerDoDim = nDim * mDim;

CountIdxTail(dataPerDoDim, doDim, dout, dout, doStruct);
CountIdxTail(mDim, nDim, n1 * n0, cout, nStruct);
CountIdxTail(1, mDim, hout * wout, hout * wout, mStruct);
```

如果 `nDim=1`，每个有效 block 的 C 轴切片覆盖全部 `cout=17`。如果 `nDim=2`，C 轴被切成两段：

```text
n block 0: channel [0..15], size=16
n block 1: channel [16],    size=1
```

这本身不是必然错误，前提是 kernel 的 blockDim、`convRunInfo`、`convApiTiling.singleCore*`、workspace 和底层 Conv3D API 的单核形状契约完全一致。

`60f6804f` 的风险在于：它以“只优化 doDim”为目标，却同时改变了 `nDim` 和 `singleCoreCo`。对本 case，`nDim` 从 1 变 2 后，`singleCoreCo` 从 17 变为 `AlignUp(17,16)/2 = 16`。尾 channel 由 `CountIdxTail()` 在 kernel 侧动态修正为 1，再调用：

```cpp
conv.SetSingleOutputShape(1, singleCoreN, singleCoreDout, singleCoreM, 0);
```

这条路径只在 `isDoDimTail || isNDimTail || isMDimTail` 时触发。也就是说，坏路径会让非尾 block 使用 `convApiTiling` 中按优化分核写入的默认单核形状，尾 block 再动态覆盖。任何 `convApiTiling` 决策、block 数、输出偏移和尾块覆盖之间的不一致，都会直接造成输出块缺失、错写或覆盖，从而表现为大于 `1e-3` 的精度失败。

因此这个问题的本质是 tiling contract 被错误优化破坏，不是 FP32 算术误差。当前安装态对同一输入的最大误差只有 `3.62e-05`，也反证了正常 tiling 下 FP32 计算精度足够。

## 建议修改

推荐保留 `numBlocksRes_` 作为 correctness baseline，`numBlocksResOpt_` 只能在满足保护条件时覆盖。

核心修改方式：

```cpp
void Conv3dTilingEngine::CoreNumBlocksDecision()
{
    ...
    NumBlocksDecisionBackTrack(numBlocksResTmp, allRanges, NUMBLOCKS_BATCH_IDX, dimsRecord);
    numBlocksRes_ = numBlocksResTmp;

    numBlocksResOpt_ = numBlocksRes_;
    if (numBlocksRes_.doDim <= DO_DIM_FILTER_THRESHOLD) {
        OptimizeDoDimOnly();
    }
}
```

`OptimizeDoDimOnly()` 中固定非 do 轴：

```cpp
auto base = numBlocksRes_;
auto best = base;

for (uint32_t doDim : filteredDoRange) {
    auto candidate = base;
    candidate.doDim = doDim;

    if (CalcTotalBlocks(candidate) > platformInfo_.aicoreNum) {
        continue;
    }
    if (CalcTotalBlocks(candidate) < CalcTotalBlocks(base)) {
        continue;
    }
    if (candidate.minCost > baseCost) {
        continue;
    }

    best = better(candidate, best);
}

numBlocksResOpt_ = best;
```

此外建议把 `CalcTotalBlocks()` 的返回值和中间乘法都改成 `uint64_t`：

```cpp
uint64_t Conv3dTilingEngine::CalcTotalBlocks(const NumBlocksRes &res) const
{
    return static_cast<uint64_t>(res.batchDim) * res.mDim * res.nDim * res.doDim * res.groupDim;
}
```

否则大 shape 下 `uint32_t` 乘法溢出会让 `candidateBlocks > aicoreNum` 或 `candidateBlocks < baseBlocks` 的保护判断失真。

## 建议补充 UT

至少补两类 host tiling UT。

第一类：锁定本精度问题 case，验证 do-only 优化不能改变 baseline：

```text
Input  [7, 15, 8, 8, 9]
Weight [17, 15, 7, 1, 6]
Output [7, 17, 6, 2, 1]
stride=(1,8,15), padding=(2,2,1,1,4,4), dilation=(1,17,3)
dtype=fp32, bias=true, groups=1, hf32=false
platform: aicoreNum=24, l2Rate=110

expect:
numBlocksResOpt_.batchDim == numBlocksRes_.batchDim
numBlocksResOpt_.mDim     == numBlocksRes_.mDim
numBlocksResOpt_.nDim     == numBlocksRes_.nDim
numBlocksResOpt_.groupDim == numBlocksRes_.groupDim
numBlocksResOpt_.doDim    == numBlocksRes_.doDim
```

第二类：通用 guard，验证 do-only 优化不改变非 do 轴：

```text
numBlocksResOpt_.batchDim == numBlocksRes_.batchDim
numBlocksResOpt_.mDim     == numBlocksRes_.mDim
numBlocksResOpt_.nDim     == numBlocksRes_.nDim
numBlocksResOpt_.groupDim == numBlocksRes_.groupDim
```

当前工作树已有类似 UT：

```text
TestConv3dTilingEngine.DoOnlyOptRejectsPrecisionErrorCase
TestConv3dTilingEngine.DoOnlyOptPreservesNonDoDimensions
```

注意：我试跑了已有构建产物：

```bash
build/tests/ut/op_host/nn_op_host_ut --gtest_filter='TestConv3dTilingEngine.DoOnlyOptRejectsPrecisionErrorCase:TestConv3dTilingEngine.DoOnlyOptPreservesNonDoDimensions'
```

结果是 `DoOnlyOptPreservesNonDoDimensions` 通过，`DoOnlyOptRejectsPrecisionErrorCase` 失败在旧断言：

```text
Value of: engine.GetConv3DV2TilingData(tilingData)
Actual: false
Expected: true
```

这说明 `build/tests/ut/op_host/nn_op_host_ut` 是未重编译的旧二进制，不能作为当前工作树最终验证结论。重编译后应再运行该 filter。由于 `build.sh` 当前没有可执行位，使用：

```bash
bash build.sh -u --ophost --noexec -O0 -j8 --ops=conv3d_v2
build/tests/ut/op_host/nn_op_host_ut --gtest_filter='TestConv3dTilingEngine.DoOnlyOptRejectsPrecisionErrorCase:TestConv3dTilingEngine.DoOnlyOptPreservesNonDoDimensions'
```

同时保留 E2E 对照：

```bash
python3 conv/conv3d_v2/examples/test_conv3d.py
```

## 最小验证闭环

建议按下面顺序验证：

1. host tiling UT：确认 `DoOnlyOptRejectsPrecisionErrorCase` 和 `DoOnlyOptPreservesNonDoDimensions` 通过。
2. 当前安装态 E2E：运行 `python3 conv/conv3d_v2/examples/test_conv3d.py`，确认 `allclose(rtol=1e-3, atol=1e-3)` 通过。
3. 若需要验证坏 commit，单独 checkout/build `60f6804f` 或在本地临时恢复该 commit 的 `CoreNumBlocksDecision()` 坏逻辑，再用同一 seed 保存输出，对比 `current_installed_run_seed20260523.npz`。
4. 若做性能回归评估，只比较合法候选 case。对本 case，guarded do-only 没有可接受候选，正确行为是保持 baseline，而不是强行让 `doDim` 更“整齐”。

## 关键判断

这个问题应该按 correctness bug 修复，而不是按数值阈值调整处理。根因是 host tiling 的 do-only 优化实现范围过大：过滤 `doRange` 后重新搜索所有轴，导致 `nDim` 等非目标轴被改变。修复应收窄优化作用面，确保只尝试替换 `doDim`，并且不能降低总并行度、不能超过 AICore 数、不能增加 cost。
