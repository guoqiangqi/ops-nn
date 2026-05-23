# 方案6：Kernel 侧支持优化分核方案分析

## 1. 文档目的

本文分析另一个替代修复方向：不限制 host 侧多轴优化，而是在 kernel 侧增强对优化分核的支持，使 `nDim/mDim/doDim/groupDim/batchDim` 变化后仍能正确处理 tail、地址、workspace、bias/scale 和底层 Conv3D API single-core shape。

这个方案对应“从执行端修复”的思路。它不是当前最小修复方案，而是用于评估：如果希望 host 保留甚至扩大多轴优化能力，kernel 端需要承担哪些契约与修改成本。

## 2. 问题背景

`conv3d_v2` 当前问题出现在 host tiling 优化后。旧优化逻辑声称只优化 `doDim`，但实际在过滤 `doRange` 后重新执行完整五轴搜索，可能改变：

```text
batchDim
mDim
nDim
doDim
groupDim
```

目标异常 case 中，分核从：

```text
batchDim=6, mDim=1, nDim=1, doDim=4, groupDim=1
```

变成：

```text
batchDim=6, mDim=1, nDim=2, doDim=2, groupDim=1
```

`nDim=2` 之后，输出 C 轴被拆成两个 block：

```text
cout = 17
n0 = 16
align(cout, n0) = 32

n block 0: C [0, 15], singleCoreN = 16
n block 1: C [16],    tail singleCoreN = 1
```

如果 host API tiling 和 kernel runtime 对这个切分的理解不一致，就可能出现输出错写、漏写、bias 地址错误或底层 Conv3D API 处理 shape 不匹配。

## 3. 当前 kernel 行为分析

### 3.1 block 数来自 `convRunInfo`

kernel 初始化时读取 `Conv3DRunInfo`：

```cpp
numBlocks = conv3dRunInfo->mDim * conv3dRunInfo->nDim *
            conv3dRunInfo->groupDim * conv3dRunInfo->doDim *
            conv3dRunInfo->batchDim;
```

因此 host 下发的 optimized dims 会直接决定 kernel 启动后的有效 block 数。

### 3.2 blockIdx 到多轴索引的映射

普通路径中，kernel 通过 `CountIdxTail()` 把 `blockIdx` 映射为各轴切片：

```cpp
dimIdx = (blockIdx / dataPerDim) % dim;
maxDimPerCore = CeilDiv(wholeDim, dim);
realDim = CeilDiv(wholeDim, maxDimPerCore);

if (dimIdx >= realDim) {
    return false;
}

isDimTail = dimIdx == realDim - 1;
singleCoreDim = !isDimTail ? maxDimPerCore :
                realWholeDim - (realDim - 1) * maxDimPerCore;
dimIdxStart = dimIdx * maxDimPerCore;
```

不同轴使用不同 `dataPerDim`：

```text
batch: dataPerBatchDim = mDim * nDim * doDim
do:    dataPerDoDim    = nDim * mDim
n:     dataPerNDim     = mDim
m:     dataPerMDim     = 1
```

group 路径还会增加：

```text
group: dataPerGroupOptDim = doDim * nDim * mDim
```

### 3.3 地址计算依赖索引起点

普通路径中的关键地址：

```text
filterStartAddr = nIdxStart * c0K
biasStartAddr   = nIdxStart
outputStartAddr = batchIdxStart * outputOneBatchSize
                + doIdxStart * c1Out * hout * wout * c0Out
                + nIdxStart * hout * wout
                + mIdxStart * c0Out
```

HW mode 中类似，但 `mIdxStart` 表示 H 方向起点：

```text
outputStartAddr = batchIdxStart * outputOneBatchSize
                + doIdxStart * c1Out * hout * wout * c0Out
                + nIdxStart * hout * wout
                + mIdxStart * wout * c0Out
```

group 路径中 bias 地址还与 `groupOptIdxStart` 相关：

```text
biasStartAddr = groupOptIdxStart * coutOpt + nIdxStart
```

因此 host 一旦改变 `nDim/mDim/doDim/groupDim`，kernel 地址计算必须完全适配新的切片。

### 3.4 tail block 会动态设置 bottom API shape

普通路径中，如果当前 block 是 do/n/m tail，会调用：

```cpp
conv.SetSingleOutputShape(1, singleCoreN, singleCoreDout, singleCoreM, 0);
```

HW mode 中会调用：

```cpp
conv.SetSingleOutputShape(1, singleCoreN, singleCoreDout, singleCoreM, wout, 0);
```

group 路径中还会带 `singleCoreGroupOpt`：

```cpp
conv.SetSingleOutputShape(
    1, singleCoreN, singleCoreDout, singleCoreM, singleCoreGroupOpt);
```

底层 `conv3d` API 的 `SetSingleOutputShape` 会更新：

```text
singleCoreCo
singleCoreDo
singleCoreM / singleCoreHo
singleCoreGroupOpt
并重新初始化 M/N/D/group 方向内部循环信息
```

但非 tail block 通常直接使用 `conv.Init(conv3dApiTiling)` 里的默认 `singleCore*`。如果 host 侧最终 `convApiTiling.singleCore*` 与 `convRunInfo` 优化分核不一致，非 tail block 可能直接错误，tail block 也只能局部修正。

## 4. 问题分析

### 4.1 kernel 不是唯一问题源

从当前代码看，风险并不只在 kernel tail 处理。host 侧 API tiling 存在 baseline shape 和 opt shape 混合的可能：

```text
SetSingleOutputShape(...)     使用 numBlocksRes_
SetSingleOutputShapeOpt(...)  使用 numBlocksResOpt_
GetTiling(...)                可能已基于 baseline shape 完成 L1/L0/UB 决策
SetFinalTiling(...)           最后覆盖 singleCore*
```

如果 L1/L0/UB 参数已经基于 baseline 计算，kernel 即使动态修正 tail，也不能保证底层 API 的 tiling 参数适用于 optimized single-core shape。

因此，方案6不能只改 kernel。它至少需要明确 host 下发的 `convApiTiling` 已经能支持 optimized dims。否则 kernel 侧只能补 tail，不能修复上游 tiling 参数不一致。

### 4.2 当前异常 case 的风险点

目标 case 的 `nDim: 1 -> 2` 会影响：

```text
singleCoreN:
  baseline: 17
  optimized non-tail: 16
  optimized tail: 1

nIdxStart:
  block 0: 0
  block 1: 16

biasStartAddr:
  block 0: 0
  block 1: 16

filterStartAddr:
  block 0: 0
  block 1: 16 * c0K

outputStartAddr:
  block 0: C offset 0
  block 1: C offset 16
```

这要求底层 Conv3D API 对 `singleCoreN=1` 的尾通道处理完全正确，并且 `convApiTiling` 中的 `nL0/nBL1/nUB`、bias load、fixpipe、workspace 逻辑都能接受该尾块形态。

### 4.3 kernel 侧必须区分默认块和尾块

当前实现只有在：

```text
isDoDimTail || isNDimTail || isMDimTail
```

时才动态调用 `SetSingleOutputShape()`。如果 host 下发的默认 `convApiTiling.singleCoreCo/singleCoreDo/singleCoreM` 不是 optimized dims 下的非 tail shape，那么非 tail block 没有机会自我修正。

因此 kernel 侧修复需要回答两个问题：

1. 非 tail block 的默认 `convApiTiling.singleCore*` 是否可信？
2. 如果不可信，kernel 是否要对每个 block 都调用 `SetSingleOutputShape()`，而不是只在 tail 时调用？

## 5. 方案原理

方案6的核心思路：

```text
host 可以继续下发优化后的多轴分核；
kernel 不假设 convApiTiling.singleCore* 一定与当前 block 匹配；
kernel 根据 convRunInfo 和 blockIdx 计算当前 block 的真实 singleCore*；
kernel 在必要时把真实 singleCore* 设置到底层 Conv3D API；
kernel 确保地址、tail、workspace、bias/scale 均以当前 block 的真实范围为准。
```

更强的版本是：

```text
每个 block 都基于 CountIdxTail() 的结果调用 SetSingleOutputShape()
```

而不是只对 tail block 调用。这可以避免默认 `convApiTiling.singleCore*` 与当前优化分核不一致的问题。

## 6. 方案设计

### 6.1 统一当前 block 的真实 shape

kernel 初始化后已经通过 `CountIdxTail()` 得到：

```text
singleCoreBatch
singleCoreDout
singleCoreN
singleCoreM
singleCoreGroupOpt
batchIdxStart
doIdxStart
nIdxStart
mIdxStart
groupOptIdxStart
isBatchDimTail
isDoDimTail
isNDimTail
isMDimTail
isGroupOptDimTail
```

方案6要求这些值成为当前 block 的唯一真实执行范围。

### 6.2 每个 block 显式设置 single output shape

普通 M mode：

```cpp
conv.Init(conv3dApiTiling);
conv.SetSingleOutputShape(1, singleCoreN, singleCoreDout, singleCoreM, singleCoreGroupOpt);
```

如果 `groups == 1`，`singleCoreGroupOpt` 可以传 `0` 或当前 API 约定值；需要与现有接口保持一致。

HW mode：

```cpp
conv.Init(conv3dApiTiling);
conv.SetSingleOutputShape(1, singleCoreN, singleCoreDout, singleCoreM, conv3dRunInfo->wout, singleCoreGroupOpt);
```

group 路径：

```cpp
conv.Init(conv3dApiTiling);
conv.SetSingleOutputShape(1, singleCoreN, singleCoreDout, singleCoreM, singleCoreGroupOpt);
```

这样非 tail block 和 tail block 都不再依赖 `convApiTiling.singleCore*` 的默认值是否与当前分核一致。

### 6.3 地址计算保持当前逻辑，但增加边界校验

地址仍以 `*_IdxStart` 为准，但需要审查并补充边界条件：

```text
0 <= batchIdxStart < batch
0 <= doIdxStart < dout
0 <= nIdxStart < cout 或 coutOpt
0 <= mIdxStart < totalM
0 <= groupOptIdxStart < groupOpt

nIdxStart + singleCoreN <= aligned coutOpt
真实输出写入不超过 cout
mIdxStart + singleCoreM <= totalM
doIdxStart + singleCoreDout <= dout
```

对于 `cout % n0 != 0` 的尾块，重点检查：

```text
singleCoreN = cout - nIdxStart
而不是 align(cout, n0) - nIdxStart
```

否则可能写入无效尾通道。

### 6.4 bias/scale/workspace 处理

bias：

```text
groups == 1:
  biasStartAddr = nIdxStart

groups != 1:
  biasStartAddr = groupOptIdxStart * coutOpt + nIdxStart
```

需要确保 `nIdxStart + singleCoreN` 不超过当前 group 的真实 cout 范围。

scale：

当前 quant 路径使用：

```text
scaleStartAddr = nIdxStart
```

如果 group 路径或 per-channel scale 与 groupOpt 有耦合，需要类似 bias 一样审查。

workspace：

当前普通路径使用：

```text
wsStartAddr = (blockIdx * 4) * mL0 * nL0
```

如果 host 多轴优化改变 block 数，workspace 总量也必须由 host 按 optimized blockDim 申请，否则 kernel 侧按更多 blockIdx 写 workspace 会越界。方案6必须确认 workspace size 使用最终 blockDim，而不是 baseline blockDim。

### 6.5 虚块处理

`CountIdxTail()` 中 `dimIdx >= realDim` 会返回 false，kernel 设置 `normalInit=false` 并在 `Process()` 直接 return。

方案6需要保证：

```text
context_->SetBlockDim() 可以大于真实有效 block 数；
无效虚块必须不读写任何 GM/workspace；
workspace 按 blockDim 分配时虚块空间可以存在，但不能越界。
```

如果为了性能减少虚块，应由 host 侧优化 blockDim 或建立有效 block 压缩映射；这已经超出 kernel 最小修复范围。

## 7. 方案分析

### 7.1 优点

1. 最大化保留 host 多轴优化能力。

host 可以继续使用完整五轴搜索，不必限制为 do-only。

2. 对 tail 支持更强。

每个 block 都显式设置真实 single-core shape 后，`nDim/mDim/doDim/groupDim` 的尾块行为更可控。

3. 可以暴露并固化 kernel 执行契约。

通过明确 `blockIdx -> singleCore* -> address -> SetSingleOutputShape()` 的链路，后续多轴优化更容易验证。

### 7.2 缺点

1. 不能单独解决 host API tiling 不一致。

如果 `convApiTiling` 的 L1/L0/UB 决策已经与 optimized single-core shape 不匹配，kernel 每块调用 `SetSingleOutputShape()` 也未必能让底层 API 参数合法。

2. 运行时开销可能增加。

每个 block 都调用 `SetSingleOutputShape()` 会增加初始化开销。虽然相对 cube 计算可能较小，但小 shape、多 block 场景可能可见。

3. kernel 修改风险高。

涉及普通路径、HW mode、with_groups、quant/scale、workspace、bias 等多个分支。任何一个分支漏改都可能只在特定 shape 下失败。

4. 验证成本高于 host do-only。

需要上板验证大量 tail 组合，不能只靠 host UT。

### 7.3 与方案2的关系

方案2从 host contract 端修，要求 API tiling 使用 optimized dims 重新完整计算。

方案6从 kernel 执行端修，要求 kernel 每个 block 按真实 shape 执行。

两者不是互斥关系。完整长期方案可能需要二者结合：

```text
host:
  selected dims -> API tiling fully recomputed

kernel:
  each block -> real singleCore* -> SetSingleOutputShape()
```

但如果只选择一个，方案2更接近根因，方案6更像增强 kernel 鲁棒性。

## 8. 实施建议

不建议把方案6作为当前 precision bug 的第一修复。推荐路径：

### 阶段一：确认 host contract

先确认：

```text
convRunInfo dims
convApiTiling.singleCore*
host SetBlockDim
workspace size
```

都来自同一套 optimized dims。如果这一点不成立，先修 host。

### 阶段二：kernel 显式 current-block shape

在普通路径、HW mode、with_groups 中统一策略：

```text
conv.Init(conv3dApiTiling)
conv.SetSingleOutputShape(current block real shape)
```

不要只在 tail 条件下调用。

### 阶段三：逐分支验证

从最小风险路径开始：

```text
groups == 1
bias == false
fp16/bf16
M_Mode
```

再扩展：

```text
fp32 + bias
cout tail
M tail
Do tail
HW_Mode
groups != 1
quant/scale/workspace
```

## 9. 验证方案

### 9.1 host/kernel 契约校验

新增调试输出或 UT 检查：

```text
blockDim == batchDim * doDim * nDim * mDim * groupDim

convApiTiling.singleCoreCo == ceil_or_tail(cout, nDim)
convApiTiling.singleCoreDo == ceil(dout, doDim)
convApiTiling.singleCoreM  == ceil(totalM, mDim)
convApiTiling.singleCoreGroupOpt == ceil(groupOpt, groupDim)
```

注意 `singleCoreCo` 默认值用于非 tail block，tail block 由 kernel current-block shape 覆盖。

### 9.2 E2E 精度 case

必测目标 case：

```bash
python3 conv/conv3d_v2/examples/test_conv3d.py
```

并扩展：

```text
cout = 17, 31, 33
dout = 1, 2, 5, 6
hout*wout = 1, 2, 7, 15
bias = true/false
dtype = fp32/fp16/bf16
groups = 1/grouped
```

### 9.3 kernel branch 覆盖

需要覆盖：

```text
KernelConv3DV2
KernelConv3DV2HwMode
KernelConv3DV2WithGroups
KernelConv3DV2Pointwise 如果共享相关路径
quant / PER_CHANNEL_NO_OFFSET 路径
```

### 9.4 性能验证

对比三种实现：

```text
baseline: 不优化分核
host do-only guarded
kernel-side current-block SetSingleOutputShape
```

重点观察：

```text
kernel time
SetSingleOutputShape 每 block 开销
tail block 比例
CUBE busy
MTE2/MTE3
workspace 访问
```

如果小 shape 因每块动态设置出现明显回退，可以考虑只在 host 标记 `requiresDynamicSingleCoreShape` 时启用，而不是所有 case 无条件启用。

## 10. 风险与规避

| 风险 | 表现 | 规避 |
| --- | --- | --- |
| host API tiling 仍不一致 | kernel 修改后仍精度失败 | 先确保 host 用 optimized dims 完整生成 tiling |
| 每 block 动态设置开销 | 小 shape 性能下降 | 增加 host flag，仅风险 case 启用 |
| workspace size 不匹配 | workspace 越界或覆盖 | host 按最终 blockDim 申请 workspace |
| bias/scale offset 错误 | 特定 C tail 输出异常 | 对 nIdxStart/groupOptIdxStart 做边界 UT |
| group path 漏改 | groups != 1 才失败 | with_groups 单独 E2E |
| HW mode 漏改 | HW mode shape 失败 | HW mode 专项 case |

## 11. 结论

方案6可以作为增强 kernel 鲁棒性的长期方案，但不适合作为当前问题的最小修复。当前问题的直接根因是 host tiling 优化破坏了分核契约：优化后的 `convRunInfo`、API tiling single-core shape 和底层 L1/L0 决策可能不是同一套分核下生成的。

如果只从 kernel 侧修，需要承担较大改动面和验证成本，并且仍然依赖 host 提供自洽的 `convApiTiling`。因此更合理的顺序是：

```text
第一阶段：host 侧 do-only 或 contract-aware 修复，先恢复 correctness。
第二阶段：如果需要保留多轴优化，再结合方案2和方案6，做完整 host+kernel contract 改造。
```

对当前 precision bug，方案6不建议单独落地；它适合作为后续性能优化和鲁棒性增强的配套方案。
