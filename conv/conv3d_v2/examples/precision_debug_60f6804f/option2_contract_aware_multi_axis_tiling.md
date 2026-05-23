# 方案2：Contract-aware 多轴优化方案分析

## 1. 文档目的

本文分析 `conv3d_v2` 精度问题的替代修复方案：保留原始优化方向中的多轴搜索能力，但把它升级为 contract-aware tiling。所谓 contract-aware，是指任何优化后的 `batchDim/mDim/nDim/doDim/groupDim` 都必须与以下信息形成同一套一致契约：

- `Conv3DRunInfo` 中下发给 kernel 的多核切分。
- `TConv3DTiling` 中下发给底层 Conv3D API 的 `singleCore*`、L1/L0/UB 决策参数。
- kernel 端 `blockIdx -> batch/do/n/m/group` 的映射逻辑。
- 尾块处理、输出偏移、weight/bias/scale/workspace 地址计算。

这个方案的目标不是简单限制优化范围，而是在允许 `nDim/mDim/groupDim/batchDim/doDim` 都可能变化的前提下，保证 host tiling、API tiling、kernel runtime 三者一致。

## 2. 问题背景

当前精度问题来源于一次 host tiling 优化。该优化引入了 `numBlocksResOpt_`，并把最终下发到 `convRunInfo` 的分核从 baseline `numBlocksRes_` 切换为 optimized `numBlocksResOpt_`。

关键路径如下：

1. `Conv3dTilingEngine::CoreNumBlocksDecision()` 计算 baseline 分核。
2. 旧优化逻辑过滤 `doRange` 后，再次调用完整五轴 `NumBlocksDecisionBackTrack()`。
3. `GetConv3DRunInfo()` 把 `numBlocksResOpt_` 写入 `tilingdata.convRunInfo`。
4. `GetConv3dApiTilingSetGroupsInfo()` 先使用 baseline 分核设置 API tiling single-core shape，再使用 opt 分核写入 opt single-core shape。
5. `Conv3dTilingBase::SetFinalTiling()` 最终通过 `ResetSingleCoreInfo()` 把 opt single-core shape 覆盖到 `TConv3DTiling`。
6. kernel 根据 `convRunInfo` 做 block 映射，根据 `convApiTiling` 初始化底层 Conv3D API。

目标异常 case：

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

问题复盘显示，坏路径把分核从：

```text
batchDim=6, mDim=1, nDim=1, doDim=4, groupDim=1, blocks=24
```

改成：

```text
batchDim=6, mDim=1, nDim=2, doDim=2, groupDim=1, blocks=24
```

这已经不再是 do-only 优化。它同时改变了 `nDim`，导致输出通道维度从单核处理全部 `17` 个通道，变成两个 `N` 切片：一个处理 `[0..15]`，一个处理尾通道 `[16]`。这类变化会影响 kernel block 映射、tail 判断、bias 地址、output 地址和底层 Conv3D API 的 single-core shape。

## 3. 当前问题分析

### 3.1 优化范围与注释不一致

旧逻辑的设计意图是通过过滤 `doRange` 提高 do 轴分核质量，减少 idle core 或负载不均。但实现方式是：

```text
baseline search:
  ranges = batchRange, mRange, nRange, doRange, groupRange
  NumBlocksDecisionBackTrack(...)
  numBlocksRes_ = result

optimized search:
  doRange = filtered(doRange)
  ranges = batchRange, mRange, nRange, filteredDoRange, groupRange
  NumBlocksDecisionBackTrack(...)
  numBlocksResOpt_ = result
```

因此二次搜索仍然是五轴搜索，只是 `doRange` 被替换了。`batchDim/mDim/nDim/groupDim` 都可能跟随 cost model 和 tie-breaker 变化。

### 3.2 `convRunInfo` 与 `convApiTiling` 的一致性是核心契约

`GetConv3DRunInfo()` 会把 `numBlocksResOpt_` 写入 `convRunInfo`：

```cpp
runInfo.batchDim = numBlocksResOpt_.batchDim;
runInfo.mDim = numBlocksResOpt_.mDim;
runInfo.nDim = numBlocksResOpt_.nDim;
runInfo.doDim = numBlocksResOpt_.doDim;
runInfo.groupDim = numBlocksResOpt_.groupDim;
```

kernel 端 `KernelConv3DV2::InitTilingData()` 又用这些字段计算真实 block 数：

```cpp
numBlocks = conv3dRunInfo->mDim * conv3dRunInfo->nDim *
            conv3dRunInfo->groupDim * conv3dRunInfo->doDim *
            conv3dRunInfo->batchDim;
```

因此 optimized dims 不只是 host 内部 cost model 结果，而是 kernel 执行契约的一部分。

同时 API tiling 中存在两套 single-core shape 设置：

```cpp
SetSingleOutputShape(...);     // baseline shapeInfo
SetSingleOutputShapeOpt(...);  // optimized singleCoreInfo
```

`SetFinalTiling()` 最后会调用 `ResetSingleCoreInfo()`，把 `singleCoreInfo` 覆盖进最终 `TConv3DTiling`。风险在于：如果 API tiling 的 L1/L0/UB 决策先基于 baseline shape 计算，然后最终只覆盖 `singleCore*`，那么 `singleCore*` 和 L1/L0 决策可能不是同一套分核下共同计算出来的结果。

### 3.3 kernel block 映射依赖分核字段

普通 M mode 路径中，kernel 通过 `CountIdxTail()` 从 `blockIdx` 解析每个轴：

```text
batch:
  dataPerBatchDim = mDim * nDim * doDim

do:
  dataPerDoDim = nDim * mDim

n:
  dataPerNDim = mDim

m:
  dataPerMDim = 1
```

核心公式：

```text
dimIdx = (blockIdx / dataPerDim) % dim
maxDimPerCore = ceil(wholeDim / dim)
realDim = ceil(wholeDim / maxDimPerCore)

if dimIdx >= realDim:
    当前 block 是无效虚块，直接 return

isTail = dimIdx == realDim - 1
singleCoreDim = isTail ? realWholeDim - (realDim - 1) * maxDimPerCore : maxDimPerCore
dimIdxStart = dimIdx * maxDimPerCore
```

所以一旦 `nDim`、`mDim`、`doDim`、`groupDim` 变化，kernel 的 `nIdxStart/mIdxStart/doIdxStart/groupOptIdxStart` 都会变化，进而影响：

- `filterGm` 起始地址。
- `biasGm` 起始地址。
- `outputGm` 起始地址。
- tail block 是否需要调用 `conv.SetSingleOutputShape()` 覆盖底层 API shape。
- quant/scale 场景下 workspace 和 scale 起始地址。

### 3.4 当前异常不是单纯数值误差

目标 case 在正常 tiling 下 fp32 输出最大误差约为 `2e-05` 到 `4e-05`，远小于 `1e-3` 阈值。坏路径出现的是 tiling contract 被破坏后的输出错写、漏写或错误切片风险，不是 FP32 累加误差。

因此，如果要保留多轴优化，必须修复契约一致性，而不是只调整精度阈值或修改 golden。

## 4. 方案原理

方案2的核心原则：

```text
optimized dims 可以改变多个轴；
但 optimized dims 必须作为唯一输入，驱动 runInfo、singleCore shape、API tiling 决策和 kernel block 映射；
不能先按 baseline 算 API tiling，再在最后局部覆盖 singleCore*。
```

换言之，优化候选不能只是：

```text
候选 cost 更低
候选 blocks <= aicoreNum
```

还必须满足：

```text
候选分核下的 singleCore* 可被 API tiling 正确建模；
候选分核下的 block 映射完整覆盖输出空间；
候选分核下所有 tail、地址、workspace 计算不越界、不漏写、不重写；
候选分核下 L1/L0/UB 参数与 singleCore* 是同一次 tiling 决策产生的。
```

## 5. 方案设计

### 5.1 重构优化入口

当前 `CoreNumBlocksDecision()` 可以拆成三步：

```cpp
auto base = SearchNumBlocks(allRanges);
numBlocksRes_ = base;

auto candidate = SearchOptimizedNumBlocks(allRanges, filteredDoRange);

if (ValidateOptimizedTilingContract(candidate)) {
    numBlocksResOpt_ = candidate;
} else {
    numBlocksResOpt_ = base;
}
```

其中 `SearchOptimizedNumBlocks()` 可以继续允许多轴变化，但不能直接写入最终结果，必须先通过 contract 校验。

### 5.2 用 optimized dims 重新计算 API tiling

当前风险点是 baseline shape 和 opt shape 分离。推荐改为：

```text
selected = numBlocksResOpt_

SetOptGroupInfo(selected.groupDim)
SetSingleOutputShape(selected.nDim, selected.doDim, selected.mDim, selected.groupDim)
GetTiling()
SetFinalTiling()
```

也就是说，`Conv3dTiling` 的输入 shapeInfo 应该直接使用最终 selected dims。`SetSingleOutputShapeOpt()` 可以保留为兼容接口，但不能形成“baseline 算 tiling，opt 覆盖 singleCore*”的混合状态。

如果暂时不改接口，也需要新增一个 API：

```cpp
bool GetConv3dApiTilingWithNumBlocks(
    const NumBlocksRes &selected,
    Conv3DV2TilingData &tilingdata);
```

它内部只接受一种 selected dims，不再同时持有 baseline 与 opt 两套 single-core 信息。

### 5.3 增加候选合法性校验

基础 guard：

```text
blocks = batchDim * mDim * nDim * doDim * groupDim
1 <= blocks <= aicoreNum
cost <= baseCost 或者满足明确收益准入规则
```

shape 覆盖校验：

```text
batch coverage:
  ceil(batch / batchDim) * validBatchBlocks >= batch

do coverage:
  ceil(dout / doDim) * validDoBlocks >= dout

n coverage:
  ceil(align(coutOpt, n0) / nDim) * validNBlocks >= coutOpt

m coverage:
  ceil(totalM / mDim) * validMBlocks >= totalM

group coverage:
  ceil(groupOpt / groupDim) * validGroupBlocks >= groupOpt
```

其中 `valid*Blocks` 不是简单等于 `dim`。kernel 端 `CountIdxTail()` 里存在：

```text
realDim = ceil(wholeDim / ceil(wholeDim / dim))
```

当 `dim` 大于真实可分块数量时，会出现无效虚块。因此 host 校验要复用或模拟这一逻辑，不能只看 `dim` 本身。

### 5.4 增加 block replay 校验

对 selected dims 做 host-side replay：

```text
for blockIdx in [0, blocks):
    解析 batchIdxStart/singleCoreBatch
    解析 doIdxStart/singleCoreDout
    解析 nIdxStart/singleCoreN
    解析 mIdxStart/singleCoreM
    解析 groupOptIdxStart/singleCoreGroupOpt

    如果是虚块，跳过
    检查各轴起止范围不越界
    标记输出区域覆盖范围

最终检查：
    所有真实输出元素被覆盖一次
    不存在越界写
    不存在重复写
```

对于普通 NDC1HWC0 输出，可按逻辑空间检查：

```text
N x D x C x H x W
```

其中 C 维度需要考虑 `cout` 与 `coutOpt`、`n0` 对齐后真实尾通道之间的关系。对于目标 case，重点是：

```text
cout = 17
n0 = 16
align(cout, n0) = 32
nDim = 2
singleCoreN = 16
n block 0 -> C [0, 15]
n block 1 -> C [16, 16]，真实长度 1
```

host replay 必须确认第二个 N block 不写 `[17, 31]` 的逻辑无效通道，也不漏写 C=16。

### 5.5 需要覆盖的分支

至少覆盖：

- `M_Mode` 与 `HW_Mode`。
- `groups == 1` 与 group 优化路径。
- `cout % n0 == 0` 与 `cout % n0 != 0`。
- `dout % doDim == 0` 与不整除。
- `totalM % mDim == 0` 与不整除。
- `bias=true/false`。
- `quant/scale` 或带 workspace 的路径。
- fp32/fp16/bf16。

## 6. 方案分析

### 6.1 优点

1. 保留性能优化空间。

相比 do-only，方案2允许 `batchDim/mDim/nDim/groupDim` 变化，因此理论上可以保留旧多轴搜索在某些 case 上的性能收益。

2. 从根上修复 contract 不一致。

它不把当前问题视作单个 `nDim` bug，而是要求所有优化分核必须完整驱动 tiling 和 kernel 运行契约。

3. 长期可维护性更好。

如果后续要继续扩展 cost model、引入 profiling repo、增加 arch35/legacy 差异策略，contract-aware 的框架比零散黑名单更稳。

### 6.2 缺点

1. 改动面明显大于 do-only。

可能涉及：

- `Conv3dTilingEngine::CoreNumBlocksDecision()`
- `GetConv3dApiTilingSetGroupsInfo()`
- `SetSingleOutputShapeByMode()` / `SetSingleOutputShapeByModeOpt()`
- `Conv3dTilingBase::SetFinalTiling()`
- tiling UT 与 replay 工具

2. 验证成本高。

只跑目标 fp32 case 不够。需要覆盖所有轴 tail、group、bias、quant、不同 dtype 和 M/HW mode。

3. 容易引入性能波动。

多轴搜索会改变单核处理粒度，例如：

```text
nDim 增大 -> singleCoreCo 减小 -> N 方向 L0/L1 循环改变
mDim 增大 -> singleCoreM 或 singleCoreHo 减小 -> M 方向 L1/L0 策略改变
doDim 增大 -> singleCoreDo 减小 -> D 方向外层循环改变
groupDim 增大 -> singleCoreGroupOpt 减小 -> group tail 与 weight/bias offset 改变
```

这些变化可能提升并行度，也可能降低 cube 利用率或增加尾块比例。必须用 profiling 数据判断。

### 6.3 与 do-only 方案对比

| 维度 | do-only guarded | 方案2 contract-aware 多轴优化 |
| --- | --- | --- |
| correctness 修复速度 | 快 | 慢 |
| 改动范围 | 小 | 大 |
| 性能优化空间 | 中等，仅 doDim | 大，多轴 |
| 验证成本 | 中等 | 高 |
| 当前问题修复确定性 | 高 | 取决于 contract 校验完整度 |
| 长期扩展性 | 一般 | 好 |

## 7. 实施建议

不建议把方案2作为当前 precision bug 的第一阶段修复。建议分两阶段：

### 阶段一：保持当前 do-only 修复

先保证：

```text
目标 fp32 case 正确
do-only 不改变非 do 轴
构建、安装、E2E 通过
```

### 阶段二：单独开发方案2

新增 contract-aware 分支，建议步骤：

1. 抽象 `SearchNumBlocks()`，返回候选而不是直接写成员变量。
2. 新增 `BuildApiTilingWithSelectedDims(selected)`，禁止 baseline/opt 混合。
3. 新增 `ValidateSelectedDimsByReplay(selected)`。
4. 对所有候选执行 `cost guard + replay guard + API tiling guard`。
5. 只在 guard 全部通过时接受多轴优化。
6. 增加 profiling A/B，确认性能收益。

## 8. 验证方案

### 8.1 correctness 验证

必测：

```bash
bash build.sh --pkg --ops=conv3d_v2 -j256
./build_out/cann-ops-nn-custom_linux-aarch64.run
python3 conv/conv3d_v2/examples/test_conv3d.py
```

UT 建议：

```text
1. 目标 fp32 case：
   baseline 与 selected dims 如果不同，必须 replay 覆盖完整且 E2E 通过。

2. cout tail：
   cout = 17, 31, 33, 47
   nDim = 1, 2, 4

3. m tail：
   hout * wout 不能整除 mDim。

4. do tail：
   dout 不能整除 doDim。

5. group tail：
   groupOpt 不能整除 groupDim。

6. mixed tail：
   同时存在 n tail、m tail、do tail。
```

### 8.2 性能验证

只比较 selected dims 与 baseline dims 不同的 case。记录：

```text
shape
dtype
groups
outputOrder
baseline dims
optimized dims
blocks
singleCoreCo/singleCoreDo/singleCoreM/singleCoreGroupOpt
kernel time
AICore utilization
CUBE busy
MTE2/MTE3
```

性能结论需要区分：

```text
correctness 已通过
性能持平
性能提升
性能回退
```

## 9. 风险与规避

| 风险 | 表现 | 规避 |
| --- | --- | --- |
| API tiling 与 runInfo 不一致 | 输出错写、漏写、精度大误差 | selected dims 作为唯一 tiling 输入 |
| replay 模型与 kernel 漂移 | UT 通过但上板失败 | replay 只做必要校验，关键 case 必须 E2E |
| cost model 与真实性能不一致 | 性能回退 | profiling 白名单准入 |
| tail 覆盖不全 | 特定 shape 才失败 | 系统覆盖 n/m/do/group tail |
| group/quant 分支遗漏 | group 或 scale 场景失败 | 分支矩阵测试 |

## 10. 结论

方案2是一个更完整、更长期的性能优化方向。它可以解决当前问题，也能保留多轴优化的潜在收益，但前提是把优化分核升级为完整 tiling contract，而不是只在旧五轴搜索外面加 guard。

当前 precision bug 的最小修复仍建议使用 do-only guarded 方案。方案2适合作为后续性能优化专项推进，实施时必须同时修改 host tiling 构造方式、增加候选 replay 校验，并用上板 E2E 与 profiling 数据闭环。
