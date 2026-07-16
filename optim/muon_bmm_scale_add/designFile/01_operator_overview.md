# MuonBmmScaleAdd 算子整体设计文档

## 1. 背景与目标

`MuonBmmScaleAdd` 算子用于融合 Batch MatMul、bias 缩放和加法，目标计算公式为：

```text
y[batch] = alpha * bias[batch] + beta * (x1[batch] @ x2[batch])
```

其中 `beta` 为 `const aclScalar *` 可选标量；当 `beta == nullptr` 时，数学语义等价于 `beta = 1.0`，但 kernel 实现应选择 no-beta epilogue entry，直接计算 `alpha * bias + acc`，消除 `beta * acc` 乘法。

如果按基础算子拆分，需要依次执行 `BatchMatMul`、`Mul`、`Mul`、`Add`，会引入中间结果写回和再次读取。`MuonBmmScaleAdd` 将批量矩阵乘和 epilogue 融合到一个算子中，减少 GM 访存和调度开销，适用于带残差项或历史输出累加项的线性层、MoE/FFN 后处理等场景。

当前文档先定义整体方案。具体 tiling 常量、kernel 文件布局和平台特化实现可以在后续设计中继续细化。

## 2. 功能语义

### 2.1 输入输出

V1 按带 batch 轴的 Batch MatMul 定义。为避免和右矩阵维度混淆，文档中批量维使用 `Batch` 表示：

```text
x1:   [Batch, M, K]
x2:   [Batch, K, N]
bias: [Batch, M, N]
y:    [Batch, M, N]
```

逐元素计算语义：

```text
acc[b, m, n] = sum(k = 0 ... K - 1) x1[b, m, k] * x2[b, k, n]

if beta == nullptr:
  y[b, m, n] = alpha * bias[b, m, n] + acc[b, m, n]
else:
  y[b, m, n] = alpha * bias[b, m, n] + beta * acc[b, m, n]
```

其中：

- `bias`：bias 矩阵。
- `alpha`：必选 `float` 值参数，用于缩放 `bias`。
- `beta`：`const aclScalar *` 可选标量，用于缩放 `x1 @ x2`；为空时数学语义等价于 `1.0`，实现上应省略 `beta` 侧乘法。
- `alpha` 为必选的 `float` 值参数，`beta` 为可选的 `float32` aclScalar；所有 batch 共享同一组系数。
- `x1[batch] @ x2[batch]` 表示每个 batch 内的标准矩阵乘，不引入 transpose 语义。

### 2.2 V1 范围

V1 建议先收敛到以下范围：

| 能力 | V1 设计 |
| --- | --- |
| 输入维度 | 仅支持 3D Batch MatMul |
| 数据格式 | ND |
| batch 语义 | `x1`、`x2`、`bias`、`y` batch 维完全一致，不支持 batch broadcast |
| `bias` 形状 | 与输出 `y` 完全一致，即 `[Batch, M, N]` |
| `alpha` / `beta` | `alpha` 为必选 `float` 值参数，`beta` 为可选 `float32` aclScalar |
| 输出原地写 | 不支持；`y` 不允许与 `x1`、`x2` 或 `bias` 共享存储 |
| 存储连续性 | 公开 aclnn 的 x1/x2/bias 可以连续，也可以非连续；判空后不检查连续性，三者均直接调用 `l0op::Contiguous`；y 及内部 Op/Tiling/Kernel 只支持连续 ND |
| transpose | 暂不支持 `transA` / `transB` |
| broadcast `bias` | 暂不支持，作为 V2 扩展 |

### 2.3 数据类型约束

当前仅支持 BF16 路径：

| x1 | x2 | bias | y | 累加精度 |
| --- | --- | --- | --- | --- |
| bfloat16 | bfloat16 | bfloat16 | bfloat16 | float32 |

约束：

- `x1`、`x2`、`bias`、`y` 的 dtype 均为 `bfloat16`。
- `alpha` 通过接口直接传入 `float` 值；`beta` 的 aclScalar dtype 仅支持 `float32`。`beta` 为空时不加载 `beta`，并选择 no-beta 路径直接累加 acc。
- 输出写回时从 `float32` 转换为 `bfloat16`。

## 3. 接口设计

算子按两段式 aclnn 接口组织：

```cpp
aclnnStatus aclnnMuonBmmScaleAddGetWorkspaceSize(
    const aclTensor *x1,
    const aclTensor *x2,
    const aclTensor *bias,
    float alpha,
    const aclScalar *beta,
    aclTensor *y,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnMuonBmmScaleAdd(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);
```

参数说明：

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| `x1` | 输入 | 左矩阵，shape 为 `[Batch, M, K]` |
| `x2` | 输入 | 右矩阵，shape 为 `[Batch, K, N]` |
| `bias` | 输入 | bias 矩阵，shape 为 `[Batch, M, N]` |
| `alpha` | 输入 | 必选 `float` 值参数，`bias` 的缩放系数 |
| `beta` | 可选输入 | `float32` aclScalar，`x1 @ x2` 的缩放系数；为空时数学语义等价于 `1.0`，kernel no-beta 路径消除乘法 |
| `y` | 输出 | 输出矩阵，shape 为 `[Batch, M, N]`；不允许与输入原地复用 |
| `workspaceSize` | 输出 | 算子执行所需 workspace 大小 |
| `executor` | 输出 | 两段式接口执行器 |
| `workspace` | 输入 | device workspace 地址 |
| `stream` | 输入 | 执行 stream |

## 4. 参数校验

第一段接口按以下顺序处理：

1. 空指针校验：`x1`、`x2`、`bias`、`y`、`workspaceSize`、`executor` 均不能为空；`alpha` 是必选 `float` 值参数，无需空指针校验；`beta` 允许为空。
2. Contiguous 预处理：创建 executor，不调用 `IsContiguous()`；依次对 x1、x2、bias 直接调用 `l0op::Contiguous` 并分别判空。
3. shape 校验：
   - `x1`、`x2`、`bias`、`y` 均为 3D tensor。
   - `x1.shape = [Batch, M, K]`，`x2.shape = [Batch, K, N]`。
   - `bias.shape = y.shape = [Batch, M, N]`。
   - `Batch`、`M`、`N`、`K` 均大于 0。
   - 四个输入输出 tensor 的 batch 维必须相等。
4. dtype 校验：
   - `x1`、`x2`、`bias`、`y` 的 dtype 均为 `bfloat16`。
   - `alpha` 是接口直接传入的 `float` 值参数；`beta` 非空时，其 aclScalar dtype 必须为 `float32`，为空时跳过该项校验。
5. format 校验：V1 仅支持 ND。
6. 输出连续性校验：`y` 必须连续；aclnn 不校验 x1/x2/bias 的连续性。
7. 内存重叠校验：`y` 不允许与原始 x1/x2/bias view 共享或重叠存储；即使已经调用 Contiguous，重叠判断仍使用原始用户 view。

Level-0、Host Tiling 和 Kernel 的内部契约固定为连续 ND，不下沉或解码 view stride。直接图调用若绕过 aclnn，必须由其运行时入口保证四个 tensor 连续。

## 5. Tiling 设计

### 5.1 Host 侧 tiling

Host tiling 负责读取 `Batch/M/N/K`、dtype 和平台 core 数，并生成 kernel 所需的基础 tiling 信息：

```text
Batch
M, N, K
dtype key = bf16
coreNum
batchSplit
mTile
nTile
kL1Tile
kL0Tile
l0ABufNum
l0BBufNum
mTileAlign
minMTile
mBlockNum
nBlockNum
taskNum
activeCoreNum
roundNum
aswWindowLen
scheduleReserved = 0
hasBeta
epilogueMode = noBeta / hasBeta
```

建议原则：

- `Batch` 维参与任务分发，每个 batch 的矩阵乘相互独立。
- `M/N` 维度用于多核切分，每个 core 负责一个或多个 `[mTile, nTile]` 输出块。
- `M/N` 输出 tile 使用 BatchMatMulV3 风格的 ASW：M 窗口内优先、N 方向蛇形，减少相邻窗口的 x2/L2 跳变。
- `K` 维度在 core 内循环累加，L1 按 `kL1Tile = 128` 分块，L0A/L0B 按 `kL0Tile = 64` 双缓冲喂给 MMAD。
- 首版只动态调整 `mTile`，`nTile` 固定为 256，`kL1Tile` 固定为 128，`kL0Tile` 固定为 64；小 N 专用 tile 不进入 V1，作为后续扩展。
- 边界块通过 `min(tile, remain)` 处理，不要求 `Batch/M/N/K` 全部整除 tile。

### 5.2 首版性能优先切分

首版按 Ascend950 / Ascend910_95 资源设计：

```text
L0A = 64 KB
L0B = 64 KB
L0C = 256 KB
L1  = 512 KB
```

优先采用：

```text
mTile = 256  // default
nTile = 256
kL1Tile = 128
kL0Tile = 64
l0ABufNum = 2
l0BBufNum = 2
```

默认资源占用：

| Buffer | 计算 | 大小 | 说明 |
| --- | --- | --- | --- |
| L1 A tile | `mTile * kL1Tile * sizeof(bfloat16)` | `256 * 128 * 2 = 64 KB` | L1 中当前 x1 分块 |
| L1 B tile | `kL1Tile * nTile * sizeof(bfloat16)` | `128 * 256 * 2 = 64 KB` | L1 中当前 x2 分块 |
| L0A DB | `2 * mTile * kL0Tile * sizeof(bfloat16)` | `2 * 256 * 64 * 2 = 64 KB` | 每份 32 KB，双缓冲正好占满 L0A |
| L0B DB | `2 * kL0Tile * nTile * sizeof(bfloat16)` | `2 * 64 * 256 * 2 = 64 KB` | 每份 32 KB，双缓冲正好占满 L0B |
| L0C | `mTile * nTile * sizeof(float)` | `256 * 256 * 4 = 256 KB` | 默认 mTile 下正好占满 L0C |

该方案在 L0A/L0B 上开双 buffer，通过 `kL0Tile = 64` 将一个 `kL1Tile = 128` 的 L1 分块拆成两次 L0 ping-pong。L0C 不做物理双 buffer；MMAD、Fixpipe 和下一 tile 复用 L0C 的核内时序由 kernel 与同步详细设计确定，不与 AIV 侧 `accChunk` 的 CrossCore consumed 语义混为一条同步边。`256 x 256` 是首版输出 tile 的资源上界，实际 `mTile` 按 M 方向的均衡切分结果确定。

首版优先在 M 方向做均衡切分，N 方向保持 `nTile = 256`。先根据 `mTile <= 256` 的容量约束得到不可少于的 M block 数，再结合铺核需求确定目标 M block 数；随后从偶数 `mTile` 候选中选择尾块最均衡的方案，避免产生 `256 + 小尾块` 这类负载不均衡切分。

```text
nTile = 256
kL1Tile = 128
kL0Tile = 64
mTileMax = 256
mTileAlign = 2
minMTile = 2

nBlockNum = ceil(N / nTile)
outerParallel = Batch * nBlockNum

minMBlockNum = ceil(M / mTileMax)
targetMBlockNum = max(minMBlockNum, ceil(coreNum / outerParallel))
maxMBlockNum = ceil(M / minMTile)
targetMBlockNum = min(targetMBlockNum, maxMBlockNum)

candidates = {t | minMTile <= t <= mTileMax, t % mTileAlign == 0}
validCandidates = {t | t in candidates, ceil(M / t) >= targetMBlockNum}

# 先最小化超出目标的 block 数，再最小化 full/tail tile 的行数差；
# 若仍相同，选择更大的 mTile，以保持单 tile 的 Cube 计算效率。
mTile = argmin(t in validCandidates, (
  ceil(M / t) - targetMBlockNum,
  t - (M - (ceil(M / t) - 1) * t),
  -t
))
```

`targetMBlockNum` 同时满足容量约束和铺核需求。候选选择首先保证实际 M block 数不少于目标值，然后优先让最后一个 M tile 接近 full tile，最后才偏向更大的 `mTile`。偶数对齐用于保证 full tile 能被两个 AIV 在 M 方向均分；L0A/L0B/L0C 容量由 `mTile <= 256`、`nTile = 256`、`kL0Tile = 64` 约束，不要求 `mTile` 做 64 对齐。候选最多 128 个，host tiling 遍历开销可以忽略。

例如 `M = 300` 时，容量约束给出 `minMBlockNum = ceil(300 / 256) = 2`。当铺核不要求更多 M block 时，均衡策略选择 `mTile = 150`，得到 `150 + 150`，而不是 `256 + 44`。若铺核要求更多 block，则按同一规则选择新的偶数 `mTile`。`mTile` 从 256 降低时，L0A 和 L0C 占用按 M 方向线性下降，不会超过默认 `256 x 256` tile 的资源上限。如果 `mTile = 2` 后仍不足以铺满核，首版只启动 `taskNum` 个有效核，不继续拆分其他维度。

多核 task 只切输出空间：

```text
mBlockNum = ceil(M / mTile)
nBlockNum = ceil(N / nTile)
taskNum   = Batch * mBlockNum * nBlockNum
activeCoreNum = min(coreNum, taskNum)
roundNum = ceil(taskNum / activeCoreNum)
aswWindowLen = largest factor of coreNum not greater than sqrt(coreNum)
```

Kernel 先恢复全局 task：

```text
index = logicalCoreId + roundIdx * activeCoreNum
if index >= taskNum:
  skip before BasicBlock/Sync

tilesPerBatch = mBlockNum * nBlockNum
batchIdx = index / tilesPerBatch
matIndex = index % tilesPerBatch
```

随后采用 BatchMatMulV3 ASW 坐标：

```text
mainWindow = min(aswWindowLen, mBlockNum)
mainRow = mBlockNum / mainWindow - 1
tailWindow = mBlockNum - mainRow * mainWindow
rowIdx = matIndex / (nBlockNum * mainWindow)

if rowIdx < mainRow:
  mIdx = rowIdx * mainWindow + matIndex % mainWindow
  nIdx = (matIndex / mainWindow) % nBlockNum
else:
  rowIdx = mainRow
  tailIndex = matIndex - mainRow * mainWindow * nBlockNum
  mIdx = mainRow * mainWindow + tailIndex % tailWindow
  nIdx = (tailIndex / tailWindow) % nBlockNum

if rowIdx is odd:
  nIdx = nBlockNum - 1 - nIdx
```

Batch 位于 ASW 外层。该走位只改变 `(mIdx,nIdx)` 访问顺序，不改变 task 数和单 task 数学语义。完整 Host/Kernel 契约见 [08_asw_algorithm_implementation.md](./08_asw_algorithm_implementation.md)。

每个 task 独立完成完整 K 维累加：

```text
for kL1Offset in range(0, K, kL1Tile):
  kValidL1 = min(kL1Tile, K - kL1Offset)
  load x1/x2 L1 tile for kValidL1
  for kL0Offset in range(0, kValidL1, kL0Tile):
    l0Buf = (kL0Offset / kL0Tile) % 2
    load L1 -> L0A[l0Buf], L0B[l0Buf]
    acc += L0A[l0Buf] @ L0B[l0Buf]
```

### 5.3 Kernel 侧 tile 语义

本文中的 Cube `M` 指单次 tile 矩阵乘里 A 矩阵和输出 C 矩阵的行数。full tile 的逻辑 Cube M 为 `mTile`，尾块的逻辑有效行数为 `mValid = min(mTile, M - mOffset)`；例如 `M = 300, mTile = 150` 时，两个 tile 的逻辑 Cube M 均为 150。若具体 LoadData/MMAD/Fixpipe 接口要求使用补齐后的物理 `mPhysical`，其对齐粒度、padding 和 tail 搬运方式由 kernel 详细设计确定；overview 不预设该接口级约束。

单个输出 tile 的逻辑为：

```text
for batchBlock in Batch:
  for mBlock in M:
    for nBlock in N:
      acc = 0
      for kBlock in K:
        load x1[batchBlock, mBlock, kBlock]
        load x2[batchBlock, kBlock, nBlock]
        acc += x1_tile @ x2_tile
      load bias[batchBlock, mBlock, nBlock]
      if hasBeta:
        y_tile = alpha * bias_tile + beta * acc
      else:
        y_tile = alpha * bias_tile + acc
      store y_tile
```

## 6. Kernel 执行流程

首版推荐按 cube matmul + fused vector epilogue 的方式实现。AIV 侧只有一个 epilogue 阶段：bias 的搬运可先行，VF 在 `ACC_READY` 后读取 acc，并根据 `beta` 选择 no-beta 或 has-beta epilogue entry，再写回 y。

Kernel 内部 AIV/AIC 滚动时序如下。图中以 `T0` 到 `T3` 四个连续输出 block 为例，`T3` 为最后一个 block：

![MuonBmmScaleAdd Fused VF AIV/AIC Rolling Pipeline](./assets/kernel_aiv_aic_pipeline_fused_vf.svg)

1. **任务分发**
   - 根据 core id 计算当前负责的 `batchBlock/mBlock/nBlock`。
   - 计算 x1/x2/bias/y 的 GM 偏移。

2. **矩阵乘累加**
   - 将 x1 tile、x2 tile 从 GM 搬运到 L1。
   - L1 中每个 `kL1Tile = 128` 分块再按 `kL0Tile = 64` 拆成两个 L0 stage。
   - L0A/L0B 使用双缓冲：一个 stage 参与 MMAD 时，另一个 stage 通过 LoadData 预取下一段 L1 数据。
   - 使用 MMAD 在 L0C 中进行 `K` 维累加。
   - 累加精度优先使用 `float32`。

3. **Epilogue 融合**
   - AIC 完成当前 tile 的 `K` 维累加后，将 matmul 累加结果搬运到 vector 可处理的本地缓冲。
   - AIV 可先搬运 bias tile；VF 计算阶段等待 `acc_tile` 就绪后，单阶段执行 epilogue：`beta` 为空时计算 `alpha * bias_tile + acc_tile`；`beta` 存在时计算 `alpha * bias_tile + beta * acc_tile`。
   - 按输出 dtype 转换并写回 y。

4. **边界处理**
   - 尾块的 `batchValid/mValid/nValid/kValid` 独立传入搬运、MMAD 和写回逻辑。
   - 对无效元素不写回，避免覆盖输出矩阵外区域。

### 6.1 AIV 共同切分

AIV 侧只负责 epilogue，不参与 `x1 @ x2` 的 K 维累加。首版按 `KERNEL_TYPE_MIX_AIC_1_2` 组织，一个 AIC 对应两个 AIV，两个 AIV 按 M 轴切分同一个 `mTile x nTile` 输出 tile：

```text
nTile = 256
aivRowTile = mTile / 2

AIV0: rows [0, min(aivRowTile, mValid))
AIV1: rows [aivRowTile, mValid)
```

full tile 时，每个 AIV 处理 `(mTile / 2) x 256` 的输出子块；默认 `mTile = 256` 时为 `128 x 256`。尾块按有效行数裁剪；即使某个 AIV 的有效行数为 0，也保持同步协议配平。

VF hot loop 内不放运行时分支。首版只区分 `beta == nullptr` 和 `beta != nullptr` 两个 entry；其中 `beta == nullptr` 必须进入 no-beta entry，直接执行 `alpha * bias + acc`，不生成 `beta * acc` 乘法。M/N 尾块由有效长度、mask 或 tail entry 处理。

### 6.2 Fused VF epilogue

fused VF 方案按本 AIV 负责的半个输出 tile 工作。bias 的 MTE2 搬运不依赖 `ACC_READY`，可以先进入 `biasChunk`；`ACC_READY` 只 gate VF 对 acc 的读取和消费。VF 生成 `outChunk` 后即可通知 AIC acc 已消费，随后 MTE3 将 `outChunk` 写回 y：

```text
if beta == nullptr:
  out = alpha * fp32(bias_bf16) + acc_f32
else:
  out = alpha * fp32(bias_bf16) + beta * acc_f32
y = cast_bf16(out)
```

单个 AIV 的流程：

1. 读取本 AIV 负责的 bias 半 tile 分片到 `biasChunk`。
2. 在 VF 读取 acc 前，等待 AIC 通知当前 tile 的 `acc` 就绪。
3. VF 读取 AIC 输出到本 AIV 的 FP32 `acc` 分片。
4. VF 将 BF16 bias 转换为 FP32，并与 `alpha` 相乘。
5. 根据 `epilogueMode` 计算输出：no-beta entry 执行 `out = alpha * bias + acc`；has-beta entry 执行 `out = alpha * bias + beta * acc`。
6. VF 生成 `outChunk` 后，通知 AIC 当前 acc 输出 buffer / Fixpipe 输出路径可以复用。
7. MTE3 将 `outChunk` 写回 `y[batchIdx, mTile, nTile]`。

按当前数据分发口径，AIC/Fixpipe 完成 `mTile x 256` FP32 L0C 后，每个 AIV 会拿到一半输出行，即 `(mTile / 2) x 256` 的 FP32 acc 分片。为保持核内空间排布口径一致，首版按最大 `mTile = 256` 的 AIV 半 tile 分配 `accChunk/biasChunk/outChunk`；当实际 `mTile` 更小时，只使用各 buffer 的前缀区域：

| Buffer | dtype | 大小（单 AIV） | 用途 |
| --- | --- | --- | --- |
| `biasChunk` | bfloat16 | `128 * 256 * 2 = 64 KB` | 本 AIV 对应的半 tile bias 输入，按最大 tile 预留 |
| `accChunk` | float | `128 * 256 * 4 = 128 KB` | 本 AIV 对应的半 tile matmul acc，按最大 tile 预留并放在 AIV 本地空间最前面 |
| `outChunk` | bfloat16 | `128 * 256 * 2 = 64 KB` | 本 AIV 对应的半 tile y 输出暂存，按最大 tile 预留 |

按 Ascend950 AIV 本地空间 `256 KB` 口径估算，首版核内 buffer 分配可以先按如下策略收敛。下表中的 `256 KB` 已包含当前三段 buffer 的对齐后大小：

| 配置 | 空间估算 | 结论 |
| --- | --- | --- |
| 单缓冲 `biasChunk + accChunk + outChunk` | `64 KB + 128 KB + 64 KB = 256 KB` | 正好占满 256 KB，作为当前半 tile 排布口径 |
| `biasChunk/outChunk` 双缓冲，`accChunk` 单缓冲 | `128 KB + 128 KB + 128 KB = 384 KB` | 超出 256 KB，不可行 |

空间排布上，`accChunk` 需要放在最前面，作为 AIC/Fixpipe 输出到 AIV 可读缓冲后的第一段连续 FP32 区域。首版单缓冲布局建议如下：

| Offset 范围 | Buffer | 大小 | 说明 |
| --- | --- | --- | --- |
| `[0 KB, 128 KB)` | `accChunk` | 128 KB | 放在最前，按最大 `128 x 256` FP32 acc 预留 |
| `[128 KB, 192 KB)` | `biasChunk` | 64 KB | 按最大 `128 x 256` BF16 bias 输入预留 |
| `[192 KB, 256 KB)` | `outChunk` | 64 KB | 按最大 `128 x 256` BF16 y 输出暂存预留 |

这里不再额外预留大块空间。当前方案的 mask、参数和 VF 中间值不单独占用大块本地 buffer；若详细实现引入新的本地 tensor，需要重新核算或调整布局。

因此首版在当前默认口径下采用半 tile 单缓冲：`accChunk`、`biasChunk`、`outChunk` 各保留一份，不做双缓冲。AIC 侧固定 `nTile = 256, kL1Tile = 128, kL0Tile = 64`，L0A/L0B 开双缓冲，`mTile` 在不超过 256 的范围内按铺核需求反推；fused VF 只改变实际有效行数，不改变最大 AIV 本地 epilogue buffer 排布。

AIV 内部 pipeline 粗略示意如下。该图按半 tile 单缓冲理解：`accChunk/biasChunk/outChunk` 在同一个 AIV 本地空间内复用，每类 buffer 只保留一份。由于 `biasChunk` 和 `outChunk` 是独立区域，MTE2 的 `Load bias(n+1)` 可以和 MTE3 的 `Store y(n)` 并行；`WAIT ACC_READY` 和 `SET ACC_CONSUMED` 仍围绕 VF 对 acc 的消费粒度，而不是围绕 MTE2/MTE3：

![MuonBmmScaleAdd AIV Inner Pipeline](./assets/kernel_aiv_inner_pipeline.svg)

该方案能在 256 KB AIV 本地空间内闭合，且没有跨 slot 保留中间结果的生命周期问题。主要限制是 `alpha * bias` 必须等 `acc` 就绪后才执行。

### 6.3 AIC/AIV 同步

首版跨核同步使用固定语义 flag，不按 pingpong buffer 或 loop generation 派生 flag。

本节只固化跨核同步语义、方向和 pipe 边界。初始 credit、循环内 Set/Wait 次数、End drain、AIV1 `FLAG_ID_MAX/+16`、tail/empty slice 配平，以及 CrossCore 前后的核内 event，由后续 AIC/AIV 同步详细设计完整定义。

| 同步语义 | 方向 | Producer pipe | Consumer pipe | 含义 |
| --- | --- | --- | --- | --- |
| `ACC_READY` | AIC -> AIV | `PIPE_FIX` | `PIPE_V` | AIC 已将当前 tile 的 FP32 acc 分发到 AIV 可读取的 buffer |
| `ACC_CONSUMED` | AIV -> AIC | `PIPE_V` | `PIPE_FIX` | AIV 的 VF 已消费当前 acc 分片，AIC 可复用 acc 输出 buffer / Fixpipe 输出路径 |

overview 只要求 AIC 在两个 AIV 都消费当前 acc 前不覆盖对应 `accChunk`，并要求尾块或空分片仍进入相同的同步语义。MTE3 写回 `y` 不参与 AIC 侧 acc buffer 复用判定。具体 flag id、wrapper、credit 和 warm-up/steady/flush 时序不在本文展开。

## 7. Buffer 与 Workspace

基础 buffer 规划：

| Buffer | 位置 | 用途 |
| --- | --- | --- |
| x1 L1 tile | L1 | 缓存当前 x1 分块 |
| x2 L1 tile | L1 | 缓存当前 x2 分块 |
| L0A / L0B DB | L0 | MMAD 输入，按 `kL0Tile = 64` 双缓冲 |
| L0C | L0C | `x1 @ x2` 累加结果 |
| bias tile | UB/LCM | epilogue 输入 |
| y tile | UB/LCM | epilogue 输出暂存 |

Workspace 策略：

- MuonBmmScaleAdd Tiling/Kernel 节点自身 workspace 为 0。
- aclnn 固定对 x1/x2/bias 调用三次 `l0op::Contiguous`；是否复用输入、形成实际中间节点以及占用多少 workspace 由 `l0op::Contiguous` 和 executor 决定。
- 公开 aclnn `workspaceSize` 不固定为 0，第一段接口始终返回 `uniqueExecutor->GetWorkspaceSize()`，包含 Contiguous 中间张量和 executor 系统实际需求。
- 若后续引入多阶段 reduce、其他格式转换或外部 MatMul executor 复用，继续按 executor 实际图申请 workspace。

## 8. 特殊系数优化

`alpha` 是必选 `float` 值参数，`beta` 是可选 `float32` aclScalar。首版特殊系数优化只保留 `beta == nullptr` 分支：

| 条件 | 优化 |
| --- | --- |
| `beta == nullptr` | 选择 no-beta epilogue entry，直接计算 `alpha * bias + acc`，消除 `beta * acc` 乘法 |

当 `beta != nullptr` 时统一走 has-beta entry，不再为 `alpha == 0/1` 或 `beta == 0/1` 额外拆分路径。

## 9. 精度与一致性

参考实现：

```python
beta_value = 1.0 if beta is None else beta
y_ref = alpha * bias + beta_value * torch.bmm(x1, x2)
```

精度策略：

- `bfloat16` 输入时，矩阵乘累加使用 `float32`。
- epilogue 中 `bias` 和 `acc` 统一提升到 `float32` 计算。
- 输出为 `bfloat16`，最终一步再 cast。

验收时按 dtype 设置误差阈值：

| dtype | atol | rtol |
| --- | --- | --- |
| bfloat16 | 2e-2 | 2e-2 |

具体阈值需要结合平台 MatMul 精度表现和测试规范最终确认。

## 10. 测试设计

本节只定义 V1 的测试覆盖维度。具体 case 矩阵、golden 实现、精度阈值、同步 UT、tail 组合和性能采集方法由测试详细设计给出。

功能用例覆盖：

1. 小 shape：`M/N/K` 在 1、2、8、16 等范围。
2. 对齐 shape：`M/N/K` 满足常见 cube 对齐。
3. 非对齐 shape：覆盖 M/N/K 尾块。
4. batch shape：覆盖 `Batch = 1, 2, 8, 32` 等场景。
5. 大 shape：覆盖 batch 维和 M/N 维联合多核切分。
6. 系数组合：`alpha = 0, 1, -1, random`；`beta = None, 0, 1, -1, random`。
7. dtype 约束：覆盖 BF16 正常路径和非 BF16 报错路径。
8. 边界值：输入包含 0、负数、较大值。
9. 连续性组合：覆盖 x1/x2/bias 的 8 种连续/非连续组合，验证每种组合都执行三次 Contiguous 调用、数值等价且 workspace 与 executor 一致。
10. 异常用例：rank 不合法、batch 不匹配、K 不匹配、bias/y shape 不匹配、dtype 不支持、空指针、y 非连续。

性能用例覆盖：

- 与 `MatMul + Mul + Mul + Add` 拆分实现对比。
- 统计 GM 读写量、端到端耗时和不同 `M/N/K` 下的收益。

## 11. 后续事项

### 11.1 待确认与扩展方向

1. V2 是否需要支持 `transA/transB`；V1 固定 `transA=false`、`transB=false`。
2. 是否需要支持 batch broadcast 和 `bias` broadcast。
3. 首版目标产品和 kernel 类型。
4. Kernel 显式 stride 支持作为 V2 扩展；V1 由 aclnn 对 x1/x2/bias 无条件调用 Contiguous，内部只接收连续 ND。
5. 小 N 专用 `nTile` 及对应铺核策略作为 V1 之后的性能扩展。

### 11.2 详细设计下沉项

1. Tiling 详细设计：tiling data、ASW 窗口与坐标、具体 LoadData/MMAD/Fixpipe 约束，以及 M/N/K tail 的物理 padding 方案。
2. Kernel 与同步详细设计：buffer 生命周期、核内 event、CrossCore 初始 credit/Set/Wait/End drain、AIV1 flag offset 和空分片协议。
3. 测试详细设计：Host UT、Kernel UT/ST、golden、边界 case 矩阵、精度标准和性能对比方法。
