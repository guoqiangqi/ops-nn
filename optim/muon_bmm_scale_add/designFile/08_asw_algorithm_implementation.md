# MuonBmmScaleAdd ASW 算法实现设计

## 1. 文档定位

本文定义可直接用于 `MuonBmmScaleAdd` V1 的 Adaptive Sliding Window（ASW）调度契约，覆盖 Host Tiling、TilingData、Kernel Controller、Block 坐标恢复、同步计数和测试。

算法主基线来自 `batch_mat_mul_v3`：

- Host：`matmul/batch_mat_mul_v3/op_host/op_tiling/arch35/batch_matmul_v3_asw_tiling.cpp`；
- Kernel Block：`matmul/batch_mat_mul_v3/op_kernel/arch35/batch_mat_mul_v3_asw_block_advanced.h`；
- Kernel 外层循环：`matmul/batch_mat_mul_v3/op_kernel/arch35/batch_mat_mul_v3_asw_kernel_advanced.h`；
- 通用 ASW 窗口长度：`matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_base_tiling_advanced.h::GetAswWindowLen`。

[07_asw_algorithm_reference.md](./07_asw_algorithm_reference.md) 中的量化 ASW 用于补充理解 Host/Kernel 分层、尾轮风险和测试不变式，不再作为 Muon 的主算法模板。

本文是当前算子的 ASW 实现契约。ASW 替换原 task 内的 SWAT 坐标置换，不与 SWAT 同时启用。

## 2. 选择 BatchMatMulV3 的原因

| 维度 | BatchMatMulV3 | DualLevelQuantBatchMatmul | MuonBmmScaleAdd |
| --- | --- | --- | --- |
| 输入 dtype | BF16/FP16 等 | FP4/INT8 量化 | BF16 |
| x1/x2 format | ND/NZ，包含 ND | x1 ND、x2 NZ | ND/ND |
| `transA/transB` | 均可配置 | 当前参考固定 false/true | 固定 false/false |
| Batch | Kernel 原生展开 | 参考 ASW 主要按二维块说明 | 固定等 batch，无 broadcast |
| GM offset | 标准矩阵地址 | 含量化 scale/NZ 地址 | 标准连续 ND 地址 |
| epilogue | Matmul 输出/普通 bias | 量化 scale 与 bias | 自定义 `alpha*bias + beta*acc` |

因此 Muon 直接适配 BatchMatMulV3 的以下部分：

1. Batch 位于 M/N 滑窗外层；
2. `index = logicalCoreId + roundIdx * activeCoreNum`；
3. M 方向窗口内优先、N 方向蛇形的坐标恢复；
4. `index < taskNum` 的尾轮有效性判断；
5. `transA=false/transB=false`、ND/ND 的 GM offset。

以下部分不能直接复制：

- Matmul 高阶/基础 API 对象和 tiling key；
- broadcast batch、向量 bias、split-K、full-load、HF32；
- 非连续 stride 解码；Muon aclnn 已无条件对 x1/x2/bias 调用 `l0op::Contiguous`；
- BatchMatMulV3 的通用 `GetRebalanceBlock()` 代价模型；Muon 的 L0C/Fixpipe/AIV epilogue buffer 约束不同；
- AIC-only Kernel；Muon 使用 MIX AIC 1:2，并由自定义 Cube/Vec/Sync 完成融合后处理。

## 3. V1 固定边界

```text
transA = false
transB = false

x1:   [Batch, M, K], BF16, continuous ND
x2:   [Batch, K, N], BF16, continuous ND
bias: [Batch, M, N], BF16, continuous ND
y:    [Batch, M, N], BF16, continuous ND
```

资源和 tile 约束沿用当前实现：

```text
2 <= mTile <= 256, mTile is even
nTile = 256
kL1Tile = 128
kL0Tile = 64
ASW_WINDOW is derived from platform AIC count
```

V1 ASW 只改变 Batch/M/N task 的执行顺序，不改变：

- K 方向完整累加；
- CubeCompute、VecCompute 和 VF 数学；
- 两个 AIV 按当前 task 的物理 M 窗口分片；
- NO_BETA/HAS_BETA 两个编译期 key；
- Tiling/Kernel 自有 workspace 为 0。

## 4. 总体流程

```text
aclnn
  -> x1/x2/bias 无条件 l0op::Contiguous
  -> MuonBmmScaleAdd Level-0

Host Tiling
  -> 校验 shape/dtype/format/平台资源
  -> 沿用现有算法选择 mTile
  -> 计算 mBlockNum/nBlockNum/taskNum
  -> 计算 activeCoreNum/roundNum/aswWindowLen
  -> 提交 ASW TilingData

Kernel Controller
  -> AIC/AIV 映射为相同 logicalCoreId
  -> for roundIdx in [0, roundNum)
       Block.UpdateTask(roundIdx, logicalCoreId)
       if task invalid: continue
       BasicBlock.ComputeBasicBlock(task, localTaskIndex)
       ++localTaskIndex
  -> BasicBlock.End(localTaskIndex)

Kernel Block
  -> 恢复 global task index 和 batchIdx
  -> 恢复 ASW M/N 坐标
  -> 计算 mValid/nValid 和连续 ND GM offset
```

## 5. TilingData 契约

### 5.1 调度字段

在现有 `MuonBmmScaleAddTilingData` 中，删除：

```text
maxTasksPerCore
swizzleDirect
swizzleCount
```

增加或保留以下调度字段：

```cpp
uint64_t taskNum;          // Batch * mBlockNum * nBlockNum
uint32_t coreNum;          // 平台 AIC 数
uint32_t activeCoreNum;    // min(coreNum, taskNum)
uint32_t roundNum;         // ceil_div(taskNum, activeCoreNum)
uint32_t batchSplit;       // V1 固定 1
uint32_t mBlockNum;
uint32_t nBlockNum;
uint32_t aswWindowLen;     // 平台 coreNum 的不大于 sqrt(coreNum) 的最大因子
uint32_t scheduleReserved; // V1 固定 0，保留用于后续调度扩展
```

其他问题规模、tile、物理对齐、buffer 和 epilogue 字段保持 `03_tiling_implementation.md` 的定义。

### 5.2 字段不变式

```text
taskNum = Batch * mBlockNum * nBlockNum > 0
0 < activeCoreNum <= coreNum
activeCoreNum = min(coreNum, taskNum)
roundNum = ceil_div(taskNum, activeCoreNum) > 0
batchSplit = 1
1 <= aswWindowLen <= coreNum
coreNum % aswWindowLen = 0
scheduleReserved = 0
```

所有乘法使用 checked arithmetic，所有 `uint32_t` 字段在窄化前检查上界。

## 6. Host ASW 算法

### 6.1 基本块

M 方向继续使用当前 `03_tiling_implementation.md` 的候选搜索：

```text
mTile is even
2 <= mTile <= 256
mBlockNum = ceil_div(M, mTile)
```

该搜索已经同时考虑铺核和 M tail 均衡，例如目标块数为 2 时可产生 `M=300 -> 150+150`。ASW 不再重复实现 BatchMatMulV3 的通用 `GetRebalanceBlock()`。

N/K 固定：

```text
nTile = 256
nBlockNum = ceil_div(N, 256)
kL1Tile = 128
kL0Tile = 64
```

当前版本不启用 `mBaseTailSplitCnt/nBaseTailSplitCnt/mTailMain/nTailMain`。M/N 最后一个基本块直接使用 `min(tile, remain)`。

### 6.2 Task 和核数

```text
tilesPerBatch = mBlockNum * nBlockNum
taskNum = Batch * tilesPerBatch
activeCoreNum = min(coreNum, taskNum)
roundNum = ceil_div(taskNum, activeCoreNum)
```

与量化参考 ASW 不同，V1 不在最后一轮把一个原始块再次展开给多个 core。最后一轮不足 `activeCoreNum` 的位置由 Kernel 独立执行 `index < taskNum` 判断，因此不存在“split 因子为 1 时重复前面坐标”的问题。

### 6.3 ASW 窗口长度

完全采用 BatchMatMulV3 的 `GetAswWindowLen()` 规则：

```cpp
uint32_t GetAswWindowLen(uint32_t coreNum)
{
    uint32_t factor = static_cast<uint32_t>(sqrt(coreNum));
    for (; factor >= 1; --factor) {
        if (coreNum % factor == 0) {
            return factor;
        }
    }
    return 1;
}
```

实现不能依赖无符号 `factor >= 1` 后继续递减；实际代码应使用不会下溢的循环写法。典型结果：

| AIC 数 | `aswWindowLen` |
| ---: | ---: |
| 32 | 4 |
| 24 | 4 |
| 20 | 4 |
| 16 | 4 |
| 8 | 2 |
| 1 | 1 |

### 6.4 Host 主流程伪代码

```cpp
bool BuildAswTiling()
{
    CHECK(ChooseMTile());

    mBlockNum = CeilDiv(M, mTile);
    nBlockNum = CeilDiv(N, N_TILE);
    CHECK(CheckedMul(mBlockNum, nBlockNum, tilesPerBatch));
    CHECK(CheckedMul(Batch, tilesPerBatch, taskNum));

    activeCoreNum = Min(coreNum, taskNum);
    CHECK(activeCoreNum > 0);
    roundNum = CeilDiv(taskNum, activeCoreNum);
    aswWindowLen = GetAswWindowLen(coreNum);
    scheduleReserved = 0;

    CHECK(ValidateAswFields());
    return true;
}
```

## 7. Kernel 坐标恢复

### 7.1 Logical core

MIX AIC 1:2 下必须先归一 block index：

```cpp
uint64_t logicalCoreId = GetBlockIdx();
if ASCEND_IS_AIV {
    logicalCoreId /= AscendC::GetTaskRation();
}
```

AIC、AIV0、AIV1 对同一 logical core 必须获得相同的 `logicalCoreId`、`roundIdx`、valid 和 task 坐标。

### 7.2 全局 task index

```text
index = logicalCoreId + roundIdx * activeCoreNum
valid = index < taskNum
```

必须先判断 valid，再解码 Batch/M/N。该判断独立于任何 tail/split 参数。

```text
tilesPerBatch = mBlockNum * nBlockNum
batchIdx = index / tilesPerBatch
matIndex = index % tilesPerBatch
```

### 7.3 M 窗口

沿用 BatchMatMulV3 的窗口定义：

```text
mainWindow = min(aswWindowLen, mBlockNum)
mainRow = mBlockNum / mainWindow - 1
tailWindow = mBlockNum - mainRow * mainWindow
```

因为 `1 <= mainWindow <= mBlockNum`，所以 `mainRow` 不会下溢，且：

```text
mainRow * mainWindow + tailWindow = mBlockNum
mainWindow <= tailWindow < 2 * mainWindow  // mBlockNum >= mainWindow
```

### 7.4 坐标公式

```text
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

该公式在每个 batch 内形成双射。Batch 位于 ASW 外层，不参与蛇形反转。

### 7.5 有效尺寸

```text
mOffset = mIdx * mTile
nOffset = nIdx * nTile
mValid = min(mTile, M - mOffset)
nValid = min(nTile, N - nOffset)
```

M/N 物理 padding 继续由 Cube/Vec 层按现有对齐字段处理。ASW 只生成逻辑有效矩形。

## 8. 连续 ND GM Offset

当前固定 `transA=false`、`transB=false`：

```text
x1Base = (batchIdx * M + mOffset) * K
x2Base = batchIdx * K * N + nOffset
biasBase = (batchIdx * M + mOffset) * N + nOffset
yBase = biasBase

for kOffset:
  x1 = x1Base + kOffset
  x2 = x2Base + kOffset * N
```

与 BatchMatMulV3 不同，Muon 的 bias 是 `[Batch,M,N]`，不是 `[N]` 或 `[Batch,N]`，因此 bias offset 必须与 y offset 相同，不能复制其仅按 N 偏移的写法。

所有 GM offset 使用 `uint64_t` checked multiply/add；Kernel 不接收被 Host 截断的值。

## 9. Controller 与同步

### 9.1 Controller 循环

```cpp
uint32_t localTaskIndex = 0;
for (uint32_t roundIdx = 0; roundIdx < tiling.roundNum; ++roundIdx) {
    if (!block_.UpdateTask(roundIdx, logicalCoreId)) {
        continue;
    }
    basicBlock_.ComputeBasicBlock(block_.GetTask(), localTaskIndex);
    ++localTaskIndex;
}
basicBlock_.End(localTaskIndex);
```

`UpdateTask()` 返回 false 时，AIC/AIV 三个角色都必须在进入 BasicBlock 和 Sync 前跳过。不同 logical core 的 `localTaskIndex` 可能相差 1，这是合法的；同一 logical core 的三个角色必须完全一致。

### 9.2 同步计数

对一个 logical core 的有效 task 数 T：

```text
if logicalCoreId >= taskNum:
    T = 0
else:
    T = ceil_div(taskNum - logicalCoreId, activeCoreNum)
```

由于 V1 的 `blockDim=activeCoreNum<=taskNum`，正常启动的 logical core 均有至少一个有效 task；保留 `T=0` 分支用于防御错误 blockDim 或后续调度扩展。各 core 的 T 只可能相差 1。

`06_kernel_sync_implementation.md` 的 ready/consumed 计数仍成立：每个有效 task 各一次 Set/Wait，最后由 `End(T)` drain。尾轮 invalid 位置不产生任何同步事件。

有效 task 内某个 AIV 的 M 分片为空时，仍按原协议执行 ready/consumed；“task invalid”和“有效 task 的 AIV 子分片为空”不能混为一类。

## 10. 分层落点

| 文件 | ASW 职责 |
| --- | --- |
| `muon_bmm_scale_add_tiling.cpp` | mTile、task/core/round、aswWindowLen |
| `muon_bmm_scale_add_tiling_def.h` | ASW TilingData 字段 |
| `muon_bmm_scale_add_basic_block_controller.h` | round 循环、valid task 计数、End drain |
| `muon_bmm_scale_add_block.h` | Batch/ASW 坐标、tail、GM offset |
| `muon_bmm_scale_add_basic_block.h` | 单个有效 task 的 AIC/AIV 编排 |
| `muon_bmm_scale_add_cube_compute*.h` | 不解码 ASW，只消费 task |
| `muon_bmm_scale_add_vec_compute.h` / `vf.h` | 不解码 ASW，只消费 task/AIV 分片 |
| `muon_bmm_scale_add_sync.h` | 不感知 ASW 坐标，只使用 localTaskIndex/count |

ASW 坐标公式只能出现在 Block 和 Host/Kernel 共享模型测试中，不能在 Cube/Vec/VF 重复实现。

## 11. 与原 SWAT 设计的替换关系

ASW 启用后：

```text
删除 swizzleDirect/swizzleCount
删除 ChooseSwizzle()/SWAT decode
保留 mTile 选择
保留 taskNum/activeCoreNum
新增 roundNum/aswWindowLen/scheduleReserved
Controller 从 taskId 步进循环改为 roundIdx 循环
Block 从 SWAT(innerIdx) 改为 ASW(matIndex)
```

Tiling key 不增加 ASW 位。V1 只有 ASW 一套调度，NO_BETA/HAS_BETA 仍是唯一 key 差异。

## 12. 逐轮逐 Kernel 推导用例

### 12.1 阅读口径

一次 launch 只下发一份 `MuonBmmScaleAddTilingData`。同一次 launch 内所有 round、AIC 和 AIV 读取的 raw TilingData 完全相同，不存在“每轮重新下发 TilingData”。每轮每个 logical kernel 变化的是 Block 派生出的 `MuonBmmScaleAddTask`：

```text
taskId/batchIdx/mIdx/nIdx
mOffset/nOffset/mValid/nValid
x1Base/x2Base/biasBase/yBase
localTaskIndex
```

下文 `K0`、`K1` 等表示 logical kernel group：

```text
Kx = {AIC_x, AIV_x_0, AIV_x_1}
```

同组 AIC、AIV0、AIV1 的 `taskId/batchIdx/mIdx/nIdx` 完全相同。AIV 再根据 task 的 `mValid` 派生本地行分片：

```text
splitRow = mTile / 2
AIV0: rowOffset=0,        rowValid=min(splitRow, mValid)
AIV1: rowOffset=splitRow, rowValid=max(0, mValid-splitRow)
```

各用例公共 TilingData 字段固定为：

```text
batchSplit=1
nTile=256
kL1Tile=128
kL0Tile=64
l0ABufNum=2
l0BBufNum=2
epilogueBufNum=1
scheduleReserved=0
hasBeta=0
epilogueMode=0
alpha=1.0
beta=1.0  // NO_BETA 路径占位值
```

`cubeMAlign/cubeNAlign/cubeKAlign/fixpipeMAlign/fixpipeNAlign` 使用 Phase 0 最终确认的平台常量，对 ASW 坐标没有影响，因此不在用例中虚构具体数值。

表中的 GM base 都是元素 offset，不是字节 offset，并且均对应 `kOffset=0`：

```text
x1Base = (batchIdx*M + mOffset)*K
x2Base = batchIdx*K*N + nOffset
biasBase = yBase = (batchIdx*M + mOffset)*N + nOffset
```

实际 K 循环使用 `x1=x1Base+kOffset`、`x2=x2Base+kOffset*N`。表中 `local0/local1` 表示该 logical core 的 `localTaskIndex=0/1`。

各用例代码块同时列出三类值：`batch/m/n/k` 到 `aswWindowLen` 是序列化 TilingData；`blockDim` 由 Host 写入 launch context；`mainWindow/mainRow/tailWindow` 由 Kernel 根据 TilingData 派生，不写入 TilingData。

### 12.2 用例一：单 task、blockDim 收缩和 AIV1 空分片

输入：

```text
x1=[1,1,64]
x2=[1,64,128]
bias/y=[1,1,128]
coreNum=8
```

Host 按当前 mTile 搜索和 ASW 规则得到：

```text
batch=1, m=1, n=128, k=64
mTile=2, nTile=256, kL1Tile=128, kL0Tile=64
mBlockNum=1, nBlockNum=1, taskNum=1
coreNum=8, activeCoreNum=1, blockDim=1, roundNum=1
aswWindowLen=2, mainWindow=1, mainRow=0, tailWindow=1
```

`aswWindowLen` 由平台 `coreNum=8` 得到 2，不因 `activeCoreNum=1` 改成 1。只启动 K0，K1..K7 不属于本次 launch，不能把它们记成 invalid round。

| round | kernel | index / local | `(b,mIdx,nIdx)` | `(mOffset,nOffset)` | `mValid x nValid` | `(x1Base,x2Base,bias/yBase)` |
| ---: | --- | --- | --- | --- | --- | --- |
| 0 | K0 | `0 / local0` | `(0,0,0)` | `(0,0)` | `1 x 128` | `(0,0,0)` |

AIV 分片：

| 角色 | rowOffset | rowValid | 行区间 | 同步 |
| --- | ---: | ---: | --- | --- |
| AIV0 | 0 | 1 | `[0,1)` | 1 次 ready/consumed |
| AIV1 | 1 | 0 | 空 | 仍执行 1 次 ready/consumed |

K0 的 `T=1`。K 方向只有 `(kOffset=0,kValid=64)`，既是唯一 L1 分块，也是唯一 L0 分块。

### 12.3 用例二：两轮、N/K tail 和尾轮 invalid kernel

输入：

```text
x1=[1,300,130]
x2=[1,130,600]
bias/y=[1,300,600]
coreNum=4
```

Host TilingData：

```text
batch=1, m=300, n=600, k=130
mTile=150, nTile=256, kL1Tile=128, kL0Tile=64
mBlockNum=2, nBlockNum=3, taskNum=6
coreNum=4, activeCoreNum=4, blockDim=4, roundNum=2
aswWindowLen=2, mainWindow=2, mainRow=0, tailWindow=2
```

逐轮结果：

| round | kernel | index / local | `(b,mIdx,nIdx)` | `(mOffset,nOffset)` | `mValid x nValid` | `(x1Base,x2Base,bias/yBase)` |
| ---: | --- | --- | --- | --- | --- | --- |
| 0 | K0 | `0 / local0` | `(0,0,0)` | `(0,0)` | `150 x 256` | `(0,0,0)` |
| 0 | K1 | `1 / local0` | `(0,1,0)` | `(150,0)` | `150 x 256` | `(19500,0,90000)` |
| 0 | K2 | `2 / local0` | `(0,0,1)` | `(0,256)` | `150 x 256` | `(0,256,256)` |
| 0 | K3 | `3 / local0` | `(0,1,1)` | `(150,256)` | `150 x 256` | `(19500,256,90256)` |
| 1 | K0 | `4 / local1` | `(0,0,2)` | `(0,512)` | `150 x 88` | `(0,512,512)` |
| 1 | K1 | `5 / local1` | `(0,1,2)` | `(150,512)` | `150 x 88` | `(19500,512,90512)` |
| 1 | K2 | `6 / invalid` | - | - | - | 不进入 Block decode/BasicBlock/Sync |
| 1 | K3 | `7 / invalid` | - | - | - | 不进入 Block decode/BasicBlock/Sync |

每核有效 task 数和同步次数：

```text
K0:T=2, K1:T=2, K2:T=1, K3:T=1
```

`mTile=150`，所以 `splitRow=75`，每个有效 task 的 AIV0/AIV1 均处理 75 行。N tail task 的两个 AIV 分别处理 `75 x 88`，不会产生空分片。

K 分块为：

| 层级 | kOffset | kValid |
| --- | ---: | ---: |
| L1 | 0 | 128 |
| L0 | 0 | 64 |
| L0 | 64 | 64 |
| L1 | 128 | 2 |
| L0 | 128 | 2 |

例如 round 1 的 K1 在最后 K tail 上访问：

```text
x1 = 19500 + 128
x2 = 512 + 128*600
```

### 12.4 用例三：ASW 主窗口、尾窗口和 N 蛇形反转

输入：

```text
x1=[1,1100,64]
x2=[1,64,600]
bias/y=[1,1100,600]
coreNum=32
```

Host TilingData：

```text
batch=1, m=1100, n=600, k=64
mTile=100, nTile=256, kL1Tile=128, kL0Tile=64
mBlockNum=11, nBlockNum=3, taskNum=33
coreNum=32, activeCoreNum=32, blockDim=32, roundNum=2
aswWindowLen=4, mainWindow=4, mainRow=1, tailWindow=7
```

![MuonBmmScaleAdd ASW 用例三逐轮 Kernel 映射](./assets/asw_case3_round_kernel_mapping.svg)

图中 K0..K31 表示 32 个 logical kernel group，每组包含一个 AIC 和两个 AIV，即实际启动 32 个 AIC 和 64 个 AIV。蓝色/绿色分别表示 round 0/1；round 1 只有 K0 的 `index=32` 有效，K1..K31 的 `index=33..63` 在 valid 判断处过滤。

`coreNum=32` 参与 mTile 搜索：`targetMBlockNum=max(ceil_div(1100,256),ceil_div(32,3))=11`，因此不能继续使用 8 核用例的 `mTile=220`。当前得到 `mTile=100`。`mIdx=0..3` 属于偶数主窗口，N 正向；`mIdx=4..10` 属于奇数尾窗口，N 反向。逐轮结果如下：

| round | kernel | index / local | `(b,mIdx,nIdx)` | `(mOffset,nOffset)` | `mValid x nValid` | `(x1Base,x2Base,bias/yBase)` |
| ---: | --- | --- | --- | --- | --- | --- |
| 0 | K0 | `0 / local0` | `(0,0,0)` | `(0,0)` | `100 x 256` | `(0,0,0)` |
| 0 | K1 | `1 / local0` | `(0,1,0)` | `(100,0)` | `100 x 256` | `(6400,0,60000)` |
| 0 | K2 | `2 / local0` | `(0,2,0)` | `(200,0)` | `100 x 256` | `(12800,0,120000)` |
| 0 | K3 | `3 / local0` | `(0,3,0)` | `(300,0)` | `100 x 256` | `(19200,0,180000)` |
| 0 | K4 | `4 / local0` | `(0,0,1)` | `(0,256)` | `100 x 256` | `(0,256,256)` |
| 0 | K5 | `5 / local0` | `(0,1,1)` | `(100,256)` | `100 x 256` | `(6400,256,60256)` |
| 0 | K6 | `6 / local0` | `(0,2,1)` | `(200,256)` | `100 x 256` | `(12800,256,120256)` |
| 0 | K7 | `7 / local0` | `(0,3,1)` | `(300,256)` | `100 x 256` | `(19200,256,180256)` |
| 0 | K8 | `8 / local0` | `(0,0,2)` | `(0,512)` | `100 x 88` | `(0,512,512)` |
| 0 | K9 | `9 / local0` | `(0,1,2)` | `(100,512)` | `100 x 88` | `(6400,512,60512)` |
| 0 | K10 | `10 / local0` | `(0,2,2)` | `(200,512)` | `100 x 88` | `(12800,512,120512)` |
| 0 | K11 | `11 / local0` | `(0,3,2)` | `(300,512)` | `100 x 88` | `(19200,512,180512)` |
| 0 | K12 | `12 / local0` | `(0,4,2)` | `(400,512)` | `100 x 88` | `(25600,512,240512)` |
| 0 | K13 | `13 / local0` | `(0,5,2)` | `(500,512)` | `100 x 88` | `(32000,512,300512)` |
| 0 | K14 | `14 / local0` | `(0,6,2)` | `(600,512)` | `100 x 88` | `(38400,512,360512)` |
| 0 | K15 | `15 / local0` | `(0,7,2)` | `(700,512)` | `100 x 88` | `(44800,512,420512)` |
| 0 | K16 | `16 / local0` | `(0,8,2)` | `(800,512)` | `100 x 88` | `(51200,512,480512)` |
| 0 | K17 | `17 / local0` | `(0,9,2)` | `(900,512)` | `100 x 88` | `(57600,512,540512)` |
| 0 | K18 | `18 / local0` | `(0,10,2)` | `(1000,512)` | `100 x 88` | `(64000,512,600512)` |
| 0 | K19 | `19 / local0` | `(0,4,1)` | `(400,256)` | `100 x 256` | `(25600,256,240256)` |
| 0 | K20 | `20 / local0` | `(0,5,1)` | `(500,256)` | `100 x 256` | `(32000,256,300256)` |
| 0 | K21 | `21 / local0` | `(0,6,1)` | `(600,256)` | `100 x 256` | `(38400,256,360256)` |
| 0 | K22 | `22 / local0` | `(0,7,1)` | `(700,256)` | `100 x 256` | `(44800,256,420256)` |
| 0 | K23 | `23 / local0` | `(0,8,1)` | `(800,256)` | `100 x 256` | `(51200,256,480256)` |
| 0 | K24 | `24 / local0` | `(0,9,1)` | `(900,256)` | `100 x 256` | `(57600,256,540256)` |
| 0 | K25 | `25 / local0` | `(0,10,1)` | `(1000,256)` | `100 x 256` | `(64000,256,600256)` |
| 0 | K26 | `26 / local0` | `(0,4,0)` | `(400,0)` | `100 x 256` | `(25600,0,240000)` |
| 0 | K27 | `27 / local0` | `(0,5,0)` | `(500,0)` | `100 x 256` | `(32000,0,300000)` |
| 0 | K28 | `28 / local0` | `(0,6,0)` | `(600,0)` | `100 x 256` | `(38400,0,360000)` |
| 0 | K29 | `29 / local0` | `(0,7,0)` | `(700,0)` | `100 x 256` | `(44800,0,420000)` |
| 0 | K30 | `30 / local0` | `(0,8,0)` | `(800,0)` | `100 x 256` | `(51200,0,480000)` |
| 0 | K31 | `31 / local0` | `(0,9,0)` | `(900,0)` | `100 x 256` | `(57600,0,540000)` |
| 1 | K0 | `32 / local1` | `(0,10,0)` | `(1000,0)` | `100 x 256` | `(64000,0,600000)` |
| 1 | K1..K31 | `33..63 / invalid` | - | - | - | 全部在坐标解码和 BasicBlock/Sync 前跳过 |

从 index 12 开始可见尾窗口的 N 顺序为 `2 -> 1 -> 0`。每个 full M tile 的 `splitRow=50`，AIV0/AIV1 各处理 50 行。每核有效 task 数为：

```text
K0:T=2
K1..K31:T=1
```

K 方向为单个 `(kOffset=0,kValid=64)` 分块。

### 12.5 用例四：Batch 外层展开及 Batch GM stride

输入：

```text
x1=[2,300,64]
x2=[2,64,512]
bias/y=[2,300,512]
coreNum=4
```

Host TilingData：

```text
batch=2, m=300, n=512, k=64
mTile=150, nTile=256, kL1Tile=128, kL0Tile=64
mBlockNum=2, nBlockNum=2, taskNum=8
coreNum=4, activeCoreNum=4, blockDim=4, roundNum=2
aswWindowLen=2, mainWindow=2, mainRow=0, tailWindow=2
```

每个 batch 有 4 个 task，因此 round 0 恰好处理 batch 0，round 1 恰好处理 batch 1：

| round | kernel | index / local | `(b,mIdx,nIdx)` | `(mOffset,nOffset)` | `mValid x nValid` | `(x1Base,x2Base,bias/yBase)` |
| ---: | --- | --- | --- | --- | --- | --- |
| 0 | K0 | `0 / local0` | `(0,0,0)` | `(0,0)` | `150 x 256` | `(0,0,0)` |
| 0 | K1 | `1 / local0` | `(0,1,0)` | `(150,0)` | `150 x 256` | `(9600,0,76800)` |
| 0 | K2 | `2 / local0` | `(0,0,1)` | `(0,256)` | `150 x 256` | `(0,256,256)` |
| 0 | K3 | `3 / local0` | `(0,1,1)` | `(150,256)` | `150 x 256` | `(9600,256,77056)` |
| 1 | K0 | `4 / local1` | `(1,0,0)` | `(0,0)` | `150 x 256` | `(19200,32768,153600)` |
| 1 | K1 | `5 / local1` | `(1,1,0)` | `(150,0)` | `150 x 256` | `(28800,32768,230400)` |
| 1 | K2 | `6 / local1` | `(1,0,1)` | `(0,256)` | `150 x 256` | `(19200,33024,153856)` |
| 1 | K3 | `7 / local1` | `(1,1,1)` | `(150,256)` | `150 x 256` | `(28800,33024,230656)` |

三个 Batch stride 分别为：

```text
x1BatchStride = M*K = 19200
x2BatchStride = K*N = 32768
biasYBatchStride = M*N = 153600
```

四个 logical core 都有 `T=2`，每轮均进入 BasicBlock/Sync。`splitRow=75`，AIV0/AIV1 每个 task 各处理 `75 x 256`。

### 12.6 用例五：M/N 均为 5012 的大尺寸 ASW

固定使用真实 32 个 AIC，K 延续前例取 64：

```text
x1=[1,5012,64]
x2=[1,64,5012]
bias/y=[1,5012,5012]
coreNum=32
```

Host TilingData 和 Kernel 派生参数：

```text
batch=1, m=5012, n=5012, k=64
mTile=252, nTile=256, kL1Tile=128, kL0Tile=64
mBlockNum=20, nBlockNum=20, taskNum=400
coreNum=32, activeCoreNum=32, blockDim=32, roundNum=13
aswWindowLen=4, mainWindow=4, mainRow=4, tailWindow=4
```

![MuonBmmScaleAdd M/N=5012 大尺寸 ASW 映射](./assets/asw_large_shape_5012_mapping.svg)

该图为 13 个 20×20 M/N 矩阵快照，每个快照对应一个 `roundIdx`。红圈表示该轮 32 个 AIC 实际执行的 task，圈内数字是 `taskId`；矩阵行列分别是 `mIdx/nIdx`。round 0..11 各圈出 32 个 task，round 12 只圈出 K0..K15 对应的 task 384..399，K16..K31 invalid。

当前 mTile 搜索过程为：

```text
nBlockNum = ceil_div(5012,256) = 20
minMBlockNum = ceil_div(5012,256) = 20
targetMBlockNum = max(20, ceil_div(32,20)) = 20
mTile = 252
mBlockNum = ceil_div(5012,252) = 20
```

M 方向正好形成 5 个 ASW 窗口，每个窗口 4 个 M block：

| ASW 窗口 | M blocks | N 方向 | task 范围 |
| --- | --- | --- | --- |
| W0 | m0..m3 | n0 -> n19 | 0..79 |
| W1 | m4..m7 | n19 -> n0 | 80..159 |
| W2 | m8..m11 | n0 -> n19 | 160..239 |
| W3 | m12..m15 | n19 -> n0 | 240..319 |
| W4 | m16..m19 | n0 -> n19 | 320..399 |

本例 `mBlockNum=20` 能被 `mainWindow=4` 整除，因此 `tailWindow=4` 与主窗口同宽；这里的 tail 只表示最后一个窗口 W4，并不表示它一定更小。

每轮仍使用：

```text
index = logicalCoreId + roundIdx*32
```

| round | index/task 范围 | 有效 logical kernels | 所在窗口 |
| ---: | --- | --- | --- |
| 0 | 0..31 | K0..K31 | W0 |
| 1 | 32..63 | K0..K31 | W0 |
| 2 | 64..95 | K0..K31 | W0/W1 |
| 3 | 96..127 | K0..K31 | W1 |
| 4 | 128..159 | K0..K31 | W1 |
| 5 | 160..191 | K0..K31 | W2 |
| 6 | 192..223 | K0..K31 | W2 |
| 7 | 224..255 | K0..K31 | W2/W3 |
| 8 | 256..287 | K0..K31 | W3 |
| 9 | 288..319 | K0..K31 | W3 |
| 10 | 320..351 | K0..K31 | W4 |
| 11 | 352..383 | K0..K31 | W4 |
| 12 | 384..399 | K0..K15 | W4；K16..K31 invalid |

边界 shape：

```text
普通 tile:       252 x 256
N tail (n19):    252 x 148
M tail (m19):    224 x 256
M/N 联合 tail:   224 x 148
```

full M tile 的 `splitRow=126`，两个 AIV 各处理 126 行；m19 的 `mValid=224`，AIV0 处理 126 行，AIV1 处理 98 行。每核有效 task 数为：

```text
K0..K15:  T=13
K16..K31: T=12
```

最后一个 task 的派生参数为：

```text
taskId=399, roundIdx=12, logicalCoreId=15
(mIdx,nIdx)=(19,19)
(mOffset,nOffset)=(4788,4864)
(mValid,nValid)=(224,148)
(x1Base,x2Base,bias/yBase)=(306432,4864,24002320)
```

## 13. 不变式

1. `taskNum == Batch*mBlockNum*nBlockNum`；
2. 每个 `index in [0,taskNum)` 恰好由一个 `(roundIdx,logicalCoreId)` 生成；
3. 所有 `index >= taskNum` 在坐标解码和同步前被过滤；
4. 每个 batch 内的 `(mIdx,nIdx)` 是完整双射；
5. `mOffset+mValid<=M`、`nOffset+nValid<=N`；
6. 所有有效输出矩形不重叠且并集为 `[Batch,M,N]`；
7. 同一 logical core 的 AIC/AIV0/AIV1 valid、task 和 T 完全一致；
8. Cube/Vec/VF 不重复解码 ASW；
9. K 循环覆盖 `[0,K)` 且 padding 为 0；
10. bias/y offset 相同，x2 使用非转置 ND 的 `kOffset*N+nOffset`。

## 14. 测试设计

### 14.1 Host UT

- `coreNum=1/8/16/20/24/32` 的 `aswWindowLen`；
- `taskNum <,=,>` coreNum；
- `taskNum % activeCoreNum = 0/1/(activeCoreNum-1)`；
- Batch=1/2/8/32；
- M/N/K 对齐、单独 tail 和联合 tail；
- checked multiply、窄化和 raw data 8 B 对齐；
- Tiling key 只由 `hasBeta` 选择。

### 14.2 Host/Kernel 共享坐标模型

穷举小规模：

```text
Batch in [1,3]
mBlockNum in [1,12]
nBlockNum in [1,12]
coreNum in [1,32]
```

收集所有 valid task，断言：

```text
count == Batch*mBlockNum*nBlockNum
all indices unique
all (batch,mIdx,nIdx) unique
coordinates in range
no missing coordinate
```

固定回归 `taskNum=52,coreNum=32`，防止量化参考实现的最后一轮重复问题进入 Muon。

### 14.3 Kernel UT/ST

- AIC/AIV0/AIV1 的 valid 序列和 localTaskIndex 一致；
- logical core 的 T 为 floor/ceil 两种情况；
- invalid 尾轮 core 不进入 BasicBlock/Sync；
- 有效 task 的 AIV 空分片仍完成同步；
- Batch GM offset、bias/y offset 和 x2 非转置 offset；
- guard/canary 验证 M/N/K 联合 tail；
- 多 stream、重复执行和同步超时检测。

## 15. 暂不进入 V1 的优化

以下能力必须独立验证后再加入，不能混入首版 ASW：

- 最后一轮把单个原始 tile 再拆给多个 logical core；
- `mBaseTailSplitCnt/nBaseTailSplitCnt` 边缘重分配；
- BatchMatMulV3 的带宽/算力浮点代价模型；
- AL1/BL1 full-load；
- split-K、Stream-K；
- broadcast batch/bias；
- Kernel view stride。

若后续增加尾轮跨核展开，必须新增显式 expanded-task 字段，并继续把 `index < taskNum` 判断与 split 因子解耦。

## 16. 完成标准

- TilingData 已删除 SWAT 字段并增加 `roundNum/aswWindowLen/scheduleReserved`；
- Host 和 Block 使用本文同一套公式；
- Batch、双非转置和连续 ND 地址闭合；
- `taskNum=52,coreNum=32` 无重复坐标；
- AIC/AIV task 数和同步 Set/Wait 配平；
- Cube/Vec/VF 不包含调度公式；
- 所有共享模型、Tiling UT、Kernel UT/ST 通过；
- 性能至少不低于原线性 task 顺序，并记录 L2 命中率和端到端耗时。
