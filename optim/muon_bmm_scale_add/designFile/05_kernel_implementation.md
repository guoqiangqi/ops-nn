# MuonBmmScaleAdd Kernel 主体详细设计

## 1. 文档目的

本文定义 `MuonBmmScaleAdd` V1 的 Kernel 计算主体，包括 MIX 1:2 入口、控制层、基本块层、AIC CubeCompute、AIV VecCompute/VF、buffer、tail 和精度策略。

代码分层参考 `dual_level_quant_batch_matmul` 的实际组织方式：入口只构造 Controller；Controller 管理 core、round/task 和 Block 坐标；BasicBlock 管理单个任务的完整生命周期；CubeCompute 与 VecCompute 分别封装 AIC/AIV 数据通路；Tools/VF 只保留纯参数或纯计算逻辑。本算子额外保留独立 Sync 层，使 BasicBlock 只调用同步语义接口，裸 CrossCore 原语不进入计算层。

上游契约：

- [01_operator_overview.md](./01_operator_overview.md)：功能和资源上界；
- [03_tiling_implementation.md](./03_tiling_implementation.md)：TilingData、key、task 和 ASW；
- [08_asw_algorithm_implementation.md](./08_asw_algorithm_implementation.md)：Host/Kernel ASW 共享公式和不变式；
- [04_aclnn_implementation.md](./04_aclnn_implementation.md)：输入、属性和输出契约。

同步契约由 [06_kernel_sync_implementation.md](./06_kernel_sync_implementation.md) 单独定义。本文只调用 `muon_bmm_scale_add_sync.h` 暴露的语义接口，禁止直接出现 CrossCore flag ID、sync mode 或裸 Set/Wait。

## 2. 文件划分

```text
op_kernel/
├── muon_bmm_scale_add.cpp
└── arch35/
    ├── muon_bmm_scale_add_tiling_data.h
    ├── muon_bmm_scale_add_tiling_key.h
    ├── muon_bmm_scale_add_block.h
    ├── muon_bmm_scale_add_basic_block_controller.h
    ├── muon_bmm_scale_add_basic_block.h
    ├── muon_bmm_scale_add_cube_compute.h
    ├── muon_bmm_scale_add_cube_compute_tools.h
    ├── muon_bmm_scale_add_vec_compute.h
    ├── muon_bmm_scale_add_vf.h
    └── muon_bmm_scale_add_sync.h
```

| 文件 | 唯一职责 |
| --- | --- |
| `muon_bmm_scale_add.cpp` | Kernel entry、tiling/key 读取、模板实例化 |
| `muon_bmm_scale_add_tiling_data.h` | Host/Kernel 共享结构 |
| `muon_bmm_scale_add_tiling_key.h` | `HAS_BETA=0/1` 模板组合 |
| `muon_bmm_scale_add_block.h` | logical core、task/ASW 坐标、tail 和 GM offset 状态 |
| `muon_bmm_scale_add_basic_block_controller.h` | core 初始化、ASW round 和 BasicBlock 驱动 |
| `muon_bmm_scale_add_basic_block.h` | 单 task 生命周期、AIC/AIV 分支和 Cube/Vec/Sync 编排 |
| `muon_bmm_scale_add_cube_compute.h` | AIC GM/L1/L0 数据通路、MMAD、Fixpipe 和核内 event |
| `muon_bmm_scale_add_cube_compute_tools.h` | Cube 参数结构和无状态搬运/MMAD/Fixpipe helper |
| `muon_bmm_scale_add_vec_compute.h` | AIV GM/UB 数据通路、bias 搬运、VF 调用、写回和核内 event |
| `muon_bmm_scale_add_vf.h` | `HAS_BETA` 编译期融合表达式和纯 VF 计算 |
| `muon_bmm_scale_add_sync.h` | 同步语义封装，具体见同步文档 |

只有 `muon_bmm_scale_add_sync.h` 可以 include 或调用裸 CrossCore 同步 API。BasicBlock include Sync 并调用语义接口，其余计算文件不得依赖 CrossCore 实现细节。

## 3. 编译期实例

V1 只有两个 Kernel 实例：

```text
NO_BETA  -> MuonBmmScaleAddBasicBlockController<false>
HAS_BETA -> MuonBmmScaleAddBasicBlockController<true>
```

两者共享相同的 Controller、Block、BasicBlock、CubeCompute 和同步协议，只在 AIV VF 表达式上不同：

```cpp
template <bool HAS_BETA>
class MuonBmmScaleAddBasicBlockController;

template <bool HAS_BETA>
class MuonBmmScaleAddBasicBlock;

template <bool HAS_BETA>
class MuonBmmScaleAddVecCompute;
```

禁止为 alpha=0/1 或非空 beta=0/1 增加 key。`HAS_BETA=false` 的编译产物不得加载 beta，也不得生成 `beta * acc`。

## 4. Kernel Entry

入口负责的工作仅包括：

1. 读取 `MuonBmmScaleAddTilingData`；
2. 按 tiling key 取得 `HAS_BETA` 编译期值；
3. 构造 BasicBlockController 对象；
4. 调用 `Init` 和 `Process`。

伪代码：

```cpp
template <bool HAS_BETA>
__aicore__ inline void RunMuonBmmScaleAdd(
    GM_ADDR x1,
    GM_ADDR x2,
    GM_ADDR bias,
    GM_ADDR y,
    GM_ADDR workspace,
    const MuonBmmScaleAddTilingData &tiling)
{
    MuonBmmScaleAddBasicBlockController<HAS_BETA> controller;
    controller.Init(x1, x2, bias, y, workspace, tiling);
    controller.Process();
}
```

V1 不读取 workspace 数据；保留 entry 参数只为符合框架 Kernel ABI。禁止将 workspace 作为未记录的 acc 中转区。

入口不解码 task、不持有 LocalTensor、不执行 AIC/AIV 分支，也不调用同步接口。

## 5. TilingData 消费

Kernel 使用以下字段：

```text
batch/m/n/k
taskNum/coreNum/activeCoreNum/roundNum/batchSplit
mBlockNum/nBlockNum
mTile/nTile/kL1Tile/kL0Tile
cubeMAlign/cubeNAlign/cubeKAlign
fixpipeMAlign/fixpipeNAlign
l0ABufNum/l0BBufNum/epilogueBufNum
aswWindowLen/scheduleReserved
hasBeta/epilogueMode/alpha/beta
```

初始化时执行轻量防御性断言：

- `activeCoreNum > 0` 且不大于 coreNum；
- `taskNum > 0`；
- `batchSplit == 1`；
- `nTile/kL1Tile/kL0Tile == 256/128/64`；
- `l0ABufNum/l0BBufNum == 2`；
- `epilogueBufNum == 1`；
- `hasBeta/epilogueMode` 与模板参数一致；
- `roundNum == ceil_div(taskNum, activeCoreNum)`；
- `aswWindowLen > 0`、`coreNum % aswWindowLen == 0`、`scheduleReserved == 0`。

Host Tiling 是主要校验者；Kernel 防御性断言用于尽早暴露 Host/Kernel 结构或 key 不一致，不替代 Host 错误处理。

## 6. 控制层与 Block 层

### 6.1 分层边界

```text
Kernel Entry
  -> MuonBmmScaleAddBasicBlockController
       -> MuonBmmScaleAddBlock
       -> MuonBmmScaleAddBasicBlock
            -> MuonBmmScaleAddCubeCompute   (AIC)
            -> MuonBmmScaleAddVecCompute    (AIV)
            -> MuonBmmScaleAddSync          (semantic sync only)

MuonBmmScaleAddCubeCompute
  -> muon_bmm_scale_add_cube_compute_tools.h

MuonBmmScaleAddVecCompute
  -> muon_bmm_scale_add_vf.h
```

参考文件与本算子落点如下：

| `dual_level_quant_batch_matmul` 参考文件 | 实际职责 | `MuonBmmScaleAdd` 落点 |
| --- | --- | --- |
| `dual_level_quant_batch_matmul.cpp` | 初始化运行环境并构造 Controller | `muon_bmm_scale_add.cpp` |
| `dual_level_quant_batch_matmul_basic_block_controller.h` | 持有 Block/BasicBlock，管理 core 与外层 round | `muon_bmm_scale_add_basic_block_controller.h` |
| `dual_level_quant_batch_matmul_block.h` | 更新块坐标、shape 和 GM offset | `muon_bmm_scale_add_block.h` |
| `dual_level_quant_batch_matmul_basic_block.h` | 编排单块内循环及 AIC/AIV 分支 | `muon_bmm_scale_add_basic_block.h` |
| `dual_level_quant_batch_matmul_cube_compute.h` / `dual_level_quant_batch_matmul_cube_compute_tools.h` | AIC 数据通路与 Cube helper | `muon_bmm_scale_add_cube_compute.h` / `muon_bmm_scale_add_cube_compute_tools.h` |
| `dual_level_quant_batch_matmul_vec_compute.h` / `dual_level_quant_batch_matmul_vf.h` | AIV 数据通路与纯 VF 计算 | `muon_bmm_scale_add_vec_compute.h` / `muon_bmm_scale_add_vf.h` |

参考 BasicBlock 中的 CrossCore Wait/Set 不直接照搬；本算子由 `MuonBmmScaleAddSync` 封装为 ready/consumed 语义接口，BasicBlock 仅保留调用时序。

各层边界与参考算子保持一致：

- Controller 只管全局调度和执行顺序；
- Block 只管可更新的 task 坐标、shape 和 offset；
- BasicBlock 只管一个 task 的生命周期和 AIC/AIV 编排；
- CubeCompute/VecCompute 各自拥有本核的 tensor、queue/event 和数据通路；
- CubeComputeTools/VF 不拥有 task 循环、GM 对象或 CrossCore 状态；
- Sync 是裸 CrossCore 原语的唯一所有者。

### 6.2 BasicBlockController

```cpp
template <bool HAS_BETA>
class MuonBmmScaleAddBasicBlockController {
public:
    __aicore__ void Init(
        GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR y,
        GM_ADDR workspace, const MuonBmmScaleAddTilingData &tiling);
    __aicore__ void Process();

private:
    MuonBmmScaleAddBlock block_;
    MuonBmmScaleAddBasicBlock<HAS_BETA> basicBlock_;
};
```

Controller 的职责是：

1. 解析当前 AIC/AIV 角色并建立统一 logical core 坐标；
2. 初始化 `block_` 并判断 logical core 是否 active；
3. inactive logical core 在 `basicBlock_`/Sync 初始化和 task 循环前返回；
4. active logical core 初始化 `basicBlock_`；
5. 按 logical core 遍历 ASW round，只对 Block 返回的有效 task 调用 BasicBlock；
6. 统一执行 BasicBlock end/drain。

Controller 不直接调用 GM/L1/L0/UB 搬运、MMAD、VF、Fixpipe 或裸 CrossCore 原语。

### 6.3 Block

`MuonBmmScaleAddBlock` 是参考算子 `BaseBlock` 的对应层，只保存和更新调度状态：

```cpp
class MuonBmmScaleAddBlock {
public:
    __aicore__ void Init(
        const MuonBmmScaleAddTilingData &tiling,
        const LogicalCoreInfo &coreInfo);
    __aicore__ bool IsActive() const;
    __aicore__ bool UpdateTask(uint32_t roundIdx);
    __aicore__ const MuonBmmScaleAddTask &GetTask() const;

private:
    const MuonBmmScaleAddTilingData *tiling_;
    LogicalCoreInfo coreInfo_;
    MuonBmmScaleAddTask task_;
};
```

`UpdateTask()` 使用 `coreInfo_.logicalCoreId + roundIdx*activeCoreNum` 生成 taskId，先执行 `taskId<taskNum` 判定，再完成 ASW 坐标、tail 和 GM offset 计算。返回 false 时不执行数据搬运、不进入 BasicBlock/Sync；Block 不持有 LocalTensor，也不调用 Sync。

### 6.4 Logical Core

一个 logical core 由一个 AIC 和两个 AIV 组成。`GetLogicalCoreId()` 与 `GetAivIndex()` 的准确 block/sub-block 映射必须通过 Phase 0 微型 Kernel 验证。

业务代码只使用：

```cpp
struct LogicalCoreInfo {
    uint32_t logicalCoreId;
    uint32_t aivIndex; // AIC 路径不使用；AIV 路径为 0/1
};
```

不允许在 BasicBlock、CubeCompute、VecCompute 或 Sync 中重复推导 block index。

### 6.5 ASW Round

```text
for roundIdx in [0, roundNum):
  taskId = logicalCoreId + roundIdx * activeCoreNum
  valid = taskId < taskNum
```

同一 logical core 的 AIC、AIV0、AIV1 必须得到完全相同的 round、valid、taskId 序列和 task 数 T。invalid round 不进入 BasicBlock；有效 task 的空 AIV 分片仍保留对应 task。

Controller 的核心循环为：

```cpp
uint32_t localTaskIndex = 0;
for (uint32_t roundIdx = 0; roundIdx < tiling.roundNum; ++roundIdx) {
    if (!block_.UpdateTask(roundIdx)) {
        continue;
    }
    basicBlock_.ComputeBasicBlock(block_.GetTask(), localTaskIndex);
    ++localTaskIndex;
}
basicBlock_.End(localTaskIndex);
```

Controller 不能因某个 AIV 的 `rowValid==0` 跳过 task；该空分片仍由 BasicBlock 完成 ready/consumed 握手。

### 6.6 Task 坐标

```cpp
struct MuonBmmScaleAddTask {
    uint64_t taskId;
    uint64_t batchIdx;
    uint32_t mIdx;
    uint32_t nIdx;
    uint64_t mOffset;
    uint64_t nOffset;
    uint32_t mValid;
    uint32_t nValid;
};
```

解码：

```text
tilesPerBatch = mBlockNum * nBlockNum
batchIdx = taskId / tilesPerBatch
innerIdx = taskId % tilesPerBatch
(mIdx, nIdx) = ASW(innerIdx, mBlockNum, nBlockNum, aswWindowLen)

mOffset = mIdx * mTile
nOffset = nIdx * nTile
mValid = min(mTile, M - mOffset)
nValid = min(nTile, N - nOffset)
```

ASW 公式必须与 `03_tiling_implementation.md` 第 12 章及 `08_asw_algorithm_implementation.md` 完全一致。Block UT 对小规模 Batch/block/core 组合验证坐标双射，并固定覆盖 `taskNum=52,coreNum=32` 的尾轮 invalid core。

### 6.7 GM Offset

V1 固定 `transA=false`、`transB=false`，且内部只接收连续 ND。元素 offset 固定为：

```text
x1 = (batchIdx * M + mOffset) * K + kOffset
x2 = (batchIdx * K + kOffset) * N + nOffset
bias/y = (batchIdx * M + mOffset) * N + nOffset
```

所有乘加必须使用已由 Host 验证不会溢出的宽类型。Kernel 不接受被截断的 32 位 GM offset。

上述连续公式是 V1 的固定内部契约：aclnn 不判断 x1/x2/bias 的连续性，判空后无条件对三者调用 `l0op::Contiguous`；y 必须连续。Level-0、TilingData 和 Kernel 不携带或解码 view stride，Block 无条件使用上述连续 ND 偏移。绕过 aclnn 的直接调用者必须在进入 MuonBmmScaleAdd 前满足同一连续性契约。

## 7. Buffer 设计

下图按一个 logical core 展示 AIC L1、L0A/L0B 双缓冲与两个 AIV 本地空间的容量划分和数据流。L1 按平台 512 KiB 预算，L0A/L0B 各按 64 KiB 预算；每个 AIV 按当前设计的 256 KiB 可见本地空间预算。图中的 “UB / AIV local space” 是布局口径，实际物理资源名称及可查询容量仍须由 Phase 0 验证。

![MuonBmmScaleAdd L1 L0A L0B and UB memory partition](./assets/kernel_l1_ub_memory_partition.svg)

### 7.1 AIC

最大逻辑 tile 为 `256 x 256`：

| Buffer | 数量 | 最大大小 | 说明 |
| --- | ---: | ---: | --- |
| x1 L1 | 1 | 64 KiB | `256*128*2` |
| x2 L1 | 1 | 64 KiB | `128*256*2` |
| L0A | 2 | 合计 64 KiB | 每份 `256*64*2` |
| L0B | 2 | 合计 64 KiB | 每份 `64*256*2` |
| L0C | 1 | 256 KiB | `256*256*4`，FP32 |

L0A/L0B 以 `kL0Tile=64` ping-pong。L0C 不做双缓冲；Fixpipe 完成当前 L0C 读取后才允许下一个 task 覆盖 L0C。

### 7.2 单个 AIV

```text
[0 KiB,   128 KiB): accChunk  FP32
[128 KiB, 192 KiB): biasChunk BF16
[192 KiB, 256 KiB): outChunk  BF16
```

每个 buffer 只有一份：

| Buffer | 最大元素数 | 大小 | 生命周期结束点 |
| --- | ---: | ---: | --- |
| accChunk | `128*256` | 128 KiB | VF 完成最后一次 acc 读取 |
| biasChunk | `128*256` | 64 KiB | VF 完成最后一次 bias 读取 |
| outChunk | `128*256` | 64 KiB | MTE3 写回完成 |

任何新增 LocalTensor 都必须说明是否占用实际本地大块空间。若总量超过平台可用空间，必须回修方案，不能靠地址重叠规避生命周期冲突。

## 8. 物理尺寸与 Tail

### 8.1 尺寸对象

```cpp
struct TileShape {
    uint32_t mValid;
    uint32_t nValid;
    uint32_t kValid;
    uint32_t mPhysical;
    uint32_t nPhysical;
    uint32_t kPhysical;
};
```

逻辑有效尺寸控制 GM 访问和写回；物理尺寸只控制 L1/L0/MMAD/Fixpipe。物理对齐值由 Phase 0 验证后通过 TilingData 提供。

### 8.2 Padding 原则

- x1 的 M/K 无效区补 0；
- x2 的 K/N 无效区补 0；
- K padding 必须为 0，不能参与有效累加；
- M/N 无效区可以参与物理 MMAD，但不得写回 GM；
- 若搬运 API 不能完整补零，先清零物理目标，再搬有效矩形；
- 不能从 GM 读取逻辑范围外数据作为 dummy；
- M/N/K 可以同时为 tail。

### 8.3 AIV 分片

```text
splitRow = mTile / 2

AIV0:
  rowStart = 0
  rowValid = min(splitRow, mValid)

AIV1:
  rowStart = splitRow
  rowValid = max(0, mValid - splitRow)
```

`mTile` 始终为偶数；M=1 时 `mTile=2`，AIV0 处理 1 行，AIV1 是空分片。AIV1 空分片不搬数据、不执行 VF、不写回，但必须参与同步协议。

Fixpipe 必须按两个逻辑 M 窗口分别输出。`mTile=150` 时窗口为 `[0,75)` 与 `[75,150)`；不能把补齐后的整个物理 M 直接二分。

若某个 AIV 的 rowValid=0，AIC 可以跳过该分片的实际 Fixpipe 写入，但仍必须通过同步抽象发布 ready；该 AIV 随后执行空分片 consumed 握手。

## 9. AIC CubeCompute 与 CubeComputeTools

### 9.1 CubeCompute 类接口

```cpp
class MuonBmmScaleAddCubeCompute {
public:
    __aicore__ void Init(
        GM_ADDR x1, GM_ADDR x2,
        const MuonBmmScaleAddTilingData &tiling);
    __aicore__ void CopyGmToL1(
        const MuonBmmScaleAddTask &task, uint32_t kL1Offset);
    __aicore__ void ComputeKTile(
        const MuonBmmScaleAddTask &task, uint32_t kL1Offset);
    __aicore__ void FixpipeToAiv(const MuonBmmScaleAddTask &task);
    __aicore__ void End();
};
```

CubeCompute 持有 AIC 路径的 GM/L1/L0 tensor 和核内 event 状态。它不管理 ASW round、logical core 坐标或 CrossCore 同步；K 维循环由 BasicBlock 编排，CubeCompute 执行具体搬运和计算。

### 9.2 CubeComputeTools

`muon_bmm_scale_add_cube_compute_tools.h` 定义无状态的参数结构与 inline helper，例如：

```cpp
struct MuonBmmScaleAddL1TileParams;
struct MuonBmmScaleAddL0ComputeParams;
struct MuonBmmScaleAddFixpipeParams;

__aicore__ inline void LoadL1ToL0A(...);
__aicore__ inline void LoadL1ToL0B(...);
__aicore__ inline void MmadCompute(...);
__aicore__ inline void FixL0CToAiv(...);
```

Tools 只将已解码的参数转换为硬件 API 调用，不保存 GM 地址、task 计数或 event 所有权。这一层对应参考算子的 `cube_compute_tools.h`。

### 9.3 K 循环

BasicBlock 对每个 AIC task 执行：

```text
clear/init L0C for current output tile

for kL1Offset in range(0, K, 128):
  kValidL1 = min(128, K - kL1Offset)
  CubeCompute.CopyGmToL1(task, kL1Offset)
  CubeCompute.ComputeKTile(task, kL1Offset)

  for each 64-wide L0 stage in ComputeKTile:
    load padded L1 -> L0A[stage]/L0B[stage]
    MMAD into FP32 L0C
```

第一个 MMAD stage 初始化 L0C，后续 stage 累加。不能因 K tail 提前退出而遗漏必要的 L0 buffer event 配平。

### 9.4 L0 Ping-pong

L0A 和 L0B 各分为 ping/pong 两份，但调度时不是四个独立 buffer，而是两个成对 stage：

```text
stage 0 = L0A ping + L0B ping
stage 1 = L0A pong + L0B pong
stage   = l0BufIdx & 1
```

同一次 MMAD 必须读取同一 stage 的 A/B；不允许 L0A 使用 ping 而 L0B 使用 pong。两者均由 MTE1 从 L1 搬入，且 MMAD 同时消费两者，因此采用一个共享的 `MTE1_M` ready event 和两个按 stage 区分的 `M_MTE1` free event：

| Event | 方向 | 数量 | 语义 |
| --- | --- | ---: | --- |
| `MTE1_M` | MTE1 -> M | 1 | L0A/L0B 两次 LoadData 均完成，M pipeline 可以读取当前 stage |
| `M_MTE1[0]` | M -> MTE1 | 1 | stage 0 的 MMAD 读取完成，MTE1 可以覆盖 ping |
| `M_MTE1[1]` | M -> MTE1 | 1 | stage 1 的 MMAD 读取完成，MTE1 可以覆盖 pong |

该结构对应参考算子 `dual_level_quant_batch_matmul_cube_compute.h` 的 Init、LaunchMatmul 和 EndSync 三段协议。本算子复用事件方向和生命周期，不照搬其 event ID；所有 ID 仍需结合当前 CubeCompute 的完整事件集合重新分配。

下图展示前三个 K stage。K0 的 MMAD 读取 ping 时，MTE1 可以并行写入 pong；K1 的 MMAD 读取 pong 时，已经释放的 ping 可以被 K2 复用。

![MuonBmmScaleAdd L0A/L0B ping-pong 同步示意图](./assets/kernel_l0ab_pingpong_sync.svg)

#### 9.4.1 初始化

首次 LoadData 之前，两个 stage 都是可写状态。`CubeCompute::Init()` 在该对象的同步生命周期开始时执行一次，并为两个 stage 各发放一个 `M_MTE1` free token；否则第一次 `WaitFlag` 会永久等待：

```cpp
for (uint32_t stage = 0; stage < L0AB_BUFFER_NUM; ++stage) {
    SetFlag<HardEvent::M_MTE1>(EVENT_M_MTE1_BASE_ID + stage);
}
```

#### 9.4.2 单个 K stage

事件归 CubeCompute 所有。`CubeComputeTools` 只执行 Load/MMAD API，不持有 event ID 或 `l0BufIdx`：

```cpp
uint32_t stage = l0BufIdx_ & 1;
LocalTensor<bfloat16_t> aL0 = aL0_[stage * A_STAGE_ELEMENT_NUM];
LocalTensor<bfloat16_t> bL0 = bL0_[stage * B_STAGE_ELEMENT_NUM];

// 等待 M pipeline 归还当前 stage，防止覆盖仍在参与 MMAD 的 A/B。
WaitFlag<HardEvent::M_MTE1>(EVENT_M_MTE1_BASE_ID + stage);

LoadL1ToL0A(aL0, ...);
LoadL1ToL0B(bL0, ...);

// 该 flag 位于两次 LoadData 之后，因此同时表示 A/B 已就绪。
SetFlag<HardEvent::MTE1_M>(EVENT_MTE1_M_ID);
WaitFlag<HardEvent::MTE1_M>(EVENT_MTE1_M_ID);

MmadCompute(cL0_, aL0, bL0, ...);

// 该 flag 排在 M pipeline 的 MMAD 之后，表示 A/B 已经不再被读取。
SetFlag<HardEvent::M_MTE1>(EVENT_M_MTE1_BASE_ID + stage);
++l0BufIdx_;
```

`SetFlag<M_MTE1>` 不需要等待 Fixpipe：Fixpipe 读取的是 L0C，不再访问 L0A/L0B。单 buffer L0C 在 MMAD、Fixpipe 和下一 task 覆盖之间还需要一组独立的逻辑依赖，不能复用 L0A/L0B 的 event 表达；它最终由 HardEvent、unitFlag 还是 API 自带顺序保证，必须在 Phase 0 单独验证。

#### 9.4.3 结束 drain

全部 task 完成后，`CubeCompute::End()` 执行一次并消费两个 stage 的最终 free token。它既等待最后仍在 M pipeline 中的 MMAD，也配平可能从未被实际 K stage 使用的初始化 token：

```cpp
for (uint32_t stage = 0; stage < L0AB_BUFFER_NUM; ++stage) {
    WaitFlag<HardEvent::M_MTE1>(EVENT_M_MTE1_BASE_ID + stage);
}
```

`l0BufIdx_` 可以跨 `ComputeKTile()` 连续递增；若要重置，必须先 drain 全部 stage，再重新执行初始化，禁止在 event 仍存活时直接置 0。

#### 9.4.4 Tail 与分支约束

- K tail 通过补 0 形成合法物理 L0 stage，仍执行完整的 `wait free -> load -> ready -> MMAD -> set free` 协议；
- 一旦执行 `WaitFlag<M_MTE1>` 消费了 free token，禁止通过 `continue`、`return` 或空分片分支绕过对应的 `SetFlag<M_MTE1>`；
- A/B 的 LoadData 必须都位于 `SetFlag<MTE1_M>` 之前；只完成一侧搬运就发布 ready 会使 MMAD 读取未就绪数据；
- 每个 `SetFlag<MTE1_M>` 都必须由 M pipeline 的对应 `WaitFlag<MTE1_M>` 消费，分支不得拆开这对 ready 操作；
- `MTE1_M` 可以在每轮配对 `SetFlag/WaitFlag` 后复用同一个 event ID，`M_MTE1` 必须为 ping/pong 使用不同 ID；
- 具体 event ID 需要在 Phase 0 与 CubeCompute 内的 GM->L1、L0C->Fixpipe 等事件统一查重并通过编译验证，禁止散落未封装的裸 event 管理代码。

### 9.5 Fixpipe

K 累加完成后：

1. BasicBlock 通过 Sync 确认上一 task 的 accChunk 已消费；
2. CubeCompute 计算 AIV0/AIV1 的逻辑源窗口和物理参数；
3. CubeCompute 将非空 FP32 acc 分片输出到对应 AIV 的 accChunk offset 0，空分片显式 no-op；
4. CubeCompute 保证所有非空 Fixpipe 写入完成；
5. BasicBlock 通过 Sync 发布当前 task 的 acc ready。

Fixpipe 窗口、stride 和目标寻址必须由 `mTile=150`、N tail 和空分片微型用例验证。CubeCompute 内不出现 Sync 调用。

当前方案的 L0C 是单 buffer，必须在 Phase 0 闭环“最后一次 MMAD 完成后 Fixpipe 才可读取、Fixpipe 完成读取后下一 task 才可覆盖”这两个方向的依赖。参考算子的 L0C 三缓冲加 `unitFlag` 方案不能直接作为本算子单 buffer 的同步证明；实现前需要确认可用 HardEvent、MMAD/Fixpipe `unitFlag` 语义或 API 隐式顺序，并据此补齐 CubeCompute 的 Init/Run/End 配平。

## 10. AIV VecCompute 与 VF

### 10.1 VecCompute 类接口

```cpp
template <bool HAS_BETA>
class MuonBmmScaleAddVecCompute {
public:
    __aicore__ void Init(
        GM_ADDR bias, GM_ADDR y,
        const MuonBmmScaleAddTilingData &tiling,
        uint32_t aivIndex);
    __aicore__ void LoadBias(const MuonBmmScaleAddTask &task);
    __aicore__ void Compute(const MuonBmmScaleAddTask &task);
    __aicore__ void Store(const MuonBmmScaleAddTask &task);
    __aicore__ void End();
};
```

VecCompute 持有 AIV 路径的 GM/UB tensor 以及 MTE2/V/MTE3 核内 event 状态，调用 VF 完成数学计算。它不管理 ASW round 或 CrossCore flag。

### 10.2 VF 边界与表达式

`muon_bmm_scale_add_vf.h` 只定义纯 VF 计算：

```cpp
template <bool HAS_BETA>
__simd_vf__ inline void MuonBmmScaleAddVF(...)
{
    if constexpr (HAS_BETA) {
        outF32 = alpha * ToFloat(biasBf16) + beta * accF32;
    } else {
        outF32 = alpha * ToFloat(biasBf16) + accF32;
    }
    outBf16 = CastBf16(outF32);
}
```

VF 不持有 GM 地址、LocalTensor 生命周期、event 或 Sync 对象。要求：

- bias 和 acc 在 FP32 中融合；
- BF16 cast 是最后一步；
- `HAS_BETA=false` 不读取 tiling.beta；
- VF hot loop 不读取 hasBeta/epilogueMode；
- tail 使用有效元素数或 mask；
- 不为 alpha/beta 特殊数值增加运行时分支。

### 10.3 AIV Task 流水

单个 task：

1. BasicBlock 调用 VecCompute，在 rowValid>0 时将 bias 有效矩形搬入 biasChunk；
2. BasicBlock 等待 Sync 通知 acc ready；
3. rowValid>0 时，VecCompute 调用 VF 读取 accChunk/biasChunk 并生成 outChunk；
4. VF 完成最后一次 acc 读取后，BasicBlock 通知 acc consumed；
5. rowValid>0 时，VecCompute 将 `rowValid*nValid` 写回 GM；
6. 空分片只执行第 2、4 步。

bias 的 MTE2 不依赖 acc ready，可以提前执行。outChunk 与 biasChunk 独立，因此上一 task 的 MTE3 可与下一 task 的 bias MTE2 重叠；复用 biasChunk 前必须保证上一 task VF 已完成读取。

## 11. BasicBlock 生命周期编排

### 11.1 类接口与所有权

```cpp
template <bool HAS_BETA>
class MuonBmmScaleAddBasicBlock {
public:
    __aicore__ void Init(
        GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR y,
        const MuonBmmScaleAddTilingData &tiling,
        const LogicalCoreInfo &coreInfo);
    __aicore__ void ComputeBasicBlock(
        const MuonBmmScaleAddTask &task,
        uint32_t localTaskIndex);
    __aicore__ void End(uint32_t localTaskCount);

private:
    __aicore__ void ComputeAicBasicBlock(
        const MuonBmmScaleAddTask &task,
        uint32_t localTaskIndex);
    __aicore__ void ComputeAivBasicBlock(
        const MuonBmmScaleAddTask &task);

    MuonBmmScaleAddCubeCompute cubeCompute_;
    MuonBmmScaleAddVecCompute<HAS_BETA> vecCompute_;
    MuonBmmScaleAddSync sync_;
};
```

BasicBlock 是 CubeCompute、VecCompute 和 Sync 的唯一编排点。`Init()` 按编译角色只初始化当前核需要的计算对象和 Sync 角色；`ComputeBasicBlock()` 不解码 taskId，只消费 Block 产生的完整 task 参数，再按编译角色进入 `ComputeAicBasicBlock()` 或 `ComputeAivBasicBlock()`。

### 11.2 AIC 路径

```cpp
for (uint32_t kL1Offset = 0; kL1Offset < tiling.k; kL1Offset += tiling.kL1Tile) {
    cubeCompute_.CopyGmToL1(task, kL1Offset);
    cubeCompute_.ComputeKTile(task, kL1Offset);
}

sync_.AicWaitAccWritableBeforeFixpipe(localTaskIndex);
cubeCompute_.FixpipeToAiv(task);
sync_.AicPublishAccReady();
```

第一个 task 的 `AicWaitAccWritableBeforeFixpipe(0)` 是语义 no-op。将等待放在 Fixpipe 前而非 Cube 计算前，可以允许 AIC 计算当前 L0C 时 AIV 消费上一 task 的 accChunk。

### 11.3 AIV 路径

```cpp
vecCompute_.LoadBias(task);
sync_.AivWaitAccReady();
vecCompute_.Compute(task);
sync_.AivPublishAccConsumed();
vecCompute_.Store(task);
```

BasicBlock 不关心同步接口内部的 flag、mode、pipe 或 AIV1 offset。空分片时 VecCompute 的搬运/计算/写回方法为 no-op，但两个 Sync 调用必须保留。

### 11.4 End 与编译分支

```text
AIC End: sync.AicDrainLastAcc(localTaskCount) -> cubeCompute.End()
AIV End: vecCompute.End()
```

```text
AIC 编译分支：Block + BasicBlock(CubeCompute + Sync)
AIV 编译分支：Block + BasicBlock(VecCompute + Sync)
```

具体 `__DAV_*_CUBE__`、`__DAV_*_VEC__` 宏和 block/sub-block API 以目标 arch35 编译环境为准。Phase 0 前不能假定其他架构宏。

## 12. 核内 Event 边界

CubeCompute/VecCompute 只管理同一核内数据通路依赖：

- CubeCompute：GM->L1、L1->L0 stage 复用、L0A/L0B->MMAD、MMAD->Fixpipe；
- VecCompute：MTE2 bias->VF、VF->MTE3 out；
- CubeComputeTools/VF：不拥有 event 状态。

AIC/AIV 之间的可见性、ready/consumed 和 end drain 全部属于 Sync。BasicBlock 只调用 Sync 语义接口，任何裸 CrossCore 原语都不得出现在 BasicBlock、CubeCompute 或 VecCompute 内。

## 13. 精度

```text
BF16 x1/x2
  -> FP32 MMAD accumulate
BF16 bias -> FP32
FP32 fused epilogue
  -> final BF16 cast
```

初始验收阈值：

```text
atol = 2e-2
rtol = 2e-2
```

NaN/Inf 单独验证传播行为。不得通过中途 BF16 截断规避本地空间或指令实现问题。

## 14. 测试设计

### 14.1 Controller/Block UT

- taskNum 小于/等于/大于 activeCoreNum；
- taskNum 不能整除 activeCoreNum；
- inactive logical core 在 BasicBlock/Sync 初始化前退出；
- AIC、AIV0、AIV1 得到一致的 task 序列和 localTaskIndex；
- Batch 与 M/N blocks 联合展开；
- `aswWindowLen=1/2/4`、主窗口和尾窗口；
- 正向/反向 N 蛇形；
- `taskNum=52,coreNum=32` 的尾轮 invalid 过滤；
- 每个 task 坐标恰好出现一次；
- 连续 offset 和 checked 上界。

### 14.2 CubeCompute/CubeComputeTools UT

- K 为 1/63/64/65/127/128/129/255/256/257；
- M/N/K 单独 tail 和联合 tail；
- CubeComputeTools 参数结构正确映射到 Load/MMAD/Fixpipe API；
- 第一个 stage 初始化、后续 stage 累加；
- padding 区为 0；
- mTile=150 两个 Fixpipe 窗口；
- AIV1 空分片的 Fixpipe 行为；
- L0A/L0B ping-pong 无提前覆盖。

### 14.3 VecCompute/VF UT

- NO_BETA/HAS_BETA 数值正确；
- no-beta 编译产物无 beta load/multiply；
- VF 不访问 GM、不管理 event/Sync；
- alpha/beta 为 0/1/-1/random/NaN/Inf/-0；
- M/N tail mask；
- AIV0/AIV1 行区间无重叠、无遗漏；
- guard/canary 验证本地和 GM 不越界。

### 14.4 BasicBlock 集成 UT

- AIC 路径的 K 循环、wait-before-Fixpipe、ready 顺序；
- AIV 路径的 bias prefetch、wait、VF、consumed、store 顺序；
- 空 AIV 分片仍执行 wait/consumed；
- T=0/1/多 task 时 End/drain 行为；
- BasicBlock 中不出现裸 CrossCore 原语。

### 14.5 Kernel ST

- Batch=1/2/8/32；
- M/N/K 常见对齐点前后值；
- M=149/150/151、299/300/301；
- N/K=511/512/513；
- taskNum 不均分和单 core 多 task；
- 多 stream、重复执行和压力运行；
- 与 FP32 torch.bmm golden 比较后 cast BF16。

同步死锁、flag 配平和空分片协议的专项用例由同步文档定义。

## 15. Phase 0 阻塞项

以下结论未闭合前不得完成对应代码：

1. MIX AIC 1:2 block/sub-block 到 logical core 的映射；
2. Cube/Fixpipe 的物理 M/N/K 对齐；
3. `mTile=150` 的两个逻辑 Fixpipe 窗口；
4. L0C 到两个 AIV accChunk 的目标寻址；
5. AIV 可用本地空间和 accChunk offset 0 约束；
6. aclnn 的 x1/x2/bias Contiguous 路径、y 连续校验和内部连续 ND 契约；
7. 目标产品上的 BF16 MMAD 和最终 cast 行为；
8. Kernel 编译分支宏及 tiling key 宏签名。

## 16. 完成标准

- Kernel 文件职责与第 2 章一致；
- 两个 key 仅在 VecCompute/VF 的 `HAS_BETA` 模板上不同；
- Entry -> Controller -> Block/BasicBlock -> CubeCompute/VecCompute 分层清晰；
- task/ASW/offset 只在 Block 中实现，单 task 编排只在 BasicBlock 中实现；
- task/ASW/offset 与 Host Tiling 完全一致；
- AIC 使用 FP32 完整 K 累加；
- AIV 只处理各自逻辑 M 分片；
- M/N/K tail 无越界且 padding 不污染结果；
- buffer 大小和生命周期在目标平台闭合；
- no-beta 编译产物无 beta 乘法；
- 只有 Sync 文件存在裸 CrossCore flag、sync mode 或 AIV1 flag offset；
- Controller/Block、BasicBlock、CubeCompute/Tools、VecCompute/VF UT 和 Kernel ST 全部通过。
