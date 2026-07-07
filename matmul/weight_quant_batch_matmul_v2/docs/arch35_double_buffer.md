# arch35 双缓冲（Double Buffer）详细介绍

> 本文档详细介绍 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台，子型号 `__DAV_310R6__` 即 Ascend 910-55 / 310R6）上对 **双缓冲（Double Buffer，又称 ping-pong 缓冲）** 机制的全层级使用方式，包括双缓冲基本原理、四层缓冲（L0 / L1 / UB / 跨核）的双缓冲策略、各 Tiling 路径下的缓冲数决策、HardEvent 与跨核 flag 同步机制、缓冲数枚举与容量校验、按位与索引优化、AIV 三管道流水时序、端到端双缓冲数据流，以及性能调优要点。
>
> 双缓冲是贯穿本算子所有矢量化反量化路径（RegBase / BasicBlock / CMCT / VCV）的核心流水线技术——通过在片上缓冲中保留多份数据 tile，使「搬运」与「计算」并行，掩盖访存延迟。理解双缓冲是理解整个算子性能机制的关键。
>
> 相关源码位置：
> - `op_kernel/arch35/tool_arch35.h`：`QUADRUPLE_BUFFER_NUM=4`、`DOUBLE_BUFFER_NUM=2`、`SINGLE_BUFFER_NUM=1`、`L1_SIZE=512`、同步 flag、`FLAG_ID_MAX=16`
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h`：RegBase 路径 L1 多缓冲（`InitL1Buffer` 的 1/2/4 buffer 交错布局、`al1pingpong_`/`bl1pingpong_`/`bubpingpong_`/`biasPingPong_`）、UB 多缓冲（`InitUbBuffer`、A16W8 转置 `vecPingpong_` 动态决策）、`InitSync`/`EndSync`/`PostProcess` 同步原语、`NotifyCube`/`WaitForVector`/`NotifyVector`/`WaitForCube`/`EndWaitForCube` 跨核双 flag 同步、`GetMaxAL1BufNum`/`GetMaxBubOutBufNum` 编译期缓冲数推导
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base.h`：RegBase 主循环 `Process`（K 内层 `GetAL1`/`GetBL1`/`IterateMatmul`/`PostProcess` ping-pong 驱动）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2.cpp`：`VEC_ANTIQUANT_CONFIGS` 7 种 UB 缓冲配置（`ubMte2BufferNum`/`ubMte2InnerSize`）
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h`：BasicBlock 路径 `cvLoopIdx_ & 1` ping-pong、`weightF16L1DbOffset_` 双缓冲偏移（含 int8 504KB 特例）、`SetAivToAic`/`WaitAivToAic`/`SetAicToAiv`/`WaitAicToAiv` 双 flag 跨核同步（含 `__DAV_310R6__` 单 flag 退化）、`ComputeBasicBlockAivNdNkNzKn`/`ComputeBasicBlockAivNdKn` 流水驱动、`End` 收尾同步
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h`：BasicBlock 立方体侧 `Init` 的 3 种 L1 布局（int8/bias/其他）、`al1DbNum_`（单/双缓冲决策）、`CheckMaxSpace` 全载容量校验、`CopyAGmToL1SingleBuffer` A0/A1 交错全载、`WaitMTE1ToMTE2`/`SetMTE1ToMTE2`（L1→L0 双缓冲同步）、`cvLoopIdx & 1` 的 AL1 ping-pong、`EndSync`/`ClearAFullLoadFlag` 收尾
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vec_compute.h`：`WaitVToMTE2`/`SetVToMTE2`（UB 输入 buffer 多缓冲覆盖同步）、`WeightAntiQuantCompute` 的 `WaitFlag<MTE3_V>`/`SetFlag<V_MTE3>` 五步流水、`ubMte2BufferNum` 按位与优化
> - `op_kernel/arch35/n_first/basic_block_config.h`：`UbBufferInfo`、`VecAntiQuantConfig`（`ubMte2BufferNum`/`ubMte2InnerSize`）、`GetBufferConfig` 5 种 UB 布局的 buffer 数、`WEIGHT_F16_UB_NZ_STRIDE=65`
> - `op_kernel/arch35/cmct_convertor.h`：CMCT `ConfigBAntiquantScmc` 5 特化（`UB_OUT_BUF_NUM`/`UB_IN_SIZE`/`UB_OUT_SIZE`）、`InvokeKernel` 推导 UB 缓冲数
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h`：ASW 路径库托管 L1/L0 双缓冲
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_iterbatch.h` / `_iterbatch_block.h`：IterBatch 路径库托管、`L0C_SIZE_256K`、`nBatchOutNum`
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_reg_base_tiling.cpp`：`DB_BUFFER=2`、`dbL0A/dbL0B/dbL0C` 决策、`depthA1/depthB1` 求解、`AL1Pingpong`/`BL1Pingpong`
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.{h,cpp}`：`BUFF_NUM_2/3/4`、`GetL1Param` 缓冲数决策（全载→单缓冲、非全载→双/四缓冲、3 缓冲禁用）、`GetL1LoadSize` 容量校验
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp`：`DB_SIZE=2`、`dbL0c` 决策、`CalL1TilingDepth`（depthA1/B1 均 ≥ 2）、`CalStepKs`（stepK = depth / DB_SIZE）
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_iterbatch_tiling.cpp`：`DB_SIZE=2`、`dbL0c` 决策、`CalcIterBatch`
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp`：`DOUBLE_BUFFER_NUM`、`dbL0A/dbL0B=2`、`dbL0C=1`、`depthA1/depthB1` 双缓冲求解

---

## 1. 双缓冲基本原理

### 1.1 为什么要双缓冲

NPU 计算核内部的执行单元按**管道（Pipe）**组织，不同管道可并行执行。但若片上缓冲只有单份数据，则「搬运下一块数据」必须等「计算完当前块」后才能开始，管道无法并行：

```
单缓冲（无流水）:
  时间 ──▶
  MTE2: [搬入块0 ████]          [搬入块1 ████]
  V:                    [算块0 ████]          [算块1 ████]
  MTE3:                           [搬出块0 ██]          [搬出块1 ██]
  ↑ 大量空闲气泡，搬运与计算串行
```

**双缓冲（ping-pong）**在缓冲中保留两份数据区（ping 区与 pong 区），搬运与计算交替使用不同区域，实现流水掩盖：

```
双缓冲（流水）:
  时间 ──▶
  MTE2: [搬入ping ████][搬入pong ████][搬入ping ████][搬入pong ████]
  V:                    [算ping ████][算pong ████][算ping ████]
  MTE3:                             [搬出ping ██][搬出pong ██][搬出ping ██]
  ↑ 搬运与计算重叠，仅首块有启动延迟
```

### 1.2 双缓冲的核心要素

实现双缓冲需三个要素：

| 要素 | 说明 | 本算子体现 |
|---|---|---|
| **多份缓冲区** | 至少 2 份（ping/pong），部分场景 4 份 | L1 的 `al1pingpong_`/`bl1pingpong_`（1/2/4）、UB 的 `ubMte2BufferNum`（2/4）、L0 的 `dbL0A`/`dbL0B`/`dbL0C`（1/2） |
| **同步机制** | 生产者写完通知消费者，消费者读完通知生产者可覆盖 | 核内 `HardEvent`（`SetFlag`/`WaitFlag`）、跨核 `CrossCoreSetFlag`/`CrossCoreWaitFlag` |
| **索引轮转** | 每轮循环切换到下一份缓冲 | `cvLoopIdx_ & 1`、`curAL1BufIdx_ = (curAL1BufIdx_ + 1) % al1pingpong_`、`ubMte2LoopIdx_ & (bufNum - 1)` |

### 1.3 缓冲数层级

arch35 上本算子的双缓冲贯穿**四个层级**，从外到内：

```
GM ──MTE2──▶ UB ──V──▶ UB ──MTE3──▶ L1 ──MTE1──▶ L0A/L0B ──MMAD──▶ L0C ──FIXP──▶ GM
              ↑ ②UB双缓冲    ↑ ②UB双缓冲   ↑ ③L1双缓冲     ↑ ④L0双缓冲        ↑ ④L0C双缓冲
              (AIV核内)                    (AIC/AIV共享)   (AIC核内)         (AIC核内)
                             ↑ ①跨核双缓冲同步 (AIV↔AIC)
```

| 层级 | 缓冲位置 | 缓冲数 | 管道 | 管理方式 |
|---|---|---|---|---|
| **① 跨核双缓冲** | L1（AIV 写、AIC 读） | 1/2/4 | AIV MTE3 ↔ AIC MTE1 | `CrossCoreSetFlag`/`CrossCoreWaitFlag` 双 flag |
| **② UB 双缓冲** | UB（AIV 私有） | 2/4 | MTE2 ↔ V ↔ MTE3 | `HardEvent::MTE2_V`/`V_MTE2`/`V_MTE3`/`MTE3_V` |
| **③ L1 双缓冲** | L1/TSCM（AIC/AIV 共享） | 1/2/4 | MTE2 ↔ MTE1 | `HardEvent::MTE2_MTE1`/`MTE1_MTE2` |
| **④ L0 双缓冲** | L0A/L0B/L0C（AIC 私有） | 1/2 | MTE1 ↔ MMAD ↔ FIXP | `MatmulImpl` 库内托管（`dbL0A`/`dbL0B`/`dbL0C`） |

> **关键特征**：L0 双缓冲由 `MatmulImpl` 库内部托管，开发者不直接操作；L1 与 UB 双缓冲由 kernel 显式管理；跨核双缓冲通过 flag 同步协调 AIV 生产与 AIC 消费。

---

## 2. L0 双缓冲（库托管）

### 2.1 L0 双缓冲概述

L0A / L0B / L0C 是立方体核（AIC）最接近 MMAD 计算单元的存储，均支持双缓冲：

| 缓冲 | 容量 | 双缓冲字段 | 作用 | 双缓冲收益 |
|---|---|---|---|---|
| **L0A** | 64 KB | `dbL0A` | A 矩阵 L0 tile | MTE1（L1→L0A）与 MMAD 并行 |
| **L0B** | 64 KB | `dbL0B` | B 矩阵 L0 tile | MTE1（L1→L0B）与 MMAD 并行 |
| **L0C** | 256 KB | `dbL0C` | MMAD 累加结果 | MMAD 写 L0C 与 FIXP（L0C→GM）并行 |

L0 双缓冲由 `matmul::MatmulImpl` 库内部托管，开发者通过 `TCubeTiling` 中的 `dbL0A`/`dbL0B`/`dbL0C` 字段配置，库内部完成 L0A/L0B 的 ping-pong 分配与 MMAD/FIXP 的调度。

### 2.2 dbL0A / dbL0B 决策

所有路径的 `dbL0A` / `dbL0B` 恒为 2（双缓冲开启）：

| 路径 | `dbL0A` | `dbL0B` | 定义位置 | 说明 |
|---|---|---|---|---|
| RegBase | `DB_BUFFER` (2) | `DB_BUFFER` (2) | `reg_base_tiling.cpp:215-216` | 恒开双缓冲 |
| Adaptive Split | `DOUBLE_BUFFER_NUM` (2) | `DOUBLE_BUFFER_NUM` (2) | `adaptive_split_tiling.cpp:226-227` | 恒开双缓冲 |
| ASW | 2 | 2 | `adaptive_sliding_window_tiling.cpp:330-331` | 恒开双缓冲 |
| IterBatch | — | — | `iterbatch_tiling.cpp` | 库托管，默认双缓冲 |

**容量约束**（`BASE_MK_LIMIT`，`basic_block_table.h:29`）：

```
L0A 双缓冲:  baseM × baseK × sizeof(xType) × 2 ≤ 64KB  ⟺  baseM × baseK ≤ 16384 (FP16)
L0B 双缓冲:  baseN × baseK × sizeof(xType) × 2 ≤ 64KB  ⟺  baseN × baseK ≤ 16384 (FP16)
```

Host 侧 `GetBaseK`（`basic_block_tiling.cpp`）首行 `baseK = FloorAlign(BASE_MK_LIMIT / max(baseM, baseN), UB_ALIGN_SIZE)`，保证 `max(baseM, baseN) × baseK ≤ BASE_MK_LIMIT`，同时满足 L0A 与 L0B 的双缓冲容量约束。

### 2.3 dbL0C 决策

`dbL0C` 是条件开启的——仅当 L0C 容量能容纳两份累加结果时才开双缓冲：

```cpp
// reg_base_tiling.cpp:217-221
int32_t dbL0C = tilingRes.basicBlock.baseM * tilingRes.basicBlock.baseN * sizeof(float) * DB_BUFFER <=
                        L0C_SIZE_V100 ?
                    DB_BUFFER : 1;
```

```cpp
// adaptive_sliding_window_tiling.cpp:221-225（ASW 额外校验 per-channel scale 空间）
basicTiling_.dbL0c = ((basicTiling_.baseM * basicTiling_.baseN * DATA_SIZE_L0C * DB_SIZE <=
                       compileInfoPtr_->l0cSize) &&
                      CheckAntiQuantScale(basicTiling_.baseN, DB_SIZE)) ? DB_SIZE : 1;
```

| 条件 | `dbL0C` | 说明 |
|---|---|---|
| `baseM × baseN × 4B × 2 ≤ 256KB`（即 `baseM × baseN ≤ 32768`） | 2 | L0C 双缓冲：MMAD 写 L0C 与 FIXP 读 L0C 并行 |
| `baseM × baseN × 4B × 2 > 256KB`（即 `baseM × baseN > 32768`） | 1 | L0C 单缓冲：MMAD 与 FIXP 串行，但 baseM×baseN 可更大 |
| ASW per-channel 且 `baseN > BASIC_BLOCK_SIZE_256`(256) | 1 | per-channel scale 占用 L0C 空间，强制单缓冲以腾出空间 |

> **Adaptive Split 路径特殊**：`dbL0C = SINGLE_BUFFER_NUM` (1)（`adaptive_split_tiling.cpp:228`），恒为单缓冲，因该路径优先保证 `baseM × baseN` 足够大以提升 MMAD 效率。

### 2.4 L0 双缓冲的流水效果

```
dbL0A=2, dbL0B=2, dbL0C=2 时 L0 流水:
  时间 ──▶
  MTE1(A): [L1→L0A_ping][L1→L0A_pong][L1→L0A_ping]...
  MTE1(B): [L1→L0B_ping][L1→L0B_pong][L1→L0B_ping]...
  MMAD:                 [A_ping×B_ping→L0C_ping][A_pong×B_pong→L0C_pong]...
  FIXP:                                           [L0C_ping→GM][L0C_pong→GM]...
```

- **dbL0A/dbL0B=2**：MTE1 向 L0A/L0B 的 ping 区搬入下一块时，MMAD 正在用 pong 区计算当前块。
- **dbL0C=2**：MMAD 向 L0C 的 ping 区写累加结果时，FIXP 正在从 pong 区把上一块结果写回 GM。

---

## 3. L1 双缓冲

L1（TSCM，512KB/核）是 AIC 与 AIV 共享的片上缓存，是双缓冲机制最复杂的层级。L1 双缓冲在不同路径下有不同的管理方式与缓冲数策略。

### 3.1 缓冲数常量

```cpp
// tool_arch35.h:42-44
static constexpr int32_t QUADRUPLE_BUFFER_NUM = 4;
static constexpr int32_t DOUBLE_BUFFER_NUM = 2;
static constexpr int32_t SINGLE_BUFFER_NUM = 1;
```

```cpp
// basic_block_tiling.h:28-30
constexpr int64_t BUFF_NUM_2 = 2;
constexpr int64_t BUFF_NUM_3 = 3;   // 3 缓冲被禁用，遇 3 降级为 2
constexpr int64_t BUFF_NUM_4 = 4;
```

> **3 缓冲禁用**：kernel 不支持 3 buffer，Host 侧 `GetL1Param`（`basic_block_tiling.cpp:830-831`）遇到 3 自动降级为 2：`a1BufferNum = a1BufferNum == BUFF_NUM_3 ? BUFF_NUM_2 : a1BufferNum`。

### 3.2 RegBase 路径的 L1 多缓冲

RegBase 路径（`weight_quant_batch_matmul_v2_reg_base_common.h`）支持最复杂的 L1 布局，缓冲数由 tiling 下发的 `AL1Pingpong` / `BL1Pingpong` 字段控制：

```cpp
// reg_base_common.h:550-558（Init）
if constexpr (L1_4BUFFER) {   // A16W4 NZ 场景
    al1pingpong_ = tiling_->AL1Pingpong;   // 1/2/4
    bl1pingpong_ = tiling_->BL1Pingpong;   // 1/2/4
    bubpingpong_ = tiling_->BL1Pingpong;   // UB 输入 buffer 数 = BL1
} else {                      // A16W8 / A16W4 ND 场景
    al1pingpong_ = Min(tiling_->AL1Pingpong, 2);   // 上限 2
    bl1pingpong_ = Min(tiling_->BL1Pingpong, 2);   // 上限 2
    bubpingpong_ = tiling_->BL1Pingpong;
}
```

#### 3.2.1 编译期缓冲数上限推导

```cpp
// reg_base_common.h:71-81
template <typename DtypeWeight, bool weightNz>
constexpr int32_t GetMaxAL1BufNum() {
    if (Is4BitWeight<DtypeWeight>() && weightNz) {
        return 4;   // w4 weightNz 场景 AL1 最多 4 buffer
    }
    return 2;       // w8/w4 weightNd 场景 AL1 最多 2 buffer
}

// reg_base_common.h:83-105
template <typename DtypeWeight, bool transposeWeight, bool weightNz, QuantType antiQuantType>
constexpr int32_t GetMaxBubOutBufNum() {
    if (Is4BitWeight<DtypeWeight>()) {
        if (weightNz) return 4;   // w4 NZ 最多 4 buffer
        return 2;                 // w4 ND 最多 2 buffer
    }
    if (IsSameType<DtypeWeight, int8_t>::value && antiQuantType == QuantType::PER_GROUP) {
        return 2;                 // A16W8 ND per-Group 最多 2 buffer
    }
    if (transposeWeight) return 2;  // w8 转置最多 2 buffer
    return 4;                       // w8 非转置最多 4 buffer
}
```

**缓冲数上限决策依据**：

| 场景 | AL1 上限 | BL1 上限 | 原因 |
|---|---|---|---|
| W4 NZ | 4 | 4 | 4-bit 占用减半，L1 可容纳更多缓冲；NZ 格式需更深流水掩盖跳写延迟 |
| W4 ND | 2 | 2 | ND 连续写无 bank 冲突，2 buffer 足够 |
| W8 ND PerGroup | 2 | 2 | PerGroup 需逐组切换 scale，缓冲数受限 |
| W8 转置 | 2 | 2 | 转置布局约束 |
| W8 非转置 | 2 | 4 | 非转置连续读，BL1 可 4 buffer 加深流水 |

#### 3.2.2 A16W4 NZ 4-buffer 交错布局

当 `L1_4BUFFER = true`（`Is4BitWeight<wType>() && weightNz`）且 `bl1pingpong_ == 4` 时，L1 的 512KB 被分为两个 256KB 半区，BL1 与 AL1 的 ping/pong 交错放置（`reg_base_common.h:606-687`）：

```
AL1 使能 4 buffer 时:
  L1 (0~256KB):   BL1_P0 | BL1_P2 | AL1_P1 | AL1_P3 | BIAS_P1
  L1 (257~512KB): BL1_P1 | BL1_P3 | AL1_P0 | AL1_P2 | BIAS_P0

AL1 使能 2 buffer 时:
  L1 (0~256KB):   BL1_P0 | BL1_P2 | AL1_P1 | BIAS_P1
  L1 (257~512KB): BL1_P1 | BL1_P3 | AL1_P0 | BIAS_P0

AL1 使能 1 buffer 时:
  L1 (0~512KB):   BL1_P0 | BL1_P2 | AL1_P0 | BL1_P1 | BL1_P3 | BIAS_P0 | BIAS_P1
```

> **AL1 1-buffer 布局的特殊性**：当 `al1pingpong_==1`（A 全载）时，AL1 只有 `aL1LocalBuf0_` 一份，不再分半区交错。BL1 的 P1/P3 起始地址取 `Max(L1_BUFFER_HALF_SIZE, bL1DataSizeTotal + aL1DataSize_)`——即 BL1 后半部分紧跟 AL1 之后（若 AL1+BL1 前半 > 256KB 则从 256KB 开始），充分利用 L1 空间。Bias 的 P0/P1 也连续放置在 BL1 之后。这种布局使 A 全载时 BL1 仍可 4-buffer ping-pong，只是 AL1 不参与轮转。

**设计意图**：BL1 的 P0/P2 与 P1/P3 分居两个半区，AL1 的 P0/P2 与 P1/P3 也分居两个半区。立方体核从 AL1_P0 读取 A 时，矢量核可同时向 BL1_P1 写入反量化后的 B，两者位于不同半区，避免 bank 冲突。这种交错布局是 4 缓冲能正常 ping-pong 的物理基础。

#### 3.2.3 4-buffer 运行时偏移计算

4-buffer 交错布局的运行时偏移在 `BL1ProcessKN1Vs1`（`reg_base_common.h:1714-1720`）中计算：

```cpp
if (bl1pingpong_ == QUADRUPLE_BUFFER) {
    l1Offset = (curBL1BufIdx & 0x1) *                       // bit0: 选半区
                   Max(L1_BUFFER_HALF_SIZE / sizeof(xType),
                       DOUBLE_BUFFER * bL1DataSize_ + aL1DataSize_) +
               ((curBL1BufIdx & 0x2) > 1) * bL1DataSize_;   // bit1: 选半区内 P0/P2
}
```

- `curBL1BufIdx & 0x1`（bit0）决定写入第 0 还是第 1 半区。
- `curBL1BufIdx & 0x2`（bit1）决定半区内是 P0 还是 P2。

这与 `InitL1Buffer` 的静态分配一一对应：P0/P2 在前半区，P1/P3 在后半区。

#### 3.2.4 RegBase 主循环的 ping-pong 驱动

RegBase 主循环 `Process`（`reg_base.h:39-60`）通过 `PostProcess` 驱动缓冲索引轮转：

```cpp
while (this->IterMatmulOut()) {
    for (int32_t kFactorIdx = 0; kFactorIdx < this->kSingleCoreIterNum_; kFactorIdx++) {
        this->GetAL1(kFactorIdx, eventIdsMte1ToMte2);      // MTE2 写 AL1[curAL1BufIdx_]
        this->GetBL1(kFactorIdx);                          // AIV 写 BL1[curBL1BufIdx_]
        this->GetBiasL1(kFactorIdx, biasEventIdsMte1ToMte2);
        this->IterateMatmul(kFactorIdx);                   // MMAD 读 AL1/BL1
        this->PostProcess(kFactorIdx, ...);                // 轮转 curAL1BufIdx_/curBL1BufIdx_/biasIdx_
    }
    this->GetTensorC();
}
```

`PostProcess`（`reg_base_common.h:2266-2295`）的索引轮转逻辑：

```cpp
// AIC 侧：BL1 消费完后通知 AIV 可覆盖，轮转 curBL1BufIdx_
if ((kFactorIdx + 1) % kBl1Factor_ == 0 || (kFactorIdx + 1) == kSingleCoreIterNum_) {
    NotifyVector(curBL1BufIdx_);                                  // 通知 AIV：BL1[curBL1BufIdx_] 已读完
    curBL1BufIdx_ = (curBL1BufIdx_ + 1) % bl1pingpong_;          // 轮转到下一份 BL1 buffer
}
// AL1：MTE1 消费完后通知 MTE2 可覆盖，轮转 curAL1BufIdx_
if ((!fullloadKaIn1Buf_ && ...) || (fullloadKaIn1Buf_ && ...)) {
    SetFlag<HardEvent::MTE1_MTE2>(eventIdsMte1ToMte2[curAL1BufIdx_]);  // 通知 MTE2：AL1 可覆盖
    curAL1BufIdx_ = (curAL1BufIdx_ + 1) % al1pingpong_;                // 轮转到下一份 AL1 buffer
}
// Bias：K 循环末尾轮转 biasIdx_
if (tiling_->matmulTiling.isBias && kFactorIdx == kSingleCoreIterNum_ - 1) {
    SetFlag<HardEvent::MTE1_MTE2>(biasEventIdsMte1ToMte2[biasIdx_]);
    biasIdx_ = (biasIdx_ + 1) % biasPingPong_;
}

// AIV 侧：仅轮转 curBL1BufIdx_（AIV 不操作 AL1）
if ((kFactorIdx + 1) % kBl1Factor_ == 0 || (kFactorIdx + 1) == kSingleCoreIterNum_) {
    curBL1BufIdx_ = (curBL1BufIdx_ + 1) % bl1pingpong_;
}
```

> **AIC 与 AIV 的 `curBL1BufIdx_` 同步**：AIC 侧 `PostProcess` 调用 `NotifyVector` 后轮转，AIV 侧 `VectorProcess` 内 `WaitForCube` 等待 AIC 通知后才能写入对应的 BL1 buffer。两者通过跨核 flag 保证 `curBL1BufIdx_` 的时序一致。

### 3.3 BasicBlock 路径的 L1 双缓冲

BasicBlock 路径（`n_first/weight_quant_batch_matmul_v2_basic_block.h`）使用 `cvLoopIdx_` 计数器驱动 WeightL1 与 AL1 的 ping-pong，通过 `& 1` 在 ping（offset 0）与 pong（offset `dbOffset`）之间切换：

#### 3.3.1 WeightL1 双缓冲

```cpp
// basic_block.h:79-88（Init）
uint64_t weightL1Space = matmulTiling->baseN * matmulTiling->stepKb * matmulTiling->baseK; // weight单块大小
uint64_t totalSize = 0;
if constexpr (IsSameType<yType, int8_t>::value) {
    totalSize = 504 * 1024; // 除去quantScale, 共使用504KB
    weightF16L1DbOffset_ = 504 * GetKBUnit<half>() - weightL1Space;
} else {
    totalSize = 512 * 1024;
    weightF16L1DbOffset_ = 512 * GetKBUnit<half>() - weightL1Space;
}
weightF16L1_ = LocalTensor<xType>(TPosition::TSCM, 0, totalSize / sizeof(xType));
```

> **`yType==int8_t` 的 504KB 特例**：当输出为 INT8（量化场景）时，L1 末尾需预留 8KB 给 `quantScale`（PER_TENSOR 为标量，PER_CHANNEL 为向量），故 WeightL1 总空间从 512KB 降为 504KB。`weightF16L1DbOffset_` 也相应从 `512*KB_UNIT - weightL1Space` 调整为 `504*KB_UNIT - weightL1Space`，保证 ping/pong 两区在缩减后的空间内正确交错。

```cpp
// basic_block.h:164（AIV 写 WeightL1）
vectorCompute_.WeightAntiQuantCompute(..., weightF16L1_[(cvLoopIdx_ & 1) * weightF16L1DbOffset_], ...);

// basic_block.h:239（AIC 读 WeightL1）
cubeCompute_.LaunchMatmul(weightF16L1_[(cvLoopIdx_ & 1) * weightF16L1DbOffset_], ...);
```

- `cvLoopIdx_ & 1 == 0`：使用 WeightL1 的 ping 区（offset 0）。
- `cvLoopIdx_ & 1 == 1`：使用 WeightL1 的 pong 区（offset `weightF16L1DbOffset_`）。

矢量核向 ping 区写入反量化结果的同时，立方体核从 pong 区读取上一轮的 weight 做 MMAD，反之亦然。

#### 3.3.2 AL1 双缓冲（`al1DbNum_`）

BasicBlock 立方体侧（`cube_compute.h:390-399`）按 `stepKa` 与 `stepKb` 的关系决定 AL1 缓冲数：

```cpp
if (matmulTiling->stepKa > matmulTiling->stepKb) {
    al1DbNum_ = SINGLE_BUFFER_NUM;   // A 全载，单缓冲
} else {
    al1DbNum_ = DOUBLE_BUFFER_NUM;   // A 非全载，双缓冲
}
```

| 场景 | `al1DbNum_` | 条件 | 原因 |
|---|---|---|---|
| A 全载 | 1（单缓冲） | `stepKa > stepKb` | M 小 K 大，A 一次性全载入 L1，后续所有 K 步复用，无需 ping-pong |
| A 非全载 | 2（双缓冲） | `stepKa ≤ stepKb` | K 方向需多次加载，用 ping-pong 重叠 MTE2 与 MMAD |

AL1 双缓冲通过 `WaitMTE1ToMTE2`/`SetMTE1ToMTE2`（`cube_compute.h:163-183`）同步：

```cpp
__aicore__ inline void WaitMTE1ToMTE2(uint64_t cvLoopIdx)
{
    // 双缓冲时首次使用不需 Wait（InitSync 已预 Set）
    if (al1DbNum_ > SINGLE_BUFFER_NUM && cvLoopIdx >= DOUBLE_BUFFER_NUM) {
        WaitFlag<HardEvent::MTE1_MTE2>(tempEventIdsMte1ToMte2[cvLoopIdx & 1]);
    }
}

__aicore__ inline void SetMTE1ToMTE2(uint64_t cvLoopIdx)
{
    if (al1DbNum_ > SINGLE_BUFFER_NUM) {
        SetFlag<HardEvent::MTE1_MTE2>(tempEventIdsMte1ToMte2[cvLoopIdx & 1]);
    }
}
```

> **`cvLoopIdx & 1` 按位与优化**：双缓冲时用 `cvLoopIdx & 1` 代替 `cvLoopIdx % 2`，减少指令开销。这是所有 2 的幂缓冲数通用的索引优化手段。

#### 3.3.3 A 矩阵全载单缓冲（`CopyAGmToL1SingleBuffer`）

当 `al1DbNum_ == SINGLE_BUFFER_NUM` 且 `stepKa > stepKb` 时，A 矩阵一次性全载到 L1 单缓冲，后续所有 K 步复用（`cube_compute.h:186-226`）：

```cpp
uint64_t maxSpace = CheckMaxSpace(param);
if (maxSpace > 0) {
    // 可全载：两次 DataCopy 把 A 的前半与后半分别写入 AL1 的两个区域
    DataCopy(aF16L1_[(cvLoopIdx & 1) * aF16L1DbOffset_], xGlobal_[aGmOffset], nd2nzParams);
    DataCopy(aF16L1_[((cvLoopIdx + 1) & 1) * aF16L1DbOffset_], xGlobal_[aGmOffset + nd2nzParams.dValue], nd2nzParams);
} else {
    // 不可全载：单次 DataCopy 写入 AL1
    DataCopy(aF16L1_, xGlobal_[aGmOffset], nd2nzParams);
}
```

**全载时的 A0/A1 交错布局**（`cube_compute.h:121-130` 注释）：

当 `CheckMaxSpace` 返回非 0（可全载）时，A 的 K 方向数据被分为前半与后半，交替写入 AL1 的两个半区：

```
L1A: |0|2|4|      |1|3|
     |A0:0~128KB  |A1:128KB~256KB|

第5块(block=5): 在A1中偏移为3(blockOffset=3), 块内偏移量 = m * (3 * k)
读取时: k = (kbOffset / kbL1Size) / 2 * kbL1Size
```

- `block = kbOffset / param.kbL1Size`：计算当前是第几块。
- `blockOffset = block / 2`：确定从 A0 还是 A1 读取，以及在半区内的块偏移。
- 最终 `SetTensorA` 的偏移 = `(cvLoopIdx & 1) * aF16L1DbOffset_ + CeilAlign(mL1Size, BLOCK_CUBE) * (block/2 * kbL1Size)`。

> **A0/A1 交错的目的**：全载单缓冲虽无 ping-pong 同步开销，但 A 数据量大时单次 `DataCopy` 会阻塞 MTE2 管道。拆为前半/后半两次搬运并交错放置到 A0/A1 两个半区，使 MTE2 可与 MTE1 部分重叠（搬后半时 MTE1 可读前半），在不引入双缓冲同步开销的前提下获得部分流水收益。

**`CheckMaxSpace` 容量校验**（`cube_compute.h:100-107`）：

```cpp
uint64_t maxSpace = aL1MaxHalfCount_ * param.kbL1Size * CeilAlign(param.mL1Size, BLOCK_CUBE);
if (param.kbL1Size > 0 && param.kSize % param.kbL1Size == 0 && !wqmmConfig.aTrans && maxSpace <= aF16L1DbOffset_) {
    return maxSpace;   // 可全载：A0/A1 交错
}
return 0;               // 不可全载：单次 DataCopy
```

全载需满足四个条件：K 能被 `kbL1Size` 整除（无尾块）、A 非转置、A0 半区空间足够（`maxSpace <= aF16L1DbOffset_`）、`kbL1Size > 0`。任一不满足则退化为单次 `DataCopy` 写入 AL1。

**`ClearAFullLoadFlag` 收尾**（`cube_compute.h:293-299`）：

```cpp
__aicore__ inline void ClearAFullLoadFlag()
{
    if (al1DbNum_ == SINGLE_BUFFER_NUM) {
        SetFlag<HardEvent::MTE1_MTE2>(cubeEventIdsMte1ToMte2_[0]);
        WaitFlag<HardEvent::MTE1_MTE2>(cubeEventIdsMte1ToMte2_[0]);
    }
}
```

> **`ClearAFullLoadFlag` 的作用**：全载单缓冲时，A 在首个 N 块的 K 循环中被一次性载入，后续 N 块复用同一份 AL1。但每个 N 块结束时 `PostProcess` 仍会 `SetFlag<MTE1_MTE2>` 通知 MTE2 可覆盖（尽管 A 不应被覆盖）。这些遗留的 Set 信号若不消耗，会污染下一个算子。`ClearAFullLoadFlag` 通过一次 Set+Wait 对消耗掉这个遗留信号，保证 MTE1→MTE2 同步通道干净。

> **全载单缓冲的优势**：A 全载后常驻 L1，后续 N 步与 K 步均复用，无需重复 MTE2，省去 AL1 的 ping-pong 同步开销。代价是 L1 空间被 A 占用，BL1 可用空间减少。

#### 3.3.4 BasicBlock 立方体侧 L1 布局（3 种场景）

BasicBlock 立方体侧（`cube_compute.h:348-407`）的 `Init` 函数根据 `yType` 与 `isBias` 将 512KB L1 划分为 WeightL1 ping/pong + Bias ping/pong + AL1 ping/pong + quantScale（可选）：

```
场景① yType=int8_t（量化输出，需 quantScale 8KB）:
  有 bias:   L1: WeightL1_P0(128KB) | Bias_P0(4KB) | AL1_P0(120KB) | AL1_P1(120KB) | Bias_P1(4KB) | WeightL1_P1(128KB) | quantScale(8KB)
  无 bias:   L1: WeightL1_P0(128KB) | AL1_P0(124KB) | AL1_P1(124KB) | WeightL1_P1(128KB) | quantScale(8KB)

场景② yType≠int8_t 且有 bias:
  L1: WeightL1_P0(128KB) | Bias_P0(4KB) | AL1_P0(124KB) | AL1_P1(124KB) | Bias_P1(4KB) | WeightL1_P1(128KB)

场景③ 其他场景（yType≠int8_t 且无 bias）:
  L1: WeightL1_P0(128KB) | AL1_P0(128KB) | AL1_P1(128KB) | WeightL1_P1(128KB)
```

**布局设计要点**：

1. **WeightL1 与 AL1 分居两端**：WeightL1_P0 在 L1 起始、WeightL1_P1 在 L1 末尾，AL1_P0/P1 居中。这使得 AIV 向 WeightL1 写入（MTE3）与 AIC 从 AL1 读取（MTE1）在物理上尽量远离，减少 bank 冲突。
2. **Bias 夹在 WeightL1 与 AL1 之间**：Bias 仅与 N 有关、与 K 无关，每个 N 块只需搬运一次，故分配较小空间（4KB）并紧邻 WeightL1。
3. **AL1 双缓冲偏移 `aF16L1DbOffset_`**：场景③ 中 `aF16L1DbOffset_ = 256*KB_UNIT - weightL1Space`，即 AL1 的 pong 区紧跟 ping 区。当 `al1DbNum_==2` 时通过 `(cvLoopIdx & 1) * aF16L1DbOffset_` 切换。
4. **Bias 双缓冲偏移 `biasL1DbOffset_`**：当 `biasType==float` 时 bias 紧邻 AL1（偏移为 `aF16L1Space + biasL1Space` 的一半）；当 `biasType==half` 时 bias 紧邻 WeightL1（偏移为 `weightL1Space`），因 half bias 更小可放在 WeightL1 旁。
5. **`aL1Count_` 与 `aL1MaxHalfCount_`**：`aL1Count_ = Ka / (baseK * stepKb)` 表示 A 矩阵在 K 方向的总块数，`aL1MaxHalfCount_ = CeilDiv(aL1Count_, 2)` 表示全载时每个半区（A0/A1）容纳的块数，用于 `CheckMaxSpace` 判断是否可全载。

### 3.4 ASW / IterBatch 路径的 L1 双缓冲（库托管）

ASW 与 IterBatch 路径的 L1 管理委托给 `MatmulImpl` 库，通过 `depthA1`/`depthB1`/`stepKa`/`stepKb` 字段配置双缓冲。

#### 3.4.1 depthA1 / depthB1 与双缓冲的关系

```cpp
// adaptive_sliding_window_tiling.cpp:234-255（CalL1TilingDepth + CalStepKs）
basicTiling_.depthA1 = leftL1Size / NUM_HALF / GetSizeWithDataType(baseM * baseK, aDtype);
basicTiling_.depthB1 = leftL1Size / NUM_HALF / GetSizeWithDataType(baseN * baseK, bDtype);

// stepK = depth / DB_SIZE（双缓冲：depth 至少 2 份）
basicTiling_.stepKa = basicTiling_.depthA1 / DB_SIZE;
basicTiling_.stepKb = basicTiling_.depthB1 / DB_SIZE;
```

**含义**：
- `depthA1`：L1 中 A 矩阵的总 K 深度（以 `baseK` 为单位的块数）。
- `stepKa`：单次 MTE2 载入的 K 深度。
- `depthA1 = stepKa × DB_SIZE`：L1 中存放 `DB_SIZE`（2）份 `stepKa` 深度的 A 数据，即双缓冲。

> **depthA1/B1 恒 ≥ 2**（`adaptive_sliding_window_tiling.cpp:236-242` 注释证明）：因 `baseM/N/K ≤ 128`、`sizeof(FP16) ≤ 2B`，单块 A ≤ 32KB，L1 ≥ 129.5KB 即可保证 `depth ≥ 2`，arch35 的 512KB L1 显然满足。故 ASW/IterBatch 路径的 L1 双缓冲恒开启。

#### 3.4.2 Adaptive Split 路径的 depthA1/depthB1 求解

Adaptive Split 路径（`adaptive_split_tiling.cpp`）的 depthA1/depthB1 有三种模式：

```cpp
// 默认：depthA1 = stepKa × DOUBLE_BUFFER_NUM（双缓冲）
tilingData_->matmulTiling.depthA1 = tilingData_->matmulTiling.stepKa * DOUBLE_BUFFER_NUM;  // :234
tilingData_->matmulTiling.depthB1 = tilingData_->matmulTiling.depthA1;                      // :237

// A 全载：depthA1 = stepKa（单缓冲）
if (aL1MaxSize 可全载) {
    tilingData_->matmulTiling.depthA1 = tilingData_->matmulTiling.stepKa;                   // :399, :476
    tilingData_->matmulTiling.depthB1 = tilingData_->matmulTiling.stepKb << 1;              // :400（B 仍双缓冲）
}

// 优化：depthA1 = stepKa << 1（双缓冲）
tilingData_->matmulTiling.depthA1 = tilingData_->matmulTiling.stepKa << 1;                  // :423
tilingData_->matmulTiling.depthB1 = tilingData_->matmulTiling.depthA1;                      // :424
```

> **Adaptive Split 的 dbL0C 特殊**：`dbL0C = SINGLE_BUFFER_NUM` (1)（`adaptive_split_tiling.cpp:228`），L0C 恒单缓冲，与 ASW/RegBase 的条件双缓冲不同。

### 3.5 Host 侧 L1 缓冲数决策（`GetL1Param`）

`basic_block_tiling.cpp:516-550` 的 `GetL1Param` 是 BasicBlock/RegBase 路径共用的缓冲数决策函数：

```cpp
void GetL1Param(bool isCubeBoundSolution, int64_t stepKMax, int64_t stepKaTmp, int64_t stepKbTmp)
{
    int64_t a1BufferNum, b1BufferNum;
    if (basicBlockParam_.groupSize > 0) {
        // per-group 场景
        int64_t a1BufferNumMax = (bDtypeBits == BITS_4 && weightNzFlag) ? BUFF_NUM_4 : BUFF_NUM_2;
        a1BufferNum = std::min(CeilDiv(stepKMax, stepKaTmp) * CeilDiv(singleM, baseM), a1BufferNumMax);
        // 单 M 块且 K 步数 ≤ bufMax 时，A 全载单缓冲
        if (CeilDiv(singleM, baseM) == 1 && CeilDiv(stepKMax, stepKaTmp) <= a1BufferNumMax) {
            a1BufferNum = 1;
            stepKaTmp = stepKMax;   // 强制 A 全载
        }
        b1BufferNum = std::min(CeilDiv(stepKMax, stepKbTmp) * CeilDiv(singleN, baseN), BUFF_NUM_4);
        // 不支持 3 buffer，降级为 2
        a1BufferNum = a1BufferNum == BUFF_NUM_3 ? BUFF_NUM_2 : a1BufferNum;
        b1BufferNum = b1BufferNum == BUFF_NUM_3 ? BUFF_NUM_2 : b1BufferNum;
    } else {
        // 非 per-group：全载→单缓冲，非全载→双缓冲
        a1BufferNum = stepKaTmp == stepKMax ? 1 : BUFF_NUM_2;
        b1BufferNum = stepKbTmp == stepKMax ? 1 : BUFF_NUM_2;
    }
}
```

**决策规则总结**：

| 条件 | 缓冲数 | 说明 |
|---|---|---|
| K 方向一次载满（`stepK == stepKMax`） | 1（单缓冲） | 无需 ping-pong，因不会重复加载 |
| K 方向多次加载 | 2（双缓冲）或 4（四缓冲） | 用 ping-pong 重叠 MTE2 与 MMAD |
| W4 NZ + PerGroup | 最多 4 | 4-bit 占用减半，L1 可容纳更多缓冲 |
| 计算结果为 3 | 降级为 2 | kernel 不支持 3 buffer |

---

## 4. UB 双缓冲（AIV 三管道流水）

UB（Unified Buffer，~248KB）是矢量核（AIV）私有缓冲，是 AIV 三管道流水（MTE2→V→MTE3）的核心。UB 双缓冲通过在 UB 中保留多份 tile，使三管道并行执行。

### 4.1 AIV 三管道与 UB 双缓冲

```
GM ──MTE2──▶ UB(ping/pong) ──V──▶ UB(ping/pong) ──MTE3──▶ L1
        (写输入)        (反量化计算)         (写输出)
```

三管道通过 4 类 HardEvent 同步，UB 多缓冲是流水化的前提：

| HardEvent | 含义 | 双缓冲作用 |
|---|---|---|
| `MTE2_V` | MTE2 写完 UB 后 V 可读 | V 读 ping 时 MTE2 可写 pong |
| `V_MTE2` | V 计算完 MTE2 可覆盖 UB | MTE2 写下一块到 ping（V 已读完） |
| `V_MTE3` | V 写完 UB 输出后 MTE3 可搬 | MTE3 搬 ping 时 V 可写 pong |
| `MTE3_V` | MTE3 搬完 V 可覆盖 UB 输出 | V 写下一块到 ping（MTE3 已搬走） |

### 4.2 UB 输入侧多缓冲（`ubMte2BufferNum`）

UB 输入侧（weight/scale/offset）的 buffer 数由 `VecAntiQuantConfig.ubMte2BufferNum` 控制（2 或 4），通过 `TEMPLATE_CUSTOM` tiling key 字段选择：

```cpp
// weight_quant_batch_matmul_v2.cpp:74-82
static constexpr VecAntiQuantConfig VEC_ANTIQUANT_CONFIGS[] = {
    {2, 512},  // idx 0: 2 buffer, 512 innerSize
    {4, 512},  // idx 1: 4 buffer, 512 innerSize
    {2, 1024}, // idx 2: 2 buffer, 1024 innerSize
    {4, 256},  // idx 3: 4 buffer, 256 innerSize
    {2, 512},  // idx 4: int8 {2, 512}, int4 {4, 512}
    {2, 256},  // idx 5: 2 buffer, 256 innerSize
    {4, 1024}, // idx 6: 4 buffer, 1024 innerSize
};
```

| `ubMte2BufferNum` | 含义 | 流水深度 |
|---|---|---|
| 2（`DOUBLE_BUFFER_NUM`） | ping-pong 双缓冲 | MTE2 写第 N+1 块时 V 读第 N 块 |
| 4（`QUADRUPLE_BUFFER_NUM`） | 4 路缓冲 | MTE2 写第 N+3 块时 V 读第 N 块，更深流水 |

> **buffer 数选择依据**：大 K 或大 batch 场景用 4 buffer 加深流水；小 K 场景用 2 buffer 节省 UB（每块更小则更易触发尾块）。7 种 `TEMPLATE_CUSTOM` 配置正是为不同 (batch, K) 场景定制 buffer 数与搬运粒度。

### 4.3 UB 输出侧多缓冲（`ubWeightOutputHighBitBufferNum`）

UB 输出侧（反量化后 weight）的 buffer 数由 `UbBufferInfo.ubWeightOutputHighBitBufferNum` 控制，与输入侧解耦：

| 格式 | 输出 buffer 数 | 原因 |
|---|---|---|
| ND | 2（DOUBLE） | ND 连续写无 bank 冲突，2 buffer 足够 ping-pong |
| NZ | 4（QUADRUPLE） | NZ 跳写有 bank 冲突约束，4 buffer 可交错掩盖 |

> **输入/输出解耦**：允许输入 4 buffer + 输出 2 buffer 等组合。如 NZ 路径输入 `ubMte2BufferNum=2`、输出 `ubWeightOutputHighBitBufferNum=4`。

### 4.4 UB 多缓冲覆盖同步（`WaitVToMTE2`/`SetVToMTE2`）

`vec_compute.h:327-353` 实现了 UB weight 输入 buffer 的多缓冲覆盖同步，是 UB 流水的核心：

```cpp
__aicore__ inline void WaitVToMTE2()
{
    TEventID vecEventIdVToMte2[QUADRUPLE_BUFFER_NUM] = {...};
    // 首次循环（ubMte2LoopIdx_ <= bufferNum - 1）无需 wait
    if (likely(ubMte2LoopIdx_ > vecConfig.ubMte2BufferNum - 1)) {
        if constexpr (vecConfig.ubMte2BufferNum == 2 || vecConfig.ubMte2BufferNum == 4) {
            // 按位与优化：2 的幂时用 & (N-1) 代替 %
            WaitFlag<HardEvent::V_MTE2>(vecEventIdVToMte2[ubMte2LoopIdx_ & (vecConfig.ubMte2BufferNum - 1)]);
        } else {
            WaitFlag<HardEvent::V_MTE2>(vecEventIdVToMte2[ubMte2LoopIdx_ % vecConfig.ubMte2BufferNum]);
        }
    }
}
```

**两个关键优化**：

1. **按位与优化**：当 `ubMte2BufferNum` 为 2 或 4（2 的幂）时，取模 `%` 优化为按位与 `& (N-1)`，减少指令开销。
2. **`ubMte2LoopIdx_ > bufferNum - 1` 守卫**：首次循环（`ubMte2LoopIdx_ = 0`）时无需 wait，因为 UB buffer 还未被写过；从第 `bufferNum` 次开始才需要 wait 上一轮的 V 完成。这避免了启动阶段的无效等待。

### 4.5 UB 输出 buffer 的五步流水

`WeightAntiQuantCompute`（`vec_compute.h:597-646`）每块经历 **Wait→Process→SetFlag→MTE3→SetFlag** 五步，全部围绕 UB 输出 buffer 的多缓冲：

```cpp
for (antiQuantKOffset = 0; ...; antiQuantKOffset += VF_CONFIG.vfKStandardLen) {
    for (antiQuantNOffset = 0; ...; antiQuantNOffset += VF_CONFIG.vfNStandardLen) {
        // ① 等 MTE3 释放 UB 输出 buffer（多缓冲覆盖同步）
        if (likely(ubComputeLoopIdx_ > bufNum - 1)) {
            WaitFlag<HardEvent::MTE3_V>(vecEventIdMte3ToV[ubComputeLoopIdx_ & (bufNum - 1)]);
        }
        // ② V 管道反量化（UB输入 → Reg → Cast/Add/Mul → Reg → UB输出）
        WeightAntiQuantProcess(nRealLen, kRealLen, antiQuantNOffset, antiQuantKOffset, ubConsumeConfig);
        // ③ V→MTE3 同步（UB 输出 buffer 可被 MTE3 读）
        SetFlag<HardEvent::V_MTE3>(eventIdVToMTE3); WaitFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
        // ④ MTE3: UB输出 → L1
        WeightHighBitUbToL1(weightHighBitL1Offset, nRealLen, kRealLen, weightHighBitL1, l1RealExternalLen);
        // ⑤ MTE3→V 同步（释放 UB 输出 buffer，可被下一轮 V 覆盖）
        SetFlag<HardEvent::MTE3_V>(vecEventIdMte3ToV[ubComputeLoopIdx_ & (bufNum - 1)]);
        ubComputeLoopIdx_++;
    }
}
```

> **`ubComputeLoopIdx_ & (bufNum - 1)` 索引**：输出 buffer 的索引同样用按位与优化，与输入侧一致。

### 4.6 RegBase 路径的 UB 双缓冲（`bubpingpong_` / `bl1pingpong_`）

RegBase 路径（`reg_base_common.h`）使用独立的 `bubpingpong_`（UB 输入 buffer 数）与 `bl1pingpong_`（L1 BL1 buffer 数），二者解耦：

```cpp
bubpingpong_ = tiling_->BL1Pingpong;   // UB 输入 buffer 数（1/2/4）
bl1pingpong_ = tiling_->BL1Pingpong;   // L1 BL1 buffer 数（1/2/4）
```

- **`bubpingpong_`**：UB 输入侧（weight/scale/offset）的 buffer 数，决定 UB 内 ping-pong 深度。
- **`bl1pingpong_`**：L1 上 BL1（反量化后 weight）的 buffer 数，决定 AIV→AIC 的流水深度。
- **二者可不同**：如 `bubpingpong_=2` 输入 + `bl1pingpong_=4` 输出（A16W4 ND PerGroup）。

RegBase 的 UB 分配（`InitUbBuffer`，`reg_base_common.h:713-801`）按 `bubpingpong_` / `bl1pingpong_` 划分：

```cpp
// W4 NZ PerGroup：weightIn/weightOut 用 bubpingpong_ buffer
weightOutUb_ = LocalTensor<xType>(TPosition::VECOUT, 0, bubpingpong_ * vecWeightOutSize_);
weightInUb_ = LocalTensor<wType>(TPosition::VECIN, ..., bubpingpong_ * vecWeightInSize_);

// W4 ND PerGroup：weightOut 用 bl1pingpong_，weightIn 用 bubpingpong_
weightOutUb_ = LocalTensor<xType>(TPosition::VECOUT, 0, bl1pingpong_ * vecWeightOutSize_);
weightInUb_ = LocalTensor<wType>(TPosition::VECIN, ..., bubpingpong_ * vecWeightInSize_);
```

#### 4.6.1 A16W8 转置场景的 `vecPingpong_` 动态决策

A16W8 转置（`bTrans==true`）场景下，UB 输入/输出 buffer 数不再由 tiling 静态下发，而是在 `InitUbBuffer` 中根据 UB tile 大小与 L1 tile 大小的关系**动态决策**（`reg_base_common.h:761-763`）：

```cpp
// A16W8 bTrans 场景
vecPingpong_ = (tiling_->nBubSize < tiling_->matmulTiling.baseN || tiling_->kBubSize < kBL1Size_) ?
                   DOUBLE_BUFFER :
                   SINGLE_BUFFER;
```

| 条件 | `vecPingpong_` | 说明 |
|---|---|---|
| `nBubSize < baseN` 或 `kBubSize < kBL1Size` | 2（双缓冲） | UB tile 小于 L1 tile，需多轮 UB 计算才能填满一份 BL1，用双缓冲掩盖 UB 内部的多轮搬运 |
| `nBubSize >= baseN` 且 `kBubSize >= kBL1Size` | 1（单缓冲） | UB tile 与 L1 tile 一一对应，无需 ping-pong |

> **动态决策的原因**：A16W8 转置场景的 UB tile 大小（`nBubSize × kBubSize`）取决于 tiling 对 `nBubSize`/`kBubSize` 的切分。当 UB tile 小于 L1 tile 时，一份 BL1 需要多轮 UB 反量化才能填满，此时 UB 输入侧必须双缓冲以保证多轮搬运与计算重叠。反之，UB tile 与 L1 tile 一一对应时，单缓冲即可，省去同步开销。这是本算子中唯一一个**运行时根据 tiling 参数动态决定缓冲数**的场景，其他场景均由编译期模板或 tiling 静态字段决定。

### 4.7 UB 双缓冲的 bank 冲突规避

UB 的 bank 宽度为 32B，共 32 个 bank。双缓冲/四缓冲的跳写需避免 bank 冲突：

**`WEIGHT_F16_UB_NZ_STRIDE = 65`**（`basic_block_config.h:29`）：NZ 格式反量化后 weight 写回 UB 时，步长从 64 改为 65，错开 bank：

```cpp
constexpr static uint16_t WEIGHT_F16_UB_NZ_STRIDE = 65;
```

> **65 的由来**：NZ 内轴 C0=16（FP16/BF16），4 个 C0 块 = 64 元素 = 128B。64 元素恰使下一块对齐到同一 bank。步长 +1（65）使下一块偏移 2B，错开 bank。

**RegBase 的 `+1` 技巧**（`reg_base_common.h:740, 775`）：

```cpp
vecWeightOutSize_ = (CeilAlign(tiling_->kBubSize, BLOCK_CUBE) + 1) * tiling_->nBubSize;
//                                    ^^^                       ^^^
//                                    对齐到 BLOCK_CUBE           +1 错开 bank
```

> **`vsstb` 指令的 32B 约束**：`vsstb`（矢量存储带跨步）指令每次处理 32B 数据，为保证下一个 32B 不在同一个 bank，需多移动一个 32B 行。`+1` 即多预留一个 BLOCK_CUBE 行的空间。

### 4.8 CMCT 路径的 UB 双缓冲（库内托管）

CMCT（Adaptive Split / N-first）路径的 UB 由 CMCT 库的 `BlockPrologue` 托管，`cmct_convertor.h` 的 `ConfigBAntiquantScmc` 5 种特化定义 UB 配置：

| 特化条件 | `UB_OUT_BUF_NUM` | `UB_IN_SIZE` | `UB_OUT_SIZE` | 说明 |
|---|---|---|---|---|
| NZ + PerChannel | 4 | 112KB | 128KB | 输出 4 buffer |
| NZ + PerGroup（INT4） | 2 | 128KB | 64KB | 输出 2 buffer |
| ND + PerChannel/PerTensor | 2 | 174KB | 66KB | 输出 2 buffer |
| ND + MX | 2 | 128KB | 66KB | 输出 2 buffer |
| NZ + MX | 4 | 64KB | 128KB | 输出 4 buffer |

> **CMCT UB 托管**：`BlockPrologue` 内部管理 AIV 的 MTE2/V/MTE3 流水与 UB 多缓冲，开发者无需手动分配 UB。配置通过 `ConfigBAntiquantScmc` 的模板参数传入，与手写路径的 `UbBufferInfo` 等价但由库统一管理。

---

## 5. 跨核双缓冲同步（AIV ↔ AIC）

矢量核反量化路径的核心是 **AIV 生产反量化后的 weight（写入 L1 BL1），AIC 消费 weight（从 L1 BL1 读入 L0B 做 MMAD）**。跨核双缓冲通过 flag 同步协调 AIV 生产与 AIC 消费。

### 5.1 跨核同步 flag 体系

```cpp
// tool_arch35.h:54-59
static constexpr uint64_t SYNC_AIV_AIC_FLAG = 8;   // AIV→AIC 通用同步
static constexpr uint64_t SYNC_AIC_AIV_FLAG = 9;   // AIC→AIV 通用同步
static constexpr uint64_t SYNC_AIC_FIX_AIV_VF_FLAG = 3;  // AIC FIXP→AIV V（VCV Y 反量化）
static constexpr uint64_t SYNC_AIV_MTE3_AIC_FIX_FLAG = 4; // AIV MTE3→AIC FIXP（VCV weight）
static constexpr uint64_t SYNC_MODE4 = 4;
static constexpr uint64_t FLAG_ID_MAX = 16;   // flag 通道扩展基数
```

### 5.2 RegBase 路径的跨核双 flag 同步

RegBase 路径（`reg_base_common.h:225-316`）使用 `FLAG_ID_MAX`（16）扩展 flag 通道，实现双缓冲的精确同步：

```cpp
// AIV 通知 AIC：BL1[curBL1BufIdx] 已写好，AIC 可读
__aicore__ inline void NotifyCube() { CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE3>(1); }

// AIC 等待 AIV：BL1[bL1BufIdx] 已写好
__aicore__ inline void WaitForVector(uint64_t bL1BufIdx)
{
    if (likely(bl1pingpong_ == DOUBLE_BUFFER)) {
        if (bL1BufIdx == 1) {
            CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(1 + FLAG_ID_MAX);  // pong: flag 通道 17
        } else {
            CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(1);                // ping: flag 通道 1
        }
    }
}

// AIC 通知 AIV：BL1[bL1BufIdx] 已读完，AIV 可覆盖
__aicore__ inline void NotifyVector(uint64_t bL1BufIdx)
{
    if (likely(bl1pingpong_ == DOUBLE_BUFFER)) {
        if (bL1BufIdx == 1) {
            CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIV_AIC_FLAG + FLAG_ID_MAX);  // pong
        } else {
            CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIV_AIC_FLAG);                // ping
        }
    }
}

// AIV 等待 AIC：BL1 已读完
__aicore__ inline void WaitForCube() { CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE3>(SYNC_AIV_AIC_FLAG); }
```

**双 flag 机制**：

| BL1 buffer | AIV→AIC 通知 flag | AIC→AIV 通知 flag | 含义 |
|---|---|---|---|
| ping（idx=0） | `1` | `SYNC_AIV_AIC_FLAG`(8) | AIV 写完 ping → AIC 可读 ping |
| pong（idx=1） | `1 + FLAG_ID_MAX`(17) | `SYNC_AIV_AIC_FLAG + FLAG_ID_MAX`(24) | AIV 写完 pong → AIC 可读 pong |

> **`FLAG_ID_MAX` 扩展的作用**：单个 flag 通道只能传递「有/无」信号，无法区分 ping/pong。通过 `+ FLAG_ID_MAX` 偏移，ping 与 pong 各用独立的 flag 通道，AIC 能精确知道哪一份 buffer 已就绪。这是双缓冲跨核同步的关键设计。

### 5.3 RegBase 4-buffer 跨核同步

当 `bl1pingpong_ == 4`（W4 NZ 场景）时，跨核同步更复杂——使用双 flag 通道覆盖 4 份 buffer：

```cpp
// reg_base_common.h:229-234（WaitForVector，4 buffer 时）
if constexpr (IS_4BIT_WEIGHT || ...) {
    CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(1 + FLAG_ID_MAX);  // 等 pong 类
    CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(1);                 // 等 ping 类
    return;
}
```

**4-buffer 的 `EndWaitForCube`**（`reg_base_common.h:286-301`）：循环结束时需消耗所有遗留的同步信号，防止泄漏到下一个算子：

```cpp
__aicore__ inline void EndWaitForCube()
{
    if constexpr (IS_4BIT_WEIGHT || ...) {
        if (bl1pingpong_ == QUADRUPLE_BUFFER) {
            WaitForCube(); WaitForCube(); WaitForCube(); WaitForCube();  // 消耗 4 个遗留信号
        } else if (bl1pingpong_ == DOUBLE_BUFFER) {
            WaitForCube(); WaitForCube();                                  // 消耗 2 个遗留信号
        } else {
            WaitForCube();
        }
        return;
    }
}
```

> **遗留信号问题**：`InitSync`（`reg_base_common.h:2148-2166`）在循环开始前预发了 `NotifyVector`（为每个 buffer 发一个），使首轮 AIV 无需等待即可写入。循环结束时，这些预发的信号可能未被消费（取决于实际迭代次数），`EndWaitForCube` 负责消耗它们，否则会泄漏到下一个算子导致错误。

### 5.4 BasicBlock 路径的跨核双 flag 同步

BasicBlock 路径（`basic_block.h:284-328`）使用 `SYNC_AIC_AIV_FLAG`(9) 与 `SYNC_AIV_AIC_FLAG`(8) 配合 `FLAG_ID_MAX` 实现双 flag 跨核同步：

```cpp
// AIV→AIC：AIV 写完 WeightL1，通知 AIC 可读
__aicore__ inline void SetAivToAic() {
    CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE3>(SYNC_AIC_AIV_FLAG);   // flag 9
}

// AIC 等 AIV：WeightL1 已写好
__aicore__ inline void WaitAivToAic() {
#ifndef __DAV_310R6__
    CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIC_AIV_FLAG + FLAG_ID_MAX);  // flag 25（pong）
#endif
    CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIC_AIV_FLAG);                // flag 9（ping）
}

// AIC→AIV：AIC 读完 WeightL1，通知 AIV 可覆盖
__aicore__ inline void SetAicToAiv() {
#if !defined(__DAV_310R6__)
    CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIV_AIC_FLAG + FLAG_ID_MAX);  // flag 24（pong）
#endif
    CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIV_AIC_FLAG);                // flag 8（ping）
}

// AIV 等 AIC：WeightL1 已读完
__aicore__ inline void WaitAicToAiv() {
    CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE3>(SYNC_AIV_AIC_FLAG);   // flag 8
}
```

**BasicBlock 双 flag 时序**（`ComputeBasicBlockAivNdNkNzKn`，`basic_block.h:160-166`）：

```cpp
if (cvLoopIdx_ > 1) {
    WaitAicToAiv();   // 等 AIC 读完上一轮的 pong（cvLoopIdx-2）
}
vectorCompute_.WeightAntiQuantCompute(..., weightF16L1_[(cvLoopIdx_ & 1) * weightF16L1DbOffset_], ...);
SetAivToAic();       // 通知 AIC：当前轮已写好
```

> **`cvLoopIdx_ > 1` 守卫**：前两轮（cvLoopIdx=0, 1）无需等待 AIC，因为 ping 与 pong 都还未被 AIC 读取过。从第三轮（cvLoopIdx=2）开始，写入的 buffer 区域在两轮前被 AIC 读取，需等待 AIC 读完。这正是双缓冲「两份 buffer 交替」的体现——延迟 2 轮才需同步。

**BasicBlock `End` 收尾**（`basic_block.h:269-282`）：

```cpp
__aicore__ inline void End() {
    if ASCEND_IS_AIC {
        cubeCompute_.EndSync(cvLoopIdx_);
    } else {
        if (cvLoopIdx_ > 0) { WaitAicToAiv(); }   // 消耗遗留的 ping 信号
        if (cvLoopIdx_ > 1) { WaitAicToAiv(); }   // 消耗遗留的 pong 信号
        vectorCompute_.End();
    }
}
```

#### 5.4.1 `__DAV_310R6__` 平台的单 flag 退化

BasicBlock 路径的双 flag 同步在 `__DAV_310R6__`（Ascend 910-55 / 310R6）平台上退化为**单 flag**。从源码可见，`WaitAivToAic` 与 `SetAicToAiv` 中的 pong flag（`+ FLAG_ID_MAX`）被 `#ifndef __DAV_310R6__` 条件编译排除：

```cpp
// WaitAivToAic: 310R6 只 wait ping(flag 9)，非 310R6 先 wait pong(flag 25) 再 wait ping(flag 9)
#ifndef __DAV_310R6__
    CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIC_AIV_FLAG + FLAG_ID_MAX);  // pong: 非 310R6 才有
#endif
    CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIC_AIV_FLAG);                // ping: 所有平台

// SetAicToAiv: 310R6 只 set ping(flag 8)，非 310R6 先 set pong(flag 24) 再 set ping(flag 8)
#if !defined(__DAV_310R6__)
    CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIV_AIC_FLAG + FLAG_ID_MAX);   // pong: 非 310R6 才有
#endif
    CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIV_AIC_FLAG);                 // ping: 所有平台
```

| 平台 | `WaitAivToAic` | `SetAicToAiv` | 同步精度 |
|---|---|---|---|
| 非 310R6（950PR/950DT/V100） | wait pong(25) + ping(9) | set pong(24) + ping(8) | 精确区分 ping/pong 两份 buffer |
| 310R6（910-55/310R6） | wait ping(9) | set ping(8) | 仅单 flag，不区分 ping/pong |

> **310R6 单 flag 的正确性**：310R6 上 C:V 核比为 1:1（一个立方体核配一个矢量核），`ComputeBasicBlockAivNdKn` 中 `kMte2BaseSize = kbL1Size`（搬运消费比 1:1），AIV 与 AIC 严格交替执行。单 flag 的「有/无」信号已足够保证时序——AIV 写完通知 AIC（set 9），AIC 读完通知 AIV（set 8），无需区分 ping/pong。而非 310R6 平台 C:V 核比为 1:2（一个立方体核配两个矢量核），两份 WeightL1 buffer 可能被两个 AIV 交替写入，必须用双 flag 精确区分哪一份就绪。

> **`SetAivToAic` 的 flag 命名注意**：`SetAivToAic` 设置的是 `SYNC_AIC_AIV_FLAG`(9) 而非 `SYNC_AIV_AIC_FLAG`(8)。这是因为 flag 常量命名以「AIC↔AIV 通道」为语义单位，而非方向——`SYNC_AIC_AIV_FLAG`(9) 是 AIV→AIC 方向的「数据就绪」通道，`SYNC_AIV_AIC_FLAG`(8) 是 AIC→AIV 方向的「buffer 可覆盖」通道。

### 5.5 VCV 路径的跨核双 flag 同步

VCV 路径特殊之处在于 **双向数据流**：AIV 不仅向 AIC 提供 weight（AIV→AIC），AIC 还向 AIV 提供 L0C(INT32) 结果（AIC→AIV），由 AIV 做 Y 反量化。使用两对 flag：

| flag | 值 | 方向 | 含义 |
|---|---|---|---|
| `SYNC_AIV_MTE3_AIC_FIX_FLAG` | 4 | AIV MTE3 → AIC FIXP | AIV 写完 weight（INT8），AIC 可做 MMAD+FIXP |
| `SYNC_AIC_FIX_AIV_VF_FLAG` | 3 | AIC FIXP → AIV V | AIC 写完 L0C(INT32) 到 UB，AIV 可做 Y 反量化 |

> VCV 路径的双 flag 详细实现见 [arch35 矢量核详细介绍](arch35_vector_core.md) 与 [arch35 反量化详细介绍](arch35_antiquant.md)。

---

## 6. 跨核双缓冲的 InitSync 预发机制

### 6.1 预发原理

跨核双缓冲要求首轮 AIV 写入 BL1 时无需等待 AIC（因 AIC 尚未启动）。这通过 `InitSync` **预发**同步信号实现——在循环开始前，AIC 先为每份 BL1 buffer 发送一个「可写」通知给 AIV。

### 6.2 RegBase 的 InitSync

```cpp
// reg_base_common.h:2143-2210（InitSync）
if ASCEND_IS_AIC {
    // 预发 NotifyVector：为每份 BL1 buffer 发一个「AIC 已读完」通知
    if (bl1pingpong_ == 4) {
        NotifyVector(0); NotifyVector(1); NotifyVector(2); NotifyVector(3);
    } else if (bl1pingpong_ == 2) {
        NotifyVector(0); NotifyVector(1);
    } else {
        NotifyVector(0);
    }

    // 预发 AL1 的 MTE1_MTE2 flag：为每份 AL1 buffer 发一个「MTE1 已读完」通知
    if constexpr (MAX_AL1_BUF_NUM == 4) {
        SetFlag<HardEvent::MTE1_MTE2>(eventIdsMte1ToMte2[0]);
        SetFlag<HardEvent::MTE1_MTE2>(eventIdsMte1ToMte2[1]);
        SetFlag<HardEvent::MTE1_MTE2>(eventIdsMte1ToMte2[2]);
        SetFlag<HardEvent::MTE1_MTE2>(eventIdsMte1ToMte2[3]);
    } else {
        SetFlag<HardEvent::MTE1_MTE2>(eventIdsMte1ToMte2[0]);
        SetFlag<HardEvent::MTE1_MTE2>(eventIdsMte1ToMte2[1]);
    }

    // 预发 BiasL1 的 MTE1_MTE2 flag
    if (tiling_->matmulTiling.isBias) {
        SetFlag<HardEvent::MTE1_MTE2>(biasEventIdsMte1ToMte2[0]);
        if (biasPingPong_ > 1) { SetFlag<HardEvent::MTE1_MTE2>(biasEventIdsMte1ToMte2[1]); }
    }
} else {
    // AIV 侧：预发 V_MTE2 与 MTE3_V flag，使首轮 MTE2 无需等待
    for (int32_t idx = 0; idx < bubpingpong_; idx++) {
        SetFlag<HardEvent::V_MTE2>(idx);   // 预发「V 已完成」使首轮 MTE2 可写
    }
    for (int32_t idx = 0; idx < bl1pingpong_; idx++) {
        SetFlag<HardEvent::MTE3_V>(idx);   // 预发「MTE3 已搬完」使首轮 V 可写输出
    }
}
```

> **预发的作用**：双缓冲的首轮没有「上一轮」可等待，若不预发，首次 `WaitFlag` 会死锁。预发使首轮的 `WaitFlag` 立即通过，从第二轮开始才真正同步上一轮的生产/消费。

### 6.3 EndSync 收尾

`EndSync`（`reg_base_common.h:2212-2264`）在循环结束后消耗所有预发但未使用的 flag，并释放 EventID：

```cpp
if ASCEND_IS_AIV {
    // 消耗 InitSync 预发的 V_MTE2 与 MTE3_V flag
    for (int32_t idx = 0; idx < bubpingpong_; idx++) {
        WaitFlag<HardEvent::V_MTE2>(idx);
    }
    for (int32_t idx = 0; idx < bl1pingpong_; idx++) {
        WaitFlag<HardEvent::MTE3_V>(idx);
    }
    // 消耗 InitSync 预发的 NotifyVector（跨核）
    EndWaitForCube();
} else {
    // AIC 侧：消耗 MTE1_MTE2 flag 并释放 EventID
    WaitFlag<HardEvent::MTE1_MTE2>(eventIdsMte1ToMte2[0..3]);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_MTE2>(eventIdsMte1ToMte2[0..3]);
    // 消耗 BiasL1 的 flag
    if (tiling_->matmulTiling.isBias) {
        WaitFlag<HardEvent::MTE1_MTE2>(biasEventIdsMte1ToMte2[0..1]);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_MTE2>(biasEventIdsMte1ToMte2[0..1]);
    }
}
```

> **W4 NZ 的 EndSync 特例**：A16W4 NZ 场景下，`EndSync` 的 AIV 侧不按 `bubpingpong_`/`bl1pingpong_` 全量消耗，而是按实际迭代数计算消耗量（`reg_base_common.h:2219-2224`）：
> ```cpp
> int32_t buffNum = Min(nIter_ * tiling_->kSize / tiling_->kBubSize, static_cast<uint64_t>(bubpingpong_));
> for (int32_t idx = 0; idx < buffNum; idx++) {
>     WaitFlag<HardEvent::V_MTE2>(idx);
>     WaitFlag<HardEvent::MTE3_V>(idx);
> }
> ```
> 因 W4 NZ 的 V_MTE2/MTE3_V flag 是按实际 UB 迭代次数发放的，若迭代次数小于 `bubpingpong_`，则只有前 `buffNum` 个 flag 被发放，全量 Wait 会死锁。

#### 6.3.1 BasicBlock 立方体侧的 EndSync

BasicBlock 立方体侧的 `EndSync`（`cube_compute.h:273-290`）有独立的 flag 消耗逻辑，按 `cvLoopIdx` 区分消耗哪份 buffer 的 flag：

```cpp
__aicore__ inline void EndSync(uint64_t cvLoopIdx)
{
    // 考虑到只循环一次时，只需要同步wait第0块缓存。不止1次时，2个同步块都需要wait
    if (cvLoopIdx > 1 && al1DbNum_ > SINGLE_BUFFER_NUM) {
        WaitFlag<HardEvent::MTE1_MTE2>(tempEventIdsMte1ToMte2[cvLoopIdx & 1]);       // 当前块
    }
    if (cvLoopIdx > 0 && al1DbNum_ > SINGLE_BUFFER_NUM) {
        WaitFlag<HardEvent::MTE1_MTE2>(tempEventIdsMte1ToMte2[(cvLoopIdx + 1) & 1]); // 另一块
    }
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_MTE2>(tempEventIdsMte1ToMte2[0]);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_MTE2>(tempEventIdsMte1ToMte2[1]);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_MTE1>(cubeEventIdMte2ToMte1_);
}
```

| `cvLoopIdx` | `al1DbNum_` | Wait 的 flag | 说明 |
|---|---|---|---|
| 0（仅 1 轮） | 1（单缓冲） | 无 | 单缓冲无 MTE1_MTE2 flag 需消耗 |
| 1（2 轮） | 2（双缓冲） | `(1+1)&1`=0 | 只需 wait ping 块（pong 块的 flag 未使用） |
| ≥2（多轮） | 2（双缓冲） | `cvLoopIdx&1` + `(cvLoopIdx+1)&1` | 两块 flag 都需 wait |

> **`cvLoopIdx & 1` 与 `(cvLoopIdx+1) & 1` 的含义**：循环结束时，最后写入的 AL1 块是 `cvLoopIdx & 1`，另一块是 `(cvLoopIdx+1) & 1`。两块的 MTE1_MTE2 flag 都需要消耗，但顺序不同——先 wait 当前块（可能还在被 MMAD 读），再 wait 另一块。单轮（`cvLoopIdx==0`）时双缓冲未真正启动，无需 wait。

---

## 7. 各路径双缓冲对照

### 7.1 四层双缓冲对照表

| 层级 | RegBase | BasicBlock | CMCT | VCV | ASW | IterBatch |
|---|---|---|---|---|---|---|
| **L0 双缓冲** | `dbL0A/B=2`，`dbL0C` 条件 | `dbL0A/B=2`，`dbL0C` 条件 | `dbL0A/B=2`，`dbL0C=1` | `dbL0A/B=2`，`dbL0C` 条件 | `dbL0A/B=2`，`dbL0C` 条件 | `dbL0A/B=2`，`dbL0C` 条件 |
| **L1 双缓冲** | 1/2/4 buffer 自管 | 2 buffer（`cvLoopIdx&1`） | 库托管（`depthA1=stepKa×2`） | 2 buffer | 库托管（`depthA1≥2`） | 库托管（`depthA1≥2`） |
| **UB 输入双缓冲** | `bubpingpong_`(1/2/4) | `ubMte2BufferNum`(2/4) | 库托管 | `ubMte2BufferNum`(2/4) | 不使用 UB | 不使用 UB |
| **UB 输出双缓冲** | `bl1pingpong_`(1/2/4) | 2(ND)/4(NZ) | 库托管 | 4(NZ) | 不使用 UB | 不使用 UB |
| **跨核双缓冲** | 双 flag + `FLAG_ID_MAX` | 双 flag + `FLAG_ID_MAX` | 库内托管 | 双向双 flag | 不需要（AIC_ONLY） | 不需要（AIC_ONLY） |

### 7.2 缓冲数决策对照

| 决策因素 | RegBase | BasicBlock | ASW/IterBatch |
|---|---|---|---|
| **A 全载** | `al1pingpong_=1` | `al1DbNum_=1` | `depthA1=stepKa`（单缓冲） |
| **A 非全载** | `al1pingpong_=2` 或 4 | `al1DbNum_=2` | `depthA1=stepKa×DB_SIZE`（双缓冲） |
| **W4 NZ** | BL1 最多 4 buffer | 输出 4 buffer | 库内 4 buffer |
| **W8 非转置** | BL1 最多 4 buffer | 输出 2 buffer | 库内 2 buffer |
| **3 buffer** | 禁用，降级为 2 | 禁用，降级为 2 | N/A |
| **dbL0C** | `baseM×baseN×8≤256K`→2 | 同 RegBase | 恒 1 |
| **dbL0A/B** | 恒 2 | 恒 2 | 恒 2 |

---

## 8. 端到端双缓冲数据流

### 8.1 RegBase 路径四层双缓冲流水

以 RegBase 路径 `bl1pingpong_=2, al1pingpong_=2, bubpingpong_=2, dbL0A/B=2, dbL0C=2` 为例，展示四层双缓冲的完整流水：

```
AIV 核:
  MTE2: [GM→UB_in_ping][GM→UB_in_pong][GM→UB_in_ping]...
  V:                    [反量化→UB_out_ping][反量化→UB_out_pong]...
  MTE3:                                    [UB_out→L1_BL1_ping][UB_out→L1_BL1_pong]...
  跨核:   NotifyCube(0)→    NotifyCube(1)→    (通知 AIC 可读 BL1)

AIC 核:
  跨核:   WaitForVector(0)←   WaitForVector(1)←   (等待 AIV 写完 BL1)
  MTE2: [GM→L1_AL1_ping][GM→L1_AL1_pong][GM→L1_AL1_ping]...
  MTE1: [L1→L0A_ping/ L0B_ping][L1→L0A_pong/ L0B_pong]...
  MMAD:                         [A_ping×B_ping→L0C_ping][A_pong×B_pong→L0C_pong]...
  FIXP:                                                  [L0C_ping→GM][L0C_pong→GM]...
  跨核:   NotifyVector(0)→    NotifyVector(1)→    (通知 AIV 可覆盖 BL1)
```

### 8.2 BasicBlock 路径双缓冲流水

BasicBlock 路径以 `cvLoopIdx_` 驱动 WeightL1 与 AL1 的 ping-pong：

```
AIV 核 (ComputeBasicBlockAivNdNkNzKn):
  cvLoopIdx=0: WaitVToMTE2(无需) → CopyGmToUb → WeightAntiQuantCompute→WeightL1[ping] → SetAivToAic
  cvLoopIdx=1: WaitVToMTE2       → CopyGmToUb → WeightAntiQuantCompute→WeightL1[pong] → SetAivToAic
  cvLoopIdx=2: WaitAicToAiv(等AIC读完ping) → WaitVToMTE2 → CopyGmToUb → WeightAntiQuantCompute→WeightL1[ping] → SetAivToAic
  ...

AIC 核 (ComputeBasicBlockAic):
  cvLoopIdx=0: WaitMTE1ToMTE2(无需) → CopyA→L1[ping] → WaitAivToAic → LaunchMatmul(WeightL1[ping]) → SetAicToAiv
  cvLoopIdx=1: WaitMTE1ToMTE2       → CopyA→L1[pong] → WaitAivToAic → LaunchMatmul(WeightL1[pong]) → SetAicToAiv
  cvLoopIdx=2: WaitMTE1ToMTE2       → CopyA→L1[ping] → WaitAivToAic → LaunchMatmul(WeightL1[ping]) → SetAicToAiv
  ...
```

> **AIV 与 AIC 的 `cvLoopIdx_` 同步**：两侧共享同一 `cvLoopIdx_` 计数器语义（虽是各自维护的成员变量），通过 `SetAivToAic`/`WaitAivToAic`/`SetAicToAiv`/`WaitAicToAiv` 双 flag 保证两侧的 ping/pong 时序一致。AIV 写 ping 时 AIC 读 pong，反之亦然。

### 8.3 ASW 路径库托管双缓冲

ASW 路径（`adaptive_sliding_window.h`）的 L0/L1 双缓冲完全由 `MatmulImpl` 库托管，kernel 仅调用高层 API：

```cpp
// adaptive_sliding_window.h:208-223（SetMMParaAndCompute）
mm_.SetQuantScalar(block_.offset_.scaleScalar);   // 或 SetQuantVector
mm_.SetBias(biasGlobal_[block_.offset_.offsetBias]);
mm_.SetTensorA(aGlobal_[block_.offset_.offsetA], aTrans);
mm_.SetTensorB(bGlobal_[block_.offset_.offsetB], bTrans);
mm_.Iterate();      // 库内部完成 GM→L1(ping-pong)→L0(ping-pong)→MMAD→L0C(ping-pong)→GM
mm_.GetTensorC(cGlobal_[block_.offset_.offsetC]);
```

> **库托管的双缓冲**：`MatmulImpl` 根据 `TCubeTiling` 中的 `depthA1`/`depthB1`/`stepKa`/`stepKb`/`dbL0A`/`dbL0B`/`dbL0C` 自动完成 L1 与 L0 的 ping-pong 调度，开发者无需手动管理同步。

---

## 9. 性能调优要点

### 9.1 缓冲数选择对性能的影响

| 因素 | 影响 | 调优建议 |
|---|---|---|
| **缓冲数过少（1）** | 搬运与计算串行，大量空闲气泡 | 仅在数据全载时使用单缓冲 |
| **缓冲数过多（4）** | 单 buffer 过小，MTE2 单次搬运量不足；UB 碎片化 | 大 K 场景用 4 buffer，小 K 用 2 buffer |
| **dbL0C=1** | MMAD 与 FIXP 串行，L0C 成为瓶颈 | 优先保证 `baseM×baseN ≤ 32768` 以开启 dbL0C=2 |
| **跨核同步开销** | 每轮 ping-pong 切换需 CrossCoreSet/WaitFlag | 大 baseN/baseK 减少轮次，降低同步频率 |

### 9.2 `TEMPLATE_CUSTOM` 7 种配置的选择

7 种 `VEC_ANTIQUANT_CONFIGS` 对应不同 (batch, K) 场景的 UB 缓冲数与搬运粒度组合：

| 配置 | `ubMte2BufferNum` | `ubMte2InnerSize` | 适用场景 |
|---|---|---|---|
| idx 0 | 2 | 512 | 通用默认，平衡流水深度与搬运量 |
| idx 1 | 4 | 512 | 大 K 场景，加深流水 |
| idx 2 | 2 | 1024 | 小 K 大 N 场景，增大单次搬运量 |
| idx 3 | 4 | 256 | 大 batch 场景，4 buffer 掩盖多 batch 延迟 |
| idx 5 | 2 | 256 | 小 K 小 N 场景（310R6 默认） |
| idx 6 | 4 | 1024 | 大 K 大 N 场景，最大吞吐 |

Host 侧 tiling 根据张量形状与硬件配置选择最优的 `TEMPLATE_CUSTOM`，直接影响 UB 双缓冲的流水深度。

### 9.3 bank 冲突规避与双缓冲的协作

双缓冲/四缓冲的 ping-pong 跳写可能触发 UB bank 冲突。本算子通过两种手段规避：

1. **`WEIGHT_F16_UB_NZ_STRIDE = 65`**：NZ 输出步长 +1 错开 bank（§4.7）。
2. **4-buffer 交错半区布局**：BL1 的 P0/P2 与 P1/P3 分居 L1 两个 256KB 半区，AIC 读 AL1_P0 时 AIV 写 BL1_P1 位于不同半区，避免 L1 bank 冲突（§3.2.2）。

> **双缓冲与 bank 冲突的矛盾**：双缓冲要求两份 buffer 物理隔离以并行访问，但若两份 buffer 恰好对齐到同一组 bank，反而引入冲突。交错布局与步长偏移是解决这一矛盾的关键设计。

---

## 10. 关键源码索引

### 10.1 双缓冲常量与配置

| 文件 | 关键内容 |
|---|---|
| `op_kernel/arch35/tool_arch35.h:42-44` | `QUADRUPLE_BUFFER_NUM=4`、`DOUBLE_BUFFER_NUM=2`、`SINGLE_BUFFER_NUM=1` |
| `op_kernel/arch35/tool_arch35.h:45` | `L1_SIZE=512`（KB） |
| `op_kernel/arch35/tool_arch35.h:54-59` | 跨核同步 flag 常量、`FLAG_ID_MAX=16` |
| `op_kernel/arch35/weight_quant_batch_matmul_v2.cpp:74-82` | `VEC_ANTIQUANT_CONFIGS` 7 种 UB 缓冲配置 |
| `op_kernel/arch35/n_first/basic_block_config.h:29` | `WEIGHT_F16_UB_NZ_STRIDE=65`（bank 冲突规避） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_reg_base_tiling.cpp:29` | `DB_BUFFER=2` |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.h:28-30` | `BUFF_NUM_2/3/4` |

### 10.2 L1 双缓冲实现

| 文件 | 关键内容 |
|---|---|
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h:71-105` | `GetMaxAL1BufNum`/`GetMaxBubOutBufNum` 编译期缓冲数上限 |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h:550-558` | `Init` 中 `al1pingpong_`/`bl1pingpong_`/`bubpingpong_` 赋值 |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h:589-709` | `InitL1Buffer` 1/2/4 buffer 布局分配（含 AL1 1-buffer 特例） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h:1714-1720` | `BL1ProcessKN1Vs1` 4-buffer 运行时偏移 |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h:2266-2295` | `PostProcess` 缓冲索引轮转 |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h:79-88` | `weightF16L1DbOffset_` WeightL1 双缓冲偏移（含 int8 504KB 特例） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h:348-407` | `Init` 立方体侧 L1 布局（3 种场景：int8/bias/其他） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h:390-399` | `al1DbNum_` 单/双缓冲决策 |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h:100-107` | `CheckMaxSpace` 全载容量校验（A0/A1 交错判定） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h:186-226` | `CopyAGmToL1SingleBuffer` 全载 A0/A1 交错搬运 |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h:163-183` | `WaitMTE1ToMTE2`/`SetMTE1ToMTE2` L1 双缓冲同步 |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h:273-290` | `EndSync` 立方体侧收尾（按 cvLoopIdx 消耗 flag） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h:293-299` | `ClearAFullLoadFlag` 全载单缓冲遗留信号清除 |

### 10.3 UB 双缓冲实现

| 文件 | 关键内容 |
|---|---|
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vec_compute.h:327-353` | `WaitVToMTE2`/`SetVToMTE2` UB 输入多缓冲覆盖同步（按位与优化） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vec_compute.h:597-646` | `WeightAntiQuantCompute` 五步流水（Wait→Process→SetFlag→MTE3→SetFlag） |
| `op_kernel/arch35/n_first/basic_block_config.h:76-89` | `UbBufferInfo` 结构（输入/输出 buffer 数解耦） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h:713-801` | `InitUbBuffer` RegBase UB 分配（`bubpingpong_`/`bl1pingpong_`/`vecPingpong_`） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h:761-763` | A16W8 转置 `vecPingpong_` 动态缓冲数决策 |
| `op_kernel/arch35/cmct_convertor.h` | `ConfigBAntiquantScmc` 5 特化（CMCT 库托管 UB buffer 数） |

### 10.4 跨核双缓冲同步

| 文件 | 关键内容 |
|---|---|
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h:225-316` | `NotifyCube`/`WaitForVector`/`NotifyVector`/`WaitForCube`/`EndWaitForCube` |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h:2143-2210` | `InitSync` 预发机制 |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h:2212-2264` | `EndSync` 收尾（消耗遗留 flag，含 W4 NZ 特例） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h:284-328` | `SetAivToAic`/`WaitAivToAic`/`SetAicToAiv`/`WaitAicToAiv` 双 flag（含 `__DAV_310R6__` 单 flag 退化） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h:160-166` | `cvLoopIdx_ > 1` 守卫的双缓冲同步时序 |

### 10.5 Host 侧双缓冲决策

| 文件 | 关键内容 |
|---|---|
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_reg_base_tiling.cpp:215-221` | `dbL0A/dbL0B=2`、`dbL0C` 条件决策 |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp:516-550` | `GetL1Param` 缓冲数决策（全载→1，非全载→2/4，3 禁用） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp:221-225` | ASW `dbL0c` 条件决策 |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp:234-255` | `CalL1TilingDepth`/`CalStepKs`（depthA1/B1 ≥ 2，stepK = depth/DB_SIZE） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp:226-228` | Adaptive Split `dbL0A/B=2`、`dbL0C=1` |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp:234-237` | `depthA1=stepKa×DOUBLE_BUFFER_NUM`（双缓冲） |

---

## 11. 相关文档

- [arch35 平台总览](arch35_overview.md)
- [arch35 L0（L0A/L0B/L0C）详细介绍](arch35_l0.md)
- [arch35 L1（TSCM）详细介绍](arch35_l1.md)
- [arch35 平台 Unified Buffer（UB）详细介绍](arch35_ub.md)
- [arch35 矢量核（Vector Core / AIV）详细介绍](arch35_vector_core.md)
- [arch35 立方体核（Cube Core / AIC）详细介绍](arch35_cube_core.md)
- [arch35 反量化（AntiQuant）详细介绍](arch35_antiquant.md)
- [arch35 FixPipe 详细介绍](arch35_fixpipe.md)
- [arch35 寄存器详细介绍](arch35_registers.md)
- [arch35 Tiling 详细介绍](arch35_tiling.md)
