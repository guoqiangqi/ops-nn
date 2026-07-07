# arch35 核间同步（Cross-Core Synchronization）详细介绍

> 本文档详细介绍 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台，子型号 `__DAV_310R6__` 即 Ascend 910-55 / 310R6）上的**核间同步机制**，包括 AIC/AIV 异构核的物理隔离与共享通路、核内管道 HardEvent 同步基础及其与跨核 flag 的耦合（AIV 生产者 MTE2→V→MTE3 链 / AIC 消费者 MTE2→MTE1→MMAD 链）、跨核 `CrossCoreSetFlag`/`CrossCoreWaitFlag` 原语、同步常量体系与 `SYNC_MODE` 模式、`FLAG_ID_MAX = 16` 双 flag 扩展机制及其「ping/pong 区分」与「双子核同步」双重语义、`CopyUb2L1` 双子核 N/K 切分派发（双 flag 同步的物理根源）、五条 Tiling 路径（RegBase / BasicBlock / VCV / Custom Backward / ASW-IterBatch）的跨核同步实现、`InitSync` 预发与 `EndSync` 收尾机制、`__DAV_310R6__` 单子核退化，以及端到端同步时序。
>
> 核间同步是本算子**所有矢量核反量化路径**（RegBase / BasicBlock / VCV / Custom Backward）能正确流水的前提——AIV（矢量核）在 UB 内把低比特 weight 反量化为 FP16/BF16 后写入 L1，AIC（立方体核）再从 L1 读入 L0B 做 MMAD。两个物理独立的核通过 L1 共享数据、通过跨核 flag 协调生产/消费时序。VCV 路径更特殊——存在 AIV→AIC（weight）与 AIC→AIV（L0C INT32 结果）**双向数据流**，需 4 套 flag 解耦同步。
>
> 相关源码位置：
> - `op_kernel/arch35/tool_arch35.h:53-59`：跨核同步常量 `SYNC_AIV_AIC_FLAG=8`、`SYNC_AIC_AIV_FLAG=9`、`SYNC_AIC_FIX_AIV_VF_FLAG=3`、`SYNC_AIV_MTE3_AIC_FIX_FLAG=4`、`SYNC_MODE4=4`、`FLAG_ID_MAX=16`
> - `op_kernel/tool.h:151-164`：通用同步常量 `SYNC_MODE0=0`、`SYNC_MODE2=2`、`SYNC_AIV_ONLY_ALL_FLAG=6`、`SYNC_AIC_ONLY_ALL_FLAG=7`、`SYNC_*_CONFIG` 编码
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h:225-316`：RegBase 路径 `NotifyCube`/`WaitForVector`/`NotifyVector`/`WaitForCube`/`EndWaitForCube`（4 场景分派 + `FLAG_ID_MAX` 双重语义）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h:438`：RegBase 局部重定义 `SYNC_AIV_AIC_FLAG = 2`（覆盖全局 8）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h:2131-2138`：RegBase `VectorProcess`（`WaitForCube`→`BL1Process`→`NotifyCube` 三步）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h:2140-2210`：RegBase `InitSync` 预发机制
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h:2212-2264`：RegBase `EndSync` 收尾（含 W4 NZ 特例）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h:2266-2295`：RegBase `PostProcess` 缓冲索引轮转 + `NotifyVector`
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h:284-328`：BasicBlock `SetAivToAic`/`WaitAivToAic`/`SetAicToAiv`/`WaitAicToAiv`（双 flag + `__DAV_310R6__` 单 flag 退化）
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h:160-166、214-220`：BasicBlock `cvLoopIdx_ > 1` 守卫
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h:269-282`：BasicBlock `End` 收尾
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h:54-86`：VCV 模板化双 flag（`SetAivToAic<pipe>`/`WaitAicToAiv<pipe>`）
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h:158-186、254-284`：VCV weight 同步 + Y 反量化移交
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h:163-183、273-299`：AIC 侧 `WaitMTE1ToMTE2`/`SetMTE1ToMTE2`/`EndSync`/`ClearAFullLoadFlag`
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vec_compute.h:324-354`：AIV 侧 `WaitVToMTE2`/`SetVToMTE2`（UB 输入多缓冲覆盖同步）
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vec_compute.h:597-646`：`WeightAntiQuantCompute` 五步流水
> - `op_kernel/weight_quant_batch_matmul_v2_common.h:135-147`：Custom 路径 `NotifyCube`/`NotifyVector`/`WaitForVector`/`WaitForCube`/`WaitFlagDevLocal`
> - `op_kernel/weight_quant_batch_matmul_v2_custom_weight_nz.h:560-566、624-641、714-767`：Custom Backward 双模式同步（`SYNC_MODE0` + `SYNC_MODE2`）
> - `op_kernel/weight_quant_batch_matmul_v2_adaptive_sliding_window.h` / `weight_quant_batch_matmul_v2_iterbatch.h`：ASW/IterBatch 路径 `AIC_ONLY`（无跨核同步）

---

## 1. 为什么需要核间同步

### 1.1 AIC 与 AIV 的物理隔离

arch35 是一颗 **AIC（立方体核）+ AIV（矢量核）异构混合** 的 NPU 芯片。每个 AI Core 包含一个 AIC 与若干 AIV，二者是**物理独立的执行单元**：

```
                    ┌──────────────────────── arch35 AI Core ────────────────────────┐
                    │                                                                  │
   GM (HBM) ──MTE2──▶ L2 Cache（全核共享）──MTE2──▶ L1 / TSCM（512KB，AIC/AIV 共享） │
                    │                                  ▲                ▲               │
                    │                                  │                │               │
                    │                      ┌───────────┴────┐  ┌────────┴────────┐      │
                    │                      │   AIC（Cube）   │  │   AIV（Vector）  │      │
                    │                      │  独立 PC/寄存器  │  │  独立 PC/寄存器  │      │
                    │                      │  MTE1→MMAD→FIXP │  │  MTE2→V→MTE3    │      │
                    │                      │  L0A/L0B/L0C    │  │  UB(248KB,私有)  │      │
                    │                      │  双子核(SUB=2)  │  │  双子核(SUB=2)  │      │
                    │                      └─────────────────┘  └─────────────────┘      │
                    └──────────────────────────────────────────────────────────────────┘
```

| 特征 | AIC（Cube） | AIV（Vector） |
|---|---|---|
| 独立 PC / 寄存器堆 | 是 | 是 |
| 私有 UB | **否**（AIC 不能访问 UB） | 是（248KB） |
| 私有 L0A/L0B/L0C | 是 | 否 |
| **共享 L1（TSCM）** | **是** | **是** |
| 核间数据通路 | L1 | L1 |
| 核间同步手段 | `CrossCoreSetFlag`/`CrossCoreWaitFlag` | `CrossCoreSetFlag`/`CrossCoreWaitFlag` |

> **关键约束**：AIC 与 AIV 各有独立的程序计数器（PC）与执行流，**软件层面无法假设两者的执行顺序**。二者唯一的物理共享通路是 L1（TSCM）。因此当 AIV 把反量化后的 weight 写入 L1、AIC 再从 L1 读取时，**必须通过软件同步原语显式协调时序**——否则 AIC 可能读到未写完的数据，或 AIV 覆盖 AIC 还在用的数据。

### 1.2 算子中的核间数据流

`WeightQuantBatchMatmulV2` 的矢量核反量化路径中，AIC 与 AIV 的协作模式如下：

```
矢量核反量化路径（RegBase / BasicBlock / Custom）:
  GM(weight低比特) ──AIV MTE2──▶ AIV UB ──AIV V(反量化)──▶ AIV UB(FP16) ──AIV MTE3──▶ L1(BL1)
                                                                                              │
                                                              AIC MTE1 ◀────────────────────┘
                                                              AIC L0B(FP16)
                                                              AIC MMAD: L0A×L0B → L0C
                                                              AIC FIXP: L0C → GM(y)
```

- **AIV 是生产者**：把低比特 weight 反量化为 FP16/BF16，经 MTE3 管道写入 L1 的 BL1 区。
- **AIC 是消费者**：经 MTE1 管道从 L1 的 BL1 区读入 L0B，做 MMAD。
- **同步需求**：AIC 必须等 AIV 写完才能读；AIV 必须等 AIC 读完才能覆盖（双缓冲 ping-pong 的前提）。

### 1.3 VCV 路径的双向数据流

VCV（Vector-Cube-Vector）路径更复杂——存在**双向数据流**：

```
VCV 路径:
  ① weight 方向（AIV→AIC）:
     GM(weight INT4/INT8) ──AIV──▶ L1(weightS8, INT8) ──AIC──▶ L0B(INT8) ──MMAD──▶ L0C(INT32)

  ② Y 结果方向（AIC→AIV）:
     AIC L0C(INT32) ──AIC FIXP──▶ UB(ubOutputS32Buffer_, INT32) ──AIV V(Y反量化)──▶ UB(FP16) ──AIV MTE3──▶ GM(y)
```

- **AIV 既是 weight 生产者，又是 Y 结果消费者**。
- 需**两对 flag** 分别同步 weight 移交（AIV→AIC）与 Y 结果移交（AIC→AIV），实现解耦流水。

### 1.4 FixPipe 路径无需核间同步

ASW / IterBatch 路径采用 FixPipe 硬件反量化，**AIV 不参与**——`Init` 与 `Process` 入口处直接 `if ASCEND_IS_AIV { return; }` 提前退出（`weight_quant_batch_matmul_v2_adaptive_sliding_window.h:100-102、135-137`，`weight_quant_batch_matmul_v2_iterbatch.h` 同构），反量化在 AIC 的 L0C→GM 阶段由硬件完成（`quantType` 由 `QuantType` 控制，走 FixPipe 的 scale/offset 表）。

```cpp
// weight_quant_batch_matmul_v2_adaptive_sliding_window.h
__aicore__ inline void Init(...) {
    if ASCEND_IS_AIV { return; }   // AIV 直接退出，无任何跨核 flag
    ...
}
__aicore__ inline void Process() {
    if ASCEND_IS_AIV { return; }   // 整个算子在 AIC 单核内完成
    ...
}
```

> 故这两条路径**无任何 `CrossCoreSetFlag`/`CrossCoreWaitFlag` 调用**，是纯 AIC_ONLY 路径。本文档后续章节均不涉及。判定一条 tiling 路径是否需要核间同步，最直接的方式是 grep `CrossCore` —— ASW/IterBatch 的 arch35 实现中该符号出现次数为 0。

---

## 2. 同步原语与常量体系

### 2.1 核内管道同步：HardEvent

arch35 计算核内部按**管道（Pipe）**组织，不同管道通过 `HardEvent` 同步（`SetFlag<HardEvent::X_Y>` / `WaitFlag<HardEvent::X_Y>`），这是**核内**同步，不跨核：

| 核 | 管道流水 | HardEvent |
|---|---|---|
| AIV | MTE2 → V → MTE3 | `MTE2_V`、`V_MTE2`、`V_MTE3`、`MTE3_V` |
| AIC | MTE2 → MTE1 → MMAD → FIXP | `MTE2_MTE1`、`MTE1_MTE2`、`MMAD_*`、`FIXP_*` |

> 核内 HardEvent 是跨核同步的基础——跨核 flag 最终要落到具体管道上（如 `CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE3>` 表示在 AIV 的 MTE3 管道 set flag）。详见 [arch35 双缓冲详细介绍](arch35_double_buffer.md) §4。

#### 2.1.1 核内管道与跨核 flag 的耦合

跨核同步并非孤立存在，而是嵌入在核内管道流水之中。理解这一耦合，才能看懂「为什么 `NotifyCube` 必须挂在 `PIPE_MTE3`、`WaitForVector` 必须挂在 `PIPE_MTE1`」。

**AIV 生产者侧（weight 反量化）的完整管道链**（`vec_compute.h` 的 `WeightAntiQuantCompute` 五步 + 外层 `ComputeBasicBlockAiv*`）：

```
AIV 管道链（每轮 cvLoop）:
  ┌─ MTE2: CopyGmToUb  (GM 低比特 weight → UB)
  │        ↑ WaitVToMTE2 (HardEvent::V_MTE2，等上一轮 V 用完 UB)
  ├─ V:    WeightAntiQuantProcess (UB 内反量化 INT4/INT8 → FP16/BF16)
  │        ↑ WaitFlag<MTE3_V> (等上一轮 MTE3 用完输出 UB)
  ├─ V→MTE3 同步: SetFlag<V_MTE3> + WaitFlag<V_MTE3> (V 算完→MTE3 可搬)
  ├─ MTE3: WeightHighBitUbToL1 (UB FP16 → L1 BL1)
  │        ↓ 此 MTE3 完成后，整轮 weight 才算"写好"
  └─ SetFlag<MTE3_V> (通知本核 V：MTE3 已搬完，UB 可复用)

  紧接 SetAivToAic / NotifyCube:
     CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE3>(flag)   ← 挂在 MTE3 管道
     语义：MTE3 把 weight 写入 L1 完成 ⇒ 通知 AIC 可读
```

> **为什么 `NotifyCube`/`SetAivToAic` 挂在 `PIPE_MTE3`**：跨核 set flag 必须挂在「数据真正写完的那个管道」上。weight 是经 MTE3 管道从 UB 搬到 L1 的，只有 MTE3 完成后才算就绪。若挂在 V 管道，AIC 会收到「V 算完但 MTE3 还没搬」的错误信号。

**AIC 消费者侧（MMAD）的完整管道链**（`cube_compute.h` 的 `ComputeBasicBlockAic`）：

```
AIC 管道链（每轮 cvLoop）:
  ┌─ MTE2: CopyAAndBiasGmToL1 (GM A/Bias → L1 AL1/BiasL1)
  │        SetFlag<MTE2_MTE1> + WaitFlag<MTE2_MTE1> (MTE2 搬完→MTE1 可读)
  ├─ MTE1: LoadData (L1 BL1 → L0B)
  │        ↑ WaitForVector / WaitAivToAic (CrossCoreWaitFlag<PIPE_MTE1>)
  │          语义：MTE1 要从 L1 读 weight 前，先等 AIV 写完
  ├─ MMAD: L0A × L0B → L0C
  └─ FIXP: L0C → GM (或 VCV 路径 L0C → UB)

  紧接 SetAicToAiv / NotifyVector:
     CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE1>(flag)   ← 挂在 MTE1 管道
     语义：MTE1 把 L1 weight 读入 L0B 完成 ⇒ L1 可被 AIV 覆盖
```

> **为什么 `WaitForVector`/`WaitAivToAic` 与 `NotifyVector`/`SetAicToAiv` 都挂在 `PIPE_MTE1`**：weight 在 AIC 侧由 MTE1 管道消费（L1→L0B）。wait 必须在 MTE1 读之前阻塞，set 必须在 MTE1 读完成后发出——二者都绑定到 MTE1 才能精确表达「读前等、读后通知」。

| 跨核原语 | 挂载管道 | 管道语义 | 数据里程碑 |
|---|---|---|---|
| `NotifyCube`/`SetAivToAic`（AIV→AIC） | AIV `PIPE_MTE3` | MTE3: UB→L1 | weight 已写入 L1（就绪） |
| `WaitForVector`/`WaitAivToAic`（AIC←AIV） | AIC `PIPE_MTE1` | MTE1: L1→L0B | 读 weight 前 wait |
| `NotifyVector`/`SetAicToAiv`（AIC→AIV） | AIC `PIPE_MTE1` | MTE1: L1→L0B | weight 已读入 L0B（L1 可覆盖） |
| `WaitForCube`/`WaitAicToAiv`（AIV←AIC） | AIV `PIPE_MTE3` | MTE3: UB→L1 | 写下一份前 wait（VCV 的 Y 同步则挂 `PIPE_FIX`/`PIPE_V`） |

> **总括**：核内 HardEvent 保证「本核管道内数据时序」，跨核 flag 把这一时序**传递给对端核的对应管道**。二者是同一同步链的两个环节——AIV 的 MTE3 完成事件，经跨核 flag 传递，变成 AIC 的 MTE1 启动条件。

### 2.2 跨核同步原语：CrossCoreSetFlag / CrossCoreWaitFlag

跨核同步通过两个核心 API：

```cpp
// 在当前核的指定管道上 set 一个跨核 flag（通知对端核）
CrossCoreSetFlag<SYNC_MODE, PIPE_X>(flagID);

// 在当前核的指定管道上 wait 一个跨核 flag（等待对端核通知）
CrossCoreWaitFlag<SYNC_MODE, PIPE_Y>(flagID);
```

| 参数 | 含义 | 取值 |
|---|---|---|
| `SYNC_MODE` | 同步模式 | `SYNC_MODE0`(0)、`SYNC_MODE2`(2)、`SYNC_MODE4`(4) |
| `PIPE_X` / `PIPE_Y` | set/wait 所在管道 | `PIPE_MTE2`、`PIPE_MTE1`、`PIPE_MTE3`、`PIPE_V`、`PIPE_FIX` 等 |
| `flagID` | flag 通道号 | 0~31（受 `FLAG_ID_MAX=16` 扩展约束） |

**语义**：
- `CrossCoreSetFlag<MODE, PIPE_X>(flag)`：在**本核**的 `PIPE_X` 管道执行流到达此处时，向对端核发送一个 `flag` 信号。
- `CrossCoreWaitFlag<MODE, PIPE_Y>(flag)`：在**本核**的 `PIPE_Y` 管道执行流到达此处时，阻塞等待对端核发来的 `flag` 信号。

> **管道绑定的意义**：跨核 flag 绑定到具体管道，意味着信号在**该管道的指令流**中生效，而非整个核。例如 AIV 在 MTE3 管道 set flag，表示「MTE3 把 weight 写入 L1 完成后」才发信号；AIC 在 MTE1 管道 wait flag，表示「MTE1 要从 L1 读 weight 前」等待信号。这保证了同步的精确性——不会因为 AIV 的 V 管道还在算下一块就误以为 weight 已就绪。

### 2.3 SYNC_MODE 同步模式

`tool.h:151-153` 与 `tool_arch35.h:58` 定义了三种同步模式：

| 模式 | 值 | 含义 | 典型用途 |
|---|---|---|---|
| `SYNC_MODE0` | 0 | 全核广播同步 | Custom 路径 `SYNC_AIV_ONLY_ALL_FLAG`（AIV 全核间同步）、`SyncAll` |
| `SYNC_MODE2` | 2 | 配对核同步（模式 2） | Custom 路径 `NotifyCube`/`NotifyVector`（`weight_quant_batch_matmul_v2_common.h:135-136`） |
| `SYNC_MODE4` | 4 | 配对核同步（模式 4） | RegBase / BasicBlock / VCV 路径的主同步模式 |

> **MODE2 vs MODE4**：二者均为配对核（一个 AIC 对应若干 AIV）同步，区别在于硬件同步队列的调度策略。本算子中 RegBase/BasicBlock/VCV 统一用 `SYNC_MODE4`，Custom Backward 路径混用 `SYNC_MODE0`（全核广播）与 `SYNC_MODE2`（配对核）。

### 2.4 同步 flag 常量

`tool_arch35.h:54-59` 与 `tool.h:154-159` 定义了所有跨核 flag 常量：

| flag 常量 | 值 | 定义位置 | 方向 | 含义 |
|---|---|---|---|---|
| `SYNC_AIC_FIX_AIV_VF_FLAG` | 3 | `tool_arch35.h:56` | AIC FIXP → AIV V | AIC 把 L0C(INT32) 写入 UB，AIV 可做 Y 反量化（VCV 专用） |
| `SYNC_AIV_MTE3_AIC_FIX_FLAG` | 4 | `tool_arch35.h:57` | AIV MTE3 → AIC FIXP | AIV 把 weight(INT8) 写入 L1，AIC 可做 MMAD+FIXP（VCV 专用） |
| `SYNC_AIV_ONLY_ALL_FLAG` | 6 | `tool.h:154` | AIV 全核 → AIV 全核 | AIV 多核间同步（Custom 路径，`SYNC_MODE0` 广播） |
| `SYNC_AIC_ONLY_ALL_FLAG` | 7 | `tool.h:155` | AIC 全核 → AIC 全核 | AIC 多核间同步（Custom 路径，`SYNC_MODE0` 广播） |
| `SYNC_AIV_AIC_FLAG` | 8 | `tool_arch35.h:54` | AIC → AIV | AIC 已消费完 L1 weight，AIV 可覆盖（"buffer 可覆盖"通道） |
| `SYNC_AIC_AIV_FLAG` | 9 | `tool_arch35.h:55` | AIV → AIC | AIV 已写完 L1 weight，AIC 可读（"数据就绪"通道） |

> **flag 命名语义**：以「AIC↔AIV 通道」为语义单位，而非方向。`SYNC_AIC_AIV_FLAG`(9) 是 **AIV→AIC 方向**的「数据就绪」通道；`SYNC_AIV_AIC_FLAG`(8) 是 **AIC→AIV 方向**的「buffer 可覆盖」通道。命名中前面的核是「信号接收方对应的核类型」的反向标记，容易引起混淆，需特别注意。

> **RegBase 局部覆盖**：RegBase 路径在 `reg_base_common.h:438` 局部重定义了 `SYNC_AIV_AIC_FLAG = 2`（覆盖全局的 8），与 BasicBlock 路径的全局值不同（详见 §5.1）。

### 2.5 FLAG_ID_MAX 双 flag 扩展机制

`tool_arch35.h:59` 定义了 `FLAG_ID_MAX = 16`，是核间同步最关键的设计：

```cpp
static constexpr uint64_t FLAG_ID_MAX = 16;
```

**核心思想**：单个 flag 通道只能传递「有/无」信号，无法区分是哪份 buffer 或哪个子核。通过 `flag + FLAG_ID_MAX` 偏移，可扩展出第二套 flag 通道，实现更精确的同步。

`FLAG_ID_MAX` 在本算子中有**两种截然不同的语义**，取决于使用方式：

#### 语义一：ping/pong 双缓冲区分

当 flag 的 wait 是**按 `bL1BufIdx` 条件选择**时，`+ FLAG_ID_MAX` 用于区分两份 ping-pong buffer：

```cpp
// RegBase: bl1pingpong_ == 2 且非 4bit/W8perGroup 场景
if (bL1BufIdx == 1) {
    CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(1 + FLAG_ID_MAX);  // pong: flag 17
} else {
    CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(1);                 // ping: flag 1
}
```

| BL1 buffer | AIV→AIC 就绪 flag | AIC→AIV 可覆盖 flag | 含义 |
|---|---|---|---|
| ping（idx=0） | `1` | `SYNC_AIV_AIC_FLAG`（8 或 2） | AIV 写完 ping → AIC 可读 ping |
| pong（idx=1） | `1 + FLAG_ID_MAX`（17） | `SYNC_AIV_AIC_FLAG + FLAG_ID_MAX` | AIV 写完 pong → AIC 可读 pong |

> **设计意图**：AIC 能精确知道哪一份 buffer 已就绪，避免 pong 未写完就误读。这是双缓冲 ping-pong 跨核同步的关键。

#### 语义二：双子核（AIV-0 / AIV-1）同步

当 flag 的 wait 是**同时 wait 两个 flag**（`flag` 与 `flag + FLAG_ID_MAX`）时，用于同步两个 AIV 子核：

```cpp
// RegBase: 4bit/W8perGroup 场景，或 BasicBlock 非 310R6 场景
CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(flag + FLAG_ID_MAX);  // 等 AIV-1
CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(flag);                 // 等 AIV-0
```

| flag | 代表的 AIV 子核 | 含义 |
|---|---|---|
| `flag`（基础值） | AIV-0（`GetSubBlockIdx() == 0`） | AIV-0 完成其负责的 N/K 半部分 |
| `flag + FLAG_ID_MAX` | AIV-1（`GetSubBlockIdx() == 1`） | AIV-1 完成其负责的 N/K 半部分 |

> **设计意图**：1:2 任务比下（`MIX_AIC_1_2`），一个 AIC 配两个 AIV 子核。两个 AIV 子核分别搬运 weight 的前半与后半，写到 L1 的不同偏移。AIC 必须等**两个 AIV 子核都写完**才能读取完整的 weight tile。双 flag（同时 wait `flag` 与 `flag + 16`）正是实现这一"全部就绪"语义的手段。

> **两种语义的判别**：看 wait 是「条件选择一个」还是「同时 wait 两个」。前者是 ping/pong 区分，后者是双子核同步。这两种语义在不同场景下共存于同一套 flag 常量上，是本算子同步机制最易混淆之处。

---

## 3. RegBase 路径跨核同步

RegBase 路径（`weight_quant_batch_matmul_v2_reg_base_common.h`）支持最复杂的跨核同步——支持 1/2/4 buffer，且按场景分派不同的 flag 策略。

### 3.1 RegBase 局部 flag 重定义

RegBase 路径在类内局部重定义了同步常量（`reg_base_common.h:438`），覆盖 `tool_arch35.h` 的全局值：

```cpp
// reg_base_common.h:438
static constexpr uint64_t SYNC_AIV_AIC_FLAG = 2;   // 覆盖 tool_arch35.h 的 8
```

| flag | 全局值（tool_arch35.h） | RegBase 局部值 | BasicBlock 值 |
|---|---|---|---|
| `SYNC_AIV_AIC_FLAG`（AIC→AIV 可覆盖） | 8 | **2** | 8 |
| `SYNC_AIC_AIV_FLAG`（AIV→AIC 就绪） | 9 | — | 9 |

> RegBase 的 AIV→AIC 就绪 flag 用硬编码 `1`（见 `NotifyCube`/`WaitForVector`），AIC→AIV 可覆盖 flag 用局部值 `2`（即 `SYNC_AIV_AIC_FLAG`）。这与 BasicBlock 用 `9`/`8` 不同，原因是两条路径的 flag 通道需隔离，避免互相干扰。

### 3.2 RegBase 四个同步原语

RegBase 的跨核同步由四个原语构成（`reg_base_common.h:225-316`）：

```cpp
// ① AIV→AIC：通知 AIC weight 已写好（AIV 侧调用）
__aicore__ inline void NotifyCube() { CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE3>(1); }

// ② AIC←AIV：AIC 等待 AIV 的 BL1[bL1BufIdx] 就绪（AIC 侧调用）
__aicore__ inline void WaitForVector(uint64_t bL1BufIdx) { /* 见 §3.3 4 场景分派 */ }

// ③ AIC→AIV：通知 AIV BL1[bL1BufIdx] 已读完，可覆盖（AIC 侧调用）
__aicore__ inline void NotifyVector(uint64_t bL1BufIdx) { /* 见 §3.3 4 场景分派 */ }

// ④ AIV←AIC：AIV 等待 AIC 释放 BL1（AIV 侧调用）
__aicore__ inline void WaitForCube() { CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE3>(SYNC_AIV_AIC_FLAG); }
```

### 3.3 WaitForVector / NotifyVector 的 4 场景分派

`WaitForVector` 与 `NotifyVector` 按 `bl1pingpong_` 与场景分派 4 种 flag 策略（`reg_base_common.h:227-282`）：

```cpp
__aicore__ inline void WaitForVector(uint64_t bL1BufIdx)
{
    // 场景①：4bit weight 或 W8-perGroup（双子核同步）
    if constexpr (IS_4BIT_WEIGHT ||
                  (IsSameType<wType, int8_t>::value && (!bTrans || antiQuantType == QuantType::PER_GROUP))) {
        CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(1 + FLAG_ID_MAX);  // 等 AIV-1
        CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(1);                 // 等 AIV-0
        return;
    }
    // 场景②：bl1pingpong_==1 且 vecCoreParallel==0（仅 AIV-0 参与）
    if (unlikely((bl1pingpong_ == 1) && (tiling_->vecCoreParallel == 0))) {
        CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(1);
        return;
    }
    // 场景③：bl1pingpong_==1 且 vecCoreParallel==1（双子核）
    if (unlikely((bl1pingpong_ == 1) && (tiling_->vecCoreParallel == 1))) {
        CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(1 + FLAG_ID_MAX);
        CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(1);
        return;
    }
    // 场景④：bl1pingpong_==2（ping/pong 区分，最常见）
    if (likely(bl1pingpong_ == DOUBLE_BUFFER)) {
        if (bL1BufIdx == 1) {
            CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(1 + FLAG_ID_MAX);  // pong
        } else {
            CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(1);                 // ping
        }
    }
}
```

| 场景 | 条件 | flag 策略 | `FLAG_ID_MAX` 语义 |
|---|---|---|---|
| ① | `IS_4BIT_WEIGHT` 或 W8-perGroup | 同时 wait `1` + `1+16` | **双子核同步**（AIV-0 + AIV-1） |
| ② | `bl1pingpong_==1` 且 `vecCoreParallel==0` | 单 flag `1` | 不使用（仅 AIV-0） |
| ③ | `bl1pingpong_==1` 且 `vecCoreParallel==1` | 同时 wait `1` + `1+16` | **双子核同步** |
| ④ | `bl1pingpong_==2`（最常见） | 按 `bL1BufIdx` 选 `1` 或 `1+16` | **ping/pong 区分** |

> `NotifyVector` 的分派逻辑与 `WaitForVector` 完全对称，只是把 `WaitFlag` 换成 `SetFlag`，flag 值从 `1` 换成 `SYNC_AIV_AIC_FLAG`（局部值 2）。

### 3.4 RegBase 的 VectorProcess 三步

RegBase 的 AIV 侧核心驱动 `VectorProcess`（`reg_base_common.h:2131-2138`）是三步：

```cpp
__aicore__ inline void VectorProcess()
{
    WaitForCube();        // ① 等 AIC 释放 BL1[curBL1BufIdx_]（可覆盖）
    BL1Process(...);      // ② AIV 反量化 + UB→L1 写入 BL1[curBL1BufIdx_]
    NotifyCube();         // ③ 通知 AIC：BL1[curBL1BufIdx_] 已就绪
}
```

对应的 AIC 侧在 `GetBL1`（`reg_base_common.h:1879-1900`）中：

```cpp
if ASCEND_IS_AIV {
    CopyUb2L1();    // 内含 WaitForCube + BL1Process + NotifyCube
} else {
    WaitForVector(curBL1BufIdx_);   // AIC 等 AIV 写完 BL1[curBL1BufIdx_]
}
```

> **AIV 与 AIC 的 `curBL1BufIdx_` 同步**：两侧各自维护 `curBL1BufIdx_`，通过 `WaitForCube`/`NotifyCube`/`WaitForVector`/`NotifyVector` 保证时序一致。AIV 写 ping 时 AIC 读 pong，反之亦然。
>
> **双端轮转机制**：两侧的 `curBL1BufIdx_` 并不通过共享变量通信，而是**各自独立递增**、靠 flag 时序保证步调一致：
> - AIC 侧在 `PostProcess`（`reg_base_common.h:2274-2275`）：`NotifyVector(curBL1BufIdx_); curBL1BufIdx_ = (curBL1BufIdx_ + 1) % bl1pingpong_;`
> - AIV 侧在 `PostProcess`（`reg_base_common.h:2291-2292`）：`curBL1BufIdx_ = (curBL1BufIdx_ + 1) % bl1pingpong_;`
>
> 因 `InitSync` 预发了 `bl1pingpong_` 份「可写」信号，AIV 首轮无需等待即可写入，且每轮的 `WaitForCube` 恰好对应 `bl1pingpong_` 轮前 AIC 释放的那份 buffer（ping-pong 交错），故两端的 `curBL1BufIdx_` 永远指向「同一份物理 buffer」——AIV 写第 N 份时，AIC 正在读第 `(N - bl1pingpong_) mod bl1pingpong_` 份。这是无锁双缓冲的本质。

### 3.5 RegBase 4-buffer 跨核同步

当 `bl1pingpong_ == 4`（A16W4 NZ 场景）时，进入场景①（`IS_4BIT_WEIGHT` 分支），使用双 flag 同步两个 AIV 子核。此时 4 份 BL1 buffer（P0/P1/P2/P3）的同步通过 `curBL1BufIdx_` 轮转 + 双 flag（同步双子核）实现：

- 每轮 AIC 同时 wait `1` 与 `1+16`，确保两个 AIV 子核都写完各自的 N/K 半部分。
- 4 份 buffer 的轮转通过 `curBL1BufIdx_ = (curBL1BufIdx_ + 1) % bl1pingpong_`（`PostProcess`，`reg_base_common.h:2275`）。

### 3.6 CopyUb2L1：双子核 N/K 切分的派发源

§3.3 场景①③与 BasicBlock/VCV 的「双子核同步」都建立在「两个 AIV 子核分别负责 weight 的前半与后半」这一前提上。这个前提的**根源**在 RegBase 的 `CopyUb2L1`（`reg_base_common.h:1943-2000`）——它按 `GetSubBlockIdx()` 把当前 BL1 块的 N 或 K 维切分给 AIV-0 / AIV-1：

```cpp
__aicore__ inline void CopyUb2L1()
{
    vecKBL1Len_ = kBL1Len_;
    vecNBL1Len_ = nBL1Len_;

    if constexpr (antiQuantType == QuantType::PER_GROUP && !weightNz && bTrans) {
        // A16W4/W8-ND-perGroup + bTrans：沿 N 切分
        if (AscendC::GetSubBlockIdx() == 1) {
            nBL1Offset_ += nBL1Len_ > tiling_->nBubSize ? tiling_->nBubSize : 0;
            vecNBL1Len_  = nBL1Len_ > tiling_->nBubSize ? nBL1Len_ - tiling_->nBubSize : nBL1Len_;
        } else {
            vecNBL1Len_  = Min(tiling_->nBubSize, static_cast<uint64_t>(nBL1Len_));
        }
        VectorProcess();           // 内含 WaitForCube + BL1Process + NotifyCube
    } else if constexpr (antiQuantType == QuantType::PER_GROUP && !weightNz && !bTrans) {
        // A16W4/W8-ND-perGroup + !bTrans：沿 K 切分
        twoVectorCoreSplitK_ = kBL1Len_ > tiling_->kBubSize;
        if (AscendC::GetSubBlockIdx() == 1) {
            kBL1Offset_ += twoVectorCoreSplitK_ ? tiling_->kBubSize : 0;
            vecKBL1Len_  = twoVectorCoreSplitK_ ? kBL1Len_ - tiling_->kBubSize : kBL1Len_;
        } else {
            vecKBL1Len_  = Min(tiling_->kBubSize, static_cast<uint64_t>(kBL1Len_));
        }
        VectorProcess();
    } else if constexpr (IS_4BIT_WEIGHT) {
        // A16W4-NZ-perGroup：优先沿 N 切，N 不足以二分时沿 K 切
        uint64_t nBubFactor = CeilDiv(nBL1Len_, tiling_->nBubSize);
        uint64_t kBubFactor = CeilDiv(kBL1Len_, tiling_->kBubSize);
        if (nBubFactor > 1) {       // 优先 N 切分
            twoVectorCoreSplitN_ = true;
            vecNBL1Len_ = CeilDiv(nBubFactor, 2) * tiling_->nBubSize;
            if (AscendC::GetSubBlockIdx() == 1) { nBL1Offset_ += vecNBL1Len_; vecNBL1Len_ = Min(...); }
            else { vecNBL1Len_ = Min(...); }
        } else if (kBubFactor > 1) { // 退而求其次 K 切分
            twoVectorCoreSplitK_ = true;
            ...
        }
        VectorProcess();
    }
}
```

| 场景（`antiQuantType`/`weightNz`/`bTrans`） | 切分轴 | AIV-0 负责 | AIV-1 负责 | 对应 §3.3 场景 |
|---|---|---|---|---|
| PER_GROUP + ND + bTrans | N | `[0, nBubSize)` | `[nBubSize, nBL1Len)` | ①（双 flag 同步） |
| PER_GROUP + ND + !bTrans | K | `[0, kBubSize)` | `[kBubSize, kBL1Len)` | ① |
| IS_4BIT_WEIGHT + NZ | N 优先，K 兜底 | N/K 前半 | N/K 后半 | ①（4 buffer） |
| 非 perGroup + 非 4bit | 不切分 | 全量 | 空转 | ②/④（单 flag 或 ping/pong） |

> **因果链**：`CopyUb2L1` 按 `GetSubBlockIdx()` 切 N/K ⇒ 两个 AIV 子核向 L1 的**不同偏移**写入同一块 BL1 的两半 ⇒ AIC 必须等**两半都写完**才能读完整的 BL1 tile ⇒ 故 `WaitForVector` 必须**同时 wait `flag` 与 `flag+FLAG_ID_MAX`**。这就是 §2.5「语义二：双子核同步」的物理来源。反过来说，若 `CopyUb2L1` 不切分（场景②④），则只需单 flag。**切分策略决定 flag 数量**，这是 RegBase 同步分派的核心判据。
>
> **`BL1Process` 的 NK/KN 多态**：`CopyUb2L1` 只决定「谁算哪半」，实际反量化与 UB→L1 搬运由 `BL1Process` 系列完成（`reg_base_common.h:191-200` 声明了 `BL1ProcessNK1Vs1`/`BL1ProcessNK1VsN`/`BL1ProcessKN1Vs1`/`BL1ProcessKN` 等多个特化），按「N 切 / K 切 / 单 V / 双 V」组合选择不同的 UB→L1 DataCopy 布局，最终都汇入 `NotifyCube`（set flag 1）通知 AIC。

---

## 4. BasicBlock 路径跨核同步

BasicBlock 路径（`n_first/weight_quant_batch_matmul_v2_basic_block.h`）使用 `tool_arch35.h` 的全局常量（`SYNC_AIC_AIV_FLAG=9`、`SYNC_AIV_AIC_FLAG=8`），通过 `cvLoopIdx_` 驱动 ping-pong，双 flag 同步双子核。

### 4.1 BasicBlock 四个同步原语

`basic_block.h:284-328` 实现了四个同步原语：

```cpp
// ① AIV→AIC：AIV 写完 WeightL1，通知 AIC 可读（单 flag，每个 AIV 子核各 set 一个）
__aicore__ inline void SetAivToAic() {
    CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE3>(SYNC_AIC_AIV_FLAG);   // flag 9
}

// ② AIC←AIV：AIC 等 AIV 写完（双 flag，等两个 AIV 子核，310R6 除外）
__aicore__ inline void WaitAivToAic() {
#ifndef __DAV_310R6__
    CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIC_AIV_FLAG + FLAG_ID_MAX);  // 等 AIV-1: flag 25
#endif
    CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIC_AIV_FLAG);                // 等 AIV-0: flag 9
}

// ③ AIC→AIV：AIC 读完 WeightL1，通知 AIV 可覆盖（双 flag，310R6 除外）
__aicore__ inline void SetAicToAiv() {
#if !defined(__DAV_310R6__)
    CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIV_AIC_FLAG + FLAG_ID_MAX);  // 通知 AIV-1: flag 24
#endif
    CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIV_AIC_FLAG);                // 通知 AIV-0: flag 8
}

// ④ AIV←AIC：AIV 等 AIC 读完（单 flag）
__aicore__ inline void WaitAicToAiv() {
    CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE3>(SYNC_AIV_AIC_FLAG);   // flag 8
}
```

| 方向 | API | flag | 管道 | `FLAG_ID_MAX` 语义 |
|---|---|---|---|---|
| AIV→AIC | `SetAivToAic` | 9 | AIV `PIPE_MTE3` set | — |
| AIC←AIV | `WaitAivToAic` | 9 + 9+16 | AIC `PIPE_MTE1` wait | **双子核同步** |
| AIC→AIV | `SetAicToAiv` | 8 + 8+16 | AIC `PIPE_MTE1` set | **双子核同步**（AIC 分别通知两个 AIV） |
| AIV←AIC | `WaitAicToAiv` | 8 | AIV `PIPE_MTE3` wait | — |

> **BasicBlock 的 `FLAG_ID_MAX` 语义是双子核同步**，而非 ping/pong 区分。两个 AIV 子核各 set 一个 flag 9（AIV-0 set flag 9，AIV-1 set flag 25），AIC 同时 wait 两个，确保两个子核都写完。ping/pong 的区分通过 `cvLoopIdx_ & 1` 索引 + `cvLoopIdx_ > 1` 守卫实现，不依赖 flag。

### 4.2 BasicBlock 的 cvLoopIdx 守卫

BasicBlock 的 AIV 侧 `ComputeBasicBlockAivNdNkNzKn`（`basic_block.h:160-166`）与 AIC 侧 `ComputeBasicBlockAic`（`basic_block.h:229-247`）通过 `cvLoopIdx_` 驱动 ping-pong：

```cpp
// AIV 侧
if (cvLoopIdx_ > 1) {
    WaitAicToAiv();   // 等 AIC 读完上一轮的 pong（cvLoopIdx-2）
}
vectorCompute_.WeightAntiQuantCompute(..., weightF16L1_[(cvLoopIdx_ & 1) * weightF16L1DbOffset_], ...);
SetAivToAic();       // 通知 AIC：当前轮已写好
```

```cpp
// AIC 侧
cubeCompute_.WaitMTE1ToMTE2(cvLoopIdx_);
cubeCompute_.CopyAAndBiasGmToL1(...);
WaitAivToAic();      // 等 AIV 写完当前轮
cubeCompute_.LaunchMatmul(weightF16L1_[(cvLoopIdx_ & 1) * weightF16L1DbOffset_], ...);
cubeCompute_.SetMTE1ToMTE2(cvLoopIdx_);
SetAicToAiv();       // 通知 AIV：当前轮已读完
```

| `cvLoopIdx_` | AIV 行为 | AIC 行为 | 是否需 `WaitAicToAiv` |
|---|---|---|---|
| 0 | 写 ping（无需等） | 读 ping（等 `WaitAivToAic`） | 否（ping 首次写入） |
| 1 | 写 pong（无需等） | 读 pong（等 `WaitAivToAic`） | 否（pong 首次写入） |
| 2 | 写 ping（需等 AIC 读完 ping） | 读 ping（等 `WaitAivToAic`） | **是**（`cvLoopIdx_ > 1`） |
| 3 | 写 pong（需等 AIC 读完 pong） | 读 pong（等 `WaitAivToAic`） | **是** |

> **`cvLoopIdx_ > 1` 守卫**：前两轮（cvLoopIdx=0,1）无需等待 AIC，因为 ping 与 pong 都未被 AIC 读取过。从第三轮（cvLoopIdx=2）开始，写入的 buffer 区域在两轮前被 AIC 读取，需等待 AIC 读完。这正是双缓冲「两份 buffer 交替」的体现——延迟 2 轮才需同步。

### 4.3 BasicBlock End 收尾

`basic_block.h:269-282` 的 `End` 在循环结束后消耗遗留的 flag：

```cpp
__aicore__ inline void End() {
    if ASCEND_IS_AIC {
        cubeCompute_.EndSync(cvLoopIdx_);
    } else {
        if (cvLoopIdx_ > 0) { WaitAicToAiv(); }   // 消耗遗留的 ping 信号（flag 8）
        if (cvLoopIdx_ > 1) { WaitAicToAiv(); }   // 消耗遗留的 pong 信号（flag 8）
        vectorCompute_.End();
    }
}
```

> **遗留信号问题**：循环中每轮 AIC 都会 `SetAicToAiv`（set flag 8），但 AIV 的 `WaitAicToAiv` 有 `cvLoopIdx_ > 1` 守卫——前两轮不 wait。这些未被消耗的 set 信号会遗留。`End` 按 `cvLoopIdx_` 消耗它们，防止泄漏到下一个算子导致错误。

---

## 5. VCV 路径跨核同步

VCV 路径（`n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h`）因双向数据流使用 **4 套 flag**，通过模板化同步函数实现解耦。

### 5.1 VCV 的 4 套 flag

| flag | 值 | 方向 | 管道 | 含义 |
|---|---|---|---|---|
| `SYNC_AIV_AIC_FLAG` | 8 | AIV MTE3 → AIC MTE1 | AIV `PIPE_MTE3` set / AIC `PIPE_MTE1` wait | AIV 完成 weight(INT8) 写入 L1，AIC 可做 MMAD |
| `SYNC_AIC_AIV_FLAG` | 9 | AIC MTE1 → AIV MTE3 | AIC `PIPE_MTE1` set / AIV `PIPE_MTE3` wait | AIC 完成 L1→L0 读取，L1 weight 可覆盖 |
| `SYNC_AIV_MTE3_AIC_FIX_FLAG` | 4 | AIV MTE3 → AIC FIXP | AIV `PIPE_MTE3` set / AIC `PIPE_FIX` wait | AIV 完成 weight(INT8) 反量化写入 L1，AIC 可做 FIXP 取 L0C |
| `SYNC_AIC_FIX_AIV_VF_FLAG` | 3 | AIC FIXP → AIV V | AIC `PIPE_FIX` set / AIV `PIPE_V` wait | AIC 完成 L0C→UB(INT32) 写入，AIV 可做 Y 反量化 |

> **两对 flag 的解耦**：flag 8/9 同步 weight 搬运（AIV→AIC），flag 3/4 同步 Y 结果移交（AIC→AIV）。两对 flag 独立运作，使 weight 反量化与 Y 反量化可并行流水——AIC 在做第 N 块的 MMAD 时，AIV 可同时做第 N-1 块的 Y 反量化。

### 5.2 VCV 模板化同步函数

VCV 路径将同步函数模板化，支持指定管道（`vcv_basic_block.h:54-86`）：

```cpp
template <const pipe_t pipe>
__aicore__ inline void SetAivToAic(uint64_t syncFlag) {
    CrossCoreSetFlag<SYNC_MODE4, pipe>(syncFlag);
}

template <const pipe_t pipe>
__aicore__ inline void WaitAivToAic(uint64_t syncFlag) {
    CrossCoreWaitFlag<SYNC_MODE4, pipe>(syncFlag + FLAG_ID_MAX);  // 双 flag（双子核）
    CrossCoreWaitFlag<SYNC_MODE4, pipe>(syncFlag);
}

template <const pipe_t pipe>
__aicore__ inline void SetAicToAiv(uint64_t syncFlag) {
    CrossCoreSetFlag<SYNC_MODE4, pipe>(syncFlag + FLAG_ID_MAX);   // 双 flag（双子核）
    CrossCoreSetFlag<SYNC_MODE4, pipe>(syncFlag);
}

template <const pipe_t pipe>
__aicore__ inline void WaitAicToAiv(uint64_t syncFlag) {
    CrossCoreWaitFlag<SYNC_MODE4, pipe>(syncFlag);
}
```

> **管道参数化**：VCV 的同步函数通过 `pipe` 模板参数指定 set/wait 所在管道。weight 同步用 `PIPE_MTE3`/`PIPE_MTE1`，Y 反量化同步用 `PIPE_V`/`PIPE_FIX`。这是 VCV 路径区别于 BasicBlock 的关键——BasicBlock 的管道是硬编码的，VCV 因双向数据流需灵活指定。

### 5.3 VCV weight 同步时序

`IterateNzKnWithKAiv`（`vcv_basic_block.h:191-226`）与 `IterateNzKnWithKAic`（`vcv_basic_block.h:228-250`）的 weight 同步：

```cpp
// AIV 侧
if (cvLoopIdx_ > 1) {
    WaitAicToAiv<PIPE_MTE3>(SYNC_AIC_AIV_FLAG);   // 等 AIC 读完 weight（flag 9）
}
vecCompute_.WeightAntiQuantCompute(..., weightS8L1_[(cvLoopIdx_ & 1) * weightS8L1DbOffset_], ...);
SetAivToAic<PIPE_MTE3>(SYNC_AIV_AIC_FLAG);         // 通知 AIC：weight 就绪（flag 8）

// AIC 侧
cubeCompute_.CopyAAndBiasGmToL1(...);
WaitAivToAic<PIPE_MTE1>(SYNC_AIV_AIC_FLAG);        // 等 AIV 写完 weight（flag 8，双 flag 等双子核）
cubeCompute_.LaunchMatmul(...);
SetAicToAiv<PIPE_MTE1>(SYNC_AIC_AIV_FLAG);         // 通知 AIV：weight 已读完（flag 9，双 flag 通知双子核）
```

### 5.4 VCV Y 反量化移交同步

VCV 路径的 Y 反量化移交是核心特色（`vcv_basic_block.h:158-186`）：

```cpp
// AIV 侧（curCvLoopIdx > 0 时，处理上一块的 Y）
SetAivToAic<PIPE_MTE3>(SYNC_AIV_MTE3_AIC_FIX_FLAG);   // 通知 AIC：AIV 已准备好接收 Y（flag 4）
WaitAicToAiv<PIPE_V>(SYNC_AIC_FIX_AIV_VF_FLAG);        // 等 AIC：L0C(INT32) 已写入 UB（flag 3）
vecCompute_.AntiQuantYWithKc(...);                      // V: Y 反量化（INT32→FP16）
vecCompute_.CopyYUbToGm(...);                           // MTE3: Y 写回 GM

// AIC 侧（cvLoopIdx_ > 0 时）
WaitAivToAic<PIPE_FIX>(SYNC_AIV_MTE3_AIC_FIX_FLAG);    // 等 AIV：准备好接收 Y（flag 4）
cubeCompute_.GetTensorC(ubOutputS32Buffer_);            // FIXP: L0C(INT32) → UB
SetAicToAiv<PIPE_FIX>(SYNC_AIC_FIX_AIV_VF_FLAG);       // 通知 AIV：Y 已写入 UB（flag 3）
```

> **UB 共享**：VCV 路径的 `ubOutputS32Buffer_`（248KB，`TPosition::LCM`）同时被 AIC 的 FIXP 写入（INT32）和 AIV 的 V 读取（Y 反量化）。flag 3/4 协调这一共享 UB 的读写时序——AIC 写完通知 AIV（set flag 3），AIV 读前等待（wait flag 3）。

### 5.5 VCV End 收尾

`vcv_basic_block.h:254-284` 的 `End` 处理最后的 Y 反量化与遗留 flag：

```cpp
if ASCEND_IS_AIC {
    if (cvLoopIdx_ > 0) {
        WaitAivToAic<PIPE_FIX>(SYNC_AIV_MTE3_AIC_FIX_FLAG);  // 等 AIV 准备好接收最后一块 Y
        cubeCompute_.GetTensorC(ubOutputS32Buffer_);
        SetAicToAiv<PIPE_FIX>(SYNC_AIC_FIX_AIV_VF_FLAG);     // 通知 AIV：最后一块 Y 已写入
    }
    cubeCompute_.EndSync(cvLoopIdx_);
} else {
    if (cvLoopIdx_ > 0) {
        SetAivToAic<PIPE_MTE3>(SYNC_AIV_MTE3_AIC_FIX_FLAG);  // 通知 AIC：准备好接收最后一块 Y
        WaitAicToAiv<PIPE_V>(SYNC_AIC_FIX_AIV_VF_FLAG);      // 等 AIC：最后一块 Y 已写入
        vecCompute_.AntiQuantYWithKc(...);                    // 最后一块 Y 反量化
        vecCompute_.CopyYUbToGm(...);
    }
    if (cvLoopIdx_ > 0) { WaitAicToAiv<PIPE_MTE3>(SYNC_AIC_AIV_FLAG); }  // 消耗遗留 weight flag
    if (cvLoopIdx_ > 1) { WaitAicToAiv<PIPE_MTE3>(SYNC_AIC_AIV_FLAG); }
    vecCompute_.End();
}
```

---

## 6. Custom Backward 路径跨核同步

Custom Backward 路径（`weight_quant_batch_matmul_v2_custom_weight_nz.h`）面向向后兼容，采用**不同的同步模式**——混用 `SYNC_MODE0`（全核广播）与 `SYNC_MODE2`（配对核），并通过 workspace 缓存 weight。

### 6.1 Custom 的 flag 体系

`weight_quant_batch_matmul_v2_common.h:135-147` 定义了 Custom 路径的同步原语：

```cpp
// AIV→AIC：weight 写入 workspace 完成
__aicore__ inline void NotifyCube() {
    WaitFlagDevLocal(SYNC_AIV_ONLY_ALL_FLAG);              // 先等所有 AIV 子核完成（SYNC_MODE0 广播）
    CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE3>(SYNC_AIV_AIC_FLAG);  // 再通知 AIC（flag 8）
}

// AIC→AIV：weight 消费完成
__aicore__ inline void NotifyVector() { CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(SYNC_AIC_AIV_FLAG); }

// AIC 等 AIV
__aicore__ inline void WaitForVector() { WaitFlagDevLocal(SYNC_AIV_AIC_FLAG); }

// AIV 等 AIC
__aicore__ inline void WaitForCube() { WaitFlagDevLocal(SYNC_AIC_AIV_FLAG); }

// WaitFlagDevLocal 是 CrossCoreWaitFlag 的封装
__aicore__ inline void WaitFlagDevLocal(int64_t flagID) { CrossCoreWaitFlag(flagID); }
```

### 6.2 Custom 的两层同步

Custom 路径的同步分两层：

**第一层：AIV 全核间同步（`SYNC_MODE0` + `SYNC_AIV_ONLY_ALL_FLAG=6`）**

```cpp
// custom_weight_nz.h:564
CrossCoreSetFlag<SYNC_MODE0, PIPE_MTE3>(this->SYNC_AIV_ONLY_ALL_FLAG);   // AIV 全核广播
```

```cpp
// custom_weight_nz.h:719（NotifyCube 内）
this->WaitFlagDevLocal(this->SYNC_AIV_ONLY_ALL_FLAG);   // 等所有 AIV 子核完成
```

> **全核广播**：`SYNC_MODE0` 模式下，`SYNC_AIV_ONLY_ALL_FLAG`(6) 是 AIV 全核间的广播信号。每个 AIV 子核完成 weight 反量化后 set flag 6，`NotifyCube` 在通知 AIC 前先 wait flag 6，确保所有 AIV 子核都写完 workspace。

**第二层：AIV↔AIC 配对核同步（`SYNC_MODE2` + flag 8/9）**

```cpp
// AIV→AIC（NotifyCube）
CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE3>(SYNC_AIV_AIC_FLAG);   // flag 8

// AIC←AIV（WaitForVector）
WaitFlagDevLocal(SYNC_AIV_AIC_FLAG);                           // wait flag 8

// AIC→AIV（NotifyVector）
CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(SYNC_AIC_AIV_FLAG);    // flag 9

// AIV←AIC（WaitForCube）
WaitFlagDevLocal(SYNC_AIC_AIV_FLAG);                           // wait flag 9
```

### 6.3 Custom 的"vector 领先 cube 一拍"策略

`custom_weight_nz.h:624-641` 实现了"vector 领先 cube 一拍"的流水策略：

```cpp
if (likely(cubeNLoopIdx > 0 && loopIdx == singleCoreLoopStart)) {
    NotifyCube();    // 通知 AIC：第 N 块 weight 就绪
}
if (likely(cubeNLoopIdx > 1 && loopIdx == singleCoreLoopStart)) {
    this->WaitForCube();   // 等 AIC：第 N-1 块 weight 消费完（workspace 可复用）
}
```

> **领先一拍**：AIV 在每个 N 块的开始通知 AIC 上一块已就绪（`NotifyCube`），并等待 AIC 消费完上上块（`WaitForCube`）。这使得 AIV 始终领先 AIC 一个 N 块，workspace 的 `WEIGHT_CACHE_COUNT=3`（`common.h:159`）份缓存轮询使用，保证 AIV 写与 AIC 读不冲突。

### 6.4 Custom AIC 侧的双模式同步

`custom_weight_nz.h:745-766` 的 `ProcessCube` 展示了 AIC 侧的同步：

```cpp
for (int32_t cubeNLoopIdx = 0; cubeNLoopIdx < this->tiling_->cubeSingleNLoop; cubeNLoopIdx++) {
    this->WaitForVector();                          // 等 AIV：weight 就绪（flag 8）
    // ... mmObj.IterateAll ...
    if (cubeNLoopIdx > 0) {
        this->WaitFlagDevLocal(this->SYNC_AIC_ONLY_ALL_FLAG);   // 等 AIC 全核（flag 7）
    }
    if (cubeNLoopIdx + 1 < this->tiling_->cubeSingleNLoop) {
        CrossCoreSetFlag<SYNC_MODE0, PIPE_FIX>(this->SYNC_AIC_ONLY_ALL_FLAG);  // AIC 全核广播（flag 7）
    }
    if (cubeNLoopIdx + 2 < this->tiling_->cubeSingleNLoop) {
        this->NotifyVector();                       // 通知 AIV：weight 消费完（flag 9）
    }
}
```

> **AIC 全核同步**：`SYNC_AIC_ONLY_ALL_FLAG`(7) 用于 AIC 多核间同步，确保所有 AIC 核都完成当前 N 块后，才通知 AIV 可覆盖 workspace。这是因为 workspace 是跨核共享的，需全部 AIC 消费完才能复用。

---

## 7. InitSync 预发机制

跨核双缓冲要求首轮 AIV 写入 BL1 时无需等待 AIC（因 AIC 尚未启动）。这通过 `InitSync` **预发**同步信号实现——在循环开始前，AIC 先为每份 BL1 buffer 发送一个「可写」通知给 AIV。

### 7.1 RegBase 的 InitSync

`reg_base_common.h:2140-2210` 的 `InitSync` 分 AIC 与 AIV 两侧预发：

```cpp
if ASCEND_IS_AIC {
    // ① 预发 NotifyVector：为每份 BL1 buffer 发一个「AIC 已读完」通知
    if (bl1pingpong_ == 4) {
        NotifyVector(0); NotifyVector(1); NotifyVector(2); NotifyVector(3);
    } else if (bl1pingpong_ == 2) {
        NotifyVector(0); NotifyVector(1);
    } else {
        NotifyVector(0);
    }

    // ② 预发 AL1 的 MTE1_MTE2 flag：为每份 AL1 buffer 发「MTE1 已读完」通知
    SetFlag<HardEvent::MTE1_MTE2>(eventIdsMte1ToMte2[0..MAX_AL1_BUF_NUM-1]);

    // ③ 预发 BiasL1 的 MTE1_MTE2 flag
    if (tiling_->matmulTiling.isBias) {
        SetFlag<HardEvent::MTE1_MTE2>(biasEventIdsMte1ToMte2[0..biasPingPong_-1]);
    }
} else {
    // AIV 侧：预发 V_MTE2 与 MTE3_V flag，使首轮 MTE2/V 无需等待
    for (int32_t idx = 0; idx < bubpingpong_; idx++) {
        SetFlag<HardEvent::V_MTE2>(idx);   // 预发「V 已完成」使首轮 MTE2 可写
    }
    for (int32_t idx = 0; idx < bl1pingpong_; idx++) {
        SetFlag<HardEvent::MTE3_V>(idx);   // 预发「MTE3 已搬完」使首轮 V 可写输出
    }
}
```

> **预发的作用**：双缓冲的首轮没有「上一轮」可等待，若不预发，首次 `WaitFlag` 会死锁。预发使首轮的 `WaitFlag` 立即通过，从第二轮开始才真正同步上一轮的生产/消费。

### 7.2 BasicBlock 的隐式预发

BasicBlock 路径没有显式的 `InitSync`，而是通过 `cvLoopIdx_ > 1` 守卫实现隐式预发——前两轮 AIV 不 wait AIC（`cvLoopIdx_ <= 1` 时不调 `WaitAicToAiv`），相当于"预支"了两轮的 buffer 使用权。

### 7.3 VCV 的隐式预发

VCV 路径同样通过 `cvLoopIdx_ > 1` 守卫隐式预发 weight 同步，Y 反量化则通过 `curCvLoopIdx > 0` 守卫——首轮不处理 Y（因尚无完成的 MMAD 结果）。

---

## 8. EndSync 收尾机制

`EndSync` 在循环结束后消耗所有预发但未使用的 flag，并释放 EventID，防止信号泄漏到下一个算子。

### 8.1 RegBase 的 EndSync

`reg_base_common.h:2212-2264` 的 `EndSync` 分 AIC 与 AIV 两侧消耗：

```cpp
if ASCEND_IS_AIV {
    // ① 消耗 InitSync 预发的 V_MTE2 与 MTE3_V flag
    if constexpr (IS_4BIT_WEIGHT && weightNz) {
        // W4 NZ 特例：按实际迭代数计算消耗量（避免全量 Wait 死锁）
        int32_t buffNum = Min(nIter_ * tiling_->kSize / tiling_->kBubSize,
                              static_cast<uint64_t>(bubpingpong_));
        for (int32_t idx = 0; idx < buffNum; idx++) {
            WaitFlag<HardEvent::V_MTE2>(idx);
            WaitFlag<HardEvent::MTE3_V>(idx);
        }
    } else if constexpr (!weightNz && antiQuantType == QuantType::PER_GROUP) {
        for (int32_t idx = 0; idx < bubpingpong_; idx++) { WaitFlag<HardEvent::V_MTE2>(idx); }
        for (int32_t idx = 0; idx < bl1pingpong_; idx++) { WaitFlag<HardEvent::MTE3_V>(idx); }
    }
    // ② 消耗 InitSync 预发的 NotifyVector（跨核）
    EndWaitForCube();
} else {
    // AIC 侧：消耗 MTE1_MTE2 flag 并释放 EventID
    WaitFlag<HardEvent::MTE1_MTE2>(eventIdsMte1ToMte2[0..MAX_AL1_BUF_NUM-1]);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_MTE2>(...);
    // 消耗 BiasL1 的 flag
    if (tiling_->matmulTiling.isBias) { ... }
}
```

### 8.2 EndWaitForCube 的缓冲数分派

`reg_base_common.h:286-316` 的 `EndWaitForCube` 按 `bl1pingpong_` 消耗遗留的跨核 flag：

```cpp
__aicore__ inline void EndWaitForCube()
{
    if constexpr (IS_4BIT_WEIGHT || (IsSameType<wType, int8_t>::value && ...)) {
        if (bl1pingpong_ == QUADRUPLE_BUFFER) {
            WaitForCube(); WaitForCube(); WaitForCube(); WaitForCube();  // 消耗 4 个遗留信号
        } else if (bl1pingpong_ == DOUBLE_BUFFER) {
            WaitForCube(); WaitForCube();                                  // 消耗 2 个遗留信号
        } else {
            WaitForCube();
        }
        return;
    }
    // ... 其他场景
}
```

> **W4 NZ 的 EndSync 特例**：A16W4 NZ 场景下，`EndSync` 的 AIV 侧不按 `bubpingpong_`/`bl1pingpong_` 全量消耗，而是按实际迭代数计算消耗量（`reg_base_common.h:2219-2224`）。因 W4 NZ 的 V_MTE2/MTE3_V flag 是按实际 UB 迭代次数发放的，若迭代次数小于 `bubpingpong_`，则只有前 `buffNum` 个 flag 被发放，全量 Wait 会死锁。

### 8.3 BasicBlock 立方体侧的 EndSync

`cube_compute.h:273-290` 的 `EndSync` 按 `cvLoopIdx` 区分消耗哪份 AL1 buffer 的 flag：

```cpp
__aicore__ inline void EndSync(uint64_t cvLoopIdx)
{
    if (cvLoopIdx > 1 && al1DbNum_ > SINGLE_BUFFER_NUM) {
        WaitFlag<HardEvent::MTE1_MTE2>(tempEventIdsMte1ToMte2[cvLoopIdx & 1]);       // 当前块
    }
    if (cvLoopIdx > 0 && al1DbNum_ > SINGLE_BUFFER_NUM) {
        WaitFlag<HardEvent::MTE1_MTE2>(tempEventIdsMte1ToMte2[(cvLoopIdx + 1) & 1]); // 另一块
    }
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_MTE2>(...);
}
```

### 8.4 ClearAFullLoadFlag

`cube_compute.h:293-299` 的 `ClearAFullLoadFlag` 处理 A 全载单缓冲的遗留信号：

```cpp
__aicore__ inline void ClearAFullLoadFlag()
{
    if (al1DbNum_ == SINGLE_BUFFER_NUM) {
        SetFlag<HardEvent::MTE1_MTE2>(cubeEventIdsMte1ToMte2_[0]);
        WaitFlag<HardEvent::MTE1_MTE2>(cubeEventIdsMte1ToMte2_[0]);
    }
}
```

> **作用**：全载单缓冲时，A 在首个 N 块的 K 循环中被一次性载入，后续 N 块复用。但每个 N 块结束时 `PostProcess` 仍会 `SetFlag<MTE1_MTE2>`（尽管 A 不应被覆盖）。这些遗留的 Set 信号若不消耗，会污染下一个算子。`ClearAFullLoadFlag` 通过一次 Set+Wait 对消耗掉这个遗留信号。

---

## 9. `__DAV_310R6__` 单子核退化

`__DAV_310R6__`（Ascend 910-55 / 310R6）平台为 1:1 核比（`MIX_AIC_1_1`，`SUB_BLOCK_NUM=1`），跨核同步退化为**单 flag**。

### 9.1 BasicBlock 的 310R6 退化

`basic_block.h:298-318` 中，`WaitAivToAic` 与 `SetAicToAiv` 的 pong flag（`+ FLAG_ID_MAX`）被条件编译排除：

```cpp
__aicore__ inline void WaitAivToAic() {
#ifndef __DAV_310R6__
    CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIC_AIV_FLAG + FLAG_ID_MAX);  // pong: 非 310R6 才有
#endif
    CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIC_AIV_FLAG);                // ping: 所有平台
}

__aicore__ inline void SetAicToAiv() {
#if !defined(__DAV_310R6__)
    CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIV_AIC_FLAG + FLAG_ID_MAX);   // pong: 非 310R6 才有
#endif
    CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIV_AIC_FLAG);                 // ping: 所有平台
}
```

| 平台 | `WaitAivToAic` | `SetAicToAiv` | `FLAG_ID_MAX` 语义 |
|---|---|---|---|
| 非 310R6（950PR/950DT/V100） | wait 25 + 9 | set 24 + 8 | 双子核同步（AIV-0 + AIV-1） |
| 310R6（910-55/310R6） | wait 9 | set 8 | 不使用（单子核） |

> **310R6 单 flag 的正确性**：310R6 上 C:V 核比为 1:1（一个立方体核配一个矢量核），AIV 不做 N/K 二切分（`basic_block.h:182-188` 的 `kMte2BaseSize = kbL1Size`，搬运消费比 1:1）。单 flag 的「有/无」信号已足够保证时序——AIV 写完通知 AIC（set 9），AIC 读完通知 AIV（set 8），无需区分双子核。而非 310R6 平台 C:V 核比为 1:2，两个 AIV 子核分别写入 weight 的前半/后半，必须用双 flag 确保两者都完成。

### 9.2 RegBase 的 310R6 处理

RegBase 路径的 `WaitForVector`/`NotifyVector` 在 310R6 上通过 `vecCoreParallel` 字段区分（场景②③），`bl1pingpong_==1` 时按 `vecCoreParallel` 决定单/双 flag。310R6 上 `vecCoreParallel==0`（单子核），走场景②（单 flag）。

---

## 10. 各路径同步对照

### 10.1 跨核同步 flag 对照表

| 路径 | flag 数 | 使用 flag | SYNC_MODE | `FLAG_ID_MAX` 语义 | 双向数据流 |
|---|---|---|---|---|---|
| **RegBase** | 2 类（1 与 2） | `1`（AIV→AIC）、`SYNC_AIV_AIC_FLAG=2`（AIC→AIV） | `SYNC_MODE4` | ping/pong 区分 **或** 双子核同步（按场景） | 否 |
| **BasicBlock** | 2 类（8 与 9） | `SYNC_AIC_AIV_FLAG=9`（AIV→AIC）、`SYNC_AIV_AIC_FLAG=8`（AIC→AIV） | `SYNC_MODE4` | 双子核同步 | 否 |
| **VCV** | 4 类（3,4,8,9） | 8/9（weight）+ 3/4（Y 反量化） | `SYNC_MODE4` | 双子核同步 | **是** |
| **Custom** | 4 类（6,7,8,9） | 6/7（全核广播）+ 8/9（配对核） | `SYNC_MODE0` + `SYNC_MODE2` | 不使用 | 否 |
| **ASW/IterBatch** | 0 | — | — | — | —（AIC_ONLY） |

### 10.2 同步原语对照

| 原语 | RegBase | BasicBlock | VCV | Custom |
|---|---|---|---|---|
| AIV→AIC 通知 | `NotifyCube()` | `SetAivToAic()` | `SetAivToAic<pipe>(flag)` | `NotifyCube()` |
| AIC 等 AIV | `WaitForVector(idx)` | `WaitAivToAic()` | `WaitAivToAic<pipe>(flag)` | `WaitForVector()` |
| AIC→AIV 通知 | `NotifyVector(idx)` | `SetAicToAiv()` | `SetAicToAiv<pipe>(flag)` | `NotifyVector()` |
| AIV 等 AIC | `WaitForCube()` | `WaitAicToAiv()` | `WaitAicToAiv<pipe>(flag)` | `WaitForCube()` |
| 预发机制 | `InitSync`（显式） | `cvLoopIdx > 1` 守卫（隐式） | `cvLoopIdx > 1` + `curCvLoopIdx > 0`（隐式） | "领先一拍"策略 |
| 收尾 | `EndSync` + `EndWaitForCube` | `End`（按 cvLoopIdx 消耗） | `End`（Y 反量化 + flag 消耗） | — |

### 10.3 缓冲数与 flag 通道关系

| 路径 | 缓冲数 | flag 通道使用 | 说明 |
|---|---|---|---|
| RegBase `bl1pingpong_==1` | 1 | 单 flag（场景②③） | 单缓冲，flag 仅同步时序 |
| RegBase `bl1pingpong_==2` | 2 | flag + flag+16（场景④，按 idx 选） | ping/pong 区分 |
| RegBase `bl1pingpong_==4` | 4 | flag + flag+16（场景①，同时 wait） | 双子核同步，4 buffer 靠 idx 轮转 |
| BasicBlock | 2（`cvLoopIdx & 1`） | flag + flag+16（同时 wait，310R6 除外） | 双子核同步，ping/pong 靠 cvLoopIdx |
| VCV | 2（`cvLoopIdx & 1`） | 4 套 flag，每套双 flag | 双子核同步 + 双向数据流 |

---

## 11. 端到端同步时序

### 11.1 RegBase 路径同步时序

以 RegBase `bl1pingpong_=2`（场景④，ping/pong 区分）为例：

```
AIV 核 (VectorProcess):
  轮次0: WaitForCube(无需,InitSync预发) → BL1Process→写BL1[ping] → NotifyCube(set flag 1)
  轮次1: WaitForCube(无需,InitSync预发) → BL1Process→写BL1[pong] → NotifyCube(set flag 17)
  轮次2: WaitForCube(wait flag 8)       → BL1Process→写BL1[ping] → NotifyCube(set flag 1)
  轮次3: WaitForCube(wait flag 8)       → BL1Process→写BL1[pong] → NotifyCube(set flag 17)
  ...

AIC 核 (GetBL1 + IterateMatmul + PostProcess):
  轮次0: WaitForVector(0)(wait flag 1)  → SetTensorB(BL1[ping]) → MMAD → NotifyVector(0)(set flag 8)
  轮次1: WaitForVector(1)(wait flag 17) → SetTensorB(BL1[pong]) → MMAD → NotifyVector(1)(set flag 8+16)
  轮次2: WaitForVector(0)(wait flag 1)  → SetTensorB(BL1[ping]) → MMAD → NotifyVector(0)(set flag 8)
  ...
```

> **flag 时序**：AIV set flag 1/17（ping/pong 就绪），AIC wait flag 1/17（按 bL1BufIdx 选）；AIC set flag 8/24（ping/pong 可覆盖），AIV wait flag 8（不区分 ping/pong，因 AIV 顺序写入）。

### 11.2 BasicBlock 路径同步时序

以 BasicBlock 非 310R6（双子核）为例：

```
AIV-0 核 (ComputeBasicBlockAivNdNkNzKn):
  cv=0: (无需wait) → WeightAntiQuant→写WeightL1[ping] → SetAivToAic(set flag 9)
  cv=1: (无需wait) → WeightAntiQuant→写WeightL1[pong] → SetAivToAic(set flag 9)
  cv=2: WaitAicToAiv(wait flag 8) → WeightAntiQuant→写WeightL1[ping] → SetAivToAic(set flag 9)
  ...

AIV-1 核 (并行):
  cv=0: (无需wait) → WeightAntiQuant→写WeightL1[ping]的另一半 → SetAivToAic(set flag 25)
  cv=1: (无需wait) → WeightAntiQuant→写WeightL1[pong]的另一半 → SetAivToAic(set flag 25)
  cv=2: WaitAicToAiv(wait flag 8) → ... → SetAivToAic(set flag 25)
  ...

AIC 核 (ComputeBasicBlockAic):
  cv=0: WaitAivToAic(wait flag 25 + 9) → LaunchMatmul(WeightL1[ping]) → SetAicToAiv(set flag 24 + 8)
  cv=1: WaitAivToAic(wait flag 25 + 9) → LaunchMatmul(WeightL1[pong]) → SetAicToAiv(set flag 24 + 8)
  cv=2: WaitAivToAic(wait flag 25 + 9) → LaunchMatmul(WeightL1[ping]) → SetAicToAiv(set flag 24 + 8)
  ...
```

> **双子核同步**：AIC 同时 wait flag 9（AIV-0）与 flag 25（AIV-1），确保两个 AIV 子核都写完各自的 N/K 半部分。AIC 同时 set flag 8（通知 AIV-0）与 flag 24（通知 AIV-1）。

### 11.3 VCV 路径同步时序

VCV 路径的双向数据流时序：

```
AIV 核:
  块0(weight): SetAivToAic<MTE3>(flag 8) → weight 写入 L1
  块1(weight): WaitAicToAiv<MTE3>(flag 9) → weight 写入 L1 → SetAivToAic<MTE3>(flag 8)
  块0(Y):     SetAivToAic<MTE3>(flag 4) → WaitAicToAiv<V>(flag 3) → AntiQuantY → CopyYUbToGm
  块1(Y):     SetAivToAic<MTE3>(flag 4) → WaitAicToAiv<V>(flag 3) → AntiQuantY → CopyYUbToGm
  ...

AIC 核:
  块0(weight): WaitAivToAic<MTE1>(flag 8) → LaunchMatmul → SetAicToAiv<MTE1>(flag 9)
  块1(weight): WaitAivToAic<MTE1>(flag 8) → LaunchMatmul → SetAicToAiv<MTE1>(flag 9)
  块0(Y):     WaitAivToAic<FIX>(flag 4) → GetTensorC(L0C→UB) → SetAicToAiv<FIX>(flag 3)
  块1(Y):     WaitAivToAic<FIX>(flag 4) → GetTensorC(L0C→UB) → SetAicToAiv<FIX>(flag 3)
  ...
```

> **解耦流水**：flag 8/9（weight）与 flag 3/4（Y）独立运作。AIC 做第 N 块的 MMAD（用 flag 8/9 同步 weight）时，AIV 可同时做第 N-1 块的 Y 反量化（用 flag 3/4 同步 Y 结果），实现 weight 反量化与 Y 反量化的并行流水。

---

## 12. 性能与正确性要点

### 12.1 死锁规避

跨核同步的死锁场景与规避：

| 死锁场景 | 原因 | 规避手段 |
|---|---|---|
| 首轮 wait 无信号 | 双缓冲首轮无「上一轮」可等 | `InitSync` 预发 flag |
| W4 NZ 全量 Wait | 实际迭代数 < `bubpingpong_`，未发放的 flag 被 Wait | `EndSync` 按实际迭代数 `buffNum` 消耗 |
| A 全载遗留 Set | `PostProcess` 每轮 Set 但 A 不覆盖 | `ClearAFullLoadFlag` 消耗遗留信号 |
| flag 通道冲突 | RegBase 与 BasicBlock 用同一 flag | RegBase 局部重定义 `SYNC_AIV_AIC_FLAG=2` |

### 12.2 flag 通道隔离

本算子通过两种手段隔离不同路径/场景的 flag 通道：

1. **局部重定义**：RegBase 在 `reg_base_common.h:438` 局部重定义 `SYNC_AIV_AIC_FLAG=2`，与 BasicBlock 的全局值 8 隔离。
2. **FLAG_ID_MAX 偏移**：通过 `flag + 16` 扩展出第二套通道，避免 ping/pong 或双子核信号互相干扰。

### 12.3 同步频率与性能

| 因素 | 影响 | 调优建议 |
|---|---|---|
| 跨核 flag 开销 | 每次 `CrossCoreSet/WaitFlag` 有固定延迟 | 增大 `baseN`/`baseK` 减少轮次，降低同步频率 |
| 双子核同步 | AIC 需等两个 AIV 都完成，木桶效应 | 平衡两 AIV 子核的工作量（N/K 均分） |
| VCV 双向同步 | 4 套 flag 的 wait 链较长 | Y 反量化与 weight 反量化解耦流水，掩盖延迟 |
| 310R6 单 flag | 少一半 flag 开销 | 310R6 上同步开销更低，但 AIV 吞吐也减半 |

### 12.4 `__CCE_KT_TEST__` 条件编译

BasicBlock 与 VCV 路径的跨核同步函数在 `__CCE_KT_TEST__`（CPU 仿真）下被条件编译排除：

```cpp
__aicore__ inline void SetAivToAic() {
#ifndef __CCE_KT_TEST__
    CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE3>(SYNC_AIC_AIV_FLAG);
#endif
}
```

> **原因**：CPU 仿真环境无真实硬件的跨核同步机制，`CrossCoreSetFlag`/`CrossCoreWaitFlag` 在仿真下是空操作或断言。条件编译排除可避免仿真的误报，同时保留硬件运行的同步逻辑。

---

## 13. 关键源码索引

### 13.1 同步常量定义

| 文件 | 行 | 关键内容 |
|---|---|---|
| `op_kernel/arch35/tool_arch35.h` | 54-59 | `SYNC_AIV_AIC_FLAG=8`、`SYNC_AIC_AIV_FLAG=9`、`SYNC_AIC_FIX_AIV_VF_FLAG=3`、`SYNC_AIV_MTE3_AIC_FIX_FLAG=4`、`SYNC_MODE4=4`、`FLAG_ID_MAX=16` |
| `op_kernel/tool.h` | 151-164 | `SYNC_MODE0=0`、`SYNC_MODE2=2`、`SYNC_AIV_ONLY_ALL_FLAG=6`、`SYNC_AIC_ONLY_ALL_FLAG=7`、`SYNC_*_CONFIG` 编码 |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | 438 | RegBase 局部 `SYNC_AIV_AIC_FLAG = 2`（覆盖全局 8） |

### 13.2 RegBase 路径同步

| 文件 | 行 | 关键内容 |
|---|---|---|
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | 225-316 | `NotifyCube`/`WaitForVector`/`NotifyVector`/`WaitForCube`/`EndWaitForCube`（4 场景分派） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | 1943-2000 | `CopyUb2L1`（按 `GetSubBlockIdx()` 切 N/K 派发双子核，双 flag 同步的物理根源） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | 2131-2138 | `VectorProcess`（`WaitForCube`→`BL1Process`→`NotifyCube` 三步） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | 1879-1900 | `GetBL1`（AIC 侧 `WaitForVector`、AIV 侧 `CopyUb2L1`） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | 2140-2210 | `InitSync` 预发机制（AIC 预发 NotifyVector、AIV 预发 V_MTE2/MTE3_V） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | 2212-2264 | `EndSync` 收尾（含 W4 NZ 特例按实际迭代数消耗） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | 2266-2295 | `PostProcess`（`NotifyVector` + 缓冲索引轮转） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base.h` | 39-60 | `Process` 主循环（`InitSync`→`IterMatmulOut`→`EndSync`） |

### 13.3 BasicBlock 路径同步

| 文件 | 行 | 关键内容 |
|---|---|---|
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h` | 284-292 | `SetAivToAic`（AIV→AIC，单 flag 9） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h` | 294-305 | `WaitAivToAic`（AIC←AIV，双 flag 9+25，310R6 单 flag） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h` | 307-318 | `SetAicToAiv`（AIC→AIV，双 flag 8+24，310R6 单 flag） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h` | 320-328 | `WaitAicToAiv`（AIV←AIC，单 flag 8） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h` | 160-166 | `cvLoopIdx_ > 1` 守卫（NK/NZ 场景） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h` | 214-220 | `cvLoopIdx_ > 1` 守卫（KN 场景） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h` | 229-247 | `ComputeBasicBlockAic`（AIC 侧同步时序） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h` | 269-282 | `End` 收尾（按 cvLoopIdx 消耗遗留 flag） |

### 13.4 VCV 路径同步

| 文件 | 行 | 关键内容 |
|---|---|---|
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h` | 54-86 | 模板化 `SetAivToAic<pipe>`/`WaitAivToAic<pipe>`/`SetAicToAiv<pipe>`/`WaitAicToAiv<pipe>` |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h` | 158-186 | `ComputeBasicBlockNzKn`（weight 同步 + Y 反量化移交） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h` | 191-226 | `IterateNzKnWithKAiv`（AIV weight 同步时序） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h` | 228-250 | `IterateNzKnWithKAic`（AIC weight 同步时序） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h` | 254-284 | `End`（最后一块 Y 反量化 + 遗留 flag 消耗） |

### 13.5 Custom Backward 路径同步

| 文件 | 行 | 关键内容 |
|---|---|---|
| `op_kernel/weight_quant_batch_matmul_v2_common.h` | 135-147 | `NotifyCube`/`NotifyVector`/`WaitForVector`/`WaitForCube`/`WaitFlagDevLocal` |
| `op_kernel/weight_quant_batch_matmul_v2_custom_weight_nz.h` | 560-566 | AIV 全核广播（`SYNC_MODE0` + flag 6） + `NotifyCube` |
| `op_kernel/weight_quant_batch_matmul_v2_custom_weight_nz.h` | 624-641 | "vector 领先 cube 一拍"策略（`NotifyCube` + `WaitForCube`） |
| `op_kernel/weight_quant_batch_matmul_v2_custom_weight_nz.h` | 714-721 | `NotifyCube`（先 wait flag 6 全核同步，再 set flag 8 通知 AIC） |
| `op_kernel/weight_quant_batch_matmul_v2_custom_weight_nz.h` | 745-767 | `ProcessCube`（AIC 侧 `WaitForVector` + AIC 全核广播 flag 7 + `NotifyVector`） |

### 13.6 AIC/AIV 核内管道同步

| 文件 | 行 | 关键内容 |
|---|---|---|
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h` | 163-183 | `WaitMTE1ToMTE2`/`SetMTE1ToMTE2`（AL1 双缓冲覆盖同步） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h` | 268-269 | `CopyAAndBiasGmToL1` 内 `SetFlag/WaitFlag<MTE2_MTE1>`（GM→L1→L0 同步） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h` | 273-290 | `EndSync`（按 cvLoopIdx 消耗 MTE1_MTE2 flag） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h` | 293-299 | `ClearAFullLoadFlag`（全载单缓冲遗留信号清除） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vec_compute.h` | 324-354 | `WaitVToMTE2`/`SetVToMTE2`（UB 输入多缓冲覆盖同步） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vec_compute.h` | 597-646 | `WeightAntiQuantCompute` 五步流水（Wait→Process→SetFlag→MTE3→SetFlag） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | 842-843 | `CopyND2NZ` 内 `SetFlag/WaitFlag<MTE2_MTE1>`（GM→L1→L0 同步） |

### 13.7 ASW / IterBatch 路径（AIC_ONLY，无跨核同步）

| 文件 | 行 | 关键内容 |
|---|---|---|
| `op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h` | 100-102、135-137 | `Init`/`Process` 入口 `if ASCEND_IS_AIV { return; }`（AIV 提前退出，无跨核 flag） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_iterbatch.h` | 78-79、113-114 | 同构 ASW，`Init`/`Process` 入口 AIV 提前退出 |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_vf.h` | — | 纯 AIV 计算辅助，无 `CrossCoreSetFlag`/`CrossCoreWaitFlag` 调用 |

---

## 14. 相关文档

- [arch35 平台总览](arch35_overview.md)
- [arch35 矢量核（Vector Core / AIV）详细介绍](arch35_vector_core.md)
- [arch35 立方体核（Cube Core / AIC）详细介绍](arch35_cube_core.md)
- [arch35 L1（TSCM）详细介绍](arch35_l1.md)（§9 跨核 L1 同步）
- [arch35 L0（L0A/L0B/L0C）详细介绍](arch35_l0.md)
- [arch35 平台 Unified Buffer（UB）详细介绍](arch35_ub.md)
- [arch35 双缓冲（Double Buffer）详细介绍](arch35_double_buffer.md)（§5 跨核双缓冲同步）
- [arch35 反量化（AntiQuant）详细介绍](arch35_antiquant.md)
- [arch35 FixPipe 详细介绍](arch35_fixpipe.md)
- [arch35 寄存器详细介绍](arch35_registers.md)
- [arch35 Tiling 详细介绍](arch35_tiling.md)
