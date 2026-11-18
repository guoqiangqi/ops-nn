# RotateQuant 公共模板整改与 RotateDualLevelQuant Tensor Kernel 实现说明

## 1. 文档范围与代码基线

本文说明 ops-tensor 仓中两部分代码：第一部分为 RotateQuant 专用 kernel、BlockMmad、BlockScheduler 下线后，如何使用公共矩阵乘模板和保留的 MX epilogue 完成计算；第二部分为 RotateDualLevelQuant 如何在相同矩阵乘与 MX 基础上，增加完整 512 元素块的 level0 归一化、尺度输出及总体调度。

算子的正式名称为 `rotate_dual_level_quant`，C++/ACLNN 名称为 `RotateDualLevelQuant`/`aclnnRotateDualLevelQuant`。本文使用代码中的正式名称。

### 1.1 本次核对的 PR 与提交

2026-11-18 使用令牌读取 PR 元数据和变更文件列表，并核对本地 HEAD。快照如下：

| 项目 | PR | 目标分支及基线提交 | PR head 与本地 HEAD |
| --- | --- | --- | --- |
| ops-tensor | [PR635](https://gitcode.com/cann/ops-tensor/pull/635) | master，`0000bc824815db3493a7011af4d8b5d1a8c8e3cb` | `ffdc0de3dc2d3252efbef3837c06f2ff4afc0495` |
| ops-nn | [PR13688](https://gitcode.com/cann/ops-nn/pull/13688) | master，`ffe00de25b03d29cfc536acdc038485e71b9672d` | `4c9802f296db80f4bdbb87fd3a65ae20d621cda8` |

本地仓库分别为 `ops-tensor_dual_level_rotate_quant` 和 `ops-nn_dual_level_rotate_quant`。下文以 `Tensor/` 和 `NN/` 代表这两个仓库根目录。实现分析依据本次代码快照，不使用此前 SRS 中的方案作为依据。

PR635 当前变更的 14 个文件均位于 `include/blaze`。普通 RotateQuant 的改造机制已经包含在这些 Tensor 模板中，但不能据此判断 NN 中所有调用点已经完成接入。

### 1.2 必须区分的当前状态

**Tensor 的双级内层已采用 ABI 5；本次 NN 快照的外层、CMake 和 tiling ABI 仍按 ABI 4 编写，两者尚未完成接口对齐。** NN 普通 RotateQuant 的 Blaze 外层也仍引用 Tensor 已删除的专用类型。本文第 14 节列出具体差异，不将待对齐的 NN 代码描述为已可联合编译执行。

Tensor 当前实现采用标准 Fixpipe 槽位、逐 K 输出的 READY/ACK，以及固定的独立量化工作区。NN 目录下原有 `rotate_dual_level_quant_kernel_contract.md` 记录的是旧 ABI 4：整任务工作区轮换、`epiloguePipeline` 和旧同步标志。该旧文档不能作为本文所述 ABI 5 的接口或同步依据。

本文覆盖 A5/DAV_3510 的 BF16/FP16 输入、MX FP4/FP8 输出路径。普通 RotateQuant 的 HIFLOAT4 基础 API 路径不属于本文的 Tensor MX 模板改造范围；RotateDualLevelQuant 当前没有 HIFLOAT4 输出实例。

## 2. 计算语义和实现中使用的符号

### 2.1 符号与数据类型

| 符号 | 含义 |
| --- | --- |
| M、N | x 按尾轴展开后的原始二维形状；一维 x 对应 M=1 |
| K | 旋转矩阵阶数，支持 32、64、128、256，N 必须能被 K 整除 |
| B=N/K | 原始每行包含的 K 宽旋转片段数 |
| RCount | 每组实际存放的旋转矩阵数：共享矩阵时为 1，逐片段矩阵时为 B |
| e、b | M 轴分组编号、原始 N 轴旋转片段编号 |
| Q=ceil(N/512) | 每行 level0 尺度数量 |
| H | Cube 调度的最大原始行 tile，当前 NN 策略从 16、32、48、64 中选择 |
| h | 当前任务有效原始行数，尾块可以小于 H |
| r_cap=ceil(H/2) | 每个 AIV 收集区预留的最大行数，当前最大为 32 |
| P | 单个 Fixpipe 结果的 UB 行跨度，单位为 BF16 元素 |
| U | `AscendC::TOTAL_UB_SIZE`，单位为字节 |

输入 x 和 rotation 使用相同的 `half` 或 `bfloat16_t`。Cube 的 L0C 累加结果为 FP32，经 Fixpipe 输出 BF16。后续 clamp、level0 的输入和 level1 的输入均处于 BF16 数据域。level0_scale 输出 FP32；level1_scale 采用一字节 E8M0 编码；y 为 `fp4x2_e2m1_t`、`fp8_e4m3fn_t` 或 `fp8_e5m2_t`。

### 2.2 从旋转到两级量化

对有效原始行 m、片段 b 和片段内列 c，首先计算右乘旋转：

$$
Z_{m,bK+c}=\operatorname{BF16}\left(\sum_{i=0}^{K-1}X_{m,bK+i}R_{e(m),b,i,c}\right).
$$

共享矩阵模式下，R 的 b 维实际上不存储，所有片段使用同一个 K×K 矩阵。分组模式只改变连续行组对应的旋转矩阵，不改变每行 N 轴上的量化分块。

若 alpha 存在且在 `(0,1)` 内，先对 Z 的每 32 个元素计算 `limit=alpha×absMax`，进行对称 clamp，得到 BF16 的 V；否则 V=Z。RotateDualLevelQuant 将这一操作放在 level0 之前，后续 MX 不再重复 clamp。

对原始每行的第 g 个 512 元素块，有限常规数值下的语义为：

$$
a_{m,g}=\max_{j\in[512g,\min(512(g+1),N))}|V_{m,j}|,
\qquad s_{0,m,g}\approx\operatorname{FP32}(a_{m,g}/C_{\max}),
$$

$$
T_{m,j}=\operatorname{BF16}_{\mathrm{RINT}}\left(\operatorname{FP32}(V_{m,j})/s_{0,m,g}\right).
$$

实际 level0 代码用 FP32 `Muls(amax, 1.0f/MAX_VALUE)` 生成 s0，而不是逐条 FP32 除法；公式中的除法表示数学语义，不承诺两种 FP32 求尺度方式逐位一致。非有限值、尺度下溢和有符号零的实际处理见第 9 节。

| y 类型 | level0 的 Cmax | level1 支持的 scaleAlg | 最终 y 的 roundMode |
| --- | ---: | --- | --- |
| FP4 E2M1 | 6 | 0、2 | rint、round、floor |
| FP8 E4M3FN | 448 | 0、1 | rint |
| FP8 E5M2 | 57344 | 0、1 | rint |

随后对 T 每 32 个元素执行现有 MX 量化，生成 E8M0 的 s1 和最终 y。概念上的重构关系为 `V≈y×decode(s1)×s0`；其中同时包含 MX 舍入误差和 T 转 BF16 的误差。

`dstTypeMax` 参与 FP4 的 level1 尺度算法选择，不替代 level0 的 dtype 最大值。level0 不会把 V 先转换成 FP4/FP8；它输出的是一个 FP32 尺度和供 MX 使用的 BF16 归一化数据。

## 3. RotateQuant 专用模板下线与公共组件组成

### 3.1 原有专用实现的组织方式

主线基线中，RotateQuant 使用以下独立组件：

| 层次 | 原有文件或类型 | 原有职责 |
| --- | --- | --- |
| dispatch policy | `KernelRotateQuant`、`BlockRotateQuant` | 为 RotateQuant 单独选择模板特化 |
| 内层 kernel | `gemm/kernel/kernel_rotate_quant.h` | 原始输入视图转换、分组调度、alpha 读取、AIC/AIV 轮转 |
| BlockMmad | `gemm/block/block_mmad_rotate_quant.h` | 专用参数结构、矩阵乘分级搬运、L0C 和旋转矩阵复用 |
| BlockScheduler | `gemm/block/block_scheduler_rotate_quant.h` | 旋转矩阵偏移、分组和专用 block shape |
| MX epilogue | `epilogue/block/block_epilogue_rotate_quant.h` | BF16 结果的 clamp、MX 量化和输出 |

旧内层通过 `(roundIdx&1)==GetSubBlockIdx()` 选择本轮执行后处理的 AIV。相邻完整任务由两个 AIV 轮流承担，一个任务本身不沿 M 拆给两个 AIV。旧 Block 的 Fixpipe 目标 UB 基址是 0；两个 AIV 各有自己的 UB，不能将“在两个 AIV 间交替交付”理解为“每个 AIV 的 UB 内有两个接收槽”。旧实现的 L1/L0 ping-pong 也不等同于 UB double buffer。

旧方案能实现旋转和 MX，但需要单独维护矩阵乘、调度与同步逻辑；增加 splitM、UBDB 或分组复用时，容易与公共矩阵乘模板形成两套机制。

### 3.2 本次实际下线的内容

PR635 删除上述三个专用文件：

```text
include/blaze/gemm/kernel/kernel_rotate_quant.h
include/blaze/gemm/block/block_mmad_rotate_quant.h
include/blaze/gemm/block/block_scheduler_rotate_quant.h
```

同时从 `block_mmad.h`、`kernel_universal.h` 删除对应 include，从 `dispatch_policy.h` 删除 `KernelRotateQuant`、`BlockRotateQuant`。保留并扩展 MX epilogue，不再新增一套仅供普通 RotateQuant 使用的矩阵乘与调度模板。

### 3.3 现在的组件分工

以下路径均相对于 `Tensor/include/blaze/`：

| 层次 | 普通 RotateQuant 使用的公共能力 | RotateDualLevelQuant 使用方式 |
| --- | --- | --- |
| policy | 四参数 `MatmulMultiBlockFixpipeOpti` | 使用同一策略接口 |
| 普通内层 | `kernel_tbmm_basic.h` 中的 `GemmUniversal` 特化 | 使用自己的 `RotateDualLevelQuantKernel` |
| 分组内层 | `kernel_grouped_matmul.h` 中的公共分组实现 | 自己读取分组并驱动公共 scheduler |
| BlockMmad | `block_mmad_matmul_fixpipe_opti.h` | 直接复用，每次计算一个 K 宽结果 |
| 普通 scheduler | `block_scheduler_matmul_basic.h` | 直接复用，网格为原始 M×N、列 tile 为 512 |
| 分组 scheduler | `block_scheduler_grouped_matmul.h` | 复用 `MatrixView::Matrix` |
| MX 后处理 | `block_epilogue_rotate_quant.h` | 复用新增的 normalized 输入入口和相同 MX 算法 |
| level0 后处理 | 无 | 新增 `block_epilogue_rotate_dual_level_quant_level0.h` |

因此，新增算子自己的核心实现文件只有两个：独立内层 kernel 和 level0 epilogue。公共组件及 MX epilogue 也有配套修改，但没有新增双级专用 BlockMmad 或专用 scheduler。

### 3.4 策略接口保持四参数

当前策略定义保持：

```cpp
MatmulMultiBlockFixpipeOpti<L0C2OutModel, FusedOpType,
                          KernelSchedule, NonContiguousType>
```

普通批矩阵乘的 schedule 为 `KernelMmadMultiBlockTBMM`；分组模板使用 `KernelGroupedMmadNoQuant`。Block 的参数类型直接使用元素类型 `half`、`bfloat16_t` 等，不再沿用专用模板中的 `AscendC::MatmulType` 包装参数体系。

接口中没有第五个 `KernelManagedOutput` 开关，也没有 `FixpipeExecutionContext`。Fixpipe 输出握手由公共 BlockMmad 持有，RHS 复用由 `BlockMmad::Params::rhsReuseMode` 配置。双级内层只编排消费者和两级后处理，不接管或绕开 Block 内部的生产者同步。

## 4. 普通 RotateQuant 如何映射到公共模板

### 4.1 共享旋转矩阵：使用折叠后的单 batch 视图

当 `RCount=1` 时，所有 K 宽片段右乘同一矩阵。普通 RotateQuant 的每 32 元素 MX 分块与 K 宽片段边界相容，因此可将 X 视为 `(M×B,K)`，调用 TBMM 视图：

```text
problemShape = (M*B, K, K, 1, 1)
                 M  N  K  batch splitBatch
```

设折叠行号 t=m×B+b，则输入元素地址是 `t×K+i`，最终 y 也能按此顺序恢复到原始 `(M,N)`。这只是张量视图，不新增 GM 重排或中间缓冲。

### 4.2 逐片段旋转矩阵：使用 batch 与行跨度

当 `RCount=B` 时，每个片段有各自矩阵。公共视图为：

```text
problemShape = (M, K, K, B, 1)
A[b,m,i] 的元素偏移 = b*K + m*N + i
R[b,i,c] 的元素偏移 = b*K*K + i*K + c
```

`kernel_tbmm_basic.h` 的 `MakeNDBatchLayout` 支持 batch 步长 K、行跨度 B×K。`NoContiguousType::NON_CONTIGUOUS_TYPE_PERM_X1` 对应这种 A 的 batch/行排列。此处的非连续指的是逻辑 batch 视图，x 的原始 ND 存储仍然连续。

`BlockSchedulerMatmulBasic` 增加末尾默认参数 `BatchInterleaved_=false`。默认保持原有 batch 外层枚举；为 true 时，`batchIdx=task%batch`，矩阵 tile 索引按 `task/batch` 解释，使相邻任务可交错处理不同 batch。它改变任务顺序，不改变元素地址及数学语义；既有实例未显式开启时仍走默认行为。

### 4.3 M 轴分组：公共分组 scheduler 的旋转视图

普通 RotateQuant 的分组复用使用 `BlockSchedulerGmmNoQuant::MatrixView::BatchTransposedA`，区别于双级算子使用的 `Matrix` 视图。

`UpdateBatchedGroup` 保留当前组的 `(M_e,N,K,RCount)`：共享矩阵时将组内调度 M 折叠成 `M_e×N/K`；逐片段矩阵时保留 M_e，并将列片段映射为 batch。`UpdateBatchedBlockInfo` 将调度网格的列段编号转换到 `coord.B`，提供标准矩阵乘形状。

公共分组内层的 `ProcessFixpipeSingleGroup` 根据这些 shape/coord 创建 A、rotation 的 GM 视图，AIC 调用公共 Block，AIV 调用 MX epilogue。组内输入坐标保持局部坐标，`GetOutputBlockCoord` 加入输出原点。共享矩阵的原点以折叠行计数，逐片段矩阵的原点以原始行计数，避免把“组内计算坐标”和“全局输出坐标”混为一套。

所有 AIC/AIV 看到相同的完整 block shape。scheduler 不再根据当前是哪个 AIV，提前返回半行形状。splitM 的切分由公共 Block 的 Fixpipe 和 epilogue 分别执行，防止同一块被重复切分。

### 4.4 普通 MX epilogue 保留的职责

`BlockEpilogueRotateQuant` 使用 `USES_FIXPIPE_INPUT=true` 声明接收协议。通用 kernel 通过该能力标记识别 epilogue，不通过算子名识别。

普通调用 `operator()(blockShape,blockCoord)` 的顺序为：

1. `input_.Wait()` 获取本次实际 Fixpipe 输出的 slot。
2. 将工作区切换到 slot 的 UB 基址，回收该 slot 先前的 MTE3 写回事件。
3. 根据完整 h 和 splitM 计算本 AIV 的局部行及全局输出偏移。
4. 对有效行执行原有 clamp、MX、y 和 scale 回写。
5. `input_.Release()` 归还本次 Fixpipe 输出的 credit。零行 AIV 也执行 Wait/Release。

普通路径保留 FP4 K=32 的输出暂存行距处理：每行只有 16 个打包字节时，先通过 `TransFp4Output` 形成适合 UB 搬出的行距。scale 仍按 32 字节 UB 行暂存，并处理最后一个奇数尺度的配对 padding。

普通双槽路径的 MX 输入、y 和 scratch 随 slot 一起位于相应半 UB。MTE3 回写事件使用 slot 对应的 0/1，`pendingWriteback_` 跟踪各槽回写，复用前等待，末尾 `Drain()` 统一收尾。这与双级算子的固定量化工作区不同，见第 11 节。

### 4.5 splitM 与硬件任务比例的边界

公共组件支持 `splitM=false/true` 和 `ubDB=1/2`。splitM=false 时只有一个 AIV 消费，公共 kernel 会让第二个 AIV 提前退出；splitM=true 时两个 AIV 消费同一完整任务的不同原始行。

这意味着 Tensor 提供了由调用侧选择的能力，并不意味着本次 NN 快照已完成所有自适应 tiling。NN 当前普通 RotateQuant 的 DAV_3510 入口仍声明 `KERNEL_TYPE_MIX_AIC_1_2`，且尚使用被删除的旧专用组合。HIFLOAT4 所在的基础 API/CMCT 分支继续独立维护，不应由 MX 模板的变更推导其已经迁移。

## 5. 复用的公共 BlockMmad 实现

### 5.1 参数与分级矩阵乘

`BlockMmad::Params` 包括 GM 地址、`oriK`、`mL1/nL1/kL1`、`mL0/nL0/kL0`、`l1Stages`、`l0cStages`、`splitM`、`ubDB`、`ubPitchGran`、`rhsReuseMode` 等。

其计算过程为：GM A/B → L1 → L0A/L0B → FP32 L0C → Fixpipe → BF16 UB。L1 与 L0 的切分只负责矩阵乘和数据生命周期，不理解 512/32 两级量化块。

外层 N 循环按 `nL0` 产生输出片；每片在所有 kL1/kL0 累加完成后，才交付一次 Fixpipe 结果。因此 K=256、kL0=64 时有四次 K 累加，但本次 K 宽旋转仍只对应一次 READY/ACK。消费者不能按 MMAD 指令次数推进槽位。

### 5.2 splitM 的实际输出方式

BF16/FP16 的 splitM 使用两条单目的地 Fixpipe copy：

```text
h0 = ceil(h/2)
h1 = h-h0
AIV0 <- L0C[0:h0, 0:tileN]
AIV1 <- L0C[h0:h, 0:tileN]，仅 h1>0 时执行这条数据 copy
```

两个 AIV 的目的 UB 均从所选 slot 的行 0 开始。即使 h1=0，Block 仍向两个 AIV 发 READY、等待两个 AIV 的 ACK；数据 copy 是否为空与握手是否参与是两个独立判断。

源 L0C 使用真实有效形状，不能为对齐 UB 行距而扩大 MMAD 或 Fixpipe 的源范围。该 BF16/FP16 splitM 分支使用显式 M/FIX 的 L0C 锁，累加时禁用 unit flag；公共 FP32 splitM 分支保留已有 DUAL_DST 路径，没有将 BF16 的特殊搬运推广到所有类型。

### 5.3 标准槽位与物理行跨度

对每个实际输出，公共 Block 内部执行：

```text
slot = ubDB==2 ? cvPingPong & 1 : 0
WaitForVector(ACK_BASE+slot, splitM)
CopyOutFromL0C2UB(..., slot)
NotifyVector(READY_BASE+slot, splitM)
++cvPingPong
```

双槽基址固定为 0 和 U/2，单槽基址为 0；不是调用方指定的任意工作区 stride。行跨度由 `GetFixpipeRowPitch` 给出：`P=CeilAlign(tileN,gran)`，gran 优先使用 `ubPitchGran`，为 0 时采用 `c0_element<UB元素类型>`。双级内层用相同规则读取 K 宽结果。

L0C ping-pong、L1 stage、UB slot 三种序号相互独立。只有“实际 Fixpipe 输出一次”才推进 UB 序号。

### 5.4 旋转矩阵 RHS 复用

| rhsReuseMode | 实际行为 | 双级内层的选择 |
| --- | --- | --- |
| ReloadPerTile | 按普通 A/B stage 路径加载 | 普通模式、逐 K 片段矩阵 |
| ResidentPanel | Init 生命周期内保留同一 B panel | 普通模式、共享旋转矩阵 |
| CacheLastPanel | 比较 B panel GM 地址，地址变化则重载 | 分组模式 |

可选复用只在 `l1Stages<=2` 且没有 bias 时开启；其他配置退回原有耦合 A/B stage 机制。复用 B 时，A 的 stage 锁与常驻 B 的锁分离，A 可以继续 ping-pong。`CacheLastPanel` 要求 panel 几何与 layout 稳定，不能把相同地址但任意变化的矩阵解释为永远可缓存。

双级算子每次的 B 均为固定 K×K，符合这项约定。分组边界和列片段变化通过实际 B 地址触发失效；不在每组重新 Init Block，保持各级缓冲及 cvPingPong 连续。分组逐片段矩阵通常会频繁换址，选择 CacheLastPanel 不代表每次调用都有缓存命中。

## 6. RotateDualLevelQuant 独立内层 Kernel

### 6.1 为什么需要独立内层

普通 RotateQuant 能在收到一个 K 宽结果后立即 MX 量化。双级算子则必须先收齐同一原始行的完整 512 块，统计统一的 s0，才能处理其中每个 32 元素 MX 块。

例如 K=32 时，一个 level0 块包含 16 个旋转结果；K=256 时包含两个。使用普通 RotateQuant 的每 K 即量化入口，会得到每 K 独立的 s0，改变数学语义；将共享矩阵的 `(M×B,K)` 折叠视图直接作为 level0 归约域，还可能混淆原始行和原始列。

因此，独立内层负责原始行坐标、512 块任务、K 结果收集及两级 epilogue 的总体调度，矩阵乘仍复用公共 Block，MX 运算仍复用现有实现。

```mermaid
flowchart LR
    A[原始行与512列任务] --> B[公共 scheduler]
    B --> C[AIC: 公共 BlockMmad逐K旋转]
    C --> D[标准 Fixpipe UB单槽或双槽]
    D --> E[AIV: CollectSlice并逐K归还槽位]
    E --> F[Gather为每行512元素]
    F --> G[可选clamp和level0归一化]
    G --> H[复用MX生成y与level1_scale]
    G --> I[level0_scale]
    H --> J[统一排序三路GM输出]
    I --> J
```

### 6.2 模板和 Params

实际类位于 `gemm/kernel/kernel_rotate_dual_level_quant.h`：

```cpp
RotateDualLevelQuantKernel<ProblemShape, BlockMmad,
                          Level0Epilogue, Level1Epilogue, EnableGrouped>
```

`ProblemShape` 为四个 int64 的 `(M,N,K,RCount)`，保留原始 M/N。Params 如下：

| 成员 | 内容 |
| --- | --- |
| problemShape | 原始矩阵和旋转信息 |
| `mmadParams` | 公共 BlockMmad 参数，双级路径要求 nL1=nL0=kL1=K、mL0=mL1=H、splitM=1 |
| groupParams | groupListGmAddr、groupNum、groupListType |
| level0Params | scaleGmAddr、scalesPerRow、tileRows、rotK、collectUbOffset、level0ScaleUbOffset、alpha、needClamp |
| level1Params | y/s1 GM 地址、原始 problemShape、roundMode、scaleAlg、dstTypeMax 等 |

ABI 5 没有 `epiloguePipeline` 成员，`mmadParams.ubDB` 直接表示标准接收槽位数。`level0Params.tileRows` 是 r_cap，不是当前任务的有效局部行数；有效局部行数来自 TileContext。

`RotateQuantTileContext` 为 `(mStart,nStart,rows,validCols)`，其中坐标始终指向原始输出矩阵。它不存储槽号，槽号由 FixpipeInput 的实际输出序号计算。

### 6.3 初始化与收尾

内层只对 Block、两个 epilogue 和 FixpipeInput 各构造一个实例：

1. 计算接收区大小 I，固定量化工作区基址为 I。
2. AIC 设置 `rhsReuseMode` 并 Init 公共 Block。
3. AIV 保存 saturation strategy，切换为 `USE_API`；初始化 level0 和 normalized MX 工作区。
4. AIV 初始化 FixpipeInput，两个 AIV 分别给每个槽位发送初始 ACK。
5. 执行普通或分组任务循环，实例及槽位序号不在每组重置。
6. AIC 回收每个槽位最终 ACK，包括未被使用槽位的初始 ACK；AIV 完成本地输出等待后恢复 saturation strategy。

内层已删除全量 `IsValid` 参数校验和静默返回逻辑。输入规格、tile 几何、slot 数、容量与偏移由 Host/tiling 保证。保留模板类型 `static_assert`、epilogue 自身的工作区断言及 group_list 内容防护；不能由“删除 IsValid”推导设备侧所有检查均被删除。

## 7. 双级算子的调度与 GM 地址

### 7.1 普通模式的任务网格

BasicScheduler 使用五维问题形状 `(M,N,K,1,1)`，其中 `mL1=baseM=H`、`nL1=baseN=512`、`kL1=baseK=K`，M/N 尾切分数量设为 1。

逻辑任务数为 `ceil(M/H)×ceil(N/512)`。任务顺序由公共 scheduler 的窗口映射决定，不应假定为简单行优先。每个核组从自己的 task index 开始按核数跨步取任务，scheduler 提供完整有效 h 和 validCols。

`ProcessTasks` 先取得 shape，再取得 coord，形成原始坐标 TileContext。每个任务只覆盖一个原始行 tile 和一个 512 列区间，不跨行 tile 或跨组汇总 s0。

### 7.2 分组模式的任务网格

GroupedScheduler 配置 `baseM=H`、`baseN=512`、`groupType=0`、`singleX/singleWeight/singleY=true`，使用默认 `MatrixView::Matrix`。内层自己构造 A/R 的地址，不使用 scheduler 的一般 GMM 权重偏移去定位旋转矩阵。

groupListType=0 表示累计行边界；groupListType=1 表示每组行数：

```text
累计模式：groupRows=entry-rowStart
计数模式：groupRows=entry
更新后：rowStart+=groupRows
```

每组将 `(groupRows,N,K,1)` 传入 `UpdateNextGroup`，以 `GetFirstBlockIdx(core)` 和 `GetBlockNums()` 分配任务。公共 scheduler 维护跨组的虚拟任务区间和起始核，避免每组都无条件从物理核 0 开始分配。输出 mStart 再加上 rowStart，恢复全局原始行号。

空组仍消耗组编号并更新调度状态，但不产生 Fixpipe 输出、不推进输出槽序号。下一个非空组必须使用其真实组编号对应的旋转矩阵。若 groupList 只覆盖 M 的一个连续前缀，未覆盖行不写 y/s0/s1。

group_list 的实际值从 GM 读取，当前 Host 只校验其 dtype、shape 和属性。内层保留累计值单调及范围检查、计数值非负及剩余行数检查；发现非法值时停止后续分组并完成已提交部分的同步收尾。这不是将非法数据定义为正常支持场景。

### 7.3 每个 K 片段的矩阵乘地址

任务内遍历 `slice=0..validCols/K-1`。N 可被 K 整除、512 也可被 K 整除，因此尾任务不需要半个 K 的矩阵乘。

设 `b=nStart/K+slice`，GM 元素偏移为：

```text
A = x + mStart*N + b*K
R = rotation + (e*RCount + (RCount==1 ? 0 : b))*K*K
```

A 视图为 `(h,K)`，行跨度 N；R 视图为 `(K,K)`，行跨度 K。传给 Block 的完整问题形状为 `(h,K,K,1)`，bias 为 nullptr。输出 tensor 的 UB 基址为 0，Block 根据内部序号自动选择 slot0 或 slot1，不能由内层把输出直接指向 collect 区。

## 8. K 宽结果收集与 512 块拼接

### 8.1 AIV 原始行拆分

对当前 h，内层和 Fixpipe 使用一致的拆分：

```text
h0=ceil(h/2)
rowOffset=GetSubBlockIdx()*h0
localRows=max(0,min(h0,h-rowOffset))
local.mStart=tile.mStart+rowOffset
```

h=1 时，AIV0 有一行、AIV1 没有有效行。两个 AIV 仍对每个 K 输出执行 Wait/Release；AIV1 只跳过数据 copy、归约和 GM 写回。

### 8.2 CollectSlice 的实际布局

接收槽位是可被 Cube 很快覆写的瞬时缓冲，collect 是必须保留到完整 512 块完成的持久缓冲。`CollectSlice` 将当前 slot 的 BF16 结果用 Vector copy 复制到 collect：

```text
collect 物理布局：[512/K, r_cap, K]
src 元素偏移：row*P+col
dst 元素偏移：slice*r_cap*K+row*K+col
```

`CollectSliceVf` 每次载入 128 个 BF16 元素，按剩余元素构造 mask 写出。K=32/64 时，单条 load 的物理读取范围大于逻辑 K，所以接收区与 collect 区都预留读取 guard。guard 不作为有效数值参与归约。

copy 后的 `PipeBarrier<PIPE_V>()` 保证本次 collect 写入完成，内层随后通过 FixpipeInput 归还 credit。从这一刻起 Cube 可以覆写接收槽，但不能影响已复制到 collect 的结果。

### 8.3 GatherVf 形成 normalized 输入

全部 slice 收齐后，`GatherVf` 将 `[slice,row,K]` 转换为 `[localRows,512]`：

```text
input[row,block*K+col] = collect[(block*r_cap+row)*K+col]
```

输入每行固定 512 元素。尾任务缺少的后续 K 片段填零，所有 512 个物理位置都被初始化。后续可连续扫描 `localRows×512` 个元素，同时保持每行 512、每 MX 块 32 的边界。

collect 的 slice 行跨度必须使用 r_cap，而不能随尾块改成 localRows；生产地址和 Gather 读取地址必须遵循同一固定布局。

## 9. 新增 level0 epilogue 的具体计算

### 9.1 可选 clamp 先于 level0

level0 epilogue 对 Gather 得到的 BF16 输入调用 `MxQuant<YType>::GroupMaxExp` 的带 limit 重载，按 32 元素计算 BF16 clamp limit，`useExp=false`。这里只使用其 limit 结果；MX 的尺度需要在 level0 之后重新统计。

`ClampVf` 使用 limit 和通过符号位构造的负 limit，执行 Max/Min 得到对称截断值。clamp 完成后进行 Vector barrier，再进入 NormalizeVf。normalized MX 初始化强制关闭 needClamp，防止同一 alpha 作用两次。

### 9.2 一次处理原始一行的 512 元素

`NormalizeVf` 每行将 512 个 BF16 值分成四个 128 元素寄存器 x0/x1/x2/x3。所有原始值先进入寄存器，再对输入 UB 原地写归一化结果，避免后续归约读取到已被覆盖的数据。

`FiniteAbs` 的步骤是：

1. BF16 位模式与 `0x7fff` 做 And，清除符号位。
2. 与 `0x7f80` 比较；绝对位模式大于等于该值时，将其对 amax 的贡献置零。
3. 对四个寄存器逐元素 Max，再执行 Reduce MAX，得到完整 512 块的有限值最大绝对值。

这一步仅排除 Inf/NaN 对 amax 统计的贡献，不把原始输入中的 Inf/NaN 全部改写成零。后续特殊值运算仍由真实数据和设备指令决定。

### 9.3 FP32 尺度和 BF16 归一化

将 amax 转 FP32，乘以由 YType 决定的 `1/MAX_VALUE`，得到 s0。代码用 FP32 位模式与 `0x00800000` 比较，把小于最小正规数的非负尺度置零；没有将零尺度替换成 1。

s0 以每行一个有效 FP32 值暂存在 UB，物理行距为 32 字节。`StoreUnAlign` 只写这一个值，随后广播到 FP32 寄存器供本行归一化使用。

`NormalizeVector` 分别将 BF16 寄存器的两部分扩展为 FP32，执行 `Div(value,s0)`，再按 `CAST_RINT` 转回 BF16，Pack/Interleave 后写回原输入位置。T 的舍入规则固定为 BF16 RINT，不随最终 FP4 的 rint/round/floor 变化。

对原始为 +0/-0 的元素，函数在除法后通过 mask 恢复原始零，避免把 0/0 的结果保留下来。因此全零有限块可输出 s0=0，并保留归一化输入中的有符号零。若非零值对应的 s0 下溢到 0，不能简单套用该全零解释。

### 9.4 level0_scale 的输出接口

`StoreLevel0Scale` 只提交 UB→GM copy，不自行发送 V_MTE3 或 MTE3_V 事件。它将每行 32 字节暂存行中的前 4 字节写到全局 s0，GM 行跨度为 `Q*sizeof(float)`。三路输出的排序和缓冲回收由内层统一负责，见第 12 节。

## 10. 复用的 level1 MX epilogue

### 10.1 普通输入和 normalized 输入使用不同入口

| 接口 | 输入来源和用途 | 是否操作 Fixpipe credit |
| --- | --- | --- |
| Init + operator() | 普通 RotateQuant，接收标准 slot 中的结果并处理输出 | 是，内部 Wait/Release |
| InitNormalized | 双级算子，固定 private workspace 初始化 | 否 |
| ComputeNormalizedTile | 读取已经归一化的 `[rows,512]`，生成 y 和 s1 的 UB 结果 | 否 |
| StoreNormalizedTile | 按原始输出坐标搬出 y/s1 | 否 |

`InitNormalized` 先 Drain 旧的普通写回状态，再设置工作区基址、GM 地址和量化属性；强制 needClamp=false、deferWriteback=false。内部设置的普通 writebackEventId=0 不用于双级输出的 event2 管理，也不会索引 `pendingWriteback_[2]`。

不能在 level0 后直接调用普通 operator()：它会再次等待已经由双级内层消费并归还的 Fixpipe 输出，造成握手次数不匹配。

### 10.2 ComputeNormalizedTile 的执行链

其主要步骤为：

```text
ComputeMxQuant(rows*512, enableClamp=false, synchronizeStages=true)
  GroupMaxExp -> Vector barrier
  GenScale    -> Vector barrier
  Quantize
Vector barrier
ClearScaleBlock(rows)
Vector barrier
ComputeTransLayout(rows, 16)
Vector barrier
必要时显式写最后一个配对 padding 字节为0
```

每行恰好 16 个物理 MX 块。尾任务中超出 validCols 的输入为零，MX 计算仍使用整行 512，但回写只覆盖有效 y、有效尺度及对外约定的配对 padding。

普通 MX 路径与 normalized 路径共享同一 `ComputeMxQuant` 数值链，normalized 路径额外启用明确的阶段间 Vector barrier。算法配置如下：

| 条件 | 选用的 MX 算法 |
| --- | --- |
| scaleAlg=0 | OCP，使用目标类型对应的最大指数 |
| scaleAlg=1，FP8 | CUBLAS，按目标 FP8 最大有限值生成尺度 |
| scaleAlg=2，FP4，dstTypeMax=6 或 7 | DYN_DTYPE_RANGE，使用现有 BF16 尾数/指数进位规则 |
| scaleAlg=2，FP4，其余合法 dstTypeMax | CUBLAS，使用 Host 下发的倒数 |

OCP 的 `zeroScaleOnZeroExp=false` 保持既有 RotateQuant 规则。`roundSubnormalScaleUp` 对 FP4 为 false、FP8 为 true。FP8 初始化时会按类型设置 `1/448` 或 `1/57344`。最终 FP4 的转换按 roundMode 选择 CAST_RINT、CAST_ROUND 或 CAST_FLOOR。

这些配置需要整体复用，不能只用一个简化的 `ceil(log2(amax/Cmax))` 公式替代所有场景，也不能将所有“零值 MX 块的有效尺度编码”强制改成 0。对外形状所需的额外 padding 字节则由专门逻辑明确写 0。

### 10.3 为什么拆分 Compute 和 Store

level0_scale、y、level1_scale 共享同一固定量化工作区的生命周期。若 level0 先发一次本地事件、MX 再独立发同一事件，容易出现同号 event 未配对或过早复用。拆分后，两个 epilogue 只负责计算/搬运，内层在计算全部结束后，用一个事件边界统一提交三个输出，再统一等待写回完成。

## 11. UB 布局与缓冲复用

### 11.1 接收区和量化区分离

令：

```text
I = Align32(r_cap*P*sizeof(BF16) + 512)
W = 55296 + r_cap*512*sizeof(BF16) + 512 + r_cap*32
privateBase = I
```

I 包括一个 K 宽接收结果及读取 guard。W 包括完整 MX 工作区、全部 K 片段收集区及其读取 guard、FP32 s0 暂存区。

```text
单槽：
0                 I                                  I+W             U
| Fixpipe接收+guard | 固定MX工作区 | collect+guard | s0 | 剩余空间       |

双槽：
0                 I                    I+W          U/2          U/2+I
| slot0接收+guard | 固定量化工作区      | 空间        | slot1接收+guard |
```

容量约束为：单槽 `I+W<=U`，双槽 `I+W<=U/2`。slot1 的 I 不超过半 UB，量化区又完整位于前半 UB，因此两个接收槽均不会覆盖持久数据。

这里的 UBDB 只对 Fixpipe 接收槽生效。双级算子没有两个完整的 W 工作区；一次任务的 Gather、level0、MX 和输出使用同一个固定区域，输出完成后再服务下一个任务。

### 11.2 MX 区内部偏移

以下偏移相对于 privateBase，容量按最大工作区列出：

| 内容 | 起始字节偏移 | 预留字节数 |
| --- | ---: | ---: |
| BF16 normalized 输入 T | 0 | 32768 |
| y 暂存区，按最大 FP8 容量 | 32768 | 16384 |
| BF16 clamp limit | 49152 | 1024 |
| uint16 maxExp | 50176 | 1024 |
| uint16 reciprocal | 51200 | 1024 |
| int8 紧凑尺度 | 52224 | 512 |
| 按 32 字节行暂存的尺度 | 52736 | 最大 1024 |
| MX 区剩余保留空间/读取余量 | 至 55296 | 包含在 54 KiB 中 |
| collect | 55296 | r_cap×512×2+512 |
| FP32 s0 的 32 字节暂存行 | 55296+r_cap×512×2+512 | r_cap×32 |

collectUbOffset 和 level0ScaleUbOffset 均是相对 privateBase 的偏移，不能解释成整个 UB 的绝对地址，也不能再乘 slot 号。

### 11.3 一个最大行 tile 示例

以 `U=253952` 字节、H=64、r_cap=32、K=P=256 为例：

| 项目 | 数值 |
| --- | ---: |
| 接收区 I | 16896 字节 |
| 量化区 W | 89600 字节 |
| privateBase | 16896 |
| 量化区终点 I+W | 106496 |
| slot1 基址 U/2 | 126976 |
| slot1 接收区终点 U/2+I | 143872 |

该布局能放入此示例 UB。253952 是用于解释的容量值，实际 kernel 必须使用设备常量 U，Host 使用匹配的平台资源，不能把本例的半 UB 基址写死。

### 11.4 与普通 RotateQuant 双槽的区别

| 内容 | 普通 RotateQuant | RotateDualLevelQuant |
| --- | --- | --- |
| Fixpipe 接收槽 | 标准单槽/双槽 | 同一套标准单槽/双槽 |
| MX 计算时机 | 一个 K 宽结果到达后即可量化 | 收齐一个 512 块后才能量化 |
| MX 与输出暂存区 | 随 slot 位于各自半 UB | 固定在 privateBase，不随 slot 切换 |
| ACK 前的工作 | 本次 MX 输出搬运的排序 | 把本次 K 结果复制到 collect |
| 输出回收 | 每 slot 的 pending 事件，末尾 Drain | 每个 512 任务统一等待 event2 |

不能将原有“W×stageCount、按整任务轮换量化区”的 Host 估算直接解释成当前标准 Fixpipe UBDB。

## 12. 跨核同步和三路输出生命周期

### 12.1 标志与本地事件分工

| 同步资源 | 当前值或规则 | 用途 |
| --- | --- | --- |
| SYNC_MODE_INTRA | 4 | AIC/AIV 核组内同步 |
| ACK_BASE | 4，双槽使用 4/5 | AIV 向 AIC 归还接收槽 |
| READY_BASE | 6，双槽使用 6/7 | AIC 向 AIV 通知接收结果有效 |
| 第二个 AIV 的同步标志路由 | AIC 侧 splitM=true 时，helper 额外使用 id+16 | 两个 AIV 的独立握手 |
| 本地 V_MTE3 event 0/1 | FixpipeInput::Release 在需要时使用 | 保证 ACK 不越过 Vector 的 Wait/copy |
| 本地 V_MTE3、MTE3_V event 2 | 双级内层 OUTPUT_EVENT | 统一管理 s0/y/s1 的输出和量化区复用 |

本地 HardEvent 编号与跨核同步标志属于不同资源，不能仅因数字相同就混用，也不能把 event2 当成第三个 Fixpipe slot。

### 12.2 一个 K 结果的生产和消费

```mermaid
sequenceDiagram
    participant C as AIC公共Block
    participant V as AIV0与AIV1
    Note over C,V: 初始化：每个AIV给每个slot一个ACK
    C->>C: MMAD完成当前K宽结果
    C->>V: 等待并消费该slot的ACK
    C->>V: Fixpipe写有效局部行
    C-->>V: READY(slot)，两个AIV均通知
    V->>V: Wait READY
    V->>V: 有效行CollectSlice，Vector barrier
    V->>V: V_MTE3 event(slot)排序
    V-->>C: ACK(slot)，两个AIV均归还
    Note over C,V: AIC可复用接收槽；collect仍保留完整一级块
```

从 AIV 指令执行顺序看，Release 的 ACK 在 V→MTE3 本地依赖之后，不会先于 READY 的消费或 CollectSlice 的完成。零行 AIV 没有 copy，但仍通过相同的本地依赖建立握手顺序。

### 12.3 为什么必须逐 K 归还 credit

K=32 时一个完整 level0 块有 16 个 Fixpipe 输出。如果等收齐 512、完成量化后才归还 ACK，单槽在第二个输出、双槽在第三个输出就可能等待未归还的槽位；消费者却还在等剩余 K 结果，形成循环等待。

当前方案每收到一片，先复制到不受 slot 覆写影响的 collect，再立刻归还该片。这样接收槽可以循环使用，同时完整 512 块的统计范围保持不变。

`Block::cvPingPong_` 和 `FixpipeInput::sequence_` 均按实际 K 输出推进，跨 task、跨 group 连续。不能使用 512 任务数作为 slot 序号，也不能仅在有有效行的 AIV 上推进序号。

### 12.4 完整 512 任务的输出顺序

当全部 slice 收齐，具有有效行的 AIV 执行：

```cpp
level0(localTile);
level1.ComputeNormalizedTile(localTile);
AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(OUTPUT_EVENT);
AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(OUTPUT_EVENT);
level0.StoreLevel0Scale(localTile);
level1.StoreNormalizedTile(localTile); // 内含y和s1两路copy
AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(OUTPUT_EVENT);
AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(OUTPUT_EVENT);
```

三路 store 使用同一 MTE3 流，event2 在它们之后统一回收；下一任务才可覆盖固定的 normalized 输入、y、s0 和 s1 暂存区。epilogue 不额外对 event2 做独立 pending 管理。

ACK 只表示 K 接收槽已释放，不表示当前任务三个 GM 输出已经完成。AIC 在最后一片复制完成后可以先结束其槽位回收；AIV 自己等待 event2，保证混合 kernel 结束前本地输出完成。无需为每个 level0 块增加跨核全局 barrier 或 GM 中转。

## 13. 输出地址、尾块与执行示例

### 13.1 三个输出的全局布局

设原始全局行号为 m，任务起始列 n0 是 512 的倍数，`S1=2*ceil(N/64)`。输出偏移为：

```text
s0 元素偏移 = m*Q+n0/512
s1 字节偏移 = m*S1+n0/32
y 字节偏移  = (m*N+n0)/ELEMENTS_PER_BYTE
ELEMENTS_PER_BYTE：FP4为2，FP8为1
```

对外 shape 为 y 与 x 相同、s0 为 `[...,ceil(N/512)]`、s1 为 `[...,ceil(N/64),2]`。E8M0 每个尺度占一字节，最后一维 2 是配对存储，不代表再做一次两元素量化。

normalized y 的 UB 源行距固定为 FP4 的 256 字节或 FP8 的 512 字节，GM 行距为实际 N 对应的字节数。s1 的 UB 源行距固定为 32 字节，GM 行距为 S1。s0 的 UB 源行距为 32 字节，GM 行距为 Q×4 字节。

因此，FP4 尾任务只有 K=32 的 16 个有效字节时，也能从完整 512 源行距的暂存区搬出，不需要再使用普通路径 K=32 的重排入口。

### 13.2 尾块与配对 padding

不足 512 的 level0 尾任务先将物理输入补零，只依据有效有限元素形成 amax。MX 计算 16 个物理组，StoreNormalizedTile 只搬出 `validCols/32` 个有效尺度。

若原始 N 对应的有效尺度数 `ceil(N/32)` 是奇数，且当前任务是原始最后一个列块，`ZeroNormalizedPaddingVf` 将额外的配对字节明确写为 0。该字节随有效尺度一起搬出；不能依赖“补零输入经过 MX 后恰好产生某个尺度编码”来满足 padding 约定。

### 13.3 K=32、N=544 的分组示例

设 M=3、groupListType=1、groupList=`[1,0,2]`，核组数为 1，ubDB=2。每行有 17 个 K 片段、2 个 level0 块：前 512 元素包含 16 片，最后 32 元素包含 1 片。

1. 组 0 有一行。AIV0 执行数据和量化，AIV1 虽无有效行，仍完成 17 次 Wait/Release。
2. 组 0 的前 512 块使用序号 0..15，对应 slot 0/1 交替；尾块使用序号 16，对应 slot0。
3. 组 1 为空，不产生输出、不增加序号，但消耗旋转矩阵的组编号 1。
4. 组 2 有两行，两 AIV 各处理一行。下一次输出序号为 17，从 slot1 开始，使用组编号 2 的旋转矩阵。
5. 每行 s0 有两个 FP32 值；s1 有 17 个有效 E8M0 字节和 1 个配对零字节，对外 shape 为 `[3,9,2]`。

该例同时说明：槽位序号不能在组边界重置、空组不能吞掉后续旋转矩阵编号、零行 AIV 不能退出握手、512 分块不能按 K=32 重新定义。

## 14. 与当前 NN 快照的具体联动差异

### 14.1 双级算子的接口差异

下面是本次直接读取代码确认的状态，而非已经完成的改动清单：

| 位置/项目 | 当前 NN 代码 | 当前 Tensor ABI 5 及需要满足的约定 |
| --- | --- | --- |
| 算子根 CMakeLists、kernel UT CMakeLists | 只匹配 ABI 标记 4 | 需匹配 5，并同步外层检查和 UT 断言 |
| tiling_data.h | `TILING_ABI_VERSION=4` | 需与新外层/内层契约同步更新 |
| 外层 policy | 四个常规参数后还有第五个 true | 当前公共 policy 仅四参数，必须删除旧第五参数 |
| 外层 Params | 写 `params.epiloguePipeline` | ABI 5 已无该字段，不应继续生成或写入 |
| 外层 `mm.ubDB` | 写死为 1 | 按标准接收槽位数传 1/2，与 FixpipeInput 一致 |
| Host UB 估算 | W×stageCount，stride=W | 应核算 I+W 与 U/U/2 的关系，slot 间距固定 U/2 |
| Host 选择双槽的收益判断 | 普通模式主要看 512 任务是否多于核数 | 一个完整任务内部已有 512/K 个输出，需考虑实际 K 输出数量 |
| level0 偏移 | collect 和 s0 相对旧任务槽 | ABI 5 中解释为相对固定 privateBase 的偏移 |

不能只把 ABI 宏数字从 4 改成 5 而保留旧 Params 和缓冲计算。也不能移除编译检查来掩盖接口不一致。

当前 `NN/cmake/third_party/ops-tensor.cmake` 已将依赖 tag 固定到 `ffdc0de3dc2d3252efbef3837c06f2ff4afc0495`，即本次 ABI 5 的 Tensor 提交，但 NN 双级外层仍按 ABI 4。因此“已经更新依赖 tag”不等于接入完成。

依赖脚本优先识别同级目录 `../ops-tensor`，其次为 `CANN_3RD_LIB_PATH/ops-tensor`。带后缀的 `ops-tensor_dual_level_rotate_quant` 不会仅凭目录存在就自动被该规则选中，联合构建应核对实际 `OPTENSOR_SOURCE_PATH`。

### 14.2 普通 RotateQuant 外层的接入差异

当前 `NN/matmul/rotate_quant/op_kernel/arch35/blaze/rotate_quant_blaze_kernel.h` 仍实例化：

```text
BlockSchedulerRotateQuant
BlockRotateQuant<KernelRotateQuant>
专用Block的MatmulType参数体系
```

这些专用类型已在 PR635 的 Tensor 快照删除。普通 RotateQuant 要使用本文第 4 节的整改方案，还必须完成外层到 TBMM/GMM 公共实例的映射、公共 Block 参数构造及相应 tiling/splitM/ubDB 下发；不能把本文的公共组合说明误读为该 NN 文件已经实现了这些调用。

普通与分组外层需要分别使用匹配的公共 problemShape/schedulerParams，epilogue 保留原始输出所需的形状语义。新的公共内层不读取 alpha 的 GM 地址；普通外层接入时需完成 alpha 读取及 `(0,1)` 判断，填入 epilogueParams.alpha/needClamp。RHS 复用模式也需通过公共 Block 参数显式选择，不能只替换类型名而保留旧参数初始化列表。

HIFLOAT4 基础 API 分支应继续走原有独立选择，不因删除 Tensor 专用模板而切入不支持该 dtype 的 MX epilogue。

### 14.3 Host 与 kernel 的责任边界

Host/tiling 负责 shape、dtype、属性组合、K 对齐、H 与各级存储容量、r_cap、splitM、ubDB、P、collect/s0 偏移及空输入计划。内层负责在这些合法参数下执行计算和同步，不再次全量校验相同的启动参数。

group_list 的 GM 内容、alpha 的实际 BF16 值属于设备读取的数据，不能与 Host 已校验的元数据混为一谈。当前内层 group_list 内容防护、外层 alpha 值选择 clamp 及编译期类型约束仍存在。

## 15. 复用边界、性能意图和验证状态

### 15.1 实现保持的复用边界

- 矩阵乘的数据通路、L0C 保护、splitM、Fixpipe UBDB、RHS 复用由公共 Block 负责。
- 普通和分组任务坐标由公共 scheduler 负责，默认配置保留既有调度行为。
- level1 继续使用既有 MxQuant tile，保留类型、尺度算法及舍入配置。
- 双级内层新增的工作集中在完整 512 块的生命周期、逐 K 收集及三路输出的统一管理。
- level0 epilogue 新增有限值统计、FP32 s0、BF16 归一化，不额外复制矩阵乘代码或 MX 指令链。

公共 grouped kernel 用 `USES_FIXPIPE_INPUT` 能力分支接入消费协议，其他已有融合分支继续保留。BasicScheduler 的 BatchInterleaved 默认 false，grouped scheduler 的 MatrixView 默认 Matrix。这些默认值用于约束改造对已有实例的影响，不构成所有共享模板已完成设备回归的证明。

### 15.2 性能意图及代价

splitM 使两个 AIV 可同时处理同一任务的不同行；标准接收双槽允许 Cube 在消费者复制/计算期间继续交付结果；RHS 复用减少重复旋转矩阵搬运。其代价是新增 collect copy、Gather、level0 归约和归一化，以及持久的 512 块 UB 容量。

当前双级方案没有对完整量化工作区做 DB，每个任务的三个输出之后同步等待 event2。由此可推断仍存在输出与下一任务量化之间的串行边界，但不能据此给出未经测量的性能收益或瓶颈占比。

### 15.3 已有检查与实际验证边界

已有本地辅助验证记录包括 C++ 桩编译、实际内层/公共 scheduler 的调度和 credit 轨迹模拟、UB 范围检查，以及普通 scheduler 默认行为的差分检查。删除 IsValid 后，51858 组普通/分组及附加场景的同步轨迹桩验证、12 种双级模板组合的桩编译通过。

这些检查用于发现接口拼装、输出覆盖、组偏移、slot 序号和缓冲生命周期问题；没有执行真实 CANN 设备编译、A5 的特殊数值/精度验证或性能测试。结合第 14 节的接口差异，当前快照不能作为联合 PR 已完成编译和上板验收的结论。

## 16. 源码导航

Tensor 路径均相对于 `include/blaze/`，对应 [PR635 当前变更](https://gitcode.com/cann/ops-tensor/pull/635)：

| 文件 | 相对主线状态 | 本文主要关注内容 |
| --- | --- | --- |
| epilogue/block/block_epilogue_rotate_dual_level_quant_level0.h | 新增 | CollectSlice、GatherVf、ClampVf、FiniteAbs、NormalizeVf、NormalizeVector、StoreLevel0Scale |
| epilogue/block/block_epilogue_rotate_quant.h | 修改 | FixpipeInput、普通 MX 接收、InitNormalized/ComputeNormalizedTile/StoreNormalizedTile |
| gemm/block/block_mmad.h | 修改 | 删除专用 Block include |
| gemm/block/block_mmad_matmul_fixpipe_opti.h | 修改 | 标准输出握手、BF16 splitM、RHS 复用、有效 L0C 形状 |
| gemm/block/block_mmad_rotate_quant.h | 删除 | 专用矩阵乘下线 |
| gemm/block/block_scheduler_grouped_matmul.h | 修改 | Matrix/BatchTransposedA、分组原点和完整任务坐标 |
| gemm/block/block_scheduler_matmul_basic.h | 修改 | 可选 BatchInterleaved，默认行为保留 |
| gemm/block/block_scheduler_rotate_quant.h | 删除 | 专用 scheduler 下线 |
| gemm/kernel/kernel_grouped_matmul.h | 修改 | 能力分支、ProcessFixpipeSingleGroup、分组消费 |
| gemm/kernel/kernel_rotate_dual_level_quant.h | 新增 | ABI 5、ProcessTasks/ProcessGroups/ProcessTile/ProduceRotation |
| gemm/kernel/kernel_rotate_quant.h | 删除 | 专用内层下线 |
| gemm/kernel/kernel_tbmm_basic.h | 修改 | TBMM 视图、公共 MX 消费和 slot 初始化/收尾 |
| gemm/kernel/kernel_universal.h | 修改 | 删除专用 kernel include |
| gemm/policy/dispatch_policy.h | 修改 | 下线专用 policy、保持公共四参数策略 |

以下文件被复用但不在本次 Tensor PR 的变更列表：`gemm/utils/sync.h` 提供标准 mode/flag 和第二 AIV 路由；`epilogue/tile/arch35/mx_quant.h` 提供 GroupMaxExp/GenScale/Quantize 及数值细节。不能把对这些已有文件的调用描述为本次新增了一套底层 API。

NN 入口和 Host 的核对位置对应 [PR13688](https://gitcode.com/cann/ops-nn/pull/13688)：

| NN 路径 | 核对内容 |
| --- | --- |
| experimental/matmul/rotate_dual_level_quant/op_kernel/arch35/blaze/rotate_dual_level_quant_blaze_kernel.h | 外层模板组合、Params、alpha 和 dtype |
| experimental/matmul/rotate_dual_level_quant/op_kernel/arch35/rotate_dual_level_quant.cpp | 混合任务类型、空输入及 tiling 分发 |
| experimental/matmul/rotate_dual_level_quant/op_kernel/arch35/rotate_dual_level_quant_tiling_data.h | 当前 ABI、tile 和 UB 字段 |
| experimental/matmul/rotate_dual_level_quant/op_host/arch35/rotate_dual_level_quant_tiling_policy.h | H/baseK 选择、现有 UB 估算与槽数 |
| experimental/matmul/rotate_dual_level_quant/op_host/rotate_dual_level_quant_common.h | shape、属性、两级块大小和输出形状 |
| experimental/matmul/rotate_dual_level_quant/CMakeLists.txt | 依赖 Tensor 标记的匹配规则 |
| matmul/rotate_quant/op_kernel/arch35/blaze/rotate_quant_blaze_kernel.h | 尚未切换的普通 RotateQuant 专用组合 |
| matmul/rotate_quant/op_kernel/arch35/rotate_quant.cpp | Blaze/基础 API 分支和任务类型 |
| cmake/third_party/ops-tensor.cmake | 依赖提交与实际选取的 Tensor 源码路径 |

接口规格可配合阅读 [aclnnRotateDualLevelQuant](aclnnRotateDualLevelQuant.md)，但其中旧 ABI 状态文字应与第 14 节列出的实际代码差异区分。本文只记录本次快照下的实现及联动事实，不修改既有 API 文档或代码。
