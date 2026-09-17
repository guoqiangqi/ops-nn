# 一维反卷积 localW 与 balancedM 优化设计

本文面向首次检视本方案的读者，说明优化目标、执行方式及可核对的准入条件。主要对象为 `Conv3DTransposeV2`，实现复用 `Conv3DBackpropInputV2` 的 arch35 Host / Kernel 路径。参考硬件为 Ascend 950（DAV_3510）。

## 1. 问题原因与设计目标

严格一维反卷积中，矩阵计算的 M 轴对应输出宽度 W，N 轴对应每组输出通道。性能主要受到以下两类问题影响：

- **长 W 的数据驻留开销。** 整行特征数据占用较多 L1 空间，限制基本块和 K 方向加载步长；拆分卷积核空间轴还会增加外层循环及累加开销。
- **核间任务不均衡。** batch、有效组数和输出通道提供的并行任务不足，或任务数不能均匀分配到计算核时，较大的单核 M 任务会拉长完成时间。Depthwise 的组扩维会把多个原始组打包成一个有效组，进一步减少组方向任务数。

方案通过局部数据加载和 M 方向任务细分降低开销。目标是减少执行时间；使用核数仅是观察指标，增加核数本身不代表收益。

| 策略 | 核心设计 | 调整范围 |
|---|---|---|
| localW | 按基本 M 块加载局部 W 窗口及卷积核所需的相邻数据，将完整 Kw 合入 K，再联合选择 W 分核 | L0 基本块、L1 加载步长和单核 M/N 分工 |
| balancedM（balanceM） | 保留常规计算与加载方案，重新选择单核 M 长度 | `singleCoreM` 及由它派生的任务数、核数；保留 L0/L1 基本参数 |

## 2. 术语与执行位置

| 记号 | 含义与代码对应 |
|---|---|
| `W`、`Win` | 反卷积输出宽 `dedx_w`、输入宽 `dedy_w` |
| `Cout`、`Cin` | 反卷积输出通道 `dedx_cin`、输入通道 `dedy_cout` |
| `G`、`Ge`、`E` | 原始组数 `groups`、有效调度组数 `real_g`、组扩维倍数 `enlarge` |
| `Kw`、`S`、`D` | W 方向卷积核大小、stride、dilation |
| `Keff` | 有效卷积核宽度：`(Kw - 1) × D + 1` |
| `C` | 平台可用 AIC 核数 |
| `tileM`、`baseM` | 单个核间任务的 M 长度、核内一次基本块计算的 M 长度；一个任务可包含多个基本块 |

两项优化位于 **inner-product 模板的自动 tiling 路径**：

```text
算子通用校验与模板选择
  ├─ smallshape / 其他模板：执行各自方案
  └─ inner-product
       ├─ 知识库 tiling 命中：使用知识库结果
       └─ 自动 tiling
            ├─ localW 准入且重算成功：提交 localW
            └─ 否则：常规 tiling → 尝试 balancedM → 提交结果
```

Smallshape 自身采用 M/N 联合分核，不调用这两项优化。LocalW 成功后直接返回，不再叠加 balancedM。以下条件描述自动策略选择；知识库命中的结果不经过这两个准入入口。

## 3. 两项优化的公共准入门槛

以下条件必须同时满足：

| 类别 | 条件 |
|---|---|
| Batch | **`batch = 1`** |
| 数据类型 | **输入特征、权重、输出均为 BF16**；shape 等辅助输入维持算子原有类型 |
| Bias | **group=1 时可选，存在时为 FP32**；本文支持的 depthwise 路径要求无 bias |
| 一维拓扑 | 输入、输出的 D/H 和 Kd/Kh 均为 1；D/H 的 stride、dilation 均为 1；D/H 的 backprop pad 均为 0 |
| 数据格式 | 输入特征、权重、输出均为 NCDHW |
| 互斥优化 | C04、FullLoad、VecTrans、SplitKernel、SplitK 均未启用，且 `kernelSplitMode = NO_SPLIT_KERNEL` |
| 其他 | `offsetX = 0`；通过算子通用参数校验 |

Batch 和 dtype 由共享入口 `IsOneDimSplitInputAdmitted()` 检查。BF16 bias 不在支持范围内；当前算子通用校验会直接拒绝该输入。

## 4. localW 的准入与设计

### 4.1 按用例快速判断

在满足公共条件的基础上：

| 用例类型 | 输出 W 门槛 | 其他业务条件 |
|---|---|---|
| group=1，`Cout ≤ 96` | **`W > 1024`** | 无组扩维，`D = 1`，bias 可选 |
| group=1，`97 ≤ Cout ≤ 768` | **`W > 2048`** | 无组扩维，`D = 1`，bias 可选 |
| group=1，`Cout > 768` | 不准入 | 超过通道块数上限 |
| Depthwise，`G > 1` | **`W > 1024`** | `Cin = Cout = G`，`Ge = G`，有效每组输入/输出通道均为 1，无 bias |
| 其他 group>1 分组卷积 | 不准入 | 不属于当前支持的业务类型 |

通道门槛的代码表达式是 `ceil(Cout / n0) ≤ 6`，或 `ceil(Cout / n0) ≤ 48 且 W > 2048`；本路径 `n0 = 16`。这些是尝试 localW 的必要条件，不能单独保证最终启用。

### 4.2 卷积参数及边界条件

还必须满足：

- `Win > 0`，`Kw > 1`，`D > 0`，**`1 ≤ S ≤ Keff ≤ 255`**。
- `blockSize = 16`，采用原始分组模式 `ORIGIN`。
- 初始空间轴加载模式为 `NO_TILING_HWK`、`TILING_HK`、`TILING_HK_WK` 之一。
- 左右 backprop pad 均在 `[0, 255]`，且严格小于 `Keff`。右侧由下式计算：

```text
expandedW = (Win - 1) × S + 1
bpRight = W - expandedW + Keff - 1 - bpLeft
```

这里检查的是 backprop pad，并非直接检查调用接口传入的正向 padding。Group=1 还要求 `D=1`，因此其步长条件可简写为 `1 ≤ S ≤ Kw ≤ 255`。

### 4.3 为什么采用这些宽度门槛

- **1024** 对应 localW 初始 `baseM` 上限：只对超过一个最大基本 M 块的输出行尝试该方案。
- **2048 与通道上限** 用来限制输出通道较多时反复加载特征窗口的开销。更宽的 W 提供更多摊销空间；这是一项启发式准入限制，不是性能收益的数学保证。
- **候选长度下限 `min(baseM, 256)`** 用于避免把 W 任务切得过碎，保留基本计算密度。它限制候选任务长度，与上述输出宽度准入门槛含义不同。

代码判断的是输出 W。输入 `Win × strideW` 只能近似反映输出宽度；应使用实际输出 shape。通常：

```text
W = (Win - 1) × S - padLeft - padRight + Keff + outputPaddingW
```

**不存在对所有用例通用的“超过某个 W 就启用 localW”的最终阈值。** Smallshape 路由、组扩维、互斥优化及 L1 容量共同决定实际范围，也可能使触发区间不连续。第 8 节给出可复核的代表点。

### 4.4 局部加载与资源一致性

LocalW 以基本块为单位将特征窗口加载到 L1，窗口覆盖宽度按 `baseM + Keff - 1` 计算；GM 中的行跨度仍保持全局布局。完整 Kw 进入 K 维计算，Host 在这一加载模型下重算 L0/L1 和分核。

如果资源兜底改变 `baseM` 或 `baseN`，必须按最终参数重新计算 N 方向任务数、W 切分、单核参数和 K 加载步长，并再次校验 L1。仅在所有检查通过后提交 tiling；失败则恢复原状态并进入常规路径。

## 5. balancedM 的准入与收益判断

### 5.1 支持的业务类型

除公共门槛外，接受以下两类：

| 类型 | 精确条件 |
|---|---|
| group=1 | `G = Ge = E = 1`，分组模式 `ORIGIN`，权重加载为 `B2_TRANSPOSE_AND_REVERSE`；**bias 可选** |
| 组扩维 depthwise | `G > 1`，`Cin = Cout = G`，`E > 1`，`Ge = ceil(G/E) < G`，有效每组输入/输出通道均为 E；模式 `ENLARGE`，权重加载为 `B2_REVERSE_ONLY`，无 bias |

Depthwise 最后一个打包组可以不满 E 个原始组。普通分组卷积及未扩维 depthwise 不属于 balancedM 的业务范围。

特征加载还须为常规模式配对：`NO_TILING_HWK + TPL_GM_TO_L1`、`TILING_HK + ENABLE_TILING_HK` 或 `TILING_HK_WK + ENABLE_TILING_HK_WK`。

BalancedM 要求 `W > 0`，没有 localW 的 `W > 1024`、输出通道上限或 group=1 的 `dilationW = 1` 限制；两项优化均允许 `strideW = 1`。最终是否修改分核，由下述评分决定。

### 5.2 共享的有限候选搜索

两项优化共用 M 切分搜索。记 N 方向任务数为 `nCnt`，则公共准入下：

```text
P = Ge × nCnt                          # 不含 M 方向的并行任务数，batch 已限制为 1
mCnt = ceil(W / tileM)
score(tileM) = ceil(P × mCnt / C) × ceil(tileM / baseM)
```

评分估计最繁忙核需要执行的基本 M 块轮数。LocalW 使用 `nCnt = ceil(有效每组输出通道 / baseN)`；balancedM 使用常规 tiling 的 `nCnt = ceil(nValue / singleCoreCin)`。

搜索 `q = 2 ... min(ceil(W/minTileM), C)`，令候选 `tileM = align_up(ceil(W/q), 16)`，排除 `tileM < minTileM` 或 `tileM ≥ W`。只在 **`candidate < current`** 时替换当前最优结果，同分保留已有方案。

- **BalancedM：** `minTileM = baseM`，以当前 `singleCoreM` 为基线；没有严格更低的评分就不修改。
- **LocalW：** `minTileM = min(baseM, 256)`，以对齐后的整 W 为基线；即使没有更优分核，仍可保留整 W 任务并启用局部 L1 窗口。因此 `enableLocalW=1` 不一定意味着 W 被分给多个核。

原始 group 数不能独立决定分核是否不均。应观察 `P × mCnt`：小于 C 时存在空闲核，不能整除 C 时最后一轮任务不满；但这两种现象都不保证继续切 M 有收益。例如当前评分已经为 1，则无法严格改善。

## 6. Kernel 内部实现

### 6.1 任务分配与运行时选择

Kernel 将 batch、有效组、M、N 等方向的任务映射到计算核。每个 M 任务的全局起点为 `mCoreIdx × singleCoreM`，尾任务使用剩余的实际长度；任务内部再按 `baseM` 迭代。输入、权重及输出地址由任务的组号、通道号和空间位置共同决定。

LocalW 复用通用 `TPL_GM_TO_L1` 模板，通过 tiling 中的 `enableLocalW` 初始化运行时标志 `isLocalW_`。`UseLocalWWindow()` 仅在这一通用加载模板中启用局部窗口分支。窗口随基本 M 块移动，因此 localW 关闭 A1/B1 的 full-load 复用标志，避免使用不属于当前窗口的缓存状态。

### 6.2 每个基本 M 块的窗口计算

`UpdateCurHoSize()` 根据任务起点和块内索引计算全局输出起点，随后调用 `UpdateLocalWLoadInfo()`。设该起点为 `m`，本块有效输出长度为 `u = baseUseM`，则需要的展开输入区间是：

```text
needStart = m - bpLeft
needEnd   = m + u - bpLeft + Keff - 1       # 右端不包含
expandedW = (Win - 1) × S + 1
```

先将该区间裁到有效展开输入范围，再向上取整除以 S，得到需要搬运的真实输入索引 `[first, last)`。对应的局部参数为：

```text
realWoSize  = last - first
localL1W    = (realWoSize - 1) × S + 1
localWoStart = first
localPadLeft  = max(first × S - needStart, 0)
localPadRight = max(needEnd - first × S - localL1W, 0)
```

在准入约束 `Keff ≥ S` 及合法边界下，每个非空输出块至少覆盖一个真实输入点。首块和末块由局部 padding 补齐边界，中间块使用滑动窗口。L1 为最大基本块预留 `baseM + Keff - 1` 的空间，实际窗口按当前块长度计算。

### 6.3 GM → L1 → L0 的数据加载

以准入的 NCDHW 路径为例：

1. **GM → L1：** 在原始输入地址上叠加 `localWoStart`，只搬运 `realWoSize` 个 W 点。源通道跨度仍使用完整全局输入大小，不能替换为局部宽度；目的 L1 跨度使用 `localL1W`。
2. **Stride 处理：** S>1 时先清零 A1，并按 S 的间隔写入真实输入，形成插零后的局部数据。**S=1 时窗口连续，不需要插零清零；即使 S=1，只要局部宽度小于整行宽度，搬运参数仍采用局部宽度。**
3. **L1 → L0A：** 设置局部左右 padding，并将 Load3D 的 `mStartPt` 置为 0，使窗口坐标从局部原点开始。边界外的零由 Load3D padding 语义提供，与 S>1 的内部插零分别处理。
4. **权重 → L0B：** 复用原有权重转置/反转或仅反转路径。完整 Kw 参与 K 维计算，按 Host 给出的 `stepKa`、`stepKb` 加载相应 K 段。

因此 stride=1 不需要新增 Kernel 专用分支。检视重点是局部宽度能否进入搬运参数、全局源跨度是否保留，以及 Load3D 的窗口坐标和 padding 是否配套。

### 6.4 计算、bias 与输出写回

局部加载后执行通用 `ComputeForNoTilingHWk()` 计算循环，BF16 输入参与 Cube 计算，结果在 FP32 L0C 中累加。Bias 存在时由原有 bias 加载与累加路径处理，无 bias 时进入对应的无 bias 计算分支。

计算完成后，通过 Fixpipe 按 `baseUseM`、`baseUseN` 写回有效数据并转换为 BF16。目标地址由任务的全局输出偏移及块内 M/N 偏移构成；写回通道跨度仍为全局输出空间大小。相邻任务的输入窗口可以重叠，但输出区间不重叠，localW 不需要额外的跨核求和。

### 6.5 balancedM 在 Kernel 中的作用

BalancedM 不增加专用 Kernel 分支。Host 改写 `singleCoreM` 后，原有任务调度自动获得新的 M 任务数、起点和尾任务长度，再执行既有加载、计算及写回流程。组扩维 depthwise 继续使用原有组打包和尾组处理；改变 M 切分不会改变原始 group 与打包组之间的映射。

## 7. 正确性与调用路径

- LocalW 必须保持全局输入/输出寻址、局部窗口起点及边界补零一致；各 M 任务覆盖完整输出且互不重叠。
- BalancedM 复用既有 kernel 的 M 分块和尾块处理；组扩维尾组由原有机制处理。
- LocalW 通过显式 tiling 字段 `enableLocalW` 控制 Kernel 局部加载分支，复用通用加载模板入口。Host、tiling 数据声明和 Kernel 对该字段的解释必须一致。
- 接口验收应覆盖 ACLNN、PyTorch eager 和 `torch.compile` 图模式。同一用例应确认实际 tiling 分支、编译成功、执行成功和数值正确；仅图捕获成功不能代表图模式验证通过。

## 8. 代表用例与验证范围

以下为本版本 Host tiling 验证点，平台配置为 36 AIC、L1 512 KiB、L0C 256 KiB。统一使用 batch=1、BF16、NCDHW、`Kw=4`、`strideW=2`、`dilationW=1`、零 padding / output padding；bias 存在时为 FP32。

| 类型 | Cin / Cout / G | Win → W | Bias | 实际选择 |
|---|---|---|---|---|
| group=1 长 W | 32 / 48 / 1 | 8161 → 16324 | 有或无 | localW |
| group=1 多输出通道 | 32 / 1024 / 1 | 1120 → 2242 | 有或无 | balancedM |
| 原始 depthwise | 24 / 24 / 24 | 8161 → 16324 | 无 | localW |
| 组扩维 depthwise | 192 / 192 / 192 | 4096 → 8194 | 无 | balancedM，E=16、Ge=12 |
| smallshape | 32 / 48 / 1 | 3360 → 6722 | 有 | 原 smallshape，不启用两项优化 |

这些是代表点，不是用例白名单或连续宽度区间。

Stride=1 的补充验证使用以下代表配置（其余公共条件相同，差异见表）：

| 类型 | Cin / Cout / G | Win → W | 附加参数 | 实际选择 |
|---|---|---|---|---|
| group=1 长 W | 32 / 48 / 1 | 16321 → 16324 | bias 有/无，随机/全一输入 | localW，baseM=singleCoreM=1024 |
| 通道与 M 尾块 | 17 / 47 / 1 | 16333 → 16333 | 左右 padding=1/2，带 bias | localW |
| 多 N 任务 | 32 / 512 / 1 | 4479 → 4482 | 无 bias | localW，baseM=singleCoreM=512 |
| depthwise | 24 / 24 / 24 | 16385 → 16388 | 无 bias，随机/全一输入 | localW，baseM=1024、singleCoreM=5472 |
| depthwise 膨胀卷积 | 17 / 17 / 17 | 16403 → 16403 | dilationW=3，左右 padding=2/7，无 bias | localW，baseM=1024、singleCoreM=8208 |

验证结果：

- **Host：19/19 项准入检查符合预期。** 包含上表正例、stride=2 回归及 batch/dtype、Kw、通道、dilation、宽度排除条件。
- **NPU：13/13 个 TTK Kernel 用例编译、执行和精度检查通过。** 编译产物使用的核数与 Host 预测一致；其中 9 个为新增 stride=1 localW 用例，2 个为 stride=2 localW 回归，另 2 个覆盖 smallshape 和 balancedM。
- CPU Golden 以 FP64 计算后转换为 BF16，使用 `rtol=atol=0.001` 的 TTK isclose 判定。3 个全一用例符合比例均为 100%；随机用例均通过 TTK 精度标准，PASS 不表示逐位完全相同。
- 本轮未进行性能对比及 ACLNN / PyTorch 图模式回归。

本地验证产物：[用例 CSV](/home/hexinhui/tmp/conv_localw_stride1_20260917/cases.csv)、[验证报告及复现步骤](/home/hexinhui/tmp/conv_localw_stride1_20260917/report.md)。

## 9. 代码检视入口

| 检视内容 | 文件与函数 |
|---|---|
| 公共门槛、各业务分支、候选评分、资源重算及执行顺序 | [inner-product Host](conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp)：`IsOneDimSplitInputAdmitted`、`IsJointLocalWSplitCapable`、`IsBalancedMSplitCapable`、各 `*BusinessAdmitted` / `*GroupOneAdmitted` / `*DepthwiseAdmitted`、`SelectMSplit`、`RunLocalWRecompute`、`DoLibApiTiling` |
| Smallshape 路由与原有联合分核 | [smallshape Host](conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_input_v2_small_shape_tiling.cpp)：`IsCapable`、`DoLibApiTiling` |
| Kernel 任务划分及单核调用 | [rowC 调度](conv/conv3d_backprop_input_v2/op_kernel/arch35/conv3d_backprop_input_v2/conv3d_dx_rowc_block.h)：`CalBasicBlockCore` |
| 局部窗口计算、缓冲区与计算循环 | [Kernel 主流程](conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_func_arch35.h)：`UpdateLocalWLoadInfo`、`UpdateCurHoSize`、`InitFullLoadFlag`、`Compute` |
| 局部输入搬运与 Load3D 参数 | [GM → L1A](conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/impl/conv_bp_sub_func_load_gm_to_l1a.h)：`CalcOutToA1DstAddr`、`CalcLoadToA1Dn2NzParams`、`LoadToA1ForDn2Nz` |
| 输出寻址、有效尾块与类型转换 | [L0C 写回](conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/impl/conv_bp_input_sub_func_store_l0c.h)：`ComputeDstOffset`、`LoadL0c2GmForNz2Dn` |
| LocalW 运行时标志的数据定义 | [tiling 数据结构](conv/conv3d_backprop_input_v2/op_host/op_tiling/conv3d_backprop_input_v2_tiling_data_arch35.h)：`enableLocalW` |

检视时重点确认：公共门槛覆盖两个入口；业务分支与模板状态一致；评分使用最终分核参数；资源兜底后参数重新自洽；失败恢复完整；局部窗口及尾块处理正确。

## 10. Tiling 阶段伪代码

以下保留实际函数名，用注释概括其作用；省略日志、重复参数传递和部分通用参数检查。`l0`、`l1`、`core` 表示可被函数更新的参数对象，`W` 表示输出宽。代码中的 `BalancedM` 对应本文所说的 balanceM。

### 10.1 总入口：先尝试 localW，常规路径末尾再尝试 balanceM

模板选择在此之前完成；smallshape 执行自己的 `DoLibApiTiling()`，不会进入下面的两个优化入口。知识库命中状态由前置的 `GetTilingFromRepo()` 设置。

```text
Conv3DDXV2InnerProductTiling::DoLibApiTiling():
    if isGetTilingFromRepo:
        return SUCCESS                         # 直接使用知识库 tiling

    if TryJointLocalWSplit():
        return SUCCESS                         # localW 已提交，不再执行 balanceM

    # localW 不准入，或尝试失败且已经恢复现场：执行常规 tiling
    CalcKSegment()                             # 常规 K 分段决策
    InitBaseMNK(l0)                             # 初始化基本计算块
    if not InitL1Params(l1, l0):
        return FAILED
    SetSingleCoreInfo(core, l0)                 # 常规 M/N 分核
    CalStepK(l1, l0)                            # 计算 K 方向加载步长

    if not IsL1ParamsValid(l1, l0):
        LegalProtection(l1, l0)                # 资源兜底
        if not IsL1ParamsValid(l1, l0):
            return FAILED
        SetSingleCoreInfo(core, l0)

    SetTilingCondition(core, l1, l0)            # 确定最终加载与模板条件
    if not CheckVectorCoreNum():
        return FAILED

    ApplyBalancedMSplit(core, l0)               # 有严格收益才更新 singleCoreM
    SetTilingData(core, l1, l0)                 # 派生最终任务数、核数并提交
    return SUCCESS
```

### 10.2 localW：准入、重算、成功提交或失败恢复

```text
IsJointLocalWSplitCapable():
    require IsOneDimSplitInputAdmitted()        # batch=1；x/w/y=BF16；可选 bias=FP32
    require IsStrictOneDimShape(runInfo)        # 严格 1D
    require IsNcdhwOnly(runInfo)                # x/w/y 均为 NCDHW
    require not IsExclusiveProviderActive(...) # 没有互斥优化
    require W > 1024 and Win > 0
    require Kw > 1 and 1 <= strideW <= 255 and dilationW > 0
    require blockSize == 16 and offsetX == 0
    require groupConvMode == ORIGIN
    require 初始模式属于 NO_TILING_HWK / TILING_HK / TILING_HK_WK
    require IsLocalWWAxisBoundsValid()          # strideW <= Keff <= 255；左右 pad 合法

    return IsLocalWDepthwiseAdmitted()          # 原始 depthwise，无 bias
        or IsLocalWGroupOneAdmitted()           # group=1，可选 bias；通道/W/dilation 门槛
    # 任一 require 不成立，返回 false；精确业务条件见第 4 节

TryJointLocalWSplit():
    if not IsJointLocalWSplitCapable():
        return false

    saved = SnapshotLocalWAttempt()            # 保存尝试前的状态
    enableLocalWSplit = true
    tilingHkWkMode = NO_TILING_HWK
    将完整 Kw 合入 K，并重算 lenHkWkC0 / kValue
    清除 SplitK、UB 分段累加及输出预初始化状态

    if not RunLocalWRecompute(l0, l1, core):
        RestoreLocalWAttempt(saved)            # 失败恢复，交回常规 tiling
        return false

    SetTilingData(core, l1, l0)                 # 唯一提交点，写入 enableLocalW
    return true

RunLocalWRecompute(l0, l1, core):
    CalcKSegment()
    InitBaseMNK(l0)                             # localW 状态下转入 InitLocalWBaseMNK()
                                               # 按局部窗口初始化并约束基本块
    if not ChooseLocalWTile(l0):
        return false
    if not InitL1Params(l1, l0):
        return false
    SetSingleCoreInfo(core, l0)                 # 根据所选 tileW 生成分核
    CalStepK(l1, l0)

    oldMN = (l0.baseM, l0.baseN)
    if not IsL1ParamsValid(l1, l0):
        LegalProtection(l1, l0)
    if not IsL1ParamsValid(l1, l0):
        return false

    if (l0.baseM, l0.baseN) != oldMN:
        if not ChooseLocalWTile(l0):            # 用最终 baseN 重算并行任务数 P
            return false                       # 再以最终 baseM/baseN 重选 tileW
        SetSingleCoreInfo(core, l0)
        CalStepK(l1, l0)
        if not IsL1ParamsValid(l1, l0):
            return false

    SetTilingCondition(core, l1, l0)
    return loadB1Condition == ENABLE_LOCAL_W
       and loadB2Condition 属于 B2_TRANSPOSE_AND_REVERSE / B2_REVERSE_ONLY

ChooseLocalWTile(l0):
    nCnt = ceil(有效每组输出通道 / l0.baseN)
    P = batch × real_g × nCnt
    choice = SelectLocalWSplit(W, l0.baseM, m0, P, coreNum)
    if not choice.enabled or GetLocalWSplitL1Width(l0.baseM) == 0:
        return false
    localWSplitTileW = choice.tileW
    return true
```

### 10.3 balanceM：业务准入后，仅接受严格改善的 M 切分

```text
IsBalancedMSplitCapable():
    require IsOneDimSplitInputAdmitted()        # 与 localW 共用 batch/dtype/bias 检查
    require IsStrictOneDimShape(runInfo)
    require IsNcdhwOnly(runInfo)
    require not IsExclusiveProviderActive(...)
    require W > 0 and offsetX == 0
    require 常规 HWK 模式与 B1 加载方式配对       # 见第 5.1 节，不接受 localW 模式
    return IsBalancedMBusinessAdmitted()        # group=1 可选 bias，或扩维 depthwise 无 bias
    # 任一 require 不成立，返回 false

ApplyBalancedMSplit(core, l0):
    if not IsBalancedMSplitCapable():
        return false
    if core.singleCoreM == 0 or core.singleCoreCin == 0 or l0.baseM == 0:
        return false

    nCnt = ceil(nValue / core.singleCoreCin)
    P = batch × real_g × nCnt
    choice = SelectMSplit(W, l0.baseM, m0, P, coreNum,
                         currentTileM=core.singleCoreM,
                         minTileM=l0.baseM)
    if not choice.enabled:
        return false                           # 无严格改善，保留常规分核

    core.singleCoreM = choice.tileW             # 不修改 L0/L1 基本参数
    return true                                # 由总入口 SetTilingData() 统一提交
```

### 10.4 共享候选搜索：两种策略的基线与启用条件不同

```text
EvaluateMSplit(W, baseM, P, coreNum, tileW):
    mCnt = ceil(W / tileW)
    criticalWork = ceil(P × mCnt / coreNum) × ceil(tileW / baseM)
    return {tileW, mCnt, criticalWork, enabled=false}

SelectMSplit(W, baseM, m0, P, coreNum, currentTileM, minTileM):
    if 任一必要参数为 0:
        return disabled_choice
    best = EvaluateMSplit(W, baseM, P, coreNum, currentTileM)
    qLimit = min(ceil(W / minTileM), coreNum)
    for q in 2 ... qLimit:
        tileW = align_up(ceil(W / q), m0)
        if tileW < minTileM or tileW >= W:
            continue
        candidate = EvaluateMSplit(W, baseM, P, coreNum, tileW)
        if candidate.criticalWork < best.criticalWork:
            candidate.enabled = true
            best = candidate                   # 同分保留已有结果
    return best

SelectLocalWSplit(W, baseM, m0, P, coreNum):
    if m0 == 0:
        return disabled_choice
    best = SelectMSplit(W, baseM, m0, P, coreNum,
                        currentTileM=align_up(W, m0),
                        minTileM=min(baseM, 256))
    best.enabled = (best.tileW != 0)            # 整 W 也是有效的 localW 候选
    return best
```

因此，**localW 的最终触发条件是“准入通过且局部窗口 tiling 重算成功”**，可以保留整 W 任务；**balanceM 的最终触发条件是“常规 tiling 成功、准入通过且候选评分严格下降”**。LocalW 成功后直接返回，两项优化不会串联执行。
