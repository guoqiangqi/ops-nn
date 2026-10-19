# Polyphase 一维反卷积需求与实现说明

本文对应 2026-10-18 完成公共搬运函数整理、全量测试后的实现，随后仅调整 kernel 目录及 include 路径。适用平台为 DAV_3510。文中以 Conv1DTranspose 的输入、输出方向解释通道，Conv3DBackpropInputV2 的字段映射见第 3 节。

## 1. 需求、验收目标与当前边界

### 1.1 功能需求

| 项目 | 目标规格 |
| --- | --- |
| 空间维度 | dedx、dedy、filter 的 D、H 均为 1；除 W 外 stride 均为 1 |
| 数据格式 | 本实现使用 NCDHW，1D 数据表示为 `[N, C, 1, 1, W]` |
| batch / group | `N >= 1`，`1 <= G <= 768` |
| 通道 | `1 <= Cin, Cout <= 768`；`Cin % G == 0`、`Cout % G == 0` |
| kernel / stride | `Kw >= 1`；总体目标 `1 <= strideW <= 64`；PHASED 扩展范围为 `[1, 63]` |
| dilation / output_padding | dilation 全为 1，output_padding 全为 0 |
| padding | W 两侧 padding 非负，D/H padding 为 0；计算后的输出宽度必须为正 |
| dtype | 目标为 BF16、FP16 |
| PHASED dense 扩展 | `Kw % strideW == 0`；保持 DIRECT_DENSE 在内部选择中的优先级 |
| strict depthwise | `G == Cin == Cout`，即每组输入、输出各一个通道 |

通道整除约束来自 group 的语义：各组具有相同的 `Cin/G` 个输入通道和 `Cout/G` 个输出通道。group 扩维只合并调度与矩阵布局，不能引入组间连接。

### 1.2 验收要求

- 功能：目标合法规格应由新增模板覆盖；精度满足 TTK 对应 dtype 标准，不能出现 AIC_ERROR、越界、未写输出或同步挂起。
- 性能：指定 CANN 包原始 binary 为 baseline；目标范围内逐用例至少 `1.1×`，范围外不退化。源码在线编译结果不能替代原包 baseline。
- 完整回归必须包括原 `convtranspose_1d_testcase.csv` 和本轮扩展集合；逐用例保留原包/候选耗时、加速比、实际模板、tilingKey、blockDim，并单列有效退化。
- 原包执行失败的用例记为无有效 baseline，报告候选精度及新耗时，不计算虚构加速比。
- 每个 Polyphase C++ 文件少于 500 行，每个函数少于 50 行；采用库上命名和排版风格，容量、协议位及调优阈值使用具名常量。

### 1.3 当前尚未覆盖的目标

**目标规格不等于当前所有分支的实际准入。** 当前 `Conv3dPolyphaseBase::T` 固定为 BF16，host 仅接受 BF16 输出；FP16 用例由原有其他模板处理。PHASED 的扩展 dense 路径仍要求 `G == 1` 且有 bias；depthwise 路径要求无 bias。DIRECT_DENSE 还受 tile 资源和调度选择约束。因此，“所有目标合法规格均由新增模板覆盖”及“全部达到 1.1×”目前均未完成。

`N == 1 && G == 1` 的 DIRECT_DENSE 保留了较宽的存量准入，未统一套用 768 通道、stride 64、dilation 1 及 output_padding 0 的扩展限制；strict full-tap 和 depthwise 的部分判断也没有显式的 768 通道上限。它们仍受上游算子校验和资源检查约束。本文记录这些差异，目录整理不改变准入。

## 2. 目录、依赖与两种主模式

专属 kernel 位于 [polyphase_impl](../op_kernel/arch35/convolution_3d_backprop/polyphase_impl)，与通用 `impl` 同级。文件名中的共同前缀 `conv_bp_input_sub_func_polyphase_` 在下表中省略。

| 文件 | 职责 |
| --- | --- |
| [conv3d_polyphase.h](../op_kernel/arch35/convolution_3d_backprop/polyphase_impl/conv3d_polyphase.h) | 协议常量、公共类型、基类及 DX/Transpose 入口；唯一公共入口头文件 |
| [data_move.h](../op_kernel/arch35/convolution_3d_backprop/polyphase_impl/conv_bp_input_sub_func_polyphase_data_move.h) | 公共 GM/L1/L0/UB 搬运模板、phase 重排及 cast 等向量原语 |
| [utils.h](../op_kernel/arch35/convolution_3d_backprop/polyphase_impl/conv_bp_input_sub_func_polyphase_utils.h) | 协议与布局检查、几何计算、内存布局和 MMAD 包装 |
| [transform.h](../op_kernel/arch35/convolution_3d_backprop/polyphase_impl/conv_bp_input_sub_func_polyphase_transform.h) | full-tap filter 打包、输入窗口、bias 与输出重排；分段输出的共同存储函数 |
| [pipeline.h](../op_kernel/arch35/convolution_3d_backprop/polyphase_impl/conv_bp_input_sub_func_polyphase_pipeline.h) | full-tap 的 Cube 计算；DX 的 full-tap 调度 |
| [direct_dense.h](../op_kernel/arch35/convolution_3d_backprop/polyphase_impl/conv_bp_input_sub_func_polyphase_direct_dense.h) | DIRECT_DENSE 任务解码、group 扩维、矩阵计算、fold 和任务循环 |
| [depthwise_segmented.h](../op_kernel/arch35/convolution_3d_backprop/polyphase_impl/conv_bp_input_sub_func_polyphase_depthwise_segmented.h) | depthwise phase/tap 边界、单段计算、串行和并行 phase 输出 |
| [dense_segmented.h](../op_kernel/arch35/convolution_3d_backprop/polyphase_impl/conv_bp_input_sub_func_polyphase_dense_segmented.h) | dense 单段 filter 打包、通道分块计算、带 bias 输出 |
| [transpose_phased.h](../op_kernel/arch35/convolution_3d_backprop/polyphase_impl/conv_bp_input_sub_func_polyphase_transpose_phased.h) | Transpose 的角色分发、统一 task/phase/tap-segment 遍历及同步初始化、收尾 |

除 `data_move.h` 外的上述子函数头文件在入口类内部包含，内容是类成员定义，不能作为独立公共头文件包含。`data_move.h` 继续通过 `../impl/` 依赖库上通用的 GM→L1、Fixpipe 和 vector helper；这些通用文件供其他模板共用，仍留在 `impl`。

Host 保留在 [op_host/op_tiling/arch35](../op_host/op_tiling/arch35)：`conv3d_backprop_input_v2_polyphase_tiling.cpp/.h` 负责选择、序列化及对外类；`_common.h` 定义 Plan、资源和具名常量；`_direct.cpp`、`_full_tap.cpp`、`_segmented.cpp` 分别构建三类 tiling 候选。Host 文件的拆分不等于 kernel 主模式数量。

Transpose 主模式只有 **DIRECT_DENSE（协议值 2）** 和 **PHASED（协议值 0）**。PHASED 内部通过编译期 `PhasedStrategy` 选择 ONE_PHASE、SERIAL_DEPTHWISE、PARALLEL_DEPTHWISE、DENSE_SEGMENTED。Transpose 的 ALL_PHASE、COARSE 和 full-tap depthwise persistent L0 分支已移除；DX 保留原 full-tap 选择与协议。报表为分析性能保留更细的名称。

```mermaid
flowchart TD
    H[Host 选择 Plan 并校验资源] --> E[conv3d_polyphase.h]
    E --> D[DIRECT_DENSE: ProcessDirectDense]
    E --> P[PHASED: ProcessPhased]
    P --> F[Full tap: ONE_PHASE]
    P --> S[Segmented: depthwise / dense]
    D --> M[公共 PolyphaseDataMove 与向量原语]
    F --> M
    S --> M
```

DX 入口只使用 full-tap PHASED。Transpose 使用两种主模式及全部适用策略。两个入口共同引用新目录内的 `conv3d_polyphase.h`，不保留旧目录转发头文件。

## 3. 数学模型与参数对应

### 3.1 记号

| 本文记号 | 反卷积语义 | host runInfo | kernel tiling |
| --- | --- | --- | --- |
| `Cin` | 输入通道 | `dedy_cout` | `cout` |
| `Cout` | 输出通道 | `dedx_cin` | `cin` |
| `Wi` | 输入宽度 | `dedy_w` | `wo` |
| `Wo` | 输出宽度 | `dedx_w` | `wi` |
| `S, K, L, R` | strideW、Kw、padLeft、padRight | 对应 W 字段 | `strideW, wk, padLeft, padRight` |
| `Ci, Co` | 单组输入、输出通道 | `Cin/G, Cout/G` | 由原始 `oriGroup` 计算 |

以下公式中 `N` 表示 batch；矩阵列块另外记作 `Nt`，避免与 batch 混淆。无 output_padding、dilation 为 1 时：

$$
W_o=(W_i-1)S+K-L-R>0.
$$

对组 `g`、组内输出通道 `o`，一维反卷积为：

$$
Y[n,gC_o+o,w]=b[gC_o+o]+\sum_{i=0}^{C_i-1}\sum_{k=0}^{K-1}
 X[n,gC_i+i,(w+L-k)/S]F[gC_i+i,o,k].
$$

只有 `(w+L-k)` 能被 `S` 整除且输入索引位于 `[0, Wi)` 的项参与求和；无 bias 时取 `b=0`。filter 的物理形状为 `[Cin, Cout/G, 1, 1, Kw]`。

### 3.2 PHASED 分解

令 `w=r+u*S`、`0<=r<S`，则合法 filter tap 必须满足：

$$
k_0=(r+L)\bmod S,\quad k=k_0+tS,\quad
q_r=\begin{cases}1+\lfloor(K-1-k_0)/S\rfloor,&k_0<K\\0,&k_0\ge K.\end{cases}
$$

输入索引变为 `u + floor((r+L)/S) - t`。这样每个 phase 都在原始连续输入上计算，不需要在 GM 物化 stride 插零数据。各 phase 的结果最后按 `r+u*S` 交织回 W。

例如 `S=3, K=6, L=1`，输出 phase 0/1/2 分别使用 tap `{1,4}`、`{2,5}`、`{0,3}`，输入平移分别为 0/0/1。`K % S == 0` 保证每个 phase tap 数相同；它不是所有反卷积的数学要求，而是当前 expanded dense 路径的布局约束。depthwise segmented 已支持不整除与 `K<S` 的空 phase。

Load3D 顺序读取递增输入窗口，而上述公式的输入索引随 tap 递减。因此 filter pack 将段内 tap 逆序排列。短尾段也按完整 `cap` 容量逆序，未用 tap 清零，输入窗口起点必须仍按 `cap` 推导；只更改 tap 数、不调整窗口和打包位置会产生错位。

### 3.3 DIRECT_DENSE 分解

先计算中间矩阵 `P[x,o,k] = sum_i X[x,i] * F[i,o,k]`，即 `M×Ci` 乘 `Ci×(c*K)`，其中 `c` 为当前输出通道块。Cube 只沿输入通道归约；AIV 再按合法 `(x,k)` 将 `P` fold 成输出 W，沿 tap 归约，最后加 bias、转 BF16。

该方式省去逐 phase filter 打包，适合能够摊薄中间矩阵与 fold 开销的规格。代价是 `P` 的列数包含 `Kw`，需要 FP32 中间输出，且 AIV 有 phase/tap 循环；它不保证比 SmallShape 快。

## 4. 实际准入与路由

公共入口检查：DAV_3510、可用 AIC 非零且 AIV/AIC 至少为 2；D/H 退化为 1，D/H stride、dilation 为 1，D/H padding 为 0，W padding 非负；dedy/filter/dedx 均为 NCDHW；输出 BF16；不启用 hf32、relu、quant、offsetX、fixedShift。其他输入 dtype、一致性及 N/C 属性合法性依赖上游公共校验。

### 4.1 主模式规格表

下表均需通过公共入口、上游合法性校验、Plan 资源检查以及最终路由选择。

| 路径 | 形状与属性条件 | bias / 额外限制 |
| --- | --- | --- |
| DIRECT_DENSE 扩展 | `N>=1, G>=1`，非 `G==Cin==Cout`，通道整除；当 `N>1` 或 `G>1` 时，`Cin/Cout/G<=768, S<=64, dilationW=1`，输出宽度满足零 output_padding 公式 | 有/无 bias；能构建合法 Direct Plan 后，该扩展条件允许多波任务 |
| DIRECT_DENSE 存量 | `N=G=1`，非 strict depthwise，正维度、通道整除 | 存量实现没有统一追加上述 768/64/dilation/output_padding 限制；仍需满足下面的调度准入 |
| PHASED full-tap depthwise | `G=Cin=Cout, S=2, K=12, dilationW=1, L=R=0` | 无 bias；Transpose 要求 output_padding 全 0；DX 也可使用 |
| PHASED segmented depthwise | `G=Cin=Cout, N>=1, 1<=S<=63, K>=1, dilationW=1, L/R>=0`，正确的正输出宽度 | 无 bias，output_padding 全 0；未显式设置通道 768 上限；只用于 Transpose |
| PHASED full-tap dense | `G=1, Cin%16=0, Cin=2*Cout, 2<=S<=5, K=2*S, dilationW=1, L=R=0` | Transpose 要求有 bias、零 output_padding，且 Direct 未接走；DX 可使用不带 bias 的 full-tap |
| PHASED segmented dense | `G=1, N>=1, Cin/Cout∈[1,768], 1<=S<=63, K>=1, K%S=0, dilationW=1, L/R>=0` | 有 bias、零 output_padding、非 strict depthwise；Direct 和 strict full-tap 候选未接走时尝试 |

strict depthwise 的定义只包括 multiplier=1。`G=Cin` 而 `Cout!=Cin` 的 multiplier 场景在该路由中属于非 strict depthwise，可以尝试 DIRECT_DENSE。

### 4.2 选择顺序

`SelectPlan` 首先分离 strict depthwise 与其他场景。depthwise 先尝试 `S=2,K=12` 的 full-tap，再尝试 segmented；full-tap 可追加 persistent 优化，segmented 可追加 phase 并行。

Transpose 非 depthwise 的顺序如下：

1. `BuildDirectDense` 构建候选，再由 `RefineDirectDenseGroups` 尝试 group 扩维。
2. Direct 候选存在时，以下任一条件允许选择：`N>1 || G>1`；`Cin>=768`；`K==1 && Cout==1`；无 bias 的 strict dense 且 `Cin>=96, Wo<=16384`；或任务只有一波且不属于“有 bias 的 strict dense”。
3. Direct 未接走时，有 bias 的 strict dense 尝试 full-tap。
4. 再尝试 expanded dense 的 segmented；仍失败则返回不适用，由其他库上模板继续选择。

这是候选可构建条件、调度选择条件和资源条件的交集，不能仅看一条通道或 stride 判断宣称全部规格准入。DX 不执行 Direct 和扩展 segmented 的选择。

外部 tiling 注册优先级为 Polyphase 95、SmallKernel 96、KernelSplitFullLoad 97、KernelSplit 98、SmallShape 99、FullLoad 100、InnerProduct 101、通用 Transpose 102。当前 Polyphase 优先于 SmallShape。内部 `ALL_PHASE`/`A_FULL`/`B_FULL` 表示本实现的驻留选择，与外部 SmallShape、SmallKernel、FullLoad 模板不同。

## 5. DIRECT_DENSE 的 tiling 与 kernel

### 5.1 tile 与工作划分

基础路径 `E=1`。设输出 tile 宽度为 `Wtile`，输出通道块为 `c`：

- `Kfull=align16(Ci)`，`Nt=align16(c*Kw)`；`Nt<=1024`。
- 输入矩阵行数按覆盖 `Wtile` 所需的输入区间上界取 16 对齐，最大 16384；`Wtile<=65520`。
- `mDim=ceil(Wo/Wtile)`，`nDim=ceil(Co/c)`；扩维后按 `E*Co` 计算 `nDim`。
- `tasks=N*ceil(G/E)*mDim*nDim`；`coreNum=min(tasks, min(36, 实际AIC数))`。核按 `task=block; task<tasks; task+=coreNum` 领取任务。

Host 枚举通道块、空间 tile 和 K 分块，检查 L1、L0A/B/C、UB。A/B 可分别全驻留或双缓冲流式加载；`baseK` 必须满足对齐和 K 分解。打分结合波数、Cube 运算、搬运、中间结果、fold 和 K 循环开销，常量属于成本模型经验值，不是数学必要条件。

### 5.2 数据流与缓存

普通 filter 和输入通过 Dn2Nz 进入 L1，L1→L0A 使用窗口为 1 的 Load3D，L1→L0B 使用 LoadData2D。K 分块在 L0C 中累加，Fixpipe 将 FP32 `P` 输出到 UB。AIV fold 对每个 phase 计算有效 tap 与输入索引，屏蔽越界输入，累加、加 bias、cast，再写回输出。

`PrepareDirectDenseTask` 按 `(groupStart, channelStart)` 缓存全驻留 B，允许同核跨 batch/空间任务复用 filter；输入 A 随任务更新。空输入窗口跳过 Cube 计算，AIV 显式生成零或 bias 输出。

### 5.3 group 扩维

`E>1` 将多个组的输入通道拼在 K 维，输出拼在 N 维，filter 构造成块对角矩阵，非本组连接填零。这样可降低小通道组的 16 对齐浪费和任务波数，但可能增加无效乘法，因此由成本模型决定是否启用。

Host 仅在原 group 任务超过可用核数时尝试扩维，`E<=min(16,G)`，候选上限还受输入/输出 C0 对齐周期约束。扩维采用 A/B 全驻留、`nDim=1`，要求额外对齐计算量不超过原方案的 1.25 倍，且模型成本优于原方案的 0.95 倍。还需通过 pack UB、16 位 Gather 索引及 NDDMA stride 边界检查。

**Direct 的 group filter pack 由 OUTPUT 角色，即 AIV0 执行。** 它在 UB 清零、NDDMA 放置各组对角块、Gather 转 NZ，再搬入 B1，通过 request/ready 与 AIC 握手；不是 PHASED 的 AIV1 filter 生产者。最后不足 E 个组时按 `liveGroups` 处理。

### 5.4 SINGLE_AIV 与 DUAL_AIV

`tasks<=coreNum` 时启用 DUAL_AIV，一次任务内按输出通道二分给 AIV0/AIV1，奇数通道前半多一个；AIC 将同一 FP32 中间矩阵分别 Fixpipe 到两路 UB。两路输出写回使用额外完成握手，不能直接去掉尾部同步。

多波任务采用 SINGLE_AIV：AIV0 做输出，AIV1 不参与。两者共享 `ProcessDirectDense<role, dualAiv>` 的唯一任务循环；双 AIV 减少单核 fold 负担，但增加一份中间结果搬运，并非固定收益。

## 6. PHASED 的 tiling 与各策略

### 6.1 统一任务框架

Transpose 由 `ProcessPhased<role, strategy>` 处理任务；角色分为 AIC/CUBE、AIV0/OUTPUT、AIV1/FILTER。任务按 batch、输出通道块、phase 内空间块、phase group 排序。`ForEachActivePhase` 统一迭代 phase，`ForEachTapSegment` 统一迭代 capped tap 段，各角色按相同几何与有效范围生产、消费数据。

full-tap 的 `tasks=N*nDim*mDim`。segmented 并行策略再乘 `dDim`；`coreNum` 不超过任务数和实际 AIC 数。这里的并行增加来自不相交输出 phase，`kDim` 始终为 1，不通过核间 Split-K、atomic 或 GM workspace 归约。

### 6.2 Transpose full-tap：ONE_PHASE

`BuildTransposeOnePhase` 搜索 `baseM`（16～256，16 对齐）、`baseK` 和空间 stripe，仅生成 ONE_PHASE。逻辑 phase 宽度为 `Wi+q-1`，其中 `q=Kw/S`；输出通道块为 16。dense 按实际轮转任务分配计算每个核的完整块和尾块工作量，依次比较任务波数、最忙核的 MMAD 次数、L0B 搬运调用数、Fixpipe 次数、矩阵计算量、搬运字节数，再比较总任务开销及空闲核槽。空闲核槽不再优先于块内循环开销，避免为了填满核而选取过小的 `baseM`。

| 策略 | filter B1 | 执行顺序与输出 | 主要权衡 |
| --- | --- | --- | --- |
| ONE_PHASE | 一个 bank 只含一个 phase，两个 bank 轮换 | 一个 phase 扫完 stripe 中的空间子块，再进入下个 phase；全部 phase 完成后输出 stripe | 节省 B1，但增加 phase 握手，输出 UB 与 stripe 长度相关 |

新的评分只用于 Transpose strict dense full-tap。depthwise ONE_PHASE 沿用原评分；DX 仍由 `BuildOriginal` 搜索 ALL_PHASE/ONE_PHASE，保持既有行为。

dense 用 NDDMA 直接组织 NZ filter，Cube 按 tap 和输入通道块累加，保留 FP32 到 AIV 后加 bias/cast。depthwise 将 16 个独立通道嵌入对角矩阵，Load3D 展开连续输入窗口，MMAD 后可在 Fixpipe 中转 BF16。输出 `S=2` 使用 Interleave，存量 `S=3/4/5` 使用 Gather 恢复连续 W。

### 6.3 ALL_PHASE 与 L0 复用的删除边界

Transpose 不再生成 ALL_PHASE 或 persistent L0 tiling，入口拒绝这两种旧协议组合；专用调度、事件生命周期及 Host 候选搜索已经删除。保留的 ALL_PHASE 协议常量和资源计算服务于 DX，不表示 Transpose 仍有此分支。

此前独立实验中的 dense L1→L0B 批量搬运及 L0B 驻留复用未合入。当前 ONE_PHASE 仍使用公共搬运函数和原有双缓冲同步。

### 6.4 COARSE 删除状态

2026-10-19 按用户选择物理删除 COARSE 的 Host 选择、kernel 策略和专用计算/搬运/同步 helper。DIRECT group-enlarge 保留；strict dense 接续既有 full-tap，资源不满足时沿既有 segmented 或外部模板回退。

验证范围仅为原 COARSE 的 row-95/103/106/144/146，同次性能调用检查最终 repeat 精度与越界，并映射每例全部十次目标调用；不代表全参数域重新验收。结果、真实路由及抖动限制见[本轮性能比较](/home/l00878086/dev/ops-test-kit/record/conv1d_admission_20261010/coarse-removal-20261019/implementation/final-performance-comparison.md)和[功能验收](/home/l00878086/dev/ops-test-kit/record/conv1d_admission_20261010/coarse-removal-20261019/implementation/final-functional-regression.md)。

### 6.5 depthwise SERIAL_DEPTHWISE

支持任意 `Kw>=1`、`S∈[1,63]`、非负 W padding。Host 枚举 `baseM=16..256`，根据 `ceil(Kw/S)`、输入窗口及 L0/UB 容量选择段容量 `cap<=64`，`baseN=16, baseK=16*cap`。tap 总数不再要求一次完整装入片上。

对 phase r 和空间区间 `[uStart,uStart+mr)`，只有下列半开 tap 区间可能贡献：

$$
t\in[\max(0,uStart+shift-(Wi-1)),\;\min(q_r,uStart+mr+shift)),\quad
shift=\lfloor(r+L)/S\rfloor.
$$

kernel 按 cap 切分该区间，每段加载 `baseM+cap-1` 的输入窗口，AIV1 打包对角 filter，Cube 将各段累加在同一 L0C 中，完成整个 phase 后再 Fixpipe。AIV0 初始化无贡献 phase，Gather 交织并存储有效 W；全零输出块直接写零。

串行表示一个任务内部遍历所有 phase，batch/通道/空间任务仍可跨核并行。`kSegment=1` 仅表示当前段的矩阵 K 分解，不代表整个 Kw 只有一个 tap 段。

### 6.6 depthwise PARALLEL_DEPTHWISE

沿用上述数学分解与段计算，当 `min(Kw,S)>=8`、`Wo>S` 且基础任务数不足以占用 AIC、至少还能分为两组时，host 尝试切分 phase group。

划分依据是有效 phase 数，不是简单平均 S；padding 会旋转有效 tap 所在的 residue 区间，`Kw<S` 还会产生中间或两端空洞。Host 和 kernel 使用相同的边界推导，`dDim` 为组数，`singleCoreGroup` 为最大物理 phase 区间宽度。各组写回不同的输出 residue 区间，包括必要的零输出，不交叉累加。

并行路径允许在同一任务内复用 `xStart` 相同的 A1 窗口；缓存不跨任务，命中时仍保持每个真实 segment 的 A1 所有权交接。输出按 phase group 重排成多行，再通过有 stride 的 UB→GM 写回。增加并行度有利于低任务数规格，但会增加 filter 打包、同步及碎片化存储，因此不能仅凭 blockDim 增大判定加速。

### 6.7 DENSE_SEGMENTED

用于 Direct 未接走的扩展有 bias dense。`q=Kw/S`；先尝试 `baseM=32`，再尝试 16；`baseN=16`，`cap` 从 `min(q,64)` 向下搜索。输入通道按 16 补齐，按 L0A/B 和 MMAD K 上限选择 channel tile，因此同一 tap 段还可有多个通道 K 块。

每组处理 `P=min(S,8)` 个 phase，`dDim=ceil(min(S,Wo)/P)`。输入窗口 GM→A1，AIV1 组织 filter B1，Cube 对 tap 段和输入通道块进行 FP32 累加；AIV0 对空 phase 置零、加 FP32 bias、转 BF16、重排并存储本组有效输出。

filter pack 有两种局部实现：满足 liveTap 至少 16、raw/NZ 双 UB、Gather 索引和 NDDMA 范围检查时，使用批量 NDDMA 加向量逆序打包；否则逐 tap 以 NDDMA 直接填 NZ，并处理输入通道尾块。这只是生产 B1 的局部选择，复用同一 PHASED 任务与段循环。

## 7. 公共搬运、资源与同步契约

### 7.1 公共搬运接口

`PolyphaseDataMove` 是静态内联模板工具，负责转换 API 参数和执行搬运；模式层负责地址、有效范围、资源布局和跨核同步。完整流水没有强制统一为同一布局，避免把不同生命周期的 buffer 混用。

| 搬运阶段 | 公共函数 | 关键单位和行为 |
| --- | --- | --- |
| GM→L1 | `GmToL1`、`GmToL1Matrix`、`GmToL1Window` | Dn2Nz；窗口版本先清零再拷贝合法输入交集；GM stride 为元素，部分目标 stride 为 C0 块 |
| GM→UB | `GmToUb<dimensions>`、`GmToUbVector` | NDDMA 轴 stride 为元素；vector 版本封装有 padding 的 DataCopy |
| UB→L1 | `UbToL1`、`UbToL1Blocks` | NZ filter 搬运；blocks 版本在内部将元素数转为数据块数 |
| L1→L0A | `L1ToL0A` | Load3D；shape 描述窗口、通道、M/K 起点，repeat destinationStride 为 512 字节 fractal 数 |
| L1→L0B | `L1ToL0B` | LoadData2D；传递矩阵 fractal 块及 K 起点 |
| L0C→UB | `L0cToUb<DstType, subBlock>` | Fixpipe；FP32 保留或 F322BF16，支持输出到第二 AIV；srcStride 单位为 `C0*sizeof(SrcType)` 字节，dstStride 为元素 |
| UB→GM | `UbToGm` | 有效行/列写回；sourceGap 为数据块数，destinationGap 为字节 |

当前 Polyphase 输出需要 phase 重排、fold 或 bias，因此统一走 L0C→UB→GM；没有实际使用的专属 L0C→GM 快路，不为未用路径增加包装。phase Gather、filter ND→NZ、bias/cast、Direct fold 的共用向量原语与搬运工具集中在同一个文件。

### 7.2 资源约束

Host 从平台读取真实 AIC/AIV 数和 L1、L0A/B/C、UB 容量。通道对齐 C0=16；BF16/FP32 分别为 2/4 字节；L0A/B bank、L0C 分别按 512/1024 字节对齐。Direct 的 UB 预算上限为 253952 字节，segmented 为 221184 字节，均还要受真实 UB 容量约束。

示例：Direct 的基础 UB 同时包含两份 `4*M*Nt` 中间矩阵、两份 BF16 输出 tile 及 bias；扩维另需 raw/NZ pack 区域与索引。serial depthwise 的 A1 约为 `32*(M+cap-1)` 字节，每个 B1 bank 为 `512*cap` 字节；扩大 S/M 会增加输出 phase 平面及 Gather 索引区，不能仅检查 MMAD 本身。

协议校验保留 DAV_3510 的 L1 524288、L0A/B 65536、L0C 262144 字节容量上限常量；移植其他芯片时必须重新核对，不能把常量校验代替 host 的真实资源检查。MMAD K、Load3D、NDDMA 与 16 位 Gather 索引的限制分别检查，不能混用元素数、字节数和 fractal 数。

### 7.3 同步与边界处理

- L0A/B 的 bank 复用必须等待 MMAD 消费完；`M_MTE1` 与 `MTE1_M` 成对管理，不能因搬运函数已内联就提前释放。
- PHASED 的 AIV1 等待 B1 bank 可写，完成 pack 后发送 ready；AIC 完成 L1→L0 读取后才释放。输出 bank 由 AIV0 释放，AIC Fixpipe 完成后再通知 AIV0。
- CrossCore 使用 sync mode 4；AIC 对应 AIV1 的 flag 通过 `16+bank` 映射。Direct group pack 和 dual-AIV 输出还有独立 request/ready/store-done 协议。
- task、phase 和真实 tap 段的遍历必须在生产者/消费者侧一致；空段不能一侧发信号、另一侧跳过。初始化和最终 drain 必须覆盖所有被播种的事件。
- padding、输入窗口左边界使用有符号索引；通道尾块、tap 尾段和空 phase 显式清零。Gather 的无效 lane 先改为已初始化的安全索引，不能依赖 mask 自动保证地址合法。

## 8. tiling 协议、日志与模式识别

所有 Polyphase 内部策略共用外部模板选择条件：`TPL_POLYPHASE=4`、NO_SPLIT_KERNEL、ORIGIN group、basic block、GM_TO_L1。本轮实际 tilingKey 为 `16777220`（`0x01000004`）。**仅凭 key 无法区分 Direct、dense/depthwise 或 segmented。**

| 字段 | 含义 |
| --- | --- |
| `reserved[0]` | 协议版本 2 |
| `reserved[1]` | PHASED=0，DIRECT_DENSE=2；旧的独立 general depthwise 模式已移除 |
| `reserved[2]` / `enableFullLoad` | Transpose PHASED：仅 ONE_PHASE=2；DX 还支持 ALL_PHASE=1；Direct：A_FULL=1、B_FULL=2、AB_FULL=3，0 表示均不全驻留 |
| `reserved[3]` | bias=0x01，dense=0x02，0x04 已退休保留并拒绝，0x08 为旧 persistL0 位（Transpose 拒绝），dualAiv=0x10，segmentedDW=0x20，parallelDW=0x40，segmentedDense=0x80 |

常用组合：Direct 无 bias SINGLE/DUAL 为 0x02/0x12，有 bias 再加 0x01；DW segmented 为 0x20，并行版本为 0x60；dense segmented 为 0x83；带 bias full-tap dense 为 0x03；含退休 0x04 位的旧组合一律拒绝。flag 必须结合 mode 与 residency 解码。

| 字段 | PHASED | DIRECT_DENSE |
| --- | --- | --- |
| `stepKa` | 每 phase 的 q 或每段 cap | A1 的 K 容量 / baseK |
| `stepKb` | strideW，即 phase 总数 | B1 的 K 容量 / baseK |
| `singleCoreM` | 一个任务的 phase 内 stripe 宽度 | 一个任务的输出 W 宽度 |
| `singleCoreCout` | full-tap 的输入通道或 DW 的 16；dense segmented 为补齐输入通道 | A1 的 K 容量 |
| `singleCoreCin` | 输出通道 tile | 一个任务的输出通道块 |
| `dDim` | phase group 数，非并行路径为 1 | 1 |
| `singleCoreGroup` | 并行 DW 的最大 phase 区间宽度，dense segmented 的 P；其他路径按序列化约定填写 | 1 |
| `kValueSegment/kSegment/kSegmentTail` | 当前 full-tap 或当前 tap 段的矩阵 K 及其分解 | 补齐的输入通道 K 及其分解 |
| `groupDim/enlarge/oriGroup` | DW enlarge=16，phase 分组不复用 groupDim | `ceil(G/E)`、E、原始 G |

报表应同时记录真实运行的 `blockDim`、host `coreNum`、mode、flags、baseM/N/K、mDim/nDim/dDim、stepKa/Kb、residency 和 enlarge。MIX_AIC_1_2 表示一个 AIC 搭配两个 AIV；不要把 blockDim 简单乘 3 后作为性能表中的 blockDim。模板名称、二进制路径与 tiling dump 必须来自同一次实际加载记录。

## 9. 测试结果、交付状态与后续维护

### 9.1 COARSE 删除及目录移动之前的完整测试

以下为删除前历史结果，不能替代当前代码验收。2026-10-18 的完整集合为 312 例，包含原 CSV 的全部 124 例。独立精度/越界测试 312/312 通过；性能采集的精度/越界也为 312/312，通过 3432 次 warmup 和 3120 次计时目标调用。原 CANN 有效 baseline 为 311 例，`PDENSE-043` 原包失败，候选耗时 24.001 μs，ratio 留空。

| 实际路由 | 用例数 | 对原 CANN 的有效退化数 |
| --- | ---: | ---: |
| DIRECT_DENSE_DUAL_AIV | 79 | 11 |
| DIRECT_DENSE_SINGLE_AIV | 21 | 3 |
| PHASED_DENSE | 17 | 2 |
| PHASED_DENSE_COARSE | 5 | 2 |
| PHASED_DENSE_SEGMENTED | 5 | 0 |
| PHASED_DEPTHWISE | 70 | 0 |
| PHASED_DEPTHWISE_SEGMENTED | 28 | 2 |
| PHASED_DEPTHWISE_SEGMENTED_PARALLEL | 49 | 21 |
| SmallShape（外部回退） | 33 | 3 |
| InnerProduct（外部回退） | 5 | 0 |
| 合计 | 312 | 44 |

目标范围内 296 例，其中 295 例具有有效 CANN baseline：观察到 206 例达到 1.1×、89 例未达到，另 1 例无 baseline。范围外有 1 例有效退化 `PDENSE-050`。相对上一版简化前结果，29 例有效改善、280 例在抖动阈值内、3 例有效变慢；后 3 例均为并行 segmented depthwise。

有效退化采用原先冻结的分段抖动阈值：baseline≤5 μs 为 0.25 μs；5～20 μs 为 0.5 μs；20～100 μs 为 3%；大于 100 μs 为 `max(3 μs, 1%)`。这一统计阈值用于分离小幅波动，不替代逐用例 1.1× 目标。候选 262 例、原 baseline 257 例的采样 spread 大于 10%，双方均通过 spread 检查的只有 31 例；因此这些数值是本轮采样观察，**不能宣布稳态性能或全量 1.1× 验收完成**。

原始证据保留在测试目录，不复制大型数据进源码仓：

- [全量逐用例对比](../../../../ops-test-kit/record/conv1d_admission_20261010/polyphase-style-simplification-20261018/reports/performance-comparison.md)
- [有效退化表](../../../../ops-test-kit/record/conv1d_admission_20261010/polyphase-style-simplification-20261018/reports/effective-regressions.md)
- [精度与性能完成记录](../../../../ops-test-kit/record/conv1d_admission_20261010/polyphase-style-simplification-20261018/final-verification.json)

### 9.2 目录迁移验证

本次移动 9 个专属 kernel 文件，更新两个算子入口及公共搬运头的 include，计算函数、Host、tiling、同步、数据布局保持原样。验证记录位于 [polyphase-directory-docs-20261018](../../../../ops-test-kit/record/conv1d_admission_20261010/polyphase-directory-docs-20261018)。迁移后 28/28 个编译目标通过，28 个目标文件及 4 个最终链接 kernel binary 均与迁移前逐字节相同，详见 [build-verification.json](../../../../ops-test-kit/record/conv1d_admission_20261010/polyphase-directory-docs-20261018/build-verification.json)。据此沿用上述完整上板结果，本次没有重新上板采集，也不宣称改善了原有性能差距。

原工程的 `kernel_src_copy` 及安装规则递归复制 `op_kernel`，新子目录无需另设 CMake 源码清单。验证编译在清理旧路径的私有源码视图中执行，并用 `.d` 依赖文件证明实际读取的是新目录。

### 9.3 后续修改约束

新增策略应优先扩展既有 Plan、统一 task/phase/segment 遍历和 `PolyphaseDataMove`，保持两种主模式。新增搬运接口必须注明 stride、offset、长度的单位，并由调用方维持相同的 buffer 生命周期和同步顺序。修改任一模式前，应同步审查 Host 资源公式、序列化字段、kernel 校验与真实加载产物。

2026-10-19 合入 Transpose ALL_PHASE 删除及新的 dense ONE_PHASE 评分。此前独立版本中，原 ALL_PHASE 的 92 例同次性能调用精度/越界通过，新评分的 7 例同次性能调用精度/越界通过；共享负载下的耗时不能据此宣称全量达到 1.1×。master rebase 后的编译和 Host 路由检查也不替代设备回归。

后续需继续解决 FP16、新模板覆盖缺口、未达到 1.1× 的规格以及原有有效退化。此前检视保留的容量常量整合、SetFlag/WaitFlag 向 Mutex 迁移建议、Direct fold 内运行时 bias 分支也仍然有效。
