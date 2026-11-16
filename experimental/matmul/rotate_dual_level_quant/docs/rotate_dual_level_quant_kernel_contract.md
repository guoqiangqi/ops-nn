# RotateDualLevelQuant NN/Tensor 流水接口约定

本文描述 NN 已实现的 Tiling ABI 4，以及 Tensor 仓需要同步实现的接口。
目标平台仅为 A5；普通 RotateQuant 的参考基线为 NN PR 13559 和 Tensor PR 607。
当前本地 Tensor 二级量化内层已适配 ABI 4，使用通用 BlockMmad、普通/分组 Scheduler、
原始行 Split-M 和单槽/双槽后处理；尚未完成 CANN 设备编译和 A5 上板验证。
NN 的 `DEVICE_KERNEL_IMPLEMENTED=false` 保持关闭，非空 ACLNN 返回 361001，
Graph tiling 拒绝非空执行；合法空输入仍返回零 workspace 的空计划。
ABI 4 的外层组装不表示 Tensor 实现、SDK 编译或设备验证已经完成。

## 组件与版本选择

复用 PR 607 的 `MatmulMultiBlockFixpipeOpti` 和通用 Fixpipe BlockMmad；
不再引用已删除的 `BlockRotateQuant`、`KernelRotateQuant`、
`block_mmad_rotate_quant.h` 或 `block_scheduler_rotate_quant.h`。
原始行与完整一级块的组合调度仍由专属内层承担。

Tensor 保留两个新增实现文件，并在原文件中完成 ABI 4 改造：

- `include/blaze/gemm/kernel/kernel_rotate_dual_level_quant.h`
- `include/blaze/epilogue/block/block_epilogue_rotate_dual_level_quant_level0.h`

MX 后处理继续适配 `block_epilogue_rotate_quant.h` 的归一化输入入口。
Tensor 内层头文件完成本合同后，需声明：

```cpp
#define BLAZE_ROTATE_DUAL_LEVEL_QUANT_PIPELINE_ABI 4
```

NN CMake 从实际选中的源码树读取这个标记，将
`NN_ROTATE_DUAL_LEVEL_QUANT_PIPELINE_ABI=4` 传入该算子的编译。
只有文件名而没有版本标记时，按不兼容处理，不包含旧内层头文件。
编译分支还检查头文件标记，避免配置后更换头文件导致误用。
发布开关开启而版本不匹配时编译失败，不能成功执行空内核。

## 公开接口与数学顺序

输入、九个属性和三个输出的顺序保持不变；仅支持 A5、FP4 E2M1 和两种 FP8。
`level0_block_size=512`、`level1_block_size=32` 是当前唯一合法取值。

1. FP16/BF16 输入与同类型 rotation 经 FP32 Cube 累加、Fixpipe 转 BF16。
2. 每 32 个元素执行可选 alpha clamp。
3. 每个原始行的 512 元素块计算 FP32 s0，再执行 FP32 Div 和 RINT BF16 转换。
4. 原有 MX 算术消费归一化 BF16，clamp 关闭，输出 y 和 E8M0 s1。

一级分母按输出类型取 6、448、57344；`dst_type_max` 仅作用于第二级。
尾块补零后计算，仅输出有效数据。一级统计和特殊值策略仍参考
DynamicDualLevelMxQuant 的 BF16 路径，组合数值行为需要设备验证。

## 原始行任务与 Split-M

令 P=N/K、Q=ceil(N/512)、H=mL1，RCount 为实际每组旋转矩阵数 1 或 P。
每个任务覆盖一个组内至多 H 个原始行及一个 512 列区间。
共享旋转也保持原始行坐标，不沿折叠的 M*P 视图做 Split-M。
普通任务数是 `ceil(M/H)*Q`；分组任务数在设备解析后为
`sum(ceil(groupRows/H))*Q`。Host 不读取 Device groupList 的实际内容。

对原始起点 m0、列块 g、有效行数 h：

```text
n0        = 512*g
validCols = min(512,N-n0)
firstB    = n0/K
slices    = validCols/K
rows0     = ceil(h/2)
rows1     = h-rows0
```

同一任务的全部 K 宽矩阵乘使用一致的行分片：AIV0 接收前 rows0 行，
AIV1 接收后 rows1 行；h=1 时只使用 AIV0。
第 b 个旋转块的 A 起点是 `m0*N+b*K`，GM 行距为 N；
R 的元素偏移是 `(group*RCount+(RCount==1?0:b))*K*K`。
调度视图的虚拟偏移不能直接用于实际共享 rotation 的寻址。

普通/分组基础调度可复用通用组件，但必须重组完整一级块。
不得把通用 TBMM/GMM 每个 K 宽任务完成后的通知原样用于一级量化。
空组仍消耗 rotation 的组索引，部分覆盖的输出后缀保持初值。
按组增量校验 Device 数值，后续非法组不提交，已经提交的前缀排空。

## Host 切块和 UB 合同

Host 枚举 H=16/32/48/64，按单槽资源可行性与负载选择。
`baseM=mL1=H`；`nL1=baseN=kL1=K`；baseK 受双缓冲 L0B 容量限制。
单 AIV 行容量 `R=maxRowsPerAiv=ceil(H/2)`，不超过 32。
MMAD 实际尾行数可以小于 H，物理缓冲仍按容量分配。

每槽布局如下，所有偏移相对本槽起点：

| 区域 | 字节数 |
|---|---:|
| MX 输入、y、量化 scratch、scale 暂存和可读余量 | 55296 |
| collect，包含向量读取 guard | R*512*2+512 |
| level0 scale 暂存，每行一个 FP32、UB 行距32B | R*32 |

```text
W            = Align32(55296+R*512*2+512+R*32)
slotBase     = slot*ubWorkspaceStrideBytes
slotStride   = ubWorkspaceStrideBytes = W
totalUbBytes = ubStageCount*W
```

collect 的布局是 `[K片段][R][K]`，第 j 片的相对偏移为
`collectUbOffset+j*R*K*2`。每个 AIV 将实际行收集为 `[localRows][512]`，
尾列补零；level0 原位写回 MX 输入区域，不增加第三份完整 temp。
K=32/64 的完整向量读取必须落在已分配的 guard 范围内。

Host 在 `2W<=UB` 且普通模式不止一波任务时选择双槽；
分组模式按容量选择，任务轮数由 Device 确定。
不为开启双槽强行缩小已经选定的单槽行 tile。
内层可按核组实际任务数进一步退化到单槽，但生产者与消费者必须一致。

`ubStageCount` 与 Block 的 `ubDB` 无关；本路径 `mmadParams.ubDB=1`。
每个槽必须独立保护 collect、归一化数据、y、两级尺度以及全部量化 scratch。

## ABI 4 内层接口

以下为 NN 外层与当前本地 Tensor 内层采用的 ABI 4 接口：

```cpp
RotateDualLevelQuantKernel<ProblemShape, BlockMmad,
                          Level0Epilogue, Level1Epilogue, EnableGrouped>
```

`ProblemShape` 为四个 int64 的 `(M,N,K,RCount)`，Params 包括：

| 成员 | 类型与含义 |
|---|---|
| problemShape | 原始形状，不折叠 M |
| `mmadParams` | 通用 BlockMmad::Params，字段见下文 |
| groupParams | groupListGmAddr、groupNum、groupListType |
| epiloguePipeline | stageCount、strideBytes |
| level0Params | 现有 Level0Epilogue::Params，tileRows 为 R，偏移相对槽位 |
| level1Params | 现有 MX Params，needClamp=false |

矩阵乘参数成员准确命名为 `mmadParams`，类型为通用 BlockMmad::Params。
NN 填充 GM 地址、oriK、mL1/nL1/kL1、mL0/nL0/kL0、
l1Stages=2、l0cStages=2、splitM=1、ubDB=1。
内层在设备构造并持有 ExecutionContext，不从 Host 传设备局部指针。
共享普通旋转使用 ResidentPanel，逐段普通旋转使用 ReloadPerTile，
分组使用 CacheLastPanel 按实际 RHS 地址失效；不因组切换反复初始化 Block。

MX 需继续公开 NORMALIZED_WORKSPACE_BYTES、MAX_NORMALIZED_ROWS 和
`ProcessNormalizedTile`，按原始坐标、固定512源行距处理有效输出。
Level0 与 MX 都需要支持 Kernel 显式切换 workspace 和输出事件。
单个组合后处理实例保留两槽的 pending 状态，不按有效调用次数推算槽号。

## 同步与三输出生命周期

单槽 READY=9、ACK=8；双槽 READY=10+slot、ACK=8+slot。
AIC 对 AIV1 额外加16，AIV 使用本子核基址，采用 mode4。
slot 根据核组 localRound 计算，跨组保持；AIV1 跳过单行任务时仍推进轮次。

AIC 按槽保存上一任务的消费者 mask。复用前在 PIPE_FIX 回收旧 mask，
连续提交该任务全部 K 宽交付，最后发一次 READY；首轮 mask=0 不等待。
AIV 在 PIPE_V 等待 READY，完成收集、clamp、level0、MX 和三路输出。
ACK 位于 PIPE_MTE3，覆盖 Y、s0、s1 的搬运释放，最后任务也回复。
AIC 结束时排空实际 pending 的槽；不为没有参与的 AIV 等待 ACK。

双槽回写采用每槽独立事件0/1。切换到另一槽不立即等待本槽回写，
再次使用本槽时只回收本槽事件，最后统一 Drain，再恢复浮点控制状态。
两级之间及多个旋转片段之间不增加 GM 中转或逐 K 块 ACK。

令本地行对应全局 m，n0=512*g、S1=2*ceil(N/64)：

```text
s0 元素偏移 = m*Q+g
s1 字节偏移 = m*S1+n0/32
y  字节偏移 = (m*N+n0)*bitsPerElement/8
```

s1 最后一个奇数尺度的配对 padding 显式写编码0；
未覆盖行的三个输出及 padding 均保留调用前内容。

## 构建与开启执行

NN 已同步 PR 13559 的 RotateQuant 配套文件，默认 Tensor 依赖固定到 PR 607 的
`162cfdce4623b124317370032b8d5b239c6ebdba`。该提交不含二级量化 ABI 4，
不能作为新算子完整计算依赖；待 Tensor 实现合入后再更新最终固定 SHA。

联合开发可通过拟定并已加入 NN 的 CMake 配置选择现有源码：

```text
-DOPTENSOR_LOCAL_SOURCE_DIR=<匹配的Tensor源码目录>
```

该路径不执行 fetch/checkout，不写死个人路径。当前本地 Tensor 已同步 PR 607
公共接口并适配二级量化 ABI 4；其他源码树仍须核对实际版本，不能仅凭路径存在判为匹配。
配置时核对源码路径及 `RotateDualLevelQuant Tensor pipeline ABI: 4` 日志。
普通和分组内核均须编译六种 dtype 实例；公开接口、Graph 属性及 binary JSON 不变。

非空 Host 预留16MiB系统 workspace，用户 GM scratch=0；空输入 workspace=0。
ACLNN 仍按 executor 返回实际空间，可能包含 Contiguous/ViewCopy 的额外分配。
在匹配两仓版本完成 SDK 编译、A5 数值及同步验证后，才能开启发布开关。
