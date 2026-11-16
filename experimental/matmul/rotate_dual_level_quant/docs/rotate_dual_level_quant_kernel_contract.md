# RotateDualLevelQuant 内层接口约定

本文对应当前 NN/Tensor 两仓实现，Tiling ABI 为 3。目标平台仅为 A5。
内层源码已接入；尚未完成 CANN SDK 编译及 A5 精度、同步和性能验证，
`DEVICE_KERNEL_IMPLEMENTED=false` 作为非空执行的发布开关继续保留。

## 组件

Tensor 仓新增两个文件：

- `include/blaze/gemm/kernel/kernel_rotate_dual_level_quant.h`
- `include/blaze/epilogue/block/block_epilogue_rotate_dual_level_quant_level0.h`

复用并适配：

- `block_mmad_rotate_quant.h`：增加显式 UB 输出地址、目标 AIV 的重载。
- `block_epilogue_rotate_quant.h`：增加 `ProcessNormalizedTile`，复用 MX 算术。

`block_scheduler_rotate_quant.h`、原 RotateQuant 内层 Kernel 及 MX Tile 的源码不变。
NN 外层组合 `RotateDualLevelQuantKernel<ProblemShape, BlockMmad, BlockScheduler,
Level0Epilogue, Level1Epilogue>`；不再依赖四个假定存在的专用组件。

## 数据域及计算顺序

1. FP16/BF16 输入及同类型 rotation 经原 BlockMmad 累加、Fixpipe，产生 BF16。
2. 同一原始行的一个一级块按每 32 个元素执行可选 clamp。
3. 每 512 个元素计算 FP32 s0，使用 FP32 Div，再 RINT 转为 BF16 temp。
4. 对 temp 每 32 个元素执行已有 MX 量化，产生 y 和 E8M0 s1。

一级分母由输出类型模板确定，为 6、448、57344；`dst_type_max` 仅影响第二级。
一级统计和归一化参考 DynamicDualLevelMxQuant 的 BF16 路径；不引入 smoothScale。
Inf/NaN 仅在一级 amax 统计中排除，原值仍参与归一化；FP32 subnormal s0 置零；
输入零元素恢复原零，避免 0/0。非零值遇零尺度及两级组合的特殊数值仍须设备验证。

## 调度与地址

令 P=N/K、Q=ceil(N/512)、T=mL1。实际每组旋转矩阵数 RCount 取 1 或 P。

Scheduler 单独使用 `(M,N,K,P)` 视图，保持原始 M 行坐标；BlockMmad 使用实际 RCount。
Scheduler 生成 `rawTasks=sum(ceil(groupRows/T))*P` 个任务，新 Kernel 组合成
`taskCount=(rawTasks/P)*Q` 个完整一级任务，再按 AIC 核数做 grid-stride 分发。

对任务 t：

```text
rowTile = t / Q
g       = t % Q
b0      = g * (512/K)
b1      = min(P, b0 + 512/K)
rawId   = rowTile*P + b
```

查询 Scheduler 的 rawId，得到原始行起点 m0、有效行数及虚拟旋转偏移。
从虚拟偏移 `(e*P+b)*K*K` 恢复组号 e，实际旋转地址为
`(e*RCount + (RCount==1 ? 0 : b))*K*K`。虚拟偏移不能直接作为共享 rotation 的地址。
A 的起始元素为 `m0*N+b*K`，行距恒为 N。

M 轴空组、组内尾行由原 Scheduler 处理；未覆盖前缀之外的输出不写。
空任务的 AIC/AIV 一致退出，不发送同步 token。

## UB 布局

每个 AIV 只有一套完整任务缓冲，任务按 AIC 的本地 round 奇偶选择 AIV。

| 区域 | 字节数及用途 |
|---|---|
| MX workspace，UB0 起始 | 54KiB，包含 BF16 输入、y、MX scratch 及可读余量 |
| collect | `T*512*2+512`，各 K 宽 BF16 结果及向量读取 guard |
| level0 scale staging | `T*32`，每行首个 FP32 有效 |

第 j 个 Fixpipe 结果连续写入 `collectOffset+j*T*K*2`，布局为 `[j][T][K]`。
AIV 收齐后重排为 UB0 的 `[rows][512]`；不足 512 的尾部填零。
完整行加载到四个寄存器后，可将 temp 原位写回 UB0，无须第三份大中间缓冲。
保留 MX 固定容量时 T 不超过 32，NN 当前取 16；所有偏移和总容量由 Host 校验。
Tiling 不按 AIV 数量对行数除二，也不使用 FP32 SplitM 接收槽。

MX 对固定 512 列计算，FP4/FP8 y 的 UB 行距分别为 256/512B；
s1 先生成每行 16B，再转成每行 32B staging。只搬有效列和有效尺度，
全局最后一个奇数尺度的 padding 显式写 E8M0 编码 0。

## 同步

AIC 为每个 AIV 维护 pending 状态：复用目标 AIV 前等待上一个完整任务 ACK；
连续提交该任务全部 K 块的 MMAD/Fixpipe；最后在 PIPE_FIX 发送一次 READY。
AIV 在 PIPE_V 等待 READY，完成重排、clamp、level0、MX、三路输出后，
在 PIPE_MTE3 回复 ACK。最后任务也回复，AIC 退出前排空 pending ACK。

使用 mode 4，READY=9、ACK=8，AIC 对 AIV1 使用 flag+16；
AIV 使用本地 base flag。矩阵乘内部 L1/L0 ping/pong 与目标 AIV 独立。
两级之间没有 GM 回写、跨核归约或每 K 块的 ACK。

## 输出地址

令 m=m0+row、n0=512*g，S1=2*ceil(N/64)：

```text
s0 元素偏移 = m*Q + g
s1 字节偏移 = m*S1 + n0/32
y  字节偏移 = (m*N+n0)*bitsPerElement/8
```

输出顺序和公开属性不变。用户 GM workspace 为零；Host 仍校验片上存储容量。
修改 Tiling 结构后必须同步编译 Host、外层和 Tensor 头文件，不混用旧 ABI 二进制。

## 开启执行前的检查

NN 构建必须实际使用本次修改的 Tensor 仓，不能继续使用远端固定版本。
现有构建脚本优先识别 NN 同级的 `ops-tensor` 目录；联调环境应按该机制提供匹配源码，
并核对配置日志中的 `Find ops-tensor source dir`。本地带后缀的项目目录名不会自动被该规则识别。

安装同一版本的 Tensor 头文件，完成 NN 编译及 A5 验证，覆盖 K=32/64/128/256、
三种输出类型、所有合法 scale_alg/round_mode、共享及列块旋转、M 轴分组、
512 尾块、32 元素尺度的奇偶 padding、零及非有限数、首尾同步和原 RotateQuant 回归。
当前发布开关关闭时，非空 ACLNN 返回 361001，Graph tiling 拒绝非空执行；合法空输入行为不变。
