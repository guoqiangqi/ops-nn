# DualLevelRotateQuant 外层 kernel 与 ops-tensor 接口约定

本文定义本次外层实现所依赖的 **拟新增接口**，不是现有 ops-tensor API 的说明。
当前不向 ops-tensor 仓写入这些文件，也不启用非空设备执行。

## 组件及模板

外层位于 `op_kernel/arch35/blaze/dual_level_rotate_quant_blaze_kernel.h`。
参考现有 RotateQuant 的组装方式，但使用独立组件；不复用每个 K 块立即量化的旧 Kernel。

- `blaze/gemm/kernel/kernel_dual_level_rotate_quant.h`
- `blaze/gemm/block/block_mmad_dual_level_rotate_quant.h`
- `blaze/gemm/block/block_scheduler_dual_level_rotate_quant.h`
- `blaze/epilogue/block/block_epilogue_dual_level_rotate_quant.h`

| 命名空间及类型 | 模板参数 |
|---|---|
| `Blaze::Gemm::Kernel::DualLevelRotateQuantKernel` | `ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler` |
| `Blaze::Gemm::Block::BlockMmadDualLevelRotateQuant` | `AType, LayoutA, BType, LayoutB, CType, LayoutC` |
| `Blaze::Gemm::Block::BlockSchedulerDualLevelRotateQuant` | `ProblemShape, bool EnableGrouped` |
| `Blaze::Epilogue::Block::BlockEpilogueDualLevelRotateQuant` | `FP32, YType, FP32, Level1ScaleType` |

`AType/BType/CType` 为现有 `AscendC::MatmulType`。输入位置为 GM，FP32 累加结果位置为 VECIN。
布局使用与现有外层相同的 `RowMajor` 标签。`ProblemShape` 为
`AscendC::Te::Shape<int64_t,int64_t,int64_t,int64_t>` <!-- codespell:ignore te -->
其含义固定为原始 `[M,N,K,B]`；B 为每组实际存储的旋转矩阵数，即 1 或 N/K，不包含 E。

外层模板参数包含 X、Y、level0、level1 四路 dtype，以及布局和 `EnableGrouped`。
level0 编译期限定为 float，level1 使用 binary 元数据指定的单字节 E8M0 类型。

## Params 接口

以下字段名即外层实际赋值使用的接口。内层实现应提供默认初始化及可赋值字段；
GM 地址均为 `GM_ADDR`，shape 字段均为上述 `ProblemShape`。

`DualLevelRotateQuantKernel::Params`：

```cpp
struct Params {
    ProblemShape problemShape{};
    typename BlockMmad::Params mmadParams{};
    typename BlockEpilogue::Params epilogueParams{};
    typename BlockScheduler::Params schParams{};
    typename BlockScheduler::GroupParams groupParams{};
    GM_ADDR workspaceGmAddr = nullptr;
    uint64_t workspaceBytes = 0;
    uint32_t aivNumRatio = 2;
};
```

字段含义如下表：

| 字段 | 类型/含义 |
|---|---|
| problemShape | 原始 `[M,N,K,B]` |
| `mmadParams` | `BlockMmad::Params` |
| `epilogueParams` | `BlockEpilogue::Params` |
| `schParams` | `BlockScheduler::Params` |
| `groupParams` | `BlockScheduler::GroupParams` |
| `workspaceGmAddr` | 用户 GM workspace，当前为 nullptr |
| `workspaceBytes` | uint64_t，当前为 0 |
| `aivNumRatio` | uint32_t，固定为 2 |

Kernel 提供 `__aicore__ inline void operator()(Params& params)`，由其创建并初始化下层组件，
组织所有 AIC/AIV 同步、K 块聚合和 Epilogue 调用。外层只组装参数，不自行插入全核屏障。

`BlockMmad::Params`：

| 字段 | 类型/含义 |
|---|---|
| `aGmAddr, bGmAddr` | x、rotation 地址 |
| `problemShape` | 原始 `[M,N,K,B]` |
| `blockL1` | `[mL1,nL1,kL1,1]`，nL1=kL1=K |
| `blockL0` | `[baseM,baseN,baseK,1]`，baseN=K，baseK 可以小于 K |
| `rotationUbBytes` | uint32_t，每个 AIV 上两份 FP32 Fixpipe 槽的总字节数 |
| `aivNumRatio` | uint32_t，固定为 2 |

`BlockEpilogue::Params`：

| 字段 | 类型/含义 |
|---|---|
| `outGmAddr, level0ScaleGmAddr, level1ScaleGmAddr` | y、FP32 scale、E8M0 scale 地址 |
| `alphaGmAddr` | 可选 BF16 alpha 的 GM 地址 |
| `problemShape` | 原始 `[M,N,K,B]` |
| `hasAlpha` | uint32_t；为 1 时读取 alpha，并仅在数值处于 (0,1) 时 clamp |
| `axis, roundMode, scaleAlg` | int32_t，沿用公开接口及共享 tiling 的编码 |
| `dstTypeMax, invDstTypeMax` | float，只用于第二级 MX |
| `level0MaxValue, level0InvMaxValue` | float；按 Y 模板类型取 6/448/57344 及倒数 |
| `level0BlockSize, level1BlockSize` | uint32_t，分别为 512、32 |
| `level0ScalesPerRow` | uint32_t，ceil(N/512) |
| `level1ScalePairsPerRow` | uint32_t，ceil(N/64) |
| `level1ScalesPerRow` | uint32_t，2*ceil(N/64)，含 padding |
| `ubOffset, ubBytes` | uint32_t，Epilogue 可使用的连续 UB 区域 |

`BlockScheduler::Params`：

| 字段 | 类型/含义 |
|---|---|
| `mL1` | uint32_t，每个任务的最大原始行数 |
| `level0BlockSize, level0ScalesPerRow, lastLevel0BlockSize` | uint32_t，512 列分块及尾块长度 |
| `rotationBlocksPerRow` | uint32_t，N/K |
| `rotationMatricesPerGroup` | uint32_t，1 或 N/K |
| `usedCoreNum` | uint32_t，Host 设置的 AIC 核数 |

`BlockScheduler::GroupParams`：

```cpp
struct GroupParams {
    GM_ADDR groupListGmAddr = nullptr;
    int64_t groupNum = 0;
    int64_t groupListType = 0;
};
```

普通模板不读取 groupList。分组模板接收同一份设备列表，支持 count/cumsum、空组和未覆盖后缀。

## 调度与数值责任

一个任务拥有同一组内最多 mL1 行、沿原始 N 轴对齐的一个 512 列块。
同一一级块的所有 K 宽旋转结果必须由同一 AIC/AIV 协作组收齐，不允许被独立调度到其他协作组。
普通任务数为 `ceil(M/mL1)*ceil(N/512)`；分组任务数为
`sum_e(ceil(groupRows[e]/mL1))*ceil(N/512)`，空组产生零任务。

对任务内一行，计算流程为：

1. 在 512 列范围内逐个计算 K 宽旋转块，K=32/64/128/256，尾任务仅计算有效列。
2. Fixpipe 以 FP32 传输。两路 AIV 按任务内有效行做 SplitM，每路保留其行的所有列块。
3. Epilogue 先将累加结果按 rint 转为 BF16，再沿原始 N 每 32 个元素做可选 clamp，
   收齐该行当前 512 列块。不能直接对 FP32 累加结果求一级最大值。
4. 计算 FP32 `s0=amax512/Cmax`，然后将 `z/s0` 转为 BF16。
5. 沿 N 每 32 个元素执行原有 MX 规则，写出 y、level0、level1。

第二步的 SplitM 必须与现有 RotateQuant 按轮次交替选择整块 AIV 的方式区分。
不能把同一行的多个 K 块交给不同 AIV 后，各自计算一个不完整的 amax512。
不足 512 的尾块只统计有效元素；不跨原始行或组边界归约。

选择 FP32 传输的依据是当前 ops-tensor 的
`blaze/epilogue/block/block_epilogue_matmul_elemwise.h` 对 B16 累加结果与
`DUAL_DST_SPLIT_M` 组合的适配缺口已有说明。这里复用其 FP32 传输、先转回语义域的方式；
BF16 转换必须发生在 clamp 和 amax512 之前，归一化后也仍转为 BF16。

任务内第 j 个旋转块的绝对列号为 `n0+j*K`，旋转矩阵的元素偏移为：

```text
matrix = B == 1 ? 0 : (n0 / K + j)
rotationElementOffset = (groupIndex * B + matrix) * K * K
xElementOffset = originalRow * N + n0 + j*K
level0ElementOffset = originalRow * ceil(N/512) + n0/512
level1ByteOffset = originalRow * (2*ceil(N/64)) + n0/32
```

普通模式 groupIndex=0；分组模式始终按原组号索引 rotation，空组仍占组号。
FP4 y 的逻辑元素偏移由 Epilogue 换算为 packed 字节位置。
仅更新覆盖行的输出；level1 的最后一个 padding 字节仅由该行尾任务写编码 0。
未覆盖行的三路输出及 padding 均不清零、不写回。

## Host tiling 与 UB 分区

共享 tiling ABI 已升为 2。初始方案采用 16 行的保守行块，尚未做性能调优。

- mL1=baseM=16，nL1=kL1=baseN=K。
- baseK 根据 L0A/L0B 双缓冲容量取上限，再向下按 16 对齐，支持 K=256 的归约 K 分片。
- Host 检查两份 A/rotation 的 L1 容量以及两份 FP32 累加 tile 的 L0C 容量。
- 两个 AIV 分别最多处理 8 行。每个 AIV 的 Fixpipe 槽总大小为 `2*8*K*sizeof(FP32)`。
- UB `[0,rotationUbBytes)` 属于 BlockMmad；剩余区域完整交给 Epilogue。
  Host 要求剩余至少 64 KiB，这是拟新增组件的最低工作区契约，不是芯片 UB 容量常数。
- Epilogue 在其区域内安排完整 512 列 BF16 聚合缓冲、归一化、MX 临时量和输出 staging。
  内层实现必须在给定预算内工作，不得覆盖前部的 Fixpipe 槽。
- 当前设计不使用用户 GM workspace。所有任务在自己的协作组中完成，不依赖全核屏障。

有效行数不足 16 时，SplitM 的两路行数为 `ceil(validM/2)` 及 `floor(validM/2)`。
当 validM 为奇数时，Fixpipe 的物理 M 补到偶数；补行不参与 BF16 转换、归约或输出写回。
零行 AIV 仍参与必要的控制同步，禁止读取无效 BF16 数据或提前返回导致 AIC 等待。
Fixpipe 槽必须在复用前等到相应 AIV 完成消费，聚合/输出缓冲同样需要完整的反向依赖。
组切换、空组跳过、末轮退出不能遗留等待，具体 flag 协议由拟新增 Kernel 统一实现。

## 当前可用性及后续接入

四个拟新增头文件齐备时，外层自动编译实际组件组装分支；任一缺失时保留禁用分支，
且编译断言禁止在依赖缺失时启用 `DEVICE_KERNEL_IMPLEMENTED`。
入口已经按 TilingKey 0/1 分发普通/分组模板，四路 dtype 来自 binary 编译宏。

当前 `DEVICE_KERNEL_IMPLEMENTED=false`，ACLNN/Graph 的非空执行限制继续生效。
后续必须实现上述四个组件、确认 UB/同步协议及零值、NaN/Inf、尺度下溢策略，完成
CANN 编译和 A5 数值验证后，才能启用非空执行。外层代码存在不代表内层计算已经实现。
