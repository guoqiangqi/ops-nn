# MatMulActKernel 代码实现分析

> 分析对象：`matmul/batch_mat_mul_v3` 中调用的 `MatMulActKernel`
> 定义位置：`matmul/mat_mul_v3/op_kernel/arch35/mat_mul_pingpong_basic_cmct.h`

## 1. 代码定位与整体调用链

`MatMulActKernel` 并不在 `batch_mat_mul_v3` 目录内，它定义在共享头文件
`matmul/mat_mul_v3/op_kernel/arch35/mat_mul_pingpong_basic_cmct.h:27`，
`batch_mat_mul_v3` 只是调用方之一（`mat_mul_v3`、`fused_mat_mul` 也调用它）。

整条链路分四层：

```
batch_mat_mul_v3.cpp (算子入口, 按 tiling key 分支)
    └── MatmulV3Advanced::MatMulActKernel        (模板装配层, mat_mul_pingpong_basic_cmct.h)
        └── Kernel::KernelMatmulWithoutQue       (kernel 层, matmul/common/cmct/kernel/kernel_matmul_without_que.h)
            ├── BlockSchedulerAswtBuiltIn        (调度层, mat_mul_v3/.../block_scheduler_aswt.h)
            └── Block::BlockMmad (pingpong without que) (计算层, cmct/block/block_mmad_pingpong_without_que.h)
```

## 2. 各层职责

### 2.1 入口分支（`batch_mat_mul_v3/op_kernel/arch35/batch_mat_mul_v3.cpp:205-244`）

kernel 入口 `batch_mat_mul_v3` 用 `if constexpr` 按 tiling key
（`BATCH_API_LEVEL` / `BATCH_FULL_LOAD` / `BATCH_L0C2OUT_MODEL` / `BATCH_ITER_MODEL`）分派。

当走 `MAT_MUL_BASIC_LEVEL` 的 basic API 时调用 `MatMulActKernel`：

- 模板实参：A/B/C/bias 的数据类型（`DTYPE_X1`/`DTYPE_X2`/`DTYPE_Y`/`DTYPE_BIAS`）、
  A/B 布局（由 `BATCH_A_TRANS`/`BATCH_B_TRANS` 决定 RowMajor/ColumnMajor）、
  可选的 `A_FULL_LOAD_MODE` / `B_FULL_LOAD_MODE`；
- 运行时实参：GM 地址、`tilingData.matMulTilingData`、`tilingData.batchDimAll`（batch 数）。

### 2.2 模板装配层 `MatMulActKernel`（`mat_mul_pingpong_basic_cmct.h:25-71`）

纯模板组装函数，本身不含计算逻辑：

- `L1TileShape` / `L0TileShape` 填 `Shape<_0,_0,_0>`，表示切分形状完全由 tiling 动态决定；
- `BlockScheduler = BuiltInAswtScheduler<FULL_LOAD_MODE>`（`block_scheduler_policy.h` 中的策略占位类型）；
- `DispatchPolicy = MatmulMultiBlockWithOutQue<...>`，即"多 block、无队列"的 ping-pong 调度策略，
  `FUSED_OP_TYPE` 可带 ADD / MUL / RELU / QUANT / RELU_QUANT / GELU_ERF / GELU_TANH 等融合算子类型；
- 用 `Block::BlockMmadBuilder` 把 A/B/C/bias 类型+布局、scheduler、policy 组装成 `BlockMmadOp`；
- Epilogue 为 `Block::BlockEpilogueEmpty`（融合逻辑在 mmad 内部完成，不走 epilogue）；
- 最后构造 `Params`：
  - shape = `{m, n, k, batch}`
  - GM 地址数组 = `{aGM, bGM, cGM, biasGM, nullptr, nullptr, x3GM}`
  - scheduler 参数 = `{&tilingData}`
- 实例化 `KernelMatmulWithoutQue` 并调用 `mm(params)`。

### 2.3 Kernel 层 `KernelMatmulWithoutQue::operator()`（`kernel_matmul_without_que.h:201-299`）

实际驱动计算的地方：

- 仅 AIC 核执行（`ASCEND_IS_AIV` 直接返回）；
- `Init()` 把 GM 地址包装成 `GlobalTensor`；
- 构造 `BlockSchedulerOp`（即 `BlockSchedulerAswtBuiltIn`），按 tiling 设置 A/B 的 L2 cache hint、
  取 tile 数、L1/L0 tile shape；超出实际所需核数的 block 直接退出；
- 按 tiling 的 `mmadParam` 设置 HF32 模式（非 5102 架构），
  初始化 `blockMmadOp`（传入 L1 buffer 数、L0C double buffer、非连续参数、splitK 标志、shiftValue 等）；
- 全载预处理：
  - `B_FULL_LOAD_MODE`：先把整个 B 矩阵 `CopyInB1` 全载进 L1，再 `CopyInC1` 载 bias；
  - `A_FULL_LOAD_MODE`：`CopyInA1` 全载 A；
- 主循环是三层 tile 遍历：
  - 外层：`for (tileIdx = curBlockIdx; tileIdx < tileNum; tileIdx += blockNum)` 在核间分摊 L1 tile（含 batch 维）；
  - 中层：按 L0 的 `baseM`/`baseN` 步进 M/N；
  - 内层：按 `blkK_` 步进 K；
  - 每步由 scheduler 算出 `blockShape` / `blockCoord`（NZ 格式或 splitK 时用特化的 coord），
    再经 `GetOffsetWithoutLayout` 算出 A/B/C/bias 的 GM 偏移，
    最后调用 `blockMmadOp(...)` 完成一个基本块的搬运 + MMA + 落盘。

### 2.4 调度层 `BlockSchedulerAswtBuiltIn`（`block_scheduler_aswt.h`）

从 `MatMulV3BasicTilingData` 读取 `mL1/nL1/kL1/baseM/baseN/baseK` 等，负责：

- tile 划分与尾块处理（`mL1TailSplitCnt` / `nL1TailSplitCnt` 把尾块再拆给多核）；
- batch=1 时的尾块多核分摊（`tailCnt_`、`perCoreBlockNum_`）；
- FP32 大 K 场景的 single-K 切分（`isSplitSingleK_`，阈值 1024/8192，
  基准 `FP32_K_SWITCH_BASE = 1024 * 32 * 8192`）；
- `UpdateMNTileIdx`：用 4 行窗口（`WINDOW_LEN = 4`）+ 奇偶行反向扫描（swizzle）遍历 tile，优化 L2 命中；
- 非连续（slice）输入的偏移计算（`sliceM_` / `srcNdStride_` / `innerBatch_`）；
- L2 cache 禁用模式（`l2CacheDisable_`：A/B/ALL 三种）。

### 2.5 计算层 `BlockMmad`（`block_mmad_pingpong_without_que.h`，共 1114 行）

真正的搬运 + MMA 实现：

- "without que" 指不用 `TQue` 队列管理 L1/L0，而是手工用 `SetFlag/WaitFlag` 硬事件
  （`MTE1_MTE2`、`FIX_M`、`M_MTE1`）做 L1/L0/L0C 的 ping-pong 同步；
- 构造/析构函数中设置并等待全部硬事件标志位；
- 支持 L0C 双缓冲（`l0cDB`）、L1 多 buffer（`l1BufNum_`）；
- 通过 `DispatchPolicy` 支持多种融合算子与量化场景。

## 3. 小结

`MatMulActKernel` 本身是 CMCT（类 CUTLASS 风格）模板体系的一个"组装器"：
类型/布局/全载模式 → `BlockMmadBuilder` + `BuiltInAswtScheduler` + `KernelMatmulWithoutQue`，
把 batch matmul 的 basic-API 场景（非全载 / A 全载 / B 全载）统一落到同一套
ping-pong 无队列 kernel 上执行。

## 4. 关键文件清单

| 文件 | 职责 |
| --- | --- |
| `matmul/batch_mat_mul_v3/op_kernel/arch35/batch_mat_mul_v3.cpp` | 算子入口，tiling key 分派 |
| `matmul/mat_mul_v3/op_kernel/arch35/mat_mul_pingpong_basic_cmct.h` | `MatMulActKernel` 模板装配 |
| `matmul/common/cmct/kernel/kernel_matmul_without_que.h` | kernel 主循环（tile 遍历） |
| `matmul/mat_mul_v3/op_kernel/arch35/block_scheduler_aswt.h` | block 调度（tile 划分/尾块/swizzle/splitK） |
| `matmul/common/cmct/block/block_mmad_pingpong_without_que.h` | MMA 计算（搬运 + ping-pong 同步） |
| `matmul/common/cmct/policy/dispatch_policy.h` | `MatmulMultiBlockWithOutQue` 调度策略定义 |
