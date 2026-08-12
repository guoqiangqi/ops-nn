# 将 WeightQuantBatchMatmulV2 ASW Kernel 改造为 cmct 方式的方案设计

本文档设计将 `weight_quant_batch_matmul_v2_adaptive_sliding_window.h`（手写 ASW kernel）改造为 `batch_mat_mul_v3` 的 cmct（Cmct::Gemm）组件化方式的详细方案，参照 `MatMulActKernel_execution_flow.md` 描述的 Kernel/Block/Scheduler/Epilogue 四层装配模式。

## 1. 改造目标与原则

### 目标
将当前 `WeightQuantBatchMatmulV2ASWKernel`（手写调度 + 手写 CustomMmad）替换为 cmct 的"类型/策略装配 + Kernel 框架驱动"模式，消除 kernel 主体里的手写 round/m/n/k 四层循环、手写 GM 偏移计算、手写 HardEvent 流水，改由 `KernelMatmulWithoutQue` + `BlockSchedulerQuantBatchMatmulV3` + `BlockMmadA8W8FixpipeQuant` 自动完成。

### 原则
- **对齐 MatMulActKernel 装配结构**：薄包装函数只做类型/策略装配，不写循环；实际执行交由 `KernelMatmulWithoutQue::operator()`。
- **复用 cmct 已有组件**：ASW 的 zigzag/window=4/tail resplit 已由 `BlockSchedulerQuantBatchMatmulV3` 实现；随路反量化 Fixpipe 已由 `BlockMmadA8W8FixpipeQuant` 的 `CopyFixpipeScalar/CopyFixpipeTensor` 实现。
- **不破坏现有 tiling 接口**：保留 `WeightQuantBatchMatmulV2ASWTilingDataParams`，仅在 cmct 入口处做适配转换。
- **保留 batch 四层广播语义**：cmct 的 `ProblemShape` 带 batch，由 Kernel 框架驱动多 batch 循环（或外层包一层 batch 循环调用 cmct kernel）。

## 2. 现状 vs 目标对照

| 维度 | 现状（手写 ASW） | 目标（cmct 方式） |
|------|------|------|
| kernel 主体 | `WeightQuantBatchMatmulV2ASWKernel` 类，含 `ComputeBasicOptiLoop/ComputeBmmOptiLoop/SetMMParaAndCompute` 手写循环 | 薄包装模板函数 `WeightQuantBatchMatmulV2ASWKernelCmct<...>(...)`，只装配类型与策略 |
| 调度 | `WeightQuantBmmAswBlock`（window=4, zigzag, tail resplit） | `BlockSchedulerQuantBatchMatmulV3`（cmct 已有，逻辑等价） |
| 计算 | `WeightQuantBatchMatmulV2CustomMmad`（手写 Nd2Nz/LoadData2D/Mmad/Fixpipe + HardEvent） | `BlockMmadA8W8FixpipeQuant`（cmct 已有，含 scale L1 搬运 + Fixpipe 随路反量化） |
| Kernel 框架 | 无，循环在 kernel 类里 | `KernelMatmulWithoutQuant`（`kernel_matmul_without_que.h`） |
| Epilogue | 无（反量化在 CustomMmad 的 FixpipeOut 里） | `BlockEpilogueEmpty`（反量化已在 BlockMmad 的 Fixpipe 阶段完成） |
| 入口装配 | `Init/Process` 两步 | `Params params = {...}; MatmulKernel mm; mm(params);` 一步 |
| GM 偏移 | `CalcGMOffset` 手算 A/B/C/scale/bias | `GetOffsetWithoutLayout`（cmct 通用，基于 blockCoord + problemShape） |
| batch 循环 | `ComputeBmmOptiLoop` 四层手写 | 由 `ProblemShape.b` + scheduler 的 batch 维驱动，或外层包 batch 循环 |

## 3. cmct 现有组件能力盘点（已确认可用）

### 3.1 调度器：`BlockSchedulerQuantBatchMatmulV3`（`block_scheduler_qbmm.h`）
- **ASW zigzag**：`WINDOW_LEN=4`，`mCoreNum=Min(4,mCnt)`，`mainRow=mCnt/mCoreNum-1`，`mTailCoreNum` 尾部行，奇偶行 N 反转（`:305-307`）—— 与 `WeightQuantBmmAswBlock::UpdateBasicIndex` 逻辑一致。
- **tail resplit**：`UpdateTailTile(mTailTile, nTailTile)` + `GetBlockShape`（`:117-244`）—— 与 `UpdateBlockParams` 逻辑一致。
- **batch 支持**：`QuantBatchMatmulV3Scheduler<fullLoadMode>` 通过 `BlockSchedulerSelector` 选择，`ProblemShape` 带 `b` 维。
- **缺口**：当前 `BlockSchedulerQuantBatchMatmulV3` 的 batch 是单维（`b`），而 ASW kernel 支持四维广播（`C1×C2×C3×C4`，A/B 按 `multiAxCx` 广播）。需在外层包四层 batch 循环，每次调用 cmct kernel 处理一个 `batchC` 切片。

### 3.2 计算 Block：`BlockMmadA8W8FixpipeQuant`（`block_mmad_a8w8_fixpipe_quant.h`）
- **scale L1 搬运**：`CopyX2ScaleInL1`（`:376-384`），`scaleL1Local_` 乒乓双 buffer，`Wait<FIX_MTE2>/Set<MTE2_FIX>/Wait<MTE2_FIX>` 同步 —— 对应 ASW 的 `CopyScaleL1`。
- **per-tensor 反量化**：`CopyFixpipeScalar`（`:549-584`），`quantPre=DEQF16/REQ8/QS322BF16_PRE/...`，`deqScalar=scalarX2Scale`，`Fixpipe(cGlobal, c1Local, intriParams)` —— 对应 ASW 的 per-tensor `FixpipeOut`。
- **per-channel 反量化**：`CopyFixpipeTensor`（`:587-621`），`quantPre=VDEQF16/VREQ8/VQS322BF16_PRE/...`，`Fixpipe(cGlobal, c1Local, scaleL1Local, intriParams)` —— 对应 ASW 的 per-channel `FixpipeOut`。
- **Mmad/L1/L0 流水**：与 `block_mmad_pingpong_without_que.h` 结构一致（乒乓双 buffer + HardEvent 四级流水）。
- **缺口 1**：`quantPre` 枚举覆盖 `REQ8/DEQF16/QS322BF16_PRE/QF322F32_PRE/...`，但 ASW kernel 的 `NoQuant` fallback 也已有。
- **缺口 2**：ASW kernel 支持 `int4b_t` 权重（`W_ELEMS_PER_BYTE=2`），`BlockMmadA8W8FixpipeQuant` 需确认 int4 的 `C0_SIZE_W`/L1B 字节计算是否覆盖（`AuxGetC0Size<int4b_t>` 应返回 32，需验证）。
- **缺口 3**：ASW kernel 的 `shiftValue`（A16W16 fixShiftVal）在 `BlockMmadA8W8FixpipeQuant` 中是否有对应字段需确认。

### 3.3 Kernel 框架：`KernelMatmulWithoutQue`（`kernel_matmul_without_que.h`）
- 当前特化条件是 `BlockEpilogue == BlockEpilogueEmpty`，需确认 `BlockMmadA8W8FixpipeQuant` 是否走 `BlockMmadBuilder` 的 `MatmulWithScale` 偏特化路径（`block_mmad_builder.h` 中 `MatmulWithScale` 的 `enable_if` 已包含）。
- `operator()` 的 tile 循环、`GetBlockShape/GetBlockCoord/GetOffsetWithoutLayout` 已通用化。

### 3.4 Epilogue：`BlockEpilogueEmpty`
- 反量化已在 `BlockMmadA8W8FixpipeQuant` 的 Fixpipe 阶段完成，Epilogue 无需再做尾融合，用 `BlockEpilogueEmpty` 即可。

## 4. 改造后的代码结构

### 4.1 新增文件
```
matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/
  weight_quant_batch_matmul_v2_asw_cmct.h          ← 新增：cmct 装配入口（薄包装模板函数）
```

### 4.2 修改文件
```
matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/
  weight_quant_batch_matmul_v2_adaptive_sliding_window.h   ← 修改：include 切到 _asw_cmct.h，或直接替换实现
  weight_quant_batch_matmul_v2.cpp                          ← 修改：入口调用切到 cmct 薄包装
```

### 4.3 保留文件（不动）
```
weight_quant_batch_matmul_v2_asw_block.h                  ← 保留（其他路径可能仍用）
weight_quant_batch_matmul_v2_asw_custom_mmad.h            ← 保留（其他路径可能仍用）
weight_quant_batch_matmul_v2_asw_custom_mmad_nodb.h       ← 保留
weight_quant_batch_matmul_v2_kernel_util.h                ← 保留（L2 hint helper 可复用）
weight_quant_batch_matmul_v2_arch35_tiling_data.h         ← 保留（tiling 结构不动）
```

## 5. 详细设计：`weight_quant_batch_matmul_v2_asw_cmct.h`

### 5.1 装配结构（对齐 MatMulActKernel 第 2 节）

```cpp
#pragma once

#include "cmct/block/block_scheduler_policy.h"
#include "cmct/block/block_scheduler_qbmm.h"
#include "cmct/block/block_mmad_builder.h"
#include "cmct/block/block_mmad_a8w8_fixpipe_quant.h"
#include "cmct/block/block_epilogue_empty.h"
#include "cmct/kernel/kernel_matmul_without_que.h"
#include "weight_quant_batch_matmul_v2_arch35_tiling_data.h"
#include "../weight_quant_batch_matmul_v2_constant.h"
#include "../tool.h"

namespace WeightQuantBatchMatmulV2::Arch35 {
using namespace Cmct;
using namespace Cmct::Gemm;

template <typename xType, typename wType, typename biasType, typename yType,
          bool aTrans, bool bTrans, QuantType antiQuantType, bool hasAntiQuantOffset, QuantType quantType,
          uint64_t FULL_LOAD_MODE = 0>
__aicore__ inline void WeightQuantBatchMatmulV2ASWKernelCmct(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR cGM, GM_ADDR scaleGM, uint64_t scaleScalar,
    const wqbmmv2_tiling::WeightQuantBatchMatmulV2ASWTilingDataParams& tilingData, int64_t batchA,
    int64_t batchB, int64_t batchC)
{
    if ASCEND_IS_AIV { return; }

    // 1. 定义 L1/L0 TileShape（_0 交由 scheduler 推导）
    using L1TileShape = AscendC::Shape<_0, _0, _0>;
    using L0TileShape = AscendC::Shape<_0, _0, _0>;

    // 2. 定义矩阵类型与布局（带 TPosition，对齐 BlockMmadBuilder 要求）
    using AType = AscendC::MatmulType<TPosition::GM, CubeFormat::ND, xType, aTrans>;
    using BType = AscendC::MatmulType<TPosition::GM, CubeFormat::ND, wType, bTrans>;
    using CType = AscendC::MatmulType<TPosition::GM, CubeFormat::ND, yType, false>;
    using BiasType = AscendC::MatmulType<TPosition::GM, CubeFormat::ND, biasType, false>;
    using ScaleType = uint64_t;  // scale 在 L1 以 uint64 存

    using LayoutA = std::conditional_t<aTrans, layout::ColumnMajor, layout::RowMajor>;
    using LayoutB = std::conditional_t<bTrans, layout::ColumnMajor, layout::RowMajor>;
    using LayoutC = layout::RowMajor;

    // 3. 选择调度器（cmct 已有 ASW zigzag + tail resplit）
    using BlockScheduler = QuantBatchMatmulV3Scheduler<FULL_LOAD_MODE>;

    // 4. 选择 dispatch policy（MatmulWithScale 触发 BlockMmadA8W8FixpipeQuant 偏特化）
    using DispatchPolicy = MatmulWithScale<L1TileShape, FULL_LOAD_MODE>;

    // 5. 构建 Block（产出 BlockMmadOp = BlockMmadA8W8FixpipeQuant）
    using BlockMmad = Block::BlockMmadBuilder<AType, LayoutA, BType, LayoutB, CType, LayoutC,
                                              BiasType, LayoutC, L1TileShape, L0TileShape,
                                              BlockScheduler, DispatchPolicy>;
    using BlockMmadOp = typename BlockMmad::BlockMmadOp;

    // 6. Epilogue：反量化已在 BlockMmad Fixpipe 完成
    using BlockEpilogue = Block::BlockEpilogueEmpty;

    // 7. ProblemShape
    using ProblemShape = MatmulShape;

    // 8. 装配 Kernel
    using MatmulKernel = Kernel::KernelMatmulWithoutQue<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename MatmulKernel::Params;

    // 9. 组装 Params
    typename BlockSchedulerOp::Params schParams = {
        tilingData.matmulTiling.baseM, tilingData.matmulTiling.baseN,
        tilingData.mTailTile, tilingData.nTailTile,
        /* mBaseTailSplitCnt */ 1, /* nBaseTailSplitCnt */ 1,
        /* mTailMain */ 0, /* nTailMain */ 0
    };
    Params params = {
        {tilingData.matmulTiling.M, tilingData.matmulTiling.N, tilingData.matmulTiling.Ka, batchC}, // shape
        {aGM, bGM, cGM, biasGM, nullptr, scaleGM, nullptr},                                          // gm addr (scale 走 quantScaleGmAddr)
        {},                                                                                            // epilogue args
        {schParams}
    };

    // 10. 设置 scale scalar（per-tensor）或 scale tensor（per-channel）
    //     —— 通过 BlockMmadOp 的 SetQuantScalar/SetQuantVector 接口，需在 Kernel 框架内调用

    // 11. 触发执行
    MatmulKernel mm;
    mm(params);
}
} // namespace WeightQuantBatchMatmulV2::Arch35
```

### 5.2 入口调用（`weight_quant_batch_matmul_v2.cpp` 改造）

在 `batch_mat_mul_v3.cpp` 的 tiling key 分派模式基础上，`weight_quant_batch_matmul_v2.cpp` 的 ASW 分支改为：

```cpp
// 原：手写 kernel
// WeightQuantBatchMatmulV2ASWKernel<...> op;
// op.Init(x, weight, antiquantScale, ...);
// op.Process();

// 新：cmct 薄包装
GET_TILING_DATA_WITH_STRUCT(WeightQuantBatchMatmulV2ASWTilingDataParams, tilingData, tilingGM);
if (tilingData.params.batchC == 1UL) {
    WeightQuantBatchMatmulV2ASWKernelCmct<DTYPE_X, DTYPE_W, DTYPE_BIAS, DTYPE_Y,
                                          aTran, bTran, antiQuantType, hasAntiQuantOffset, quantType>(
        aGM, bGM, biasGM, cGM, antiquantScaleGM, scaleScalar,
        tilingData, 1, 1, 1);
} else {
    // 四层 batch 广播循环（保留 ComputeBmmOptiLoop 的 batch 偏移计算）
    ComputeBmmBatchLoop<...>(aGM, bGM, biasGM, cGM, antiquantScaleGM, tilingData,
        [&](int64_t batchAOff, int64_t batchBOff, int64_t batchCOff) {
            WeightQuantBatchMatmulV2ASWKernelCmct<...>(
                aGM + batchAOff * M * K, bGM + batchBOff * N * K, biasGM, cGM + batchCOff * M * N,
                antiquantScaleGM, scaleScalar, tilingData, 1, 1, 1);
        });
}
```

## 6. 改造步骤（分 6 步）

### 步骤 1：确认 cmct 组件覆盖度（验证）
- **验证点 A**：`BlockMmadA8W8FixpipeQuant` 是否支持 `int4b_t` 权重（`AuxGetC0Size<int4b_t>`、L1B 字节计算）。
- **验证点 B**：`BlockMmadA8W8FixpipeQuant` 是否支持 `shiftValue`（A16W16 fixShiftVal），若不支持需在该 Block 中补充字段。
- **验证点 C**：`BlockSchedulerQuantBatchMatmulV3` 的 `GetBlockShape` 在 `mTailTile/nTailTile` 场景下与 `WeightQuantBmmAswBlock::UpdateBlockParams` 的行为是否完全等价（边界条件：`mSplitAddrOffset >= singleCoreM` 时返回 `{0,0}`）。
- **验证点 D**：`KernelMatmulWithoutQuant` 的 `GetOffsetWithoutLayout` 是否正确处理 scale/bias 的 batch 偏移（`biasWithBatch`）。
- **产出**：一份验证清单，标注每个点"已支持/需补充"。

### 步骤 2：编写 `weight_quant_batch_matmul_v2_asw_cmct.h`（装配入口）
- 按 5.1 节模板编写薄包装模板函数。
- 重点处理：
  - `scaleScalar`（per-tensor）与 `scaleGM`（per-channel）的传递——需在 `BlockMmadOp` 构造后、`operator()` 前调用 `SetQuantScalar/SetQuantVector`。由于 cmct Kernel 框架在 `operator()` 内部才构造 `BlockMmadOp`，需通过 `Params.mmadParams.quantScaleGmAddr` 传递 scale GM 地址，通过 `CacheQuantScalar` 传递 scalar。
  - `shiftValue` 的传递——通过 `BlockMmadOp.Init` 的 `shiftValue` 参数（`KernelMatmulWithoutQue::operator()` 已透传 `bs.GetShiftValue()`）。
- **验证**：编译通过，单测跑通单 batch 场景。

### 步骤 3：改造 `weight_quant_batch_matmul_v2.cpp` 入口
- 在 ASW tiling key 分支中调用 `WeightQuantBatchMatmulV2ASWKernelCmct`。
- 单 batch（`batchC==1`）：直接调用。
- 多 batch（`batchC>1`）：保留四层 batch 广播循环（从 `ComputeBmmOptiLoop` 抽取为独立 helper），每个内层 batch 调一次 cmct kernel。
- **验证**：编译通过，单 batch + 多 batch 单测跑通。

### 步骤 4：迁移 tiling 参数适配
- `WeightQuantBatchMatmulV2ASWTilingDataParams` 的 `matmulTiling`（`TCubeTiling`）直接作为 `BlockSchedulerOp::Params` 的 `baseM/baseN` 来源。
- `mTailTile/nTailTile` 映射到 `schParams.mTailTile/nTailTile`。
- `l2CacheDisable` 通过 `SetL2CacheHintHelper` 在 kernel 入口前调用（保留 `kernel_util.h`）。
- **验证**：tiling 数据正确传递，tile 划分与原 ASW 一致。

### 步骤 5：精度对齐验证
- 对比改造前后输出（`half/bf16/int8` 三种 yType × `per-tensor/per-channel` 两种 quantType × `有bias/无bias`）。
- 重点检查：
  - Fixpipe `quantPre` 枚举映射是否与原 `FixpipeOut` 一致（`DEQF16 vs QS322BF16_PRE` 等）。
  - `deqScalar` 的位宽与原 `quantScalar_`（uint64）是否一致。
  - per-channel scale 的 L1 布局与搬运 stride 是否一致。
- **验证**：所有组合精度对齐（相对误差 < 1e-3）。

### 步骤 6：性能验证与回退保留
- 性能对比改造前后（典型 shape：M=128/256/512, N=128/256/512, K=128/256/512）。
- 若性能下降：分析瓶颈（L1/L0 buffer 数、首轮减半、scale 搬运流水），考虑：
  - 切换 `FULL_LOAD_MODE`（A/B 全载）。
  - 在 `BlockMmadA8W8FixpipeQuant` 中补首轮减半优化（对齐 `DoBFullLoadOrAswt:827-840`）。
- 保留旧实现（`_asw_custom_mmad.h`/`_asw_block.h`）作为回退，通过 tiling key 切换。
- **验证**：性能持平或更优，否则走回退路径。

## 7. 风险与缓解

| 风险 | 影响 | 缓解 |
|------|------|------|
| `BlockMmadA8W8FixpipeQuant` 不支持 int4 权重 | int4 场景编译/运行错误 | 步骤 1 验证；若不支持，在该 Block 中补充 `W_ELEMS_PER_BYTE` 逻辑（对齐 `_asw_custom_mmad.h:40`） |
| `BlockSchedulerQuantBatchMatmulV3` 的 batch 仅单维 | 四维 batch 广播丢失 | 外层包四层 batch 循环（保留 `ComputeBmmOptiLoop` 的 batch 偏移计算逻辑） |
| `shiftValue`（A16W16）未透传 | A16W16 场景精度错误 | 步骤 1 验证；若未透传，在 `BlockMmadA8W8FixpipeQuant` 的 `Init`/`MmadCompute`/`CopyInBiasBt`/`FixpipeOut` 中补 `fixShiftVal` 字段 |
| cmct Kernel 框架的 `GetOffsetWithoutLayout` 不处理 scale/bias batch 偏移 | 多 batch 场景 scale/bias 偏移错误 | 在 batch 循环中通过 GM 指针偏移传递（`scaleGM + batchCOff * N`），不依赖 `GetOffsetWithoutLayout` |
| Fixpipe `quantPre` 枚举映射不完全一致 | 某些 dtype 反量化结果错误 | 步骤 5 精度对齐；必要时在 `BlockMmadA8W8FixpipeQuant` 的 `CopyFixpipeScalar/CopyFixpipeTensor` 中补枚举分支 |
| 性能回退 | 改造后性能下降 | 步骤 6 性能验证；保留旧实现作为 tiling key 回退 |

## 8. 改造后的执行流程（对齐 MatMulActKernel 第 10 节）

```
weight_quant_batch_matmul_v2 (kernel 入口, 按 tiling key 分派)
  └─ (可选) 四层 batch 广播循环 (ComputeBmmBatchLoop)
     └─ WeightQuantBatchMatmulV2ASWKernelCmct (类型/策略装配)
        └─ KernelMatmulWithoutQue::operator()
           ├─ Init: 绑定 GM GlobalTensor (a/b/c/bias/scale)
           ├─ BlockSchedulerQuantBatchMatmulV3: 推导 tileNum/tileL1/tileL0
           │    ├─ ASW zigzag (window=4, 奇偶行 N 反转)
           │    └─ tail resplit (mTailTile × nTailTile)
           ├─ BlockMmadOp.Init (BlockMmadA8W8FixpipeQuant):
           │    配置 m/n/k, L1/L0 tile, buffer 数, pingpong, scale/bias 布局
           ├─ for tileIdx (跨 block) -> for mOffset -> for nOffset -> for kOffset
           │    └─ blockMmadOp.operator()
           │         ├─ 外层 kL1Iter (GM->L1, Nd2Nz, 乒乓双 buffer)
           │         │    ├─ CopyInA1/B1 (x/weight)
           │         │    ├─ CopyX2ScaleInL1 (scale, per-channel)
           │         │    └─ CopyInBiasL1 (bias, 可选)
           │         ├─ 内层 kL0Iter (L1->L0, LoadData2D, 乒乓双 buffer)
           │         │    └─ Mmad (L0A·L0B -> L0C, 带 bias)
           │         └─ 收尾: CopyFixpipeScalar/CopyFixpipeTensor
           │              (L0C -> GM, Fixpipe 随路反量化: DEQF16/VDEQF16/REQ8/VREQ8/...)
           └─ (无 SetMMLayoutTransform, 因 weight_quant 不用 matmul layout transform)
```

## 9. 关键差异点：weight_quant vs batch_mat_mul_v3 的 cmct 装配

| 维度 | batch_mat_mul_v3（MatMulActKernel） | weight_quant_batch_matmul_v2（改造后） |
|------|------|------|
| BlockScheduler | `BuiltInAswtScheduler` | `QuantBatchMatmulV3Scheduler` |
| DispatchPolicy | `MatmulMultiBlockWithOutQue` | `MatmulWithScale` |
| BlockMmadOp | `BlockMmad`（`block_mmad_pingpong_without_que.h`） | `BlockMmadA8W8FixpipeQuant` |
| Epilogue | `BlockEpilogueEmpty` | `BlockEpilogueEmpty`（反量化在 BlockMmad Fixpipe 完成） |
| scale 传递 | 无 | `mmadParams.quantScaleGmAddr` + `CacheQuantScalar` |
| Fixpipe | `CopyOut`（F322BF16/F322F16/NoQuant） | `CopyFixpipeScalar/CopyFixpipeTensor`（DEQF16/VDEQF16/REQ8/VREQ8/...） |
| batch | `ProblemShape.b` 单维 | 外层四层 batch 循环 + `ProblemShape.b=1` |
| shiftValue | 无 | `bs.GetShiftValue()` 透传到 BlockMmad（A16W16） |

## 10. 验收标准

1. **编译**：arch35 编译通过，无 warning。
2. **精度**：所有 yType × quantType × bias 组合，输出与改造前一致（相对误差 < 1e-3）。
3. **性能**：典型 shape 性能持平或更优（回退路径保留）。
4. **代码量**：kernel 主体代码量减少 > 50%（消除手写循环/偏移/流水）。
5. **可维护性**：后续增加新 dtype/新融合算子只需扩展 `BlockMmadA8W8FixpipeQuant` 的 `quantPre` 枚举，无需改 kernel 主体。
