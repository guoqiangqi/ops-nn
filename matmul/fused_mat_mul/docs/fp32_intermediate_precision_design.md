# FusedMatMul Add/Mul fp32中间精度升级方案设计文档

## 1. 需求概述

### 1.1 背景
当前 `fused_mat_mul` 算子的 add/mul 融合路径在 fp16/bf16 输入时，中间计算（x1*x2 + x3 或 x1*x2 * x3）直接在 fp16/bf16 精度下完成，存在精度损失。需要将中间计算提升为 fp32 精度，提升计算精度。

### 1.2 需求描述
- 对于 fuse 操作中的 add 和 mul 操作，将 16 位（fp16/bf16）的中间计算提升为 fp32
- 具体包含：
  1. x1*x2 计算结果（matmul输出）搬出到 UB 时，使用 fixpipe 或 on-the-fly 将精度提升为 fp32
  2. x3 从 GM 搬入 UB 之后，将精度转化为 fp32
  3. fused 计算完成之后，再将结果转化回原 fp16/bf16，之后再搬到 GM
- **fp32 中间精度对 fp16/bf16 无条件开启**（不再要求 cubeMathType=4 gating）

### 1.3 适用范围
- 仅 3510 架构（5102 当前无 add/mul 路径）
- 仅 add + mul 融合（不含 relu/gelu）
- 仅 fp16/bf16 输入（fp32 输入跳过，不做多余转换）
- 在现有 `F_OPTYPE_ADD`/`F_OPTYPE_MUL` 分支内自动判断，不新增 optype

## 2. 修改方案

### 2.1 整体策略

核心原理：通过 `MmadOutType_t<OutType>` 类型萃取，将 half/bfloat16 的 MMAD 计算类型映射为 float，使 matmul 结果在 UB 中以 fp32 存储。融合操作（Add/Mul）在 fp32 精度下完成，结果最后 Cast 回原始 dtype 输出到 GM。

两条路径分别处理：
1. **FixpipeOpti 路径**：`BlockEpilogueFixpipeFusion` 内部处理 Cast-in（x3 fp16→fp32）、Add/Mul（fp32）、Cast-out（结果 fp32→fp16）
2. **MixWithoutQue 路径**（on-the-fly）：`FusionAdd`/`FusionMul` 内部 Cast x3→fp32，`BlockEpilogueElementwise::DoFusionAndCast` 处理 Cast-out

### 2.2 文件修改详情

---

#### 文件 1：`matmul/common/cmct/utils/precision_utils.h`（**新建**）

**改动说明**：
- 新增 `MmadOutType_t<OutType>` 类型萃取：half→float, bfloat16→float, float→float
- 新增 `IsFp32IntermediateNeeded<OutType>` constexpr 判断：half/bfloat16→true, float→false

**文件内容**：
```cpp
#pragma once
#include "kernel_operator.h"

namespace Cmct {
namespace Gemm {

template <typename OutType>
struct MmadOutType_t {
    using type = OutType; // 默认：float→float
};

template <>
struct MmadOutType_t<half> {
    using type = float; // fp16→fp32
};

template <>
struct MmadOutType_t<bfloat16_t> {
    using type = float; // bf16→fp32
};

template <typename OutType>
constexpr bool IsFp32IntermediateNeeded = !AscendC::IsSameType<OutType, float>::value;

} // namespace Gemm
} // namespace Cmct
```

---

#### 文件 2：`matmul/common/cmct/epilogue/fusion/fusion_add.h`

**改动说明**：
- 增加 `#include "../../utils/precision_utils.h"`
- 新增成员变量 `inputCastLocal_`（LocalTensor<DataTypeOut>），用于 Cast x3→fp32 的目标缓冲
- 模板参数 `DataTypeOut_` 和 `DataTypeIn_` 的语义变化：
  - 原始：两者相同（如 `FusionAdd<half, half>`），Add 在 half 精度下完成
  - 新增：`DataTypeOut_=float`（计算精度），`DataTypeIn_=half/bfloat16`（原始 dtype），Add 在 fp32 下完成
- `operator()` 中 `srcLocal` 参数类型改为 `DataTypeOut`（与 MMAD 计算类型一致）
- `operator()` 中增加条件分支：
  - `DataTypeOut == DataTypeIn`（同类型）：`Add(outputLocal, inputLocal_, srcLocal, stageSize)`
  - `DataTypeOut != DataTypeIn`（fp32 中间精度）：先 `Cast(inputCastLocal_, inputLocal_, CAST_NONE, stageSize)` 将 x3 上转 fp32，再 `Add(outputLocal, inputCastLocal_, srcLocal, stageSize)` 在 fp32 下完成
- `Init()` 中增加 `inputCastLocal_` 的 UB 布局分配（仅在 DataTypeOut != DataTypeIn 时）

---

#### 文件 3：`matmul/common/cmct/epilogue/fusion/fusion_mul.h`

**改动说明**：
- 与 fusion_add.h 类似：
  - 增加 `#include "../../utils/precision_utils.h"`
  - 新增成员 `inputCastLocal_`
  - `operator()` `srcLocal` 类型改为 `DataTypeOut`
  - 条件分支：同类型走 `Mul(outputLocal, inputLocal_, srcLocal, stageSize)`，fp32 中间精度走 Cast + Mul
  - `Init()` 增加 `inputCastLocal_` UB 布局

---

#### 文件 4：`matmul/common/cmct/epilogue/block_epilogue_fixpipe_fusion.h`

**改动说明**：
- 增加 `#include "../utils/precision_utils.h"`
- 支持模板参数 `DataTypeIn_=float`（MmadOutType）而 `DataTypeOut_=half/bfloat16`（原始 dtype）
- 新增成员变量：
  - `x3CastLocal_`：LocalTensor<DataTypeIn>（Cast x3→fp32 的目标缓冲）
  - `mmLocalOut_`：LocalTensor<DataTypeOut>（Cast mm结果 fp32→原 dtype 的目标缓冲）
- `x3Global_` 类型从 `GlobalTensor<DataTypeIn>` 改为 `GlobalTensor<DataTypeOut>`（x3 在 GM 中是原始 dtype）
- x3 DataCopy stride 使用 `sizeof(DataTypeOut)`（不是 sizeof(DataTypeIn)）
- `ProcessFusionStages()` 中增加条件分支：
  - `DataTypeIn == DataTypeOut`（同类型）：原有逻辑不变
  - `DataTypeIn != DataTypeOut`（fp32 中间精度）：
    1. DataCopy x3 从 GM（DataTypeOut）到 UB
    2. Cast x3Local→x3CastLocal_（CAST_NONE，DataTypeOut→DataTypeIn）
    3. PipeBarrier<PIPE_V>
    4. Add/Mul(mmLocal, mmLocal, x3CastLocal_, curCount) — fp32 精度
    5. PipeBarrier<PIPE_V>
    6. Cast mmLocalOut_, mmLocal（CAST_RINT，DataTypeIn→DataTypeOut）
    7. PipeBarrier<PIPE_V>
    8. DataCopy mmLocalOut_→GM（DataTypeOut）
- UB 空间计算增加 castBufferElems 和 x3StageElems 的 fp32 调整
- `CanImplement()` 检查 `l0M * l0N * sizeof(DataTypeIn_) > TOTAL_UB_SIZE`

---

#### 文件 5：`matmul/mat_mul_v3/op_kernel/arch35/mat_mul_fixpipe_opti_basic_cmct.h`

**改动说明**：
- 增加 `#include "cmct/utils/precision_utils.h"`
- `FixpipeInternal::FusionOpSelector` 条件化：
  - `FusionOpSelector<OP_TYPE_ADD, OutType>` → `FusionAdd<MmadOutType_t<OutType>::type, OutType>`（OutType=half/bf16 时使用 float 作为 DataTypeOut_）
  - `FusionOpSelector<OP_TYPE_MUL, OutType>` → `FusionMul<MmadOutType_t<OutType>::type, OutType>`
  - 当 OutType=float 时，`MmadOutType_t<float>::type=float`，与原始 `FusionAdd<float, float>` 一致
- `BlockEpilogueSelector` 条件化：
  - ADD/MUL 分支使用 `BlockEpilogueFixpipeFusion<L0TileShape, OutType, MmadOutType_t<OutType>::type, ...>`
  - 当 OutType=float 时，DataTypeIn=DataTypeOut=float，走同类型路径
- `MatMulFixpipeOptiActKernel` 中 `using MmadOutType = typename MmadOutType_t<OutType>::type`

---

#### 文件 6：`matmul/fused_mat_mul/op_kernel/arch35/fused_mat_mul_add_mul_basic_cmct.h`（**新建**）

**改动说明**：
- 新增 `AddMulFusionOpSelector` 模板：
  - `<OP_TYPE_ADD, OutType>` → `FusionAdd<MmadOutType_t<OutType>::type, OutType>`
  - `<OP_TYPE_MUL, OutType>` → `FusionMul<MmadOutType_t<OutType>::type, OutType>`
- 新增 `MatMulAddMixWithoutQueActKernel` — on-the-fly 路径的 ADD fp32 中间精度 kernel
- 新增 `MatMulMulMixWithoutQueActKernel` — on-the-fly 路径的 MUL fp32 中间精度 kernel
- 两者使用 `BlockEpilogueElementwise<L0TileShape, OutType, MmadOutType, FusionOp>`（已有 `DoFusionAndCast` 自动处理 Cast-out）
- `FULL_LOAD_MODE` 模板参数（默认 `MAT_MUL_NO_FULL_LOAD`）
- 调用签名：`(... yGM, workspaceGM, tilingData, batch, x3GM)`，使用 `user` 变量获取 workspace

---

#### 文件 7：`matmul/fused_mat_mul/op_kernel/fused_mat_mul.cpp`

**改动说明**：
- 增加 `#include "cmct/utils/precision_utils.h"`（MmadOutType_t）
- 增加 `#include "./arch35/fused_mat_mul_add_mul_basic_cmct.h"`（新的 ADD/MUL kernel）
- `FusedOneEleMatMul` 函数中增加 `using MmadOutType = typename MmadOutType_t<DTYPE_Y>::type`
- ADD 分支模板类型变化：
  - 原：`BlockEpilogue<L0TileShape, DTYPE_Y, DTYPE_Y, FusionAdd<DTYPE_Y, DTYPE_Y>>`
  - 新：`BlockEpilogue<L0TileShape, DTYPE_Y, MmadOutType, FusionAdd<MmadOutType, DTYPE_Y>>`
- MUL 分支类似变化
- 3510 ADD/MUL MixWithoutQue 调用替换：
  - 原：`MatMulMixWithoutQueActKernel<DTYPE_X1, ..., OP_TYPE_ADD>(x1GM, x2GM, biasGM, yGM, x3GM, tilingData)`
  - 新：`MatMulAddMixWithoutQueActKernel<DTYPE_X1, ..., FULL_LOAD_MODE>(x1GM, x2GM, biasGM, yGM, user, tilingData, 0, x3GM)`
- 3510 ADD/MUL FixpipeOpti 调用不变（FusionOpSelector 自动处理）
- GELU 调用签名修改：`x1GM, x2GM, biasGM, yGM, tilingData`（去掉 workspace 参数，使用 user 变量）

## 3. 适配文件清单

| # | 文件路径 | 类型 | 改动说明 | 状态 |
|---|---------|------|---------|------|
| 1 | `matmul/common/cmct/utils/precision_utils.h` | 新建 | MmadOutType_t 类型萃取 + IsFp32IntermediateNeeded constexpr | ✅ 已恢复 |
| 2 | `matmul/common/cmct/epilogue/fusion/fusion_add.h` | 修改 | srcLocal 类型改为 DataTypeOut + 条件 Cast x3→fp32 + inputCastLocal_ 成员 | ✅ 已修复 |
| 3 | `matmul/common/cmct/epilogue/fusion/fusion_mul.h` | 修改 | srcLocal 类型改为 DataTypeOut + 条件 Cast x3→fp32 + inputCastLocal_ 成员 | ✅ 已修复 |
| 4 | `matmul/common/cmct/epilogue/block_epilogue_fixpipe_fusion.h` | 修改 | fp32 中间精度条件分支（Cast-in/Cast-out）+ UB 空间调整 | ✅ 已完成 |
| 5 | `matmul/mat_mul_v3/op_kernel/arch35/mat_mul_fixpipe_opti_basic_cmct.h` | 修改 | FusionOpSelector/BlockEpilogueSelector 条件化 + MmadOutType | ✅ 已完成 |
| 6 | `matmul/fused_mat_mul/op_kernel/arch35/fused_mat_mul_add_mul_basic_cmct.h` | 新建 | AddMulFusionOpSelector + fp32 中间精度 MixWithoutQue kernel | ✅ 已完成 |
| 7 | `matmul/fused_mat_mul/op_kernel/fused_mat_mul.cpp` | 修改 | MmadOutType + ADD/MUL kernel dispatch 替换 | ✅ 已完成 |

## 4. 关键约束

- 不修改 op_api 接口（`aclnnFusedMatmulGetWorkspaceSize` 的参数签名不变）
- 不修改 tiling key 选择逻辑（仅增加维度，不改变已有 key 的计算方式）
- 不修改 GELU/RELU/NONE 路径
- 不修改 `F_OPTYPE_16CAST32`
- 不修改 5102 架构代码
- fp32 输入时 `MmadOutType_t<float>::type=float`，所有条件分支自动走同类型路径（无额外转换）
- `IsFp32IntermediateNeeded<OutType>` 为 false 时（OutType=float），Cast 分支不执行
- **fp32 中间精度对 fp16/bf16 无条件开启**，不再依赖 cubeMathType=4 条件

## 5. Cast API 说明

- **上转（upcast）**：`AscendC::Cast(dst, src, AscendC::RoundMode::CAST_NONE, count)` — half/bf16→float，无损转换
- **下转（downcast）**：`AscendC::Cast(dst, src, AscendC::RoundMode::CAST_RINT, count)` — float→half/bf16，带舍入
- **同步**：每次 Cast 之后需要 `AscendC::PipeBarrier<PIPE_V>()` 确保数据就绪