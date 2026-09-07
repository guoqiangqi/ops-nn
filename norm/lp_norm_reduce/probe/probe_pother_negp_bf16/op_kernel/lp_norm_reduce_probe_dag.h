/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file lp_norm_reduce_probe_dag.h
 * \brief lp_norm_reduce P_OTHER 分支 DAG（Kernel 直调穿刺版）
 *
 * 照 DESIGN.md §3.5 Design Contract（Compute Chain #7）：
 *   P_OTHER DAG = lp_norm_v2 LpNormV2POtherDag 删除尾节点（Pow1 开 1/p 根 + Maxs/epsilon 夹紧）
 *   后的前缀子集：
 *   CopyIn → Cast(fp32) → Abs → Power(Var p) → ReduceSumOp → Cast(out, RINT) → CopyOut
 *   —— 不开 p 次根、不夹 epsilon（LpNormUpdate 职责，本算子功能红线）。
 * 常量与编号照抄 V2 lp_norm_v2_dag.h（TEMPLATE_P_OTHER=6，VAR_INDEX_1=1，
 * CAST_MODE_* 与 CANN 枚举实测一致）。
 *
 * bf16 实例化（DESIGN.md §3.2 实例化矩阵）：Dag<bfloat16_t, float, bfloat16_t>
 *   —— bf16 全分支升 FP32 计算（尾数 7bit 精度不足，V2 kernel GetPromoteType 先例），
 *   Cast<float, bfloat16_t, CAST_NONE>（升精度 ∈ cast_none）/
 *   Cast<bfloat16_t, float, CAST_RINT>（降精度 ∈ cast_round_all）dav_3510 双向支持。
 */

#ifndef LP_NORM_REDUCE_PROBE_DAG_H
#define LP_NORM_REDUCE_PROBE_DAG_H

#include "atvoss/util/elems.h"
#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"
#include "atvoss/reduce/reduce_operator.h"

namespace LpNormReduceProbe {

// 模板编号照抄 V2（lp_norm_v2_dag.h L29-35）
constexpr uint32_t TEMPLATE_P_OTHER = 6; // 其他整数（≥4 及负 p）幂路径分支

// DAG 常量照抄 V2（与 CANN RoundMode 枚举实测一致）
constexpr int CAST_MODE_NONE = 0;
constexpr int CAST_MODE_RINT = 1;

// 标量变量下发索引照抄 V2（lp_norm_v2_dag.h L42）
constexpr int VAR_INDEX_1 = 1;

} // namespace LpNormReduceProbe

namespace LpNormReduceProbe {
using namespace Ops::Base;
using namespace AscendC;

// y = Σ|x|^p（不开 1/p 根、不夹 epsilon）
// bf16 实例化：T=bfloat16_t（CopyIn/输出）、PromoteT=float（计算域）、OutT=bfloat16_t
// Power 指数经 Placeholder::Var<float, VAR_INDEX_1> 消费（kernel 侧 SetVar 下发 tilingData.p）
template <typename T, typename PromoteT, typename OutT>
struct LpNormReducePOtherDag {
    using OpCopyIn0 = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;

    using Cast0 = Bind<Vec::Cast<PromoteT, T, CAST_MODE_NONE>, OpCopyIn0>;
    using Abs0 = Bind<Vec::Abs<PromoteT>, Cast0>;
    using Pow0 = Bind<Vec::Power<PromoteT>, Abs0, Placeholder::Var<PromoteT, VAR_INDEX_1>>;
    using ReduceOp0 = Bind<Vec::ReduceSumOp<PromoteT>, Pow0>;

    // 相对 V2 POtherDag 删除：Pow1（开 1/p 根，Power(Var recp)）与 OpMaxs（epsilon 夹紧）
    // —— LpNormUpdate 职责（DESIGN.md §1.2 功能红线）
    using Cast1 = Bind<Vec::Cast<OutT, PromoteT, CAST_MODE_RINT>, ReduceOp0>;

    using OpCopyOut = Bind<Vec::CopyOut<OutT>, Placeholder::Out0<OutT>, Cast1>;
    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

} // namespace LpNormReduceProbe

#endif // LP_NORM_REDUCE_PROBE_DAG_H
