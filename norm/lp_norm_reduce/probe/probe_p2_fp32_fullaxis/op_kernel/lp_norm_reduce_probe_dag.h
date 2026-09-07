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
 * \brief lp_norm_reduce P2 分支 DAG（Kernel 直调穿刺版）
 *
 * 照 DESIGN.md §3.5 Design Contract（Compute Chain #1）：
 *   P2 DAG = lp_norm_v2 LpNormV2P2Dag 删除尾节点（Sqrt + Maxs/epsilon）后的前缀子集：
 *   CopyIn → Cast(fp32) → Mul(x,x) → ReduceSumOp → Cast(out, RINT) → CopyOut
 *   —— 不开 p 次根、不夹 epsilon（LpNormUpdate 职责，本算子功能红线）。
 * 常量与编号照抄 V2 lp_norm_v2_dag.h（TEMPLATE_P2=2，CAST_MODE_* 与 CANN 枚举一致）。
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
constexpr uint32_t TEMPLATE_P2 = 2; // p=2 平方和分支

// DAG 常量照抄 V2（与 CANN RoundMode/SelectMode 枚举实测一致）
constexpr int CAST_MODE_NONE = 0;
constexpr int CAST_MODE_RINT = 1;

} // namespace LpNormReduceProbe

namespace LpNormReduceProbe {
using namespace Ops::Base;
using namespace AscendC;

// y = Σx²（不开根、不夹 epsilon）
// fp32 全程：T=OutT=PromoteT=float，Cast<float,float> 同型 NoOp 由 DAG 自动消除
template <typename T, typename PromoteT, typename OutT>
struct LpNormReduceP2Dag {
    using OpCopyIn0 = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;

    using Cast0 = Bind<Vec::Cast<PromoteT, T, CAST_MODE_NONE>, OpCopyIn0>;
    using Mul0 = Bind<Vec::Mul<PromoteT>, Cast0, Cast0>;
    using ReduceOp0 = Bind<Vec::ReduceSumOp<PromoteT>, Mul0>;

    // 相对 V2 P2Dag 删除：Sqrt0（开 1/2 根）与 OpMaxs（epsilon 夹紧）——LpNormUpdate 职责
    using Cast1 = Bind<Vec::Cast<OutT, PromoteT, CAST_MODE_RINT>, ReduceOp0>;

    using OpCopyOut = Bind<Vec::CopyOut<OutT>, Placeholder::Out0<OutT>, Cast1>;
    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

} // namespace LpNormReduceProbe

#endif // LP_NORM_REDUCE_PROBE_DAG_H
