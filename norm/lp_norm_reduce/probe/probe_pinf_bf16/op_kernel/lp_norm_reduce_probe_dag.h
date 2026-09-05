/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file lp_norm_reduce_probe_dag.h
 * \brief lp_norm_reduce probe P_INF DAG（y = max|x|）
 *
 * 照 DESIGN.md §3.5 Design Contract（Compute Chain）：
 *   P_INF DAG = lp_norm_v2 LpNormV2PInfDag 删除尾节点（Maxs/epsilon）后的前缀子集：
 *   CopyIn → Cast(promote) → Abs → ReduceMaxOp → Cast(out, RINT) → CopyOut
 *   —— 不开 p 次根、不夹 epsilon（LpNormUpdate 职责，本算子功能红线）。
 * 常量编号照抄 V2 lp_norm_v2_dag.h（TEMPLATE_P_INF=5，CAST_MODE_* 与 CANN 枚举一致）。
 *
 * bf16 实例化（DESIGN.md §3.2 矩阵，V2 tiling L170-173 先例）：
 *   tiling 侧结构等价用法 Dag<half, float, half>（sizeof(half)==sizeof(bfloat16_t)==2，
 *   派生量只依赖 dtype 字节大小与 DAG 拓扑）；kernel 侧按 bf16 binary 实例化为
 *   Dag<bfloat16_t, float, bfloat16_t>——本穿刺直接以真实 dtype 实例化（升精度结构等价实测）：
 *   Cast<float, bfloat16_t, NONE>（cast_none 支持 Tuple<float, bfloat16_t>）
 *   → Abs<float> → ReduceMaxOp<float> → Cast<bfloat16_t, float, RINT>
 *   （cast_round_all 支持 Tuple<bfloat16_t, float>）。
 */

#ifndef LP_NORM_REDUCE_PROBE_DAG_H
#define LP_NORM_REDUCE_PROBE_DAG_H

#include "atvoss/util/elems.h"
#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"
#include "atvoss/reduce/reduce_operator.h"

using namespace Ops::Base;

namespace LpNormReduceProbe {

constexpr uint32_t TEMPLATE_P_INF = 5; // p == INT_MAX（+inf 映射，编号照抄 V2）

constexpr int CAST_MODE_NONE = 0;
constexpr int CAST_MODE_RINT = 1;

using namespace AscendC;

// y = max|x|（不开根、不夹 epsilon；max/min 选择语义无累加误差）
template <typename T, typename PromoteT, typename OutT>
struct LpNormReducePInfDag {
    using OpCopyIn0 = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;

    using Cast0 = Bind<Vec::Cast<PromoteT, T, CAST_MODE_NONE>, OpCopyIn0>;
    using Abs0 = Bind<Vec::Abs<PromoteT>, Cast0>;
    using ReduceOp0 = Bind<Vec::ReduceMaxOp<PromoteT>, Abs0>;

    // 相对 V2 PInfDag 删除：OpMaxs（epsilon 夹紧是 LpNormUpdate 职责）
    using Cast1 = Bind<Vec::Cast<OutT, PromoteT, CAST_MODE_RINT>, ReduceOp0>;

    using OpCopyOut = Bind<Vec::CopyOut<OutT>, Placeholder::Out0<OutT>, Cast1>;
    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

} // namespace LpNormReduceProbe

#endif // LP_NORM_REDUCE_PROBE_DAG_H
