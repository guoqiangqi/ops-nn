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
 * \brief lp_norm_reduce P_NINF 分支 DAG + P2 对照 DAG（Kernel 直调穿刺版）
 *
 * 照 DESIGN.md §3.5 Design Contract（7 分支计算链表 P_NINF 行）：
 *   P_NINF DAG = lp_norm_v2 LpNormV2PNInfDag 删除尾节点（Maxs/epsilon）后的前缀子集：
 *   CopyIn → Cast(promote=fp32) → Abs → ReduceMinOp → Cast(out, RINT) → CopyOut
 *   —— 不开 p 次根、不夹 epsilon（LpNormUpdate 职责，本算子功能红线）。
 * 另含 P2 DAG（Σx²，同为 V2 前缀子集）：仅用于「sum 类分支空输入 → 0」Empty pattern
 * NPU 对照验证（任务书 ③），min 路径本体不使用。
 * 常量与编号照抄 V2 lp_norm_v2_dag.h（TEMPLATE_P_NINF=4，CAST_MODE_* 与 CANN 枚举一致）。
 *
 * bf16 实例化（DESIGN.md §3.2 矩阵 + §3.5 promote 规则）：
 *   P_NINF × BF16 → Dag<bfloat16_t, float, bfloat16_t>（BF16 全分支升 FP32 计算，
 *   V2 GetPromoteType<bfloat16_t>::T=float 先例；tiling 侧结构等价 Dag<half,float,half>）。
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
constexpr uint32_t TEMPLATE_P2 = 2;     // p=2 平方和分支（sum 类对照用）
constexpr uint32_t TEMPLATE_P_NINF = 4; // p=INT_MIN（-2147483648，-inf 映射）min 分支

// DAG 常量照抄 V2（与 CANN RoundMode 枚举实测一致）
constexpr int CAST_MODE_NONE = 0;
constexpr int CAST_MODE_RINT = 1;

} // namespace LpNormReduceProbe

namespace LpNormReduceProbe {
using namespace Ops::Base;
using namespace AscendC;

// y = min|x|（P_NINF：p=INT_MIN=-2147483648 映射，DESIGN.md §3.5）
// bf16 升 fp32 计算：Cast(bf16→fp32, NONE) → Abs(fp32) → ReduceMinOp(fp32) → Cast(bf16, RINT)
// 相对 V2 PNInfDag 删除：OpMaxs（epsilon 夹紧）——LpNormUpdate 职责，本算子功能红线
template <typename T, typename PromoteT, typename OutT>
struct LpNormReducePNInfDag {
    using OpCopyIn0 = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;

    using Cast0 = Bind<Vec::Cast<PromoteT, T, CAST_MODE_NONE>, OpCopyIn0>;
    using Abs0 = Bind<Vec::Abs<PromoteT>, Cast0>;
    using ReduceOp0 = Bind<Vec::ReduceMinOp<PromoteT>, Abs0>;

    // 相对 V2 PNInfDag 删除：OpMaxs（epsilon 夹紧）——不开根、不夹 epsilon
    using Cast1 = Bind<Vec::Cast<OutT, PromoteT, CAST_MODE_RINT>, ReduceOp0>;

    using OpCopyOut = Bind<Vec::CopyOut<OutT>, Placeholder::Out0<OutT>, Cast1>;
    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

// y = Σx²（P2 sum 类对照 DAG——「空输入 → 0」Empty pattern NPU 验证专用，任务书 ③）
// 与 probe_p2_fp32_fullaxis 同构（V2 P2Dag 删 Sqrt/Maxs 尾节点），此处仅用于 Empty 路径
template <typename T, typename PromoteT, typename OutT>
struct LpNormReduceP2Dag {
    using OpCopyIn0 = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;

    using Cast0 = Bind<Vec::Cast<PromoteT, T, CAST_MODE_NONE>, OpCopyIn0>;
    using Mul0 = Bind<Vec::Mul<PromoteT>, Cast0, Cast0>;
    using ReduceOp0 = Bind<Vec::ReduceSumOp<PromoteT>, Mul0>;

    using Cast1 = Bind<Vec::Cast<OutT, PromoteT, CAST_MODE_RINT>, ReduceOp0>;

    using OpCopyOut = Bind<Vec::CopyOut<OutT>, Placeholder::Out0<OutT>, Cast1>;
    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

} // namespace LpNormReduceProbe

#endif // LP_NORM_REDUCE_PROBE_DAG_H
