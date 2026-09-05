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
 * \brief lp_norm_reduce P0 分支 DAG（Kernel 直调穿刺版）
 *
 * 照 DESIGN.md §3.5 Design Contract（Compute Chain，模板划分表 TEMPLATE_P0=0）：
 *   P0 DAG = lp_norm_v2 LpNormV2P0Dag 删除尾节点（OpMaxs/epsilon 夹紧）后的前缀子集：
 *   CopyIn → Cast(fp32) → Compare(EQ 0) → Duplicate(0) → Select(0,1) → ReduceSumOp
 *          → Cast(out, RINT) → CopyOut
 *   —— 非零元素计数语义 y = Σ(|x|≠0 ? 1 : 0)（0^0 按计数语义记 0，非 numpy 默认 1）。
 * 常量与编号照抄 V2 lp_norm_v2_dag.h（TEMPLATE_P0=0；CAST_MODE_NONE/RINT、COMPARE_MODE_EQ、
 * SEL_MODE_TENSOR_SCALAR 与 CANN 枚举实测一致）。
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
constexpr uint32_t TEMPLATE_P0 = 0; // p=0 非零元素计数分支

// DAG 常量照抄 V2（与 CANN RoundMode/CmpMode/SelMode 枚举实测一致）
constexpr int CAST_MODE_NONE = 0;
constexpr int CAST_MODE_RINT = 1;
constexpr int COMPARE_MODE_EQ = 2;        // AscendC::CMPMODE::EQ
constexpr int SEL_MODE_TENSOR_SCALAR = 1; // AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE

} // namespace LpNormReduceProbe

namespace LpNormReduceProbe {
using namespace Ops::Base;
using namespace AscendC;

// y = Σ(|x|≠0 ? 1 : 0)（非零元素计数；空集记 0 = sum 单位元）
// bf16 升精度链（DESIGN.md §3.5 promote 规则 bfloat16_t→float）：
//   Cast<float, bfloat16_t> 升 fp32 → fp32 域 Compare/Select/ReduceSum → Cast<bfloat16_t, RINT> 回原 dtype
template <typename T, typename PromoteT, typename OutT>
struct LpNormReduceP0Dag {
    using OpCopyIn0 = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;

    using Cast0 = Bind<Vec::Cast<PromoteT, T, CAST_MODE_NONE>, OpCopyIn0>;
    using ConstZero = MAKE_CONST(PromoteT, 0);
    // EQ 标量比较：mask[i] = (x[i] == 0)（CompareScalar，IEEE 语义：-0.0==0 为真、NaN==0 为假）
    using OpMask = Bind<Vec::Compare<uint8_t, PromoteT, COMPARE_MODE_EQ>, Cast0, ConstZero>;
    using ConstOne = MAKE_CONST(PromoteT, 1);
    using DupZero = Bind<Vec::Duplicate<PromoteT>, ConstZero>;
    // tensor/scalar 选择：dst[i] = mask[i] ? 0(tensor) : 1(scalar) → 非零指示量
    using OpSel = Bind<Vec::Select<uint8_t, PromoteT, SEL_MODE_TENSOR_SCALAR>, OpMask, DupZero, ConstOne>;
    using ReduceOp0 = Bind<Vec::ReduceSumOp<PromoteT>, OpSel>;

    // 相对 V2 P0Dag 删除：OpMaxs（epsilon 夹紧）——LpNormUpdate 职责，本算子功能红线
    using Cast1 = Bind<Vec::Cast<OutT, PromoteT, CAST_MODE_RINT>, ReduceOp0>;

    using OpCopyOut = Bind<Vec::CopyOut<OutT>, Placeholder::Out0<OutT>, Cast1>;
    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

} // namespace LpNormReduceProbe

#endif // LP_NORM_REDUCE_PROBE_DAG_H
