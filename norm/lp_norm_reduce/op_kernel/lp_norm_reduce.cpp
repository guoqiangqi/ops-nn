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
 * \file lp_norm_reduce.cpp
 * \brief lp_norm_reduce kernel entry
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "atvoss/reduce/reduce_sch.h"
#include "arch35/lp_norm_reduce_dag.h"
#include "arch35/lp_norm_reduce_tiling_key.h"
#include "arch35/lp_norm_reduce_tiling_data.h"

using namespace ReduceOpTmpl;
using namespace AscendC;
using namespace LpNormReduce;

namespace {
// 空 Tensor 场景由 ReduceTensorEmpty 用该值 Duplicate 出输出:
// 求和族的单位元是 0; |x| 非负故 max 的单位元也是 0; min 的单位元是 +inf
template <uint32_t TemplateNum>
__aicore__ inline float GetEmptyFillValue()
{
    if constexpr (TemplateNum == TEMPLATE_P_NINF) {
        return INFINITY;
    } else {
        return 0.0f;
    }
}

template <typename Op, bool SetP = false>
__aicore__ inline void RunReduceOp(TPipe& pipe, GM_ADDR x, GM_ADDR y, GM_ADDR workspace,
                                   const ReduceOpTilingData* reduceTiling, float emptyFill, int64_t p)
{
    Op op(reduceTiling);
    if constexpr (SetP) {
        op.template SetVar<int64_t, VAR_INDEX_P>(p);
    }
    op.Init(&pipe, x, y, workspace);
    op.Process(emptyFill);
}
} // namespace

template <REDUCE_TPL_PARAM, uint32_t TemplateNum>
__global__ __aicore__ void lp_norm_reduce(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    if (g_coreType == AIC) {
        return;
    }
    if (workspace == nullptr) {
        return;
    }
    SetSysWorkspace(workspace);
    GM_ADDR userWS = GetUserWorkspace(workspace);
    if (userWS == nullptr) {
        return;
    }

    REGISTER_TILING_DEFAULT(optiling::LpNormReduceTilingData);
    GET_TILING_DATA_WITH_STRUCT(optiling::LpNormReduceTilingData, tilingData, tiling);
    TPipe pipe;

    const float emptyFill = GetEmptyFillValue<TemplateNum>();

    if constexpr (TemplateNum == TEMPLATE_P0) { // p == 0: sum(x != 0)
        using Op = ReduceSch<REDUCE_TPL_VALUE, LpNormReduce::LpNormReduceP0Dag<DTYPE_X, float, DTYPE_Y>::OpDag>;
        RunReduceOp<Op>(pipe, x, y, userWS, &tilingData.reduceTiling, emptyFill, tilingData.p);
    } else if constexpr (TemplateNum == TEMPLATE_P1) { // p == 1: sum(|x|)
        using Op = ReduceSch<REDUCE_TPL_VALUE, LpNormReduce::LpNormReduceP1Dag<DTYPE_X, float, DTYPE_Y>::OpDag>;
        RunReduceOp<Op>(pipe, x, y, userWS, &tilingData.reduceTiling, emptyFill, tilingData.p);
    } else if constexpr (TemplateNum == TEMPLATE_P2) { // p == 2: sum(x * x)
        using Op = ReduceSch<REDUCE_TPL_VALUE, LpNormReduce::LpNormReduceP2Dag<DTYPE_X, float, DTYPE_Y>::OpDag>;
        RunReduceOp<Op>(pipe, x, y, userWS, &tilingData.reduceTiling, emptyFill, tilingData.p);
    } else if constexpr (TemplateNum == TEMPLATE_P3) { // p == 3: sum(|x|^3)
        using Op = ReduceSch<REDUCE_TPL_VALUE, LpNormReduce::LpNormReduceP3Dag<DTYPE_X, float, DTYPE_Y>::OpDag>;
        RunReduceOp<Op>(pipe, x, y, userWS, &tilingData.reduceTiling, emptyFill, tilingData.p);
    } else if constexpr (TemplateNum == TEMPLATE_P_NINF) { // p == INT32_MIN: min(|x|)
        using Op = ReduceSch<REDUCE_TPL_VALUE, LpNormReduce::LpNormReducePNInfDag<DTYPE_X, float, DTYPE_Y>::OpDag>;
        RunReduceOp<Op>(pipe, x, y, userWS, &tilingData.reduceTiling, emptyFill, tilingData.p);
    } else if constexpr (TemplateNum == TEMPLATE_P_INF) { // p == INT32_MAX: max(|x|)
        using Op = ReduceSch<REDUCE_TPL_VALUE, LpNormReduce::LpNormReducePInfDag<DTYPE_X, float, DTYPE_Y>::OpDag>;
        RunReduceOp<Op>(pipe, x, y, userWS, &tilingData.reduceTiling, emptyFill, tilingData.p);
    } else if constexpr (TemplateNum == TEMPLATE_P_OTHER) { // p >= 4: sum(|x|^p)
        using Op = ReduceSch<REDUCE_TPL_VALUE, LpNormReduce::LpNormReducePOtherDag<DTYPE_X, float, DTYPE_Y>::OpDag>;
        RunReduceOp<Op, true>(pipe, x, y, userWS, &tilingData.reduceTiling, emptyFill, tilingData.p);
    }
}
