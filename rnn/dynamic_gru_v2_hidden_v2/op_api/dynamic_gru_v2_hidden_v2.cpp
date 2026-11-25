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
 * \file dynamic_gru_v2_hidden_v2.cpp
 * \brief l0op launcher of DynamicGRUV2HiddenV2.
 */

#include "dynamic_gru_v2_hidden_v2.h"

#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "aclnn_kernels/common/op_error_check.h"

using namespace op;
namespace l0op {
OP_TYPE_REGISTER(DynamicGruV2HiddenV2);

// named null tuple: OP_CHECK's return_expr cannot contain commas (the preprocessor would split it)
static const auto gruHiddenNullptrInner =
    std::tuple<aclTensor*, aclTensor*, aclTensor*, aclTensor*, aclTensor*, aclTensor*>(nullptr, nullptr, nullptr,
                                                                                     nullptr, nullptr, nullptr);

const std::tuple<aclTensor*, aclTensor*, aclTensor*, aclTensor*, aclTensor*, aclTensor*> DynamicGruV2HiddenV2(
    const aclTensor* xWeightInput, const aclTensor* weightHidden, const aclTensor* biasHidden,
    const aclTensor* seqLength, const aclTensor* initH, const char* direction, int64_t cellDepth, double keepProb,
    double cellClip, int64_t numProj, bool timeMajor, const char* activation, const char* gateOrder, bool resetAfter,
    bool isTraining, aclTensor* yOut, aclTensor* outputHOut, aclTensor* updateOut, aclTensor* resetOut,
    aclTensor* newOut, aclTensor* hiddenNewOut, aclOpExecutor* executor)
{
    L0_DFX(DynamicGruV2HiddenV2, xWeightInput, weightHidden, biasHidden, seqLength, initH, direction, cellDepth,
           keepProb, cellClip, numProj, timeMajor, activation, gateOrder, resetAfter, isTraining, yOut, outputHOut,
           updateOut, resetOut, newOut, hiddenNewOut);

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        DynamicGruV2HiddenV2, OP_INPUT(xWeightInput, weightHidden, biasHidden, seqLength, initH),
        OP_OUTPUT(yOut, outputHOut, updateOut, resetOut, newOut, hiddenNewOut),
        // keep_prob / cell_clip are declared as Float in the op def: cast the aclnn double to float so that
        // host tiling reads them back through GetAttrPointer<float> without a dtype/slot mismatch.
        OP_ATTR(direction, cellDepth, static_cast<float>(keepProb), static_cast<float>(cellClip), numProj, timeMajor,
                activation, gateOrder, resetAfter, isTraining));
    OP_CHECK(ret == ACLNN_SUCCESS,
            OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR,
                                   "DynamicGruV2HiddenV2 ADD_TO_LAUNCHER_LIST_AICORE failed; propagate the lower-layer "
                                   "first error."),
            return gruHiddenNullptrInner);

    return std::tuple<aclTensor*, aclTensor*, aclTensor*, aclTensor*, aclTensor*, aclTensor*>(
        yOut, outputHOut, updateOut, resetOut, newOut, hiddenNewOut);
}
} // namespace l0op
