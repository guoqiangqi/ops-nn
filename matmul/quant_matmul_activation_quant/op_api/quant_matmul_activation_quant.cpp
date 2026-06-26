/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "quant_matmul_activation_quant.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(QuantMatmulActivationQuant);

const std::array<aclTensor*, QUANT_MATMUL_ACTIVATION_QUANT_OUT_NUM> QuantMatmulActivationQuant(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* x1Scale, const aclTensor* x2Scale, const aclTensor* bias,
    aclTensor* y, aclTensor* yScale, bool transposeX1, bool transposeX2, int64_t groupSize, const char* activationType,
    const char* quantMode, const char* roundMode, int64_t scaleAlg, double dstTypeMax, aclOpExecutor* executor)
{
    L0_DFX(
        QuantMatmulActivationQuant, x1, x2, x1Scale, x2Scale, bias, y, yScale, transposeX1, transposeX2,
        groupSize, activationType, roundMode, scaleAlg, dstTypeMax);

    // 运行QuantMatmulActivationQuant算子的InferShape函数，推导输出shape
    auto ret = INFER_SHAPE(
        QuantMatmulActivationQuant, OP_INPUT(x1, x2, x1Scale, x2Scale, bias), OP_OUTPUT(y, yScale),
        OP_ATTR(transposeX1, transposeX2, groupSize, activationType, quantMode, roundMode, scaleAlg, dstTypeMax));

    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "InferShape failed.");
        return {nullptr, nullptr};
    }

    ret = ADD_TO_LAUNCHER_LIST_AICORE(
        QuantMatmulActivationQuant, OP_INPUT(x1, x2, x1Scale, x2Scale, bias), OP_OUTPUT(y, yScale),
        OP_ATTR(transposeX1, transposeX2, groupSize, activationType, roundMode, scaleAlg, dstTypeMax));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ADD_TO_LAUNCHER_LIST_AICORE failed.");
        return {nullptr, nullptr};
    }
    return {y, yScale};
}

} // namespace l0op