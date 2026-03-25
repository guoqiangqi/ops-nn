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
 * \file rms_norm_dynamic_mx_quant.cpp
 * \brief
 */
#include "rms_norm_dynamic_mx_quant.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/common_types.h"
#include "opdev/platform.h"
#include "aclnn_kernels/cast.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(RmsNormDynamicMxQuant); // 完成算子原型的关联
static constexpr size_t DIGIT_TWO = 2;
static constexpr size_t BLOCK_SIZE = 32;

// 获取mxScaleOut的shape
static Shape GetMxOutPutShape(const aclTensor* x)
{
    Shape mxscaleShape = x->GetViewShape();
    size_t xDimNum = x->GetViewShape().GetDimNum();
    size_t xLastDimIdx = xDimNum - 1;
    size_t xLastDim = x->GetViewShape().GetDim(xLastDimIdx);
    size_t xLastDimAligned = (xLastDim + BLOCK_SIZE - 1) / BLOCK_SIZE;
    mxscaleShape.SetDim(xLastDimIdx, (xLastDimAligned + DIGIT_TWO - 1) / DIGIT_TWO);
    mxscaleShape.AppendDim(DIGIT_TWO);
    return mxscaleShape;
}

const std::array<aclTensor*, RMS_NORM_DYNAMIC_MX_QUANT_OUT_NUM> RmsNormDynamicMxQuant(
    const aclTensor* x, const aclTensor* gamma, const aclTensor* beta, double epsilon, int64_t scaleAlg,
    char* roundMode, int64_t dstType, bool outputRstd, int64_t yType, aclOpExecutor* executor)
{
    // 调用接口，将算子执行任务加到执行器executor中
    L0_DFX(RmsNormDynamicMxQuant, x, gamma, beta, epsilon, scaleAlg, roundMode, dstType, outputRstd);
    Shape dummyShape({0});
    if(outputRstd) {
        Shape rstdShape;
        size_t xDimNum = x->GetViewShape().GetDimNum();
        size_t gammaDimNum = gamma->GetViewShape().GetDimNum();
        for (uint32_t i = 0; i < xDimNum - gammaDimNum; ++i) {
            rstdShape.AppendDim(x->GetViewShape().GetDim(i));
        }
        for (uint32_t i = 0; i < gammaDimNum; ++i) {
            rstdShape.AppendDim(1);
        }
        dummyShape = rstdShape;
    }

    auto yOut = executor->AllocTensor(x->GetViewShape(), op::DataType(yType), x->GetViewFormat());
    Shape mxscaleShape = GetMxOutPutShape(x);
    auto mxscaleOut = executor->AllocTensor(mxscaleShape, DataType::DT_FLOAT8_E8M0);
    auto rstdOut = executor->AllocTensor(dummyShape, DataType::DT_FLOAT, x->GetViewFormat());

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        RmsNormDynamicMxQuant, OP_INPUT(x, gamma, beta), OP_OUTPUT(yOut, mxscaleOut, rstdOut),
        OP_ATTR(static_cast<float>(epsilon), scaleAlg, roundMode, dstType, outputRstd));
    if (ret != ACL_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "RmsNormDynamicMxQuant ADD_TO_LAUNCHER_LIST_AICORE failed.");
        return {nullptr, nullptr, nullptr, nullptr};
    }
    return {yOut, mxscaleOut, rstdOut};
}

} // namespace l0op