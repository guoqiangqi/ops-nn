/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "convrot_quant.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/format_utils.h"
#include "aclnn_kernels/common/op_error_check.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(ConvRotQuant);

static op::Shape GetOutPutShape(const aclTensor* x)
{
    op::Shape outputShape;
    size_t dimNum = x->GetViewShape().GetDimNum();
    for (size_t i = 0; i < dimNum - 1; i++) {
        outputShape.AppendDim(x->GetViewShape().GetDim(i));
    }
    return outputShape;
}

std::tuple<aclTensor*, aclTensor*> ConvRotQuant(
    const aclTensor* x, const aclTensor* rot,
    aclOpExecutor* executor)
{
    OP_LOGD("Ly debug", "ConvRotQuant L2");
    // L0_DFX(ConvRotQuant, x, rot, dstType);

    // 获取输入shape信息
    auto xShape = x->GetViewShape();
    auto rotShape = rot->GetViewShape();

    // AllocTensor 只传数据类型和格式，shape 由 INFER_SHAPE 推导
    Format format = Format::FORMAT_ND;
    op::DataType yDtype = op::DataType::DT_INT8;  // 默认INT8

    auto yOut = executor->AllocTensor(yDtype, format, format);
    auto scaleOut = executor->AllocTensor(op::DataType::DT_FLOAT, format, format);

    // 使用 INFER_SHAPE 推导输出 shape
    auto ret = INFER_SHAPE(ConvRotQuant, OP_INPUT(x, rot), OP_OUTPUT(yOut, scaleOut));
    OP_CHECK_INFERSHAPE(ret != ACLNN_SUCCESS, return std::tuple(nullptr, nullptr), "ConvRotQuant InferShape failed.");

    OP_LOGD("Ly debug", "before tiling");
    ret = ADD_TO_LAUNCHER_LIST_AICORE(
        ConvRotQuant, OP_INPUT(x, rot), OP_OUTPUT(yOut, scaleOut));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ConvRotQuant launch kernel failed.");
        return std::tuple<aclTensor*, aclTensor*>(nullptr, nullptr);
    }
    return std::tuple<aclTensor*, aclTensor*>(yOut, scaleOut);
}

} // namespace l0op