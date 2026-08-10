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
 * \file inplace_add_layer_norm.cpp
 * \brief
 */
#include "inplace_add_layer_norm.h"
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

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(InplaceAddLayerNorm);

const std::array<aclTensor*, INPLACE_ADD_LAYER_NORM_OUT_NUM> InplaceAddLayerNorm(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma, const aclTensor* beta,
    const aclTensor* biasOptional, double epsilon, bool additionalOutput, aclOpExecutor* executor)
{
    L0_DFX(InplaceAddLayerNorm, x1, x2, gamma, beta, epsilon, additionalOutput);

    // mean/rstd 的 shape：合轴前的外维(x1 维数 - gamma 维数)保留，归一化维置 1
    Shape meanShape;
    size_t x1DimNum = x1->GetViewShape().GetDimNum();
    size_t gammaDimNum = gamma->GetViewShape().GetDimNum();
    for (uint32_t i = 0; i < x1DimNum - gammaDimNum; i++) {
        meanShape.AppendDim(x1->GetViewShape().GetDim(i));
    }
    for (uint32_t i = 0; i < gammaDimNum; i++) {
        meanShape.AppendDim(1);
    }

    // y/x 复用 x1 的 shape/dtype/format；mean/rstd 恒 fp32
    auto yOut = executor->AllocTensor(x1->GetViewShape(), x1->GetDataType(), x1->GetViewFormat());
    auto meanOut = executor->AllocTensor(meanShape, DataType::DT_FLOAT, x1->GetViewFormat());
    auto rstdOut = executor->AllocTensor(meanShape, DataType::DT_FLOAT, x1->GetViewFormat());
    auto xOut = executor->AllocTensor(x1->GetViewShape(), x1->GetDataType(), x1->GetViewFormat());

    // 算子输出顺序与 def 一致：x1(=y)、mean、rstd、x2(=x)
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(InplaceAddLayerNorm, OP_INPUT(x1, x2, gamma, beta, biasOptional),
                                           OP_OUTPUT(yOut, meanOut, rstdOut, xOut),
                                           OP_ATTR(static_cast<float>(epsilon), additionalOutput));
    if (ret != ACL_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "InplaceAddLayerNorm ADD_TO_LAUNCHER_LIST_AICORE failed.");
        return {nullptr, nullptr, nullptr, nullptr};
    }
    return {yOut, meanOut, rstdOut, xOut};
}
} // namespace l0op
