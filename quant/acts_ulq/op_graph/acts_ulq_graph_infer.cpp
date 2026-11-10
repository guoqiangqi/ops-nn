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
 * \file acts_ulq_graph_infer.cpp
 * \brief acts_ulq operator graph infer resource
 */
#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;
namespace ops {

static constexpr uint32_t INPUT_DATA_IDX = 0;
static constexpr uint32_t INPUT_CLAMP_MIN_IDX = 1;
static constexpr uint32_t INPUT_CLAMP_MAX_IDX = 2;
static constexpr uint32_t OUTPUT_IDX = 0;
static constexpr uint32_t OUTPUT_CLAMP_MIN_MASK_IDX = 1;
static constexpr uint32_t OUTPUT_CLAMP_MAX_MASK_IDX = 2;
static constexpr uint32_t OUTPUT_X_CLAMPED_LOSS_IDX = 3;

ge::graphStatus InferDataTypeForActsUlq(gert::InferDataTypeContext* context)
{
    const ge::DataType dataDtype = context->GetInputDataType(INPUT_DATA_IDX);
    const ge::DataType clampMinDtype = context->GetInputDataType(INPUT_CLAMP_MIN_IDX);
    const ge::DataType clampMaxDtype = context->GetInputDataType(INPUT_CLAMP_MAX_IDX);
    OP_CHECK_IF(dataDtype == ge::DT_UNDEFINED || clampMinDtype == ge::DT_UNDEFINED ||
                    clampMaxDtype == ge::DT_UNDEFINED || clampMinDtype != dataDtype || clampMaxDtype != dataDtype,
                OP_LOGE(context,
                        "ActsULQ: dtype of clamp_min/clamp_max must be the same as x, but got x[%d], "
                        "clamp_min[%d], clamp_max[%d]",
                        static_cast<int32_t>(dataDtype), static_cast<int32_t>(clampMinDtype),
                        static_cast<int32_t>(clampMaxDtype)),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context->SetOutputDataType(OUTPUT_IDX, dataDtype) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "ActsULQ: set output dtype of y failed"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(context->SetOutputDataType(OUTPUT_X_CLAMPED_LOSS_IDX, dataDtype) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "ActsULQ: set output dtype of x_clamped_loss failed"), return ge::GRAPH_FAILED);
    // 掩码输出 dtype 合法域 = x dtype（缺省/预声明同值）或 bool；预声明的其他值归一化为 x dtype
    const uint32_t maskIdx[2] = {OUTPUT_CLAMP_MIN_MASK_IDX, OUTPUT_CLAMP_MAX_MASK_IDX};
    for (uint32_t i = 0; i < 2; i++) {
        const ge::DataType maskDtype = context->GetOutputDataType(maskIdx[i]);
        if (maskDtype == dataDtype || maskDtype == ge::DT_BOOL) {
            continue;
        }
        OP_CHECK_IF(context->SetOutputDataType(maskIdx[i], dataDtype) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context, "ActsULQ: set output dtype of mask %u failed", i), return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(ActsULQ).InferDataType(InferDataTypeForActsUlq);
} // namespace ops
