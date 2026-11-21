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
static constexpr uint32_t OUTPUT_IDX = 0;
static constexpr uint32_t OUTPUT_CLAMP_MIN_MASK_IDX = 1;
static constexpr uint32_t OUTPUT_CLAMP_MAX_MASK_IDX = 2;
static constexpr uint32_t OUTPUT_X_CLAMPED_LOSS_IDX = 3;

static ge::graphStatus InferDataTypeForActsUlq(gert::InferDataTypeContext* context)
{
    // 纯推导（2026-11-20 用户裁决，inferdtype 按惯例做薄）：本层不做业务校验——
    // x/clamp_min/clamp_max 三 dtype 一致性由 tiling 层 CheckClampDtypeMatch 拦截
    // （双层重复，AU-P18 已覆盖）；两 mask dtype 一致性由派发层 binList 匹配拒绝
    // （混合预声明组合无注册 binary 自然拒）
    const ge::DataType dataDtype = context->GetInputDataType(INPUT_DATA_IDX);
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
