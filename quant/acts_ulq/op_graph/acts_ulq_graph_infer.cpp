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
 * \brief ActsULQ InferDataType: mask 声明一致性校验与输出 dtype 推导
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "op_common/log/log.h"

#include <string>

using namespace ge;

namespace ops {
namespace {
constexpr size_t kInputX = 0;
constexpr size_t kInputClampMin = 1;
constexpr size_t kInputClampMax = 2;
constexpr size_t kOutputY = 0;
constexpr size_t kOutputClampMinMask = 1;
constexpr size_t kOutputClampMaxMask = 2;
constexpr size_t kOutputLoss = 3;
} // namespace

// mask 声明一致性校验：两 mask 声明 dtype 不一致时报错并拒绝。
static ge::graphStatus Verify4ActsULQ(gert::InferDataTypeContext* context)
{
    const ge::DataType clampMinMaskType = context->GetOutputDataType(kOutputClampMinMask);
    const ge::DataType clampMaxMaskType = context->GetOutputDataType(kOutputClampMaxMask);
    OP_CHECK_IF(clampMinMaskType != clampMaxMaskType,
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                    context->GetNodeName(), "clamp_min_mask and clamp_max_mask",
                    (Ops::Base::ToString(clampMinMaskType) + " and " + Ops::Base::ToString(clampMaxMaskType)).c_str(),
                    "the mask dtypes must be equal; each mask must be BOOL, FLOAT16 or FLOAT"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 输出 dtype 推导：y / x_clamped_loss = dtype(x)；mask 未声明取 dtype(x)，已声明直传。
static ge::graphStatus InferDataType4ActsULQ(gert::InferDataTypeContext* context)
{
    if (Verify4ActsULQ(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType xDtype = context->GetInputDataType(kInputX);
    context->SetOutputDataType(kOutputY, xDtype);
    context->SetOutputDataType(kOutputLoss, xDtype);

    // 两 mask 同形态：未声明（UNDEFINED）按规范形态 x.dtype 推导，已声明直传
    const ge::DataType maskDeclared = context->GetOutputDataType(kOutputClampMinMask);
    const ge::DataType maskDtype = (maskDeclared == ge::DT_UNDEFINED) ? xDtype : maskDeclared;
    context->SetOutputDataType(kOutputClampMinMask, maskDtype);
    context->SetOutputDataType(kOutputClampMaxMask, maskDtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(ActsULQ).InferDataType(InferDataType4ActsULQ);

} // namespace ops
