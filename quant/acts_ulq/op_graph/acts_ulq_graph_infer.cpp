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
 * \brief ActsUlq graph-mode InferDataType (design/InferShapeDtype.md 契约)
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "op_common/log/log.h"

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

static ge::graphStatus InferDataTypeForActsUlq(gert::InferDataTypeContext* context)
{
    // y / x_clamped_loss = dtype(x)；mask 输出双形态（x.dtype 或 DT_BOOL，两 mask 同形态），
    // 未声明时按规范形态（x.dtype）推导。
    const ge::DataType xDtype = context->GetInputDataType(kInputX);
    OP_CHECK_IF(xDtype != ge::DT_FLOAT16 && xDtype != ge::DT_FLOAT,
                OP_LOGE(context, "ActsULQ: dtype(x) must be float16/float32"), return ge::GRAPH_FAILED);
    const size_t clampInputs[] = {kInputClampMin, kInputClampMax};
    const char* clampNames[] = {"clamp_min", "clamp_max"};
    for (size_t i = 0; i < 2; i++) {
        OP_CHECK_IF(context->GetInputDataType(clampInputs[i]) != xDtype,
                    OP_LOGE(context, "ActsULQ: dtype(%s) must equal dtype(x)", clampNames[i]), return ge::GRAPH_FAILED);
    }

    context->SetOutputDataType(kOutputY, xDtype);
    context->SetOutputDataType(kOutputLoss, xDtype);

    const ge::DataType maskDeclaredMin = context->GetOutputDataType(kOutputClampMinMask);
    const ge::DataType maskDeclaredMax = context->GetOutputDataType(kOutputClampMaxMask);
    if (maskDeclaredMin == ge::DT_UNDEFINED) {
        context->SetOutputDataType(kOutputClampMinMask, xDtype);
        context->SetOutputDataType(kOutputClampMaxMask, xDtype);
    } else {
        OP_CHECK_IF(maskDeclaredMin != maskDeclaredMax,
                    OP_LOGE(context, "ActsULQ: clamp_min_mask/clamp_max_mask dtype must be consistent"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(maskDeclaredMin != ge::DT_BOOL && maskDeclaredMin != xDtype,
                    OP_LOGE(context, "ActsULQ: mask output dtype must be %d or DT_BOOL", static_cast<int>(xDtype)),
                    return ge::GRAPH_FAILED);
        context->SetOutputDataType(kOutputClampMinMask, maskDeclaredMin);
        context->SetOutputDataType(kOutputClampMaxMask, maskDeclaredMin);
    }
    OP_LOGI(context->GetNodeName(), "ActsULQ InferDataType: x dtype=%d.", static_cast<int>(xDtype));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(ActsUlq).InferDataType(InferDataTypeForActsUlq);

} // namespace ops
