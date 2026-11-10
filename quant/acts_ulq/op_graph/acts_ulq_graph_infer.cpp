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
 * \brief ActsULQ graph-mode InferDataType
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

static ge::graphStatus InferDataTypeForActsULQ(gert::InferDataTypeContext* context)
{
    // y / x_clamped_loss = dtype(x)；mask 输出双形态（x.dtype 或 DT_BOOL，两 mask 同形态），
    // 未声明时按规范形态（x.dtype）推导。
    const ge::DataType xDtype = context->GetInputDataType(kInputX);
    OP_CHECK_IF(xDtype != ge::DT_FLOAT16 && xDtype != ge::DT_FLOAT,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "x", Ops::Base::ToString(xDtype).c_str(),
                                                      "dtype(x) must be float16/float32"),
                return ge::GRAPH_FAILED);
    const size_t clampInputs[] = {kInputClampMin, kInputClampMax};
    const char* clampNames[] = {"clamp_min", "clamp_max"};
    for (size_t i = 0; i < 2; i++) {
        const ge::DataType clampDtype = context->GetInputDataType(clampInputs[i]);
        OP_CHECK_IF(clampDtype != xDtype,
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        context->GetNodeName(), (std::string(clampNames[i]) + " and x").c_str(),
                        (Ops::Base::ToString(clampDtype) + " and " + Ops::Base::ToString(xDtype)).c_str(),
                        ("dtype(" + std::string(clampNames[i]) + ") must equal dtype(x)").c_str()),
                    return ge::GRAPH_FAILED);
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
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        context->GetNodeName(), "clamp_min_mask and clamp_max_mask",
                        (Ops::Base::ToString(maskDeclaredMin) + " and " + Ops::Base::ToString(maskDeclaredMax)).c_str(),
                        "clamp_min_mask/clamp_max_mask dtype must be consistent"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(maskDeclaredMin != ge::DT_BOOL && maskDeclaredMin != xDtype,
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        context->GetNodeName(), "clamp_min_mask and x",
                        (Ops::Base::ToString(maskDeclaredMin) + " and " + Ops::Base::ToString(xDtype)).c_str(),
                        "mask output dtype must be x dtype or DT_BOOL"),
                    return ge::GRAPH_FAILED);
        context->SetOutputDataType(kOutputClampMinMask, maskDeclaredMin);
        context->SetOutputDataType(kOutputClampMaxMask, maskDeclaredMin);
    }
    OP_LOGI(context->GetNodeName(), "ActsULQ InferDataType: x dtype=%d.", static_cast<int>(xDtype));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(ActsULQ).InferDataType(InferDataTypeForActsULQ);

} // namespace ops
