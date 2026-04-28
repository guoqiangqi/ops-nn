/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/**
 * \file multilabel_margin_loss_infershape.cpp
 * \brief MultilabelMarginLoss shape & dtype inference.
 *
 * out:
 *   reduction='none' && self has 2D shape [N, C]: out = [N]
 *   otherwise:                                    out = scalar (dim=0)
 * is_target: same shape as target
 *
 * out dtype: matches self dtype
 * is_target dtype: int32 (always)
 */

#include <cstring>
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

constexpr int64_t REDUCTION_NONE_NUM = 0;

static ge::graphStatus InferShape4MultilabelMarginLoss(gert::InferShapeContext* context)
{
    const gert::Shape* selfShape = context->GetInputShape(0);
    const gert::Shape* targetShape = context->GetInputShape(1);
    if (selfShape == nullptr || targetShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape* outShape = context->GetOutputShape(0);
    gert::Shape* isTargetShape = context->GetOutputShape(1);
    if (outShape == nullptr || isTargetShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    int64_t reduction = 1;
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const char* reductionStr = attrs->GetStr(0);
        if (reductionStr != nullptr) {
            if (strcmp(reductionStr, "none") == 0) {
                reduction = 0;
            } else if (strcmp(reductionStr, "sum") == 0) {
                reduction = 2;
            } else {
                reduction = 1;
            }
        } else {
            const int64_t* reductionInt = attrs->GetAttrPointer<int64_t>(0);
            if (reductionInt != nullptr) {
                reduction = *reductionInt;
            }
        }
    }

    size_t selfDimNum = selfShape->GetDimNum();
    if (reduction == REDUCTION_NONE_NUM && selfDimNum == 2) {
        outShape->SetDimNum(1);
        outShape->SetDim(0, selfShape->GetDim(0));
    } else {
        *outShape = gert::Shape();
    }

    *isTargetShape = *targetShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4MultilabelMarginLoss(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    context->SetOutputDataType(1, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MultilabelMarginLossV2)
    .InferShape(InferShape4MultilabelMarginLoss)
    .InferDataType(InferDataType4MultilabelMarginLoss);

} // namespace ops
