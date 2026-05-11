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
 * technically reviewed for functional accuracy and security.
 */

#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {
static ge::graphStatus InferShapeINTrainingUpdateGradGammaBeta(gert::InferShapeContext* context)
{
    const gert::Shape* resGammaShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, resGammaShape);
    gert::Shape* pdGammaShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, pdGammaShape);
    gert::Shape* pdBetaShape = context->GetOutputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, pdBetaShape);

    const size_t dimNum = resGammaShape->GetDimNum();
    OP_CHECK_IF(dimNum < 2, OP_LOGE(context, "INTrainingUpdateGradGammaBeta requires input rank >= 2"),
        return GRAPH_FAILED);

    *pdGammaShape = *resGammaShape;
    pdGammaShape->SetDim(0, 1);
    *pdBetaShape = *pdGammaShape;
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(INTrainingUpdateGradGammaBeta).InferShape(InferShapeINTrainingUpdateGradGammaBeta);
}  // namespace ops
