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
 * \file gelu_grad_v2_infershape.cpp
 * \brief
 */
#include "op_util.h"
#include "log/log.h"
#include "infershape_broadcast_util.h"
#include "platform/platform_info.h"
#include "register/op_impl_registry.h"

using namespace ge;
using namespace Ops::Base;
namespace ops {

constexpr size_t INPUT_IDX_DY_GRAD = 0;
constexpr size_t INPUT_IDX_X = 1;
constexpr size_t OUTPUT_IDX_Z = 0;

ge::graphStatus CopyShapeInput2OutputWithIdx(gert::InferShapeContext* context, int64_t input_idx, int64_t output_idx)
{
    auto in_shape = context->GetInputShape(input_idx);
    OP_CHECK_NULL_WITH_CONTEXT(context, in_shape);
    auto out_shape = context->GetOutputShape(output_idx);
    OP_CHECK_NULL_WITH_CONTEXT(context, out_shape);
    *out_shape = *in_shape;
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus InferShapeForGeluGradV2(gert::InferShapeContext* context) {
  auto dyGradShape = context->GetInputShape(INPUT_IDX_DY_GRAD);
  OP_CHECK_NULL_WITH_CONTEXT(context, dyGradShape);
  auto xGradShape = context->GetInputShape(INPUT_IDX_X);
  OP_CHECK_NULL_WITH_CONTEXT(context, xGradShape);
  auto outShape = context->GetOutputShape(OUTPUT_IDX_Z);
  OP_CHECK_NULL_WITH_CONTEXT(context, outShape);

  if (Ops::Base::IsUnknownRank(dyGradShape) || Ops::Base::IsUnknownRank(xGradShape)) {
    OP_LOGD(context->GetNodeName(), "Input shape is -2, set output shape to (-2, )");
    return SetUnknownRank(outShape);
  } else if (Ops::Base::IsUnknownShape(dyGradShape) || Ops::Base::IsUnknownShape(xGradShape)) {
    outShape->SetDimNum(xGradShape->GetDimNum());
    for (uint32_t i = 0; i < xGradShape->GetDimNum(); i++) {
      outShape->SetDim(i, -1);
    }
    return ge::GRAPH_SUCCESS;
  } else {
    const int64_t dyShapeSize = dyGradShape->GetShapeSize();
    const int64_t xShapeSize = xGradShape->GetShapeSize();
    if ((dyShapeSize != 1) && (xShapeSize != 1)) {
        OP_CHECK(*dyGradShape != *xGradShape,
        VECTOR_INFER_SHAPE_INNER_ERR_REPORT(
            context->GetNodeName(), ConcatString("input dy_shape ", ops::ToString(*dyGradShape),
                                                " must be same as input x_shape ", ops::ToString(*xGradShape))),
        return ge::GRAPH_FAILED);
    }
    
    CopyShapeInput2OutputWithIdx(context, 1, 0);
  }

  OP_LOGD(context->GetNodeName(), "End to do InferShapeForGeluGradV2");
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(GeluGradV2).InferShape(InferShapeForGeluGradV2);
} // namespace ops
