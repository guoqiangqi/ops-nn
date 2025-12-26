/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mse_loss_grad_infer.cc
 * \brief mse_loss_grad_infer
 */

#include "register/op_impl_registry.h"
#include "infershape_broadcast_util.h"
#include "log/log.h"

using namespace ge;
using namespace Ops::Base;

namespace ops {

void SetUnknownRank(gert::Shape &shape)
{
    shape.SetDimNum(0);
    shape.AppendDim(UNKNOWN_RANK_DIM_VALUE);
}

/*
 * @brief: check whether the output shape is unknown rank
 * @param [out] shape: the output shape ptr
 * @return ge::graphStatus
 */
bool IsUnknownRank(const gert::Shape &shape)
{
    return shape.GetDimNum() == 1 && shape.GetDim(0) == UNKNOWN_RANK_DIM_VALUE;
}

bool IsUnknownShape(const gert::Shape &shape)
{
    size_t dimNum = shape.GetDimNum();
    for (size_t i = 0; i < dimNum; i++) {
        if (shape.GetDim(i) == UNKNOWN_DIM_VALUE) {
            return true;
        }
    }
    return false;
}

static bool BroadcastDim(int64_t& dim1, const int64_t dim2)
{
    /* column is dim1, row is dim2, matrix value is broadcast(dim1, dim2)
    dim -1  0  1  d2
    -1  -1  0 -1  d2
    0    0  0  0  E
    1   -1  0  1  d2
    d1  d1  E  d1 E
    */

    // no need to broadcast
    if (dim1 == dim2) {
        return true;
    }

    if ((dim1 != 1) && (dim2 != 1)) {
        // dynamic shape infershape
        if ((dim1 == -1) || (dim2 == -1)) {
            dim1 = (dim1 == -1) ? dim2 : dim1;
            return true;
        }

        OP_LOGE("BroadcastDim", "%ld and %ld cannot broadcast!", dim1, dim2);
        return false;
    }

    // static shape infershape
    dim1 = (dim1 == 1) ? dim2 : dim1;

    return true;
}

/*
 * @brief: broadcast new shape to output shape
 * @param [in] shape: const gert::Shape*, new shape to broadcast
 * @param [in/out] shapeOutput: gert::Shape*, output shape
 * @return succeed or not
 */
static bool BroadcastShapeToOutShape(const gert::Shape* shape, gert::Shape* shapeOutput)
{
    OP_LOGD(
        "BroadcastShapeToOutShape", "start broadcast %s to %s!", ToString(*shape).c_str(),
        ToString(*shapeOutput).c_str());

    if (IsUnknownRank(*shape) || IsUnknownRank(*shapeOutput)) {
        OP_LOGD("BroadcastShapeToOutShape", "the input shape is [-2], set output shape is [-2]!");
        SetUnknownRank(*shapeOutput);
        return true;
    }

    size_t shapeLen = shape->GetDimNum();
    size_t shapeYLen = shapeOutput->GetDimNum();
    if (shapeLen > shapeYLen) {
        shapeOutput->SetDimNum(shapeLen);
        size_t lenSub = shapeLen - shapeYLen;
        for (size_t i = shapeYLen; i > 0; i--) {
            int64_t dim1 = shape->GetDim(lenSub + i - 1);
            int64_t dim2 = shapeOutput->GetDim(i - 1);
            OP_CHECK_IF(
                !BroadcastDim(dim1, dim2),
                OP_LOGE("BroadcastShapeToOutShape", "%ld and %ld cannot broadcast!", dim1, dim2), return false);
            shapeOutput->SetDim(lenSub + i - 1, dim1);
        }
        for (size_t i = 0; i < lenSub; i++) {
            shapeOutput->SetDim(i, shape->GetDim(i));
        }
    } else {
        auto lenSub = shapeYLen - shapeLen;
        for (size_t i = 0; i < shapeLen; i++) {
            int64_t dim1 = shapeOutput->GetDim(lenSub + i);
            int64_t dim2 = shape->GetDim(i);
            OP_CHECK_IF(
                !BroadcastDim(dim1, dim2),
                OP_LOGE("BroadcastShapeToOutShape", "%ld and %ld cannot broadcast!", dim1, dim2), return false);
            shapeOutput->SetDim(lenSub + i, dim1);
        }
    }
    return true;
}


static bool BroadcastShape(const std::vector<const gert::Shape*>& inShapes, gert::Shape* outShape)
{
    size_t size = inShapes.size();
    OP_CHECK_IF(size == 0, OP_LOGE("BroadcastShape", "inShapes is empty!"), return false);
    *outShape = *inShapes[0];

    for (size_t i = 1UL; i < size; i++) {
        OP_CHECK_IF(
            !BroadcastShapeToOutShape(inShapes[i], outShape),
            OP_LOGE(
                "BroadcastShape", "intput shapes %s cannot broadcast!", ToString(inShapes).c_str()),
            return false);
    }

    return true;
}

ge::graphStatus Infershape4MseLossGrad(gert::InferShapeContext* context) {
    const size_t inputCount = 3;
    std::vector<const gert::Shape*> to_broadcast_shapes(inputCount);
    for (size_t i = 0; i < inputCount; i++) {
        auto in_shape = context->GetInputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, in_shape);
        to_broadcast_shapes[i] = in_shape;
    }
    auto out_shape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, out_shape);

    OP_CHECK_IF(!BroadcastShape(to_broadcast_shapes, out_shape),
        OP_LOGE(context->GetNodeName(), "BroadcastShape failed!"), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType4MseLossGrad(gert::InferDataTypeContext* context) {
    OP_LOGD(context->GetNodeName(), "InferDataType4MseLossGrad enter");
    auto input_x_dtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, input_x_dtype);
    OP_LOGD(context->GetNodeName(), "InferDataType4MseLossGrad end");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MseLossGrad).InferShape(Infershape4MseLossGrad).InferDataType(InferDataType4MseLossGrad);
} // namespace ops