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
 * \file dua_quantize_add_layer_norm_infershape.cpp
 * \brief InferShape and InferDataType registration
 */
#include "register/op_impl_registry.h"
#include "op_common/log/log.h"

using namespace ge;

namespace ops {

// 输入序：x1(0) x2(1) gamma(2) beta(3) bias(4) scales1(5) scales2(6) zero_points1(7) zero_points2(8)
// 输出序：y1(0) y2(1) x(2)
static constexpr size_t kInX1 = 0;
static constexpr size_t kOutY1 = 0;
static constexpr size_t kOutY2 = 1;
static constexpr size_t kOutX = 2;

static ge::graphStatus InferShapeDuaQuantizeAddLayerNorm(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeDuaQuantizeAddLayerNorm");

    const gert::Shape* x1Shape = context->GetInputShape(kInX1);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Shape);
    // 三输出 shape 全部 = x1.shape（y1.shape = y2.shape = x.shape = x1.shape）
    // 注：底座此处 y2 取 x2.shape；x1.shape == x2.shape 由算子校验保证，故合法输入下二者等价，
    //     本实现统一取 x1.shape。
    gert::Shape* y1Shape = context->GetOutputShape(kOutY1);
    gert::Shape* y2Shape = context->GetOutputShape(kOutY2);
    gert::Shape* xShape = context->GetOutputShape(kOutX);
    OP_CHECK_NULL_WITH_CONTEXT(context, y1Shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, y2Shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    *y1Shape = *x1Shape;
    *y2Shape = *x1Shape;
    *xShape = *x1Shape;

    OP_LOGD(context->GetNodeName(), "End to do InferShapeDuaQuantizeAddLayerNorm");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeDuaQuantizeAddLayerNorm(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeDuaQuantizeAddLayerNorm");

    // y1/y2 固定 INT8（不受 dtype 属性影响——该属性当前未生效）；x 随 x1 dtype
    const ge::DataType x1Dtype = context->GetInputDataType(kInX1);
    context->SetOutputDataType(kOutY1, ge::DT_INT8);
    context->SetOutputDataType(kOutY2, ge::DT_INT8);
    context->SetOutputDataType(kOutX, x1Dtype);

    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeDuaQuantizeAddLayerNorm");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(DuaQuantizeAddLayerNorm)
    .InferShape(InferShapeDuaQuantizeAddLayerNorm)
    .InferDataType(InferDataTypeDuaQuantizeAddLayerNorm);

} // namespace ops
