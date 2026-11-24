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
 * \file ascend_dequant_infershape.cpp
 * \brief AscendDequant shape / dtype / shape-range inference.
 *
 *   Format 说明：本算子不再注册 InferFormat，deq_scale 固定 NCHW 的设置与老版
 *   canndev AscendDequantInferShape 一致，保留在 InferShape 内完成；x/y 的格式
 *   跟随由 op_def 注册的静态格式组合决定（ascend_dequant_def.cpp 中 x/y 并行注册
 *   NHWC/NCHW/NCDHW/NDHWC/ND）。rank(x)==5 的 3D 场景按相邻 Conv3D 对齐格式的
 *   邻居信息推断（SetQuant3DFormat）依赖图邻居访问，V2 InferShapeContext 不暴露
 *   该能力，此项不做。
 */

#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_shape_range_context.h"
#include "exe_graph/runtime/runtime_attrs.h"
#include "graph/types.h"
#include "op_common/log/log.h"
#include "register/op_impl_registry.h"

namespace ops {

namespace {

constexpr size_t INPUT_X_IDX = 0;
constexpr size_t DEQ_SCALE_IDX = 1;
constexpr size_t OUTPUT_Y_IDX = 0;
constexpr size_t ATTR_DTYPE_IDX = 2;

} // namespace

// ---------------------------------------------------------------------------
// InferShape4AscendDequant(context) — y.shape 直接透传 x.shape（与老版本一致）
//   图模式不做 dtype / rank / 广播 / 已声明 y 的拦截，这些约束由 tiling 在真实
//   shape 上校验。
//   与老版 canndev AscendDequantInferShape 一致，将 deq_scale 的格式固定为 NCHW
//   （V2 InferShapeContext 只暴露只读 Tensor 指针，此处 const_cast 后写入）。
// ---------------------------------------------------------------------------
static ge::graphStatus InferShape4AscendDequant(gert::InferShapeContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("AscendDequant", "%s is nullptr!", "context"), return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "Enter shape infer. ");

    const gert::Shape* xShape = context->GetInputShape(INPUT_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    gert::Shape* yShape = context->GetOutputShape(OUTPUT_Y_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    *yShape = *xShape;

    gert::Tensor* scaleTensor = const_cast<gert::Tensor*>(context->GetInputTensor(DEQ_SCALE_IDX));
    OP_CHECK_NULL_WITH_CONTEXT(context, scaleTensor);
    scaleTensor->SetOriginFormat(ge::FORMAT_NCHW);
    scaleTensor->SetStorageFormat(ge::FORMAT_NCHW);
    OP_LOGD(context->GetNodeName(), "Set deq_scale format to NCHW.");

    OP_LOGD(context->GetNodeName(), "Leave shape infer. ");
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// InferDataTypeForAscendDequant(context) — y dtype follows attr `dtype`
//   0 -> float32 (proto default), 1 -> float16.
//
//   The output dtype is unknown at this point, so only the attribute value range
//   is validated.
// ---------------------------------------------------------------------------
static ge::graphStatus InferDataTypeForAscendDequant(gert::InferDataTypeContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("AscendDequant", "%s is nullptr!", "context"), return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "Enter dtype infer. ");

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const int64_t* dtypePtr = (attrs == nullptr) ? nullptr : attrs->GetInt(ATTR_DTYPE_IDX);
    if (dtypePtr != nullptr) {
        // 老版：op.GetAttr("dtype", type) 成功即按属性设置，无值域校验
        context->SetOutputDataType(OUTPUT_Y_IDX, static_cast<ge::DataType>(*dtypePtr));
        OP_LOGD(context->GetNodeName(), "Infer output dtype[%d] by attr.", static_cast<int32_t>(*dtypePtr));
    } else {
        // 老版：属性缺失时保留 OneInOneOutDynamicInfer 写入的输入 dtype
        context->SetOutputDataType(OUTPUT_Y_IDX, context->GetInputDataType(INPUT_X_IDX));
        OP_LOGD(context->GetNodeName(), "Attr dtype missing, follow input dtype.");
    }
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// InferShapeRangeForAscendDequant(context) — 复刻老版 OneInOneOutDynamicInfer 对动态
//   shape 的处理：y 的 shape range 直接取自 x（老版还会 MakeUpShapeRange 补全，缺省区间
//   即 shape 本身，拷贝上下界等价）。
// ---------------------------------------------------------------------------
static ge::graphStatus InferShapeRangeForAscendDequant(gert::InferShapeRangeContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("AscendDequant", "%s is nullptr!", "context"), return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "Enter shape-range infer. ");

    const gert::Range<gert::Shape>* xRange = context->GetInputShapeRange(INPUT_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xRange);
    gert::Range<gert::Shape>* yRange = context->GetOutputShapeRange(OUTPUT_Y_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yRange);
    *yRange->GetMin() = *xRange->GetMin();
    *yRange->GetMax() = *xRange->GetMax();
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AscendDequant)
    .InferShape(InferShape4AscendDequant)
    .InferShapeRange(InferShapeRangeForAscendDequant)
    .InferDataType(InferDataTypeForAscendDequant);
} // namespace ops
