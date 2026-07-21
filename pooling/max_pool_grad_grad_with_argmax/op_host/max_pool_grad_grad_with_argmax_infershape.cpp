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
 * \file max_pool_grad_grad_with_argmax_infershape.cpp
 * \brief InferShape and InferDataType implementation for
 *        MaxPoolGradGradWithArgmax.
 *
 * Output shape:
 *   y.shape = argmax.shape
 *
 * Output dtype:
 *   y.dtype = x.dtype
 */

#include "exe_graph/runtime/infer_shape_context.h"
#include "graph/utils/type_utils.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "util/shape_util.h"

using namespace ge;

namespace ops {
namespace {
constexpr size_t INDEX_X = 0;
constexpr size_t INDEX_GRAD = 1;
constexpr size_t INDEX_ARGMAX = 2;
constexpr size_t INDEX_OUTPUT = 0;
} // namespace

static ge::graphStatus InferShapeForMaxPoolGradGradWithArgmax(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const char* opName = "MaxPoolGradGradWithArgmax";

    OP_LOGD(context->GetNodeName(),
            "runtime2.0 MaxPoolGradGradWithArgmax infershape running.");

    const gert::Shape* xShape = context->GetInputShape(INDEX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    const gert::Shape* gradShape = context->GetInputShape(INDEX_GRAD);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradShape);

    const gert::Shape* argmaxShape = context->GetInputShape(INDEX_ARGMAX);
    OP_CHECK_NULL_WITH_CONTEXT(context, argmaxShape);

    gert::Shape* yShape = context->GetOutputShape(INDEX_OUTPUT);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    /*
     * MaxPoolGradGradWithArgmax 的输出 shape 只由 argmax 决定：
     *
     * x       : [N, H, W, C]
     * grad    : [N, H, W, C]
     * argmax  : [N, Ho, Wo, C]
     * y       : [N, Ho, Wo, C]
     *
     * 因此，即使 x 或 grad 中存在动态维，只要 argmax shape 已知，
     * 输出 shape 就可以直接由 argmax 推导。
     */

    // argmax 为 unknown rank 时，输出同样为 unknown rank。
    if (Ops::Base::IsUnknownRank(*argmaxShape)) {
        Ops::Base::SetUnknownRank(*yShape);
        OP_LOGD(context->GetNodeName(),
                "MaxPoolGradGradWithArgmax argmax rank is unknown, "
                "set output to unknown rank.");
        return ge::GRAPH_SUCCESS;
    }

    /*
     * 直接复制 argmax shape，包括其中的动态维。
     *
     * 例如：
     *   argmax = [1, -1, -1, 8]
     *   output = [1, -1, -1, 8]
     *
     * 不要把输出设置为 [-1, -1, -1, -1]，否则会丢失已经确定的
     * batch 和 channel 维度，可能影响动态编译时的 shape/range 推导
     * 以及输出内存计算。
     */
    *yShape = *argmaxShape;

    if (Ops::Base::IsUnknownShape(*argmaxShape)) {
        OP_LOGD(context->GetNodeName(),
                "MaxPoolGradGradWithArgmax handles dynamic argmax shape, "
                "output shape = argmax shape: %s.",
                Ops::Base::ToString(*yShape).c_str());
        return ge::GRAPH_SUCCESS;
    }

    OP_LOGD(context->GetNodeName(),
            "runtime2.0 MaxPoolGradGradWithArgmax infershape success, "
            "output shape = %s.",
            Ops::Base::ToString(*yShape).c_str());

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForMaxPoolGradGradWithArgmax(
    gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const ge::DataType xDtype = context->GetInputDataType(INDEX_X);

    if (xDtype != ge::DT_FLOAT &&
        xDtype != ge::DT_FLOAT16 &&
        xDtype != ge::DT_BF16) {
        OP_LOGE_FOR_INVALID_DTYPE(
            context->GetNodeName(),
            "x data type",
            ge::TypeUtils::DataTypeToSerialString(xDtype).c_str(),
            "float, float16, bfloat16");
        return ge::GRAPH_FAILED;
    }

    context->SetOutputDataType(INDEX_OUTPUT, xDtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MaxPoolGradGradWithArgmax)
    .InferShape(InferShapeForMaxPoolGradGradWithArgmax)
    .InferDataType(InferDataTypeForMaxPoolGradGradWithArgmax);

} // namespace ops
