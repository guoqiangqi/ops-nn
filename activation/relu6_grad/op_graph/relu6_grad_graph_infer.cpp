/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <vector>

#include "graph/operator_reg.h"
#include "log/log.h"
#include "op_host/infershape_broadcast_util.h"

namespace ge {
namespace {
bool ToRuntimeShape(const Shape& shape, gert::Shape& runtimeShape)
{
    const auto dims = shape.GetDims();
    if (dims.size() > gert::Shape::kMaxDimNum) {
        return false;
    }
    runtimeShape.SetDimNum(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
        runtimeShape.SetDim(i, dims[i]);
    }
    return true;
}
} // namespace

IMPLEMT_COMMON_INFERFUNC(Relu6GradGraphInferShape)
{
    const auto gradients = op.GetInputDescByName("gradients");
    const auto features = op.GetInputDescByName("features");
    gert::Shape gradientsShape;
    gert::Shape featuresShape;
    gert::Shape outputShape;
    if (!ToRuntimeShape(gradients.GetShape(), gradientsShape) || !ToRuntimeShape(features.GetShape(), featuresShape)) {
        OP_LOGE(op.GetName().c_str(), "Input rank exceeds runtime shape capacity.");
        return GRAPH_FAILED;
    }
    if (!Ops::Base::BroadcastShape(&gradientsShape, &featuresShape, &outputShape)) {
        OP_LOGE(op.GetName().c_str(), "gradients and features cannot broadcast.");
        return GRAPH_FAILED;
    }
    std::vector<int64_t> outputDims(outputShape.GetDimNum());
    for (size_t i = 0; i < outputDims.size(); ++i) {
        outputDims[i] = outputShape.GetDim(i);
    }
    auto backprops = op.GetOutputDescByName("backprops");
    backprops.SetShape(Shape(outputDims));
    backprops.SetOriginShape(Shape(outputDims));
    backprops.SetDataType(gradients.GetDataType());
    return op.UpdateOutputDesc("backprops", backprops);
}

// GE static graphs use the legacy registry; keep its broadcast contract aligned
// with the runtime2.0 InferShape4Broadcast registration in op_host.
COMMON_INFER_FUNC_REG(Relu6Grad, Relu6GradGraphInferShape);
} // namespace ge
