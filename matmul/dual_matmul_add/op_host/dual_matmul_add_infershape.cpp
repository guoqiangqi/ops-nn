/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_impl_registry.h"
#include "error_util.h"

namespace {
const size_t kXIdx = 0;
const size_t kWHighIdx = 1;
const size_t kWLowIdx = 2;
const size_t kResultIdx = 0;
const size_t kMinDimNum = 2;
const size_t kIdxM = 0;
const size_t kIdxN = 1;
const size_t kAttrScaleIdx = 0;
const size_t kAttrTransXIdx = 1;
const size_t kAttrTransWIdx = 2;
const size_t kAttrYDtypeIdx = 3;
const int32_t kYDtypeFp32 = 0;
const int32_t kYDtypeBf16 = 1;
} // namespace

namespace Ops::NN::MatMul {
ge::graphStatus InferShapeForDualMatmulAdd(gert::InferShapeContext* context)
{
    auto op_name = context->GetNodeName();
    auto xShape = context->GetInputShape(kXIdx);
    auto wHighShape = context->GetInputShape(kWHighIdx);
    auto wLowShape = context->GetInputShape(kWLowIdx);
    auto resultShape = context->GetOutputShape(kResultIdx);
    auto attrs = context->GetAttrs();

    OP_CHECK_IF(xShape == nullptr || wHighShape == nullptr || wLowShape == nullptr ||
                resultShape == nullptr || attrs == nullptr,
                CUBE_INNER_ERR_REPORT(op_name, "input or output shape or attrs is null"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(xShape->GetDimNum() != kMinDimNum || wHighShape->GetDimNum() != kMinDimNum ||
                wLowShape->GetDimNum() != kMinDimNum,
                CUBE_INNER_ERR_REPORT(op_name, "all inputs must be 2D"), return ge::GRAPH_FAILED);

    bool transX = *(attrs->GetAttrPointer<bool>(kAttrTransXIdx));
    bool transW = *(attrs->GetAttrPointer<bool>(kAttrTransWIdx));

    int64_t M = transX ? xShape->GetDim(1) : xShape->GetDim(0);
    int64_t K = transX ? xShape->GetDim(0) : xShape->GetDim(1);
    int64_t wHighK = transW ? wHighShape->GetDim(1) : wHighShape->GetDim(0);
    int64_t N = transW ? wHighShape->GetDim(0) : wHighShape->GetDim(1);
    int64_t wLowK = transW ? wLowShape->GetDim(1) : wLowShape->GetDim(0);
    int64_t wLowN = transW ? wLowShape->GetDim(0) : wLowShape->GetDim(1);

    OP_CHECK_IF(K != wHighK, CUBE_INNER_ERR_REPORT(op_name, "x K(%ld) must match w_high K(%ld)", K, wHighK),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(K != wLowK, CUBE_INNER_ERR_REPORT(op_name, "x K(%ld) must match w_low K(%ld)", K, wLowK),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(N != wLowN, CUBE_INNER_ERR_REPORT(op_name, "w_high N(%ld) must match w_low N(%ld)", N, wLowN),
                return ge::GRAPH_FAILED);

    resultShape->SetDimNum(kMinDimNum);
    resultShape->SetDim(kIdxM, M);
    resultShape->SetDim(kIdxN, N);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeForDualMatmulAdd(gert::InferDataTypeContext* context)
{
    auto op_name = context->GetNodeName();
    auto attrs = context->GetAttrs();
    OP_CHECK_IF(attrs == nullptr,
                CUBE_INNER_ERR_REPORT(op_name, "attrs is null"), return ge::GRAPH_FAILED);

    int32_t yDtype = kYDtypeFp32;
    auto yDtypePtr = attrs->GetAttrPointer<int32_t>(kAttrYDtypeIdx);
    if (yDtypePtr != nullptr) {
        yDtype = *yDtypePtr;
    }

    ge::DataType outDtype = ge::DT_FLOAT;
    if (yDtype == kYDtypeBf16) {
        outDtype = ge::DT_BF16;
    }

    context->SetOutputDataType(kResultIdx, outDtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(DualMatmulAdd).InferShape(InferShapeForDualMatmulAdd).InferDataType(InferDataTypeForDualMatmulAdd);
} // namespace Ops::NN::MatMul
