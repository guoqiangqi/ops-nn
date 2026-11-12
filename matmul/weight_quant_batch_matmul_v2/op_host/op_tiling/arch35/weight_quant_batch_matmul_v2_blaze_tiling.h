/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include "../../weight_quant_batch_matmul_v2_blaze_contract.h"
#include "exe_graph/runtime/tiling_context.h"

namespace optiling {
namespace weight_quant_batch_matmul_v2 {

inline Ops::NN::WqbmmV2::BlazeTensorDesc GetBlazeTensorDesc(const gert::CompileTimeTensorDesc* desc,
                                                         const gert::StorageShape* shape)
{
    Ops::NN::WqbmmV2::BlazeTensorDesc result;
    result.present = desc != nullptr || shape != nullptr;
    if (desc == nullptr || shape == nullptr) {
        result.shapeValid = !result.present;
        return result;
    }
    result.dtype = desc->GetDataType();
    result.format = desc->GetStorageFormat();
    const auto& storage = shape->GetStorageShape();
    result.shapeValid = storage == shape->GetOriginShape();
    for (size_t i = 0; i < storage.GetDimNum(); ++i) {
        result.shape.push_back(storage.GetDim(i));
    }
    return result;
}

inline Ops::NN::WqbmmV2::BlazeB8Result ClassifyBlazeB8Tiling(gert::TilingContext* context, bool isDav960)
{
    using namespace Ops::NN::WqbmmV2;
    BlazeB8Contract c;
    c.isDav960 = isDav960;
    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return {BlazeB8Status::INVALID, "missing operator attributes"};
    }
    const auto* transA = attrs->GetAttrPointer<bool>(0);
    const auto* transB = attrs->GetAttrPointer<bool>(1);
    if (transA == nullptr || transB == nullptr) {
        return {BlazeB8Status::INVALID, "missing transpose attributes"};
    }
    const auto* group = attrs->GetAttrNum() > 2 ? attrs->GetAttrPointer<int64_t>(2) : nullptr;
    const auto* inner = attrs->GetAttrNum() > 4 ? attrs->GetAttrPointer<int64_t>(4) : nullptr;
    c.transA = transA != nullptr && *transA;
    c.transB = transB != nullptr && *transB;
    c.groupSize = group == nullptr ? 0 : *group;
    c.innerPrecise = inner == nullptr ? 0 : *inner;
    c.x = GetBlazeTensorDesc(context->GetInputDesc(0), context->GetInputShape(0));
    c.weight = GetBlazeTensorDesc(context->GetInputDesc(1), context->GetInputShape(1));
    c.scale = GetBlazeTensorDesc(context->GetInputDesc(2), context->GetInputShape(2));
    c.offset = GetBlazeTensorDesc(context->GetOptionalInputDesc(3), context->GetOptionalInputShape(3));
    c.quantScale = GetBlazeTensorDesc(context->GetOptionalInputDesc(4), context->GetOptionalInputShape(4));
    c.quantOffset = GetBlazeTensorDesc(context->GetOptionalInputDesc(5), context->GetOptionalInputShape(5));
    c.bias = GetBlazeTensorDesc(context->GetOptionalInputDesc(6), context->GetOptionalInputShape(6));
    c.y = GetBlazeTensorDesc(context->GetOutputDesc(0), context->GetOutputShape(0));
    if (c.transB && c.weight.shape.size() == 2) {
        std::swap(c.weight.shape[0], c.weight.shape[1]);
    }
    return ClassifyBlazeB8(c);
}
} // namespace weight_quant_batch_matmul_v2
} // namespace optiling
