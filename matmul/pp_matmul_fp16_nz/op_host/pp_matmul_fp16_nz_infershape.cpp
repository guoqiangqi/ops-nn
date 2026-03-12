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
 * \file hello_world_infershape.cpp
 * \brief Minimal infershape - output shape = input shape
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

// [M, K] X [K, N] -> [M, N]
// This code just calculates dimensions for output
static ge::graphStatus InferShapePpMatmulFp16Nz(gert::InferShapeContext* context)              
{                                                                                              
    auto x1Shape = context->GetInputShape(0);
    auto x2Shape = context->GetInputShape(1);
    auto yShape = context->GetOutputShape(0);

    if (!x1Shape || !x2Shape || !yShape) {
        return ge::GRAPH_FAILED;
    }

    auto dims = x1Shape->GetDimNum();
    if (dims == 2) {
        uint32_t M = x1Shape->GetDim(0);
        uint32_t K = x1Shape->GetDim(1);
        uint32_t N = (K == x2Shape->GetDim(0)) ? x2Shape->GetDim(1) : x2Shape->GetDim(0);
        yShape->SetDimNum(2);
        yShape->SetDim(0, M);
        yShape->SetDim(1, N);
    } else if (dims == 3) {
        uint32_t B = x1Shape->GetDim(0);
        uint32_t M = x1Shape->GetDim(1);
        uint32_t K = x1Shape->GetDim(2);
        uint32_t N = (K == x2Shape->GetDim(1)) ? x2Shape->GetDim(2) : x2Shape->GetDim(1);
        yShape->SetDimNum(3);
        yShape->SetDim(0, B);
        yShape->SetDim(1, M);
        yShape->SetDim(2, N);
    } else {
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(PpMatmulFp16Nz).InferShape(InferShapePpMatmulFp16Nz);
} // namespace ops
