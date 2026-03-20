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
 * \file sym_stride_custom_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/sym_stride_custom_tiling_data.h"
#include "../../op_kernel/arch35/sym_stride_custom_tiling_key.h"

namespace optiling {

struct SymStrideCustomCompileInfo {};

// tiling 分发入口
static ge::graphStatus SymStrideCustomTilingFunc(gert::TilingContext* context)
{
    // Get input tensor shape information
    const gert::StorageShape* inputStorageShape = context->GetInputShape(0);
    const gert::Shape& shape = inputStorageShape->GetStorageShape();
    
    // Get dim attribute
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const int64_t* dimPtr = attrs->GetAttrPointer<int64_t>(0);
    int32_t dim = static_cast<int32_t>((dimPtr != nullptr) ? *dimPtr : 0);
    
    // Handle negative dim
    int32_t dimCount = static_cast<int32_t>(shape.GetDimNum());
    if (dim < 0) {
        dim += dimCount;
    }
    
    // Compute stride value at the specified dimension
    // For a tensor with shape [d0, d1, d2, d3], strides are:
    // stride[0] = d1*d2*d3, stride[1] = d2*d3, stride[2] = d3, stride[3] = 1
    int64_t strideValue = 1;
    for (int32_t i = dim + 1; i < dimCount; ++i) {
        strideValue *= shape.GetDim(i);
    }
    
    // Set tiling data
    SymStrideCustomTilingData* tiling = context->GetTilingData<SymStrideCustomTilingData>();
    tiling->dim = dim;
    tiling->strideValue = strideValue;
    
    // Use 1 core for scalar output
    context->SetBlockDim(1);
    
    // Set tiling key
    const uint64_t tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
    context->SetTilingKey(tilingKey);
    
    // No workspace needed
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSymStrideCustom([[maybe_unused]] gert::TilingParseContext* context)
{   
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(SymStrideCustom).Tiling(SymStrideCustomTilingFunc).TilingParse<SymStrideCustomCompileInfo>(TilingParseForSymStrideCustom);
} // namespace optiling
