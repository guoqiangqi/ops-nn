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
 * \file diagonal_copy_custom_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/diagonal_copy_custom_tiling_data.h"
#include "../../op_kernel/arch35/diagonal_copy_custom_tiling_key.h"

namespace optiling {

struct DiagonalCopyCustomCompileInfo {};

// tiling 分发入口
static ge::graphStatus DiagonalCopyCustomTilingFunc(gert::TilingContext* context)
{
    // 获取输入shape和属性
    const gert::StorageShape* storageShape = context->GetInputShape(0);
    const gert::Shape& inputShape = storageShape->GetStorageShape();
    int64_t n_dims = inputShape.GetDimNum();
    
    // 获取属性值
    int64_t offset = 0;
    int64_t dim1 = 0;
    int64_t dim2 = 1;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* offsetPtr = attrs->GetAttrPointer<int64_t>(0);
        const int64_t* dim1Ptr = attrs->GetAttrPointer<int64_t>(1);
        const int64_t* dim2Ptr = attrs->GetAttrPointer<int64_t>(2);
        if (offsetPtr != nullptr) offset = *offsetPtr;
        if (dim1Ptr != nullptr) dim1 = *dim1Ptr;
        if (dim2Ptr != nullptr) dim2 = *dim2Ptr;
    }
    
    // 处理负维度
    if (dim1 < 0) dim1 += n_dims;
    if (dim2 < 0) dim2 += n_dims;
    
    // 计算对角线长度
    int64_t dim1_size = inputShape.GetDim(dim1);
    int64_t dim2_size = inputShape.GetDim(dim2);
    int64_t diag_len;
    if (offset >= 0) {
        diag_len = (dim1_size < dim2_size - offset) ? dim1_size : (dim2_size - offset);
    } else {
        diag_len = (dim1_size + offset < dim2_size) ? (dim1_size + offset) : dim2_size;
    }
    
    // 计算输出大小
    int64_t output_size = 1;
    for (int64_t i = 0; i < n_dims; i++) {
        if (i != dim1 && i != dim2) {
            output_size *= inputShape.GetDim(i);
        }
    }
    output_size *= diag_len;
    
    // 获取输入形状的3D表示
    int64_t shape0, shape1, shape2;
    if (n_dims >= 3) {
        shape0 = inputShape.GetDim(0);
        shape1 = inputShape.GetDim(1);
        shape2 = inputShape.GetDim(2);
    } else if (n_dims == 2) {
        shape0 = inputShape.GetDim(0);
        shape1 = inputShape.GetDim(1);
        shape2 = 1;
    } else {
        shape0 = inputShape.GetDim(0);
        shape1 = 1;
        shape2 = 1;
    }
    
    // Core 分区
    int64_t n_cores = 32;
    
    // Tiling 策略
    constexpr int64_t VEC_LEN = 64; // 256 bytes / 4 bytes per float
    int64_t elems_per_core = (output_size + n_cores - 1) / n_cores;
    int64_t tile_length = ((elems_per_core + VEC_LEN - 1) / VEC_LEN) * VEC_LEN;
    
    // 限制 tile_length
    constexpr int64_t max_tile_length = 16384;
    if (tile_length > max_tile_length) {
        tile_length = max_tile_length;
    }
    
    // 设置 tiling data
    DiagonalCopyCustomTilingData tilingData;
    tilingData.outputSize = output_size;
    tilingData.inputShape0 = shape0;
    tilingData.inputShape1 = shape1;
    tilingData.inputShape2 = shape2;
    tilingData.offset = offset;
    tilingData.dim1 = dim1;
    tilingData.dim2 = dim2;
    tilingData.tileLength = tile_length;
    tilingData.nCores = n_cores;
    
    // 保存 tiling data
    context->SetBlockDim(n_cores);
    auto tilingDataPtr = context->GetRawTilingData();
    tilingDataPtr->Append((uint8_t*)&tilingData, sizeof(tilingData));
    
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForDiagonalCopyCustom([[maybe_unused]] gert::TilingParseContext* context)
{   
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(DiagonalCopyCustom).Tiling(DiagonalCopyCustomTilingFunc).TilingParse<DiagonalCopyCustomCompileInfo>(TilingParseForDiagonalCopyCustom);
} // namespace optiling
