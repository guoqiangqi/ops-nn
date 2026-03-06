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
 * \file avg_pool2d_v2_custom_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/avg_pool2d_v2_custom_tiling_data.h"
#include "../../op_kernel/arch35/avg_pool2d_v2_custom_tiling_key.h"

namespace optiling {

struct AvgPool2dV2CustomCompileInfo {};
const uint32_t BLOCK_DIM = 64;
const uint32_t VEC_LEN_FP32 = 64; // 256 / 4 = 64

// tiling 分发入口
static ge::graphStatus AvgPool2dV2CustomTilingFunc(gert::TilingContext* context)
{
    AvgPool2dV2CustomTilingData tiling;
    const gert::StorageShape* x_shape = context->GetInputShape(0);

    // Get input dimensions [N, H, W, C] - NHWC format
    uint32_t batch_size = x_shape->GetStorageShape().GetDim(0);
    uint32_t height = x_shape->GetStorageShape().GetDim(1);
    uint32_t width = x_shape->GetStorageShape().GetDim(2);
    uint32_t channels = x_shape->GetStorageShape().GetDim(3);

    // Get attributes
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const int64_t* kernel_size_ptr = attrs->GetAttrPointer<int64_t>(0);
    const int64_t* stride_ptr = attrs->GetAttrPointer<int64_t>(1);
    const int64_t* padding_ptr = attrs->GetAttrPointer<int64_t>(2);
    uint32_t kernelSize = static_cast<uint32_t>(*kernel_size_ptr);
    uint32_t stride = static_cast<uint32_t>(*stride_ptr);
    uint32_t padding = static_cast<uint32_t>(*padding_ptr);

    uint32_t kernelH = kernelSize;
    uint32_t kernelW = kernelSize;
    uint32_t strideH = stride;
    uint32_t strideW = stride;
    uint32_t paddingH = padding;
    uint32_t paddingW = padding;

    // Calculate output dimensions
    uint32_t outH = (height + 2 * paddingH - kernelH) / strideH + 1;
    uint32_t outW = (width + 2 * paddingW - kernelW) / strideW + 1;

    // Total tasks = batch * out_h * out_w
    uint32_t tileW;
    if (strideW == 1) {
        tileW = 18;
    } else {
        tileW = (strideW * 6 > kernelW) ? strideW * 6 : kernelW;
    }

    uint32_t windowsPerLoad = (tileW / strideW > 1) ? tileW / strideW : 1;
    uint32_t groupsPerRow = (outW + windowsPerLoad - 1) / windowsPerLoad;
    uint32_t totalTasks = batch_size * outH * groupsPerRow;
    uint32_t tasksPerCore = (totalTasks + BLOCK_DIM - 1) / BLOCK_DIM;

    tiling.batch_size = batch_size;
    tiling.height = height;
    tiling.width = width;
    tiling.channels = channels;
    tiling.out_h = outH;
    tiling.out_w = outW;
    tiling.kernel_h = kernelH;
    tiling.kernel_w = kernelW;
    tiling.stride_h = strideH;
    tiling.stride_w = strideW;
    tiling.padding_h = paddingH;
    tiling.padding_w = paddingW;
    tiling.tile_w = tileW;
    tiling.total_tasks = totalTasks;
    tiling.tasks_per_core = tasksPerCore;

    auto rawTilingData = context->GetRawTilingData();
    OP_CHECK_IF(
        sizeof(tiling) > rawTilingData->GetCapacity(),
        OP_LOGE(
            context->GetNodeName(), "actual tiling data size %zu > context tiling data size %zu", sizeof(tiling),
            rawTilingData->GetCapacity()),
        return ge::GRAPH_FAILED);

    auto capSize = rawTilingData->GetCapacity();
    void* ptrData = rawTilingData->GetData();
    OP_CHECK_IF(
        memcpy_s(ptrData, capSize, static_cast<void*>(&tiling), sizeof(tiling)) != 0,
        OP_LOGE(context->GetNodeName(), "Set tiling data is failed!"), return ge::GRAPH_FAILED);
    rawTilingData->SetDataSize(sizeof(tiling));

    const uint64_t tilingKey = GET_TPL_TILING_KEY(TPL_SCH_MODE_0);
    context->SetTilingKey(tilingKey);

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAvgPool2dV2Custom([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AvgPool2dV2Custom)
    .Tiling(AvgPool2dV2CustomTilingFunc)
    .TilingParse<AvgPool2dV2CustomCompileInfo>(TilingParseForAvgPool2dV2Custom);
} // namespace optiling
