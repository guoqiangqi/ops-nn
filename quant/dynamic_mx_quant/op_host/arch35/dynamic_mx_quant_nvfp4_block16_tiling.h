/**
 * Copyright (c) 2026-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef DYNAMIC_MX_QUANT_NVFP4_BLOCK16_TILING_H
#define DYNAMIC_MX_QUANT_NVFP4_BLOCK16_TILING_H
#include "../../op_kernel/arch35/dynamic_mx_quant_nvfp4_block16_tilingdata.h"
#include "platform/platform_info.h"
namespace optiling {
using namespace DynamicMxQuant;
inline ge::graphStatus TryNvfp4Block16Tiling(gert::TilingContext* context, const DynamicMxQuantTilingParam& param,
                                             bool& handled)
{
    handled = false;
    if (param.scaleAlg != 3)
        return ge::GRAPH_SUCCESS;
    std::string fullSoc;
    context->GetPlatformInfo()->GetPlatformRes("version", "SoC_version", fullSoc);
    if (fullSoc != "Ascend950DT_9574")
        return ge::GRAPH_SUCCESS;
    const auto& shape = context->GetInputShape(0)->GetStorageShape();
    const int64_t width = shape.GetDim(shape.GetDimNum() - 1);
    if (width <= 0 || width % 32 == 0 || width > int64_t(0xffffffffU) / 2)
        return ge::GRAPH_SUCCESS;
    int64_t rows = 1;
    for (size_t i = 0; i + 1 < shape.GetDimNum(); ++i)
        rows *= shape.GetDim(i);
    if (rows <= 0)
        return ge::GRAPH_SUCCESS;
    const bool flat = width % 16 == 0;
    const int64_t blocks = Ops::Base::CeilDiv(width, int64_t(16));
    const int64_t pitch = Ops::Base::CeilAlign(width, int64_t(64));
    const int64_t paddedBlocks = pitch / 16;
    const int64_t budget = flat ? 90 : 88;
    int64_t capacity = (param.ubSize - 4096) / budget / 64 * 64;
    if (capacity < 64 || capacity > 32767 || blocks + 2 * capacity >= 65536)
        return ge::GRAPH_SUCCESS;
    if (!flat && paddedBlocks > capacity)
        return ge::GRAPH_SUCCESS;
    auto* ext = context->GetTilingData<DynamicMxQuantNvfp4Block16TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, ext);
    *ext = DynamicMxQuantNvfp4Block16TilingData{};
    auto& data = ext->legacy;
    data.k = width;
    data.rows = rows;
    data.blocks = blocks;
    data.scaleStride = Ops::Base::CeilAlign(blocks, int64_t(2));
    data.tasksPerRow = flat ? Ops::Base::CeilDiv(blocks, int64_t(32)) : 1;
    data.totalTasks = flat ? Ops::Base::CeilDiv(rows * blocks, int64_t(32)) : rows;
    const int64_t cores = std::max(int64_t(1), std::min(data.totalTasks, param.totalCoreNum));
    data.tasksPerCore = data.totalTasks / cores;
    data.formerCoreNum = data.totalTasks % cores;
    const int64_t maxCoreBlocks = (data.tasksPerCore + (data.formerCoreNum != 0 ? 1 : 0)) * 32;
    const int64_t inPlaceCapacity = (param.ubSize - 4096) / 72 / 64 * 64;
    if (flat && maxCoreBlocks > capacity && maxCoreBlocks <= 6 * inPlaceCapacity)
        capacity = std::min(capacity, int64_t(2048));
    data.ubBlockNum = capacity;
    data.isDense = 2;
    data.roundMode = param.roundMode;
    data.maxLowBound = param.maxLowBound;
    ext->layoutMode = flat ? 1 : 2;
    ext->rowPitch = pitch;
    ext->blocksPerPaddedRow = paddedBlocks;
    ext->rowsPerBatch = flat ? 0 : std::min(capacity / paddedBlocks, int64_t(65535));
    ext->scaleSlotBytes = flat ? 2 * capacity : capacity;
    context->SetBlockDim(cores);
    context->SetTilingKey(GET_TPL_TILING_KEY(TPL_TAIL_AXIS_NVFP4, TPL_SCALE_ALG_NVFP4,
                                             static_cast<uint64_t>(param.roundMode), TPL_NOT_CARE_SCALE));
    auto* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = param.workspaceSize;
    OP_LOGI(context->GetNodeName(),
            "NVFP4_BLOCK16 fullSoc=%s sentinel=%ld mode=%ld rows=%ld k=%ld blocks=%ld cores=%ld "
            "tasks=%ld ubBlocks=%ld rowPitch=%ld batchRows=%ld scaleSlotBytes=%ld",
            fullSoc.c_str(), data.isDense, ext->layoutMode, rows, width, blocks, cores, data.totalTasks, capacity,
            pitch, ext->rowsPerBatch, ext->scaleSlotBytes);
    handled = true;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling
#endif
