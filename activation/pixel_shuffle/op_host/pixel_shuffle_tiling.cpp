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
 * \file pixel_shuffle_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "pixel_shuffle/op_kernel/pixel_shuffle_tiling_data.h"
#include "pixel_shuffle/op_kernel/pixel_shuffle_tiling_key.h"
#include <algorithm>

namespace optiling {

struct PixelShuffleCompileInfo {};

static ge::graphStatus GetAndValidateAttrs(gert::TilingContext* context, int64_t& r)
{
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        OP_LOGW(context->GetNodeName(), "No attributes found");
        return ge::GRAPH_FAILED;
    }

    const int64_t* scale_ptr = attrs->GetInt(0);
    if (scale_ptr == nullptr) {
        OP_LOGE(context->GetNodeName(), "r attribute is required but not set");
        return ge::GRAPH_FAILED;
    }

    r = *scale_ptr;
    if (r < 2) {
        OP_LOGE(context->GetNodeName(), "r must be >= 2, got %ld", r);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static uint32_t GetElementSize(ge::DataType dt)
{
    if (dt == ge::DT_FLOAT16) {
        return 2;
    }
    // 默认为 float32 (4字节)，确保返回值不为 0
    return 4;
}

// 核心修改点：增加对 elementSize 的防御性检查
static void ComputeTilingParameters(PixelShuffleTilingData* tilingData, uint32_t elementSize)
{
    const uint64_t kDefaultTileByteLimit = 64ull * 1024ull * 1024ull; // 64MB
    int64_t totalLen = tilingData->totalLength;
    int64_t suggestedTiles = 1;

    // G.EXP.22-CPP: 确保除法运算不会导致除零错误
    if (elementSize > 0 && totalLen > 0) {
        uint64_t elemsPerTile = kDefaultTileByteLimit / elementSize;
        if (elemsPerTile > 0) {
            suggestedTiles = static_cast<int64_t>((static_cast<uint64_t>(totalLen) + elemsPerTile - 1) / elemsPerTile);
        } else {
            // 如果单个元素就超过了 limit，则每个 tile 处理一个元素
            suggestedTiles = totalLen;
        }
    }
    
    tilingData->tileNum = std::max<int64_t>(1, suggestedTiles);
    tilingData->tileDataNum = static_cast<uint32_t>((totalLen + tilingData->tileNum - 1) / tilingData->tileNum);
    
    // 再次检查除零：确保 tileDataNum 至少为 1
    if (tilingData->tileDataNum == 0) {
        tilingData->tileDataNum = 1;
    }
}

static ge::graphStatus PixelShuffleTilingFunc(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do PixelShuffleTilingFunc");

    auto inputShape = context->GetInputShape(0);
    auto outputShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);

    int64_t r = 0;
    if (GetAndValidateAttrs(context, r) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    auto xShape = inputShape->GetOriginShape();
    PixelShuffleTilingData* tilingData = context->GetTilingData<PixelShuffleTilingData>();
    tilingData->N = xShape.GetDim(0);
    tilingData->C_in = xShape.GetDim(1);
    tilingData->H = xShape.GetDim(2);
    tilingData->W = xShape.GetDim(3);
    tilingData->r = r;
    tilingData->totalLength = tilingData->N * tilingData->C_in * tilingData->H * tilingData->W;

    // 校验输入合法性，防止后续计算 totalLength 为 0 导致的逻辑异常
    if (tilingData->totalLength <= 0 || (tilingData->C_in % (r * r) != 0)) {
        OP_LOGE(context->GetNodeName(), "Invalid dims or C_in not divisible by r*r");
        return ge::GRAPH_FAILED;
    }

    uint32_t elementSize = 4; // 默认值
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc) {
        ge::DataType dt = inputDesc->GetDataType();
        const std::set<ge::DataType> supportedDtypes = {ge::DT_FLOAT, ge::DT_FLOAT16};
        if (supportedDtypes.count(dt) == 0) {
            OP_LOGE(context->GetNodeName(), "Unsupported data type: %d", dt);
            return ge::GRAPH_FAILED;
        }
        elementSize = GetElementSize(dt);
    }

    // 即使 GetElementSize 逻辑看起来安全，这里依然进行非零判定
    if (elementSize == 0) {
        OP_LOGW(context->GetNodeName(), "elementSize is 0, fallback to 4");
        elementSize = 4;
    }

    ComputeTilingParameters(tilingData, elementSize);

    uint32_t block_dim = static_cast<uint32_t>(std::min<int64_t>(tilingData->tileNum, 4));
    context->SetBlockDim(std::max<uint32_t>(1, block_dim));

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForPixelShuffle([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(PixelShuffle).Tiling(PixelShuffleTilingFunc).TilingParse<PixelShuffleCompileInfo>(TilingParseForPixelShuffle);
} // namespace optiling