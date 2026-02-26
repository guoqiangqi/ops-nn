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
#include "tiling_base/tiling_util.h"
#include "tiling_base/tiling_templates_registry.h"
#include "pixel_shuffle/op_kernel/pixel_shuffle_tiling_data.h"
#include "pixel_shuffle/op_kernel/pixel_shuffle_tiling_key.h"
#include <algorithm>

namespace optiling {

struct PixelShuffleCompileInfo {};
enum class PixelShuffleTilingKey : uint32_t
{
    TILING_KEY_EXAMPLE_FLOAT = 0,
    TILING_KEY_EXAMPLE_FLOAT16 = 1,
};

// tiling 分发入口
static ge::graphStatus PixelShuffleTilingFunc(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do PixelShuffleTilingFunc");

    // ND格式 tiling 逻辑
    auto inputShape = context->GetInputShape(0);
    auto outputShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);

    auto xShape = inputShape->GetOriginShape();

    // 获取算子属性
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
    int64_t r = *scale_ptr;
    if (r < 2) {
        OP_LOGE(context->GetNodeName(), "r must be >= 2, got %ld", r);
        return ge::GRAPH_FAILED;
    }

    // 根据输入输出信息和算子属性构造tiling数据结构
    PixelShuffleTilingData* tilingData = context->GetTilingData<PixelShuffleTilingData>();
    tilingData->N = xShape.GetDim(0);
    tilingData->C_in = xShape.GetDim(1);
    tilingData->H = xShape.GetDim(2);
    tilingData->W = xShape.GetDim(3);
    tilingData->r = r;
    
    if (tilingData->N <= 0 || tilingData->C_in <= 0 || tilingData->H <= 0 || tilingData->W <= 0 || tilingData->r <= 0) {
        OP_LOGE(context->GetNodeName(), "Invalid tiling dims (non-positive)");
        return ge::GRAPH_FAILED;
    }
    // totalLength
    tilingData->totalLength = tilingData->N * tilingData->C_in * tilingData->H * tilingData->W;

    // check channel divisibility C_in % (r*r) == 0
    int64_t denom = tilingData->r * tilingData->r;
    if (denom == 0 || (tilingData->C_in % denom != 0)) {
        OP_LOGE(context->GetNodeName(), "C_in must be divisible by r*r: C_in=%ld r=%ld", tilingData->C_in, tilingData->r);
        return ge::GRAPH_FAILED;
    }
    
    // 估算默认 tileNum（根据一个保守的每-tile字节限制），以便后续模板选择使用
    const uint64_t kDefaultTileByteLimit = 64ull * 1024ull * 1024ull; // 64MB

    // 根据输入数据类型调整每元素字节数（支持 float 和 float16）

    const std::set<ge::DataType> supportedDtypeALL = {ge::DT_FLOAT, ge::DT_FLOAT16};
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT16};
    uint32_t elementSize = 4; // default float32
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc) {
        auto dt = inputDesc->GetDataType();
        if(supportedDtypeALL.count(dt) == 0) {
            OP_LOGE(context->GetNodeName(), "Unsupported data type: %d", dt);
            return ge::GRAPH_FAILED;
        }

        if (supportedDtype.count(dt) == 0) elementSize = 4;
        else elementSize = 2;
    }else {
        OP_LOGW(context->GetNodeName(), "Input descriptor not found, defaulting to float32 element size");
    }

    uint64_t elemsPerTile = 0;
    if (elementSize > 0) elemsPerTile = kDefaultTileByteLimit / elementSize;
    int64_t suggestedTiles = 1;
    if (tilingData->totalLength <= 0) {
        suggestedTiles = 1;
    } else if (elemsPerTile == 0) {
        suggestedTiles = tilingData->totalLength;
    } else {
        suggestedTiles = static_cast<int64_t>((static_cast<uint64_t>(tilingData->totalLength) + elemsPerTile - 1) / elemsPerTile);
    }
    if (suggestedTiles < 1) suggestedTiles = 1;
    tilingData->tileNum = suggestedTiles;

    // 根据 tileNum 计算每个 tile 的元素数量（向上取整），并保证非零。
    if (tilingData->tileNum <= 0) tilingData->tileNum = 1;
    tilingData->tileDataNum = static_cast<uint32_t>((tilingData->totalLength + tilingData->tileNum - 1) / tilingData->tileNum);
    if (tilingData->tileDataNum == 0) tilingData->tileDataNum = 1;

    OP_LOGI(context->GetNodeName(),
            "PixelShuffle tiling data: N=%ld C_in=%ld H=%ld W=%ld r=%ld totalLen=%ld tileNum=%ld",
            tilingData->N, tilingData->C_in, tilingData->H, tilingData->W, tilingData->r,
            tilingData->totalLength, tilingData->tileNum);

    // Ensure blockDim is set (non-zero) so runtime kernel launch receives a valid value.
    // Use a conservative default: no more than 4 blocks and not more than tileNum.
    uint32_t block_dim = static_cast<uint32_t>(std::min<int64_t>(tilingData->tileNum, 4));
    if (block_dim == 0) block_dim = 1;
    context->SetBlockDim(block_dim);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForPixelShuffle([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(PixelShuffle).Tiling(PixelShuffleTilingFunc).TilingParse<PixelShuffleCompileInfo>(TilingParseForPixelShuffle);
} // namespace optiling
