/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security.
 */

#include <algorithm>
#include <cstdint>
#include <limits>

#include "log/log.h"
#include "op_host/tiling_templates_registry.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/in_training_update_grad_gamma_beta_tiling_data.h"
#include "../op_kernel/in_training_update_grad_gamma_beta_tiling_key.h"

namespace optiling {
namespace {
constexpr uint32_t BLOCK_BYTES = 32U;
constexpr uint32_t DTYPE_SIZE = sizeof(float);
constexpr uint32_t ELEMS_PER_BLOCK = BLOCK_BYTES / DTYPE_SIZE;
constexpr uint64_t UB_SAFETY_BYTES = 64U * 1024U;

uint32_t AlignUp(uint32_t value, uint32_t align)
{
    return (value + align - 1U) / align * align;
}
}  // namespace

struct INTrainingUpdateGradGammaBetaCompileInfo {};

static ge::graphStatus INTrainingUpdateGradGammaBetaTilingFunc(gert::TilingContext* context)
{
    INTrainingUpdateGradGammaBetaTilingData* tiling =
        context->GetTilingData<INTrainingUpdateGradGammaBetaTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const gert::StorageShape* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const gert::StorageShape* betaShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, betaShape);
    const gert::Shape& storageShape = inputShape->GetStorageShape();
    const gert::Shape& betaStorageShape = betaShape->GetStorageShape();
    const size_t dimNum = storageShape.GetDimNum();

    OP_CHECK_IF(dimNum < 2, OP_LOGE(context, "input rank must be at least 2"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(betaStorageShape.GetDimNum() != dimNum, OP_LOGE(context, "res_beta rank must match res_gamma"),
        return ge::GRAPH_FAILED);
    for (size_t i = 0; i < dimNum; ++i) {
        OP_CHECK_IF(betaStorageShape.GetDim(i) != storageShape.GetDim(i),
            OP_LOGE(context, "res_beta shape must match res_gamma"), return ge::GRAPH_FAILED);
    }

    uint64_t reduceSize = static_cast<uint64_t>(storageShape.GetDim(0));
    const uint64_t channelSize = static_cast<uint64_t>(storageShape.GetDim(1));
    for (size_t i = 2; i < dimNum; ++i) {
        OP_CHECK_IF(storageShape.GetDim(i) != 1, OP_LOGE(context, "only trailing dimensions of size 1 are supported"),
            return ge::GRAPH_FAILED);
    }
    OP_CHECK_IF(reduceSize == 0U || channelSize == 0U, OP_LOGE(context, "shape dimensions must be positive"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(reduceSize > std::numeric_limits<uint32_t>::max() ||
        channelSize > std::numeric_limits<uint32_t>::max(), OP_LOGE(context, "shape exceeds uint32 tiling range"),
        return ge::GRAPH_FAILED);

    platform_ascendc::PlatformAscendC ascendcPlatform(context->GetPlatformInfo());
    uint64_t ubSize = 0U;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    uint32_t coreNum = static_cast<uint32_t>(ascendcPlatform.GetCoreNum());
    OP_CHECK_IF(coreNum == 0U || ubSize <= UB_SAFETY_BYTES, OP_LOGE(context, "invalid platform info"),
        return ge::GRAPH_FAILED);

    const uint32_t n = static_cast<uint32_t>(reduceSize);
    const uint32_t c = static_cast<uint32_t>(channelSize);
    uint32_t blockNum = std::min(c, coreNum);
    blockNum = std::max(blockNum, 1U);
    uint32_t cPerCore = AlignUp((c + blockNum - 1U) / blockNum, ELEMS_PER_BLOCK);
    blockNum = (c + cPerCore - 1U) / cPerCore;
    const uint32_t cTailCore = c - cPerCore * (blockNum - 1U);

    const uint32_t cAligned = AlignUp(cPerCore, ELEMS_PER_BLOCK);
    const uint64_t ubBudget = ubSize - UB_SAFETY_BYTES;
    const uint64_t accBytes = 2ULL * cAligned * DTYPE_SIZE;
    const uint64_t perNBytes = 2ULL * cAligned * DTYPE_SIZE;
    uint32_t nTile = 1U;
    if (ubBudget > accBytes && perNBytes > 0U) {
        nTile = static_cast<uint32_t>((ubBudget - accBytes) / perNBytes);
        nTile = std::max(nTile, 1U);
    }
    nTile = std::min(nTile, n);
    const uint32_t nTileNum = (n + nTile - 1U) / nTile;
    const uint32_t nTailLen = n - nTile * (nTileNum - 1U);

    tiling->n = n;
    tiling->c = c;
    tiling->blockNum = blockNum;
    tiling->cPerCore = cPerCore;
    tiling->cTailCore = cTailCore;
    tiling->nTile = nTile;
    tiling->nTileNum = nTileNum;
    tiling->nTailLen = nTailLen;

    context->SetBlockDim(blockNum);
    context->SetTilingKey(GET_TPL_TILING_KEY(IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_SCH_MODE_DEFAULT));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForINTrainingUpdateGradGammaBeta([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(INTrainingUpdateGradGammaBeta)
    .Tiling(INTrainingUpdateGradGammaBetaTilingFunc)
    .TilingParse<INTrainingUpdateGradGammaBetaCompileInfo>(TilingParseForINTrainingUpdateGradGammaBeta);
}  // namespace optiling
