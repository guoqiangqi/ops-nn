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
 * \file apply_adagrad_d_tiling.cpp
 * \brief Tiling for ApplyAdagradD (experimental, ascend910b)
 *
 * UB layout per tile (float16/bfloat16, sizeof(T)=2, worst case):
 *   3 × VECIN double-buf (var/accum/grad): 3×2×tileDataNum×2B = 12t
 *   2 × VECOUT double-buf (var_out/accum_out): 2×2×tileDataNum×2B = 8t
 *   4 × VECCALC float32 scratch (varF/accumF/gradF/tmpF): 4×tileDataNum×4B = 16t
 *   lrBuf: 32B fixed (negligible)
 *   Total: 36t bytes → UB_FACTOR = 18 (relative to sizeof(T)=2)
 *
 * For float32 (sizeof(T)=4): (3+2+1)×tileDataNum×4B = 24t → factor 6.
 * Worst case UB_FACTOR = 18 covers both cases.
 */

#include "log/log.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../op_kernel/apply_adagrad_d_tiling_data.h"
#include "../op_kernel/apply_adagrad_d_tiling_key.h"

namespace optiling {

using namespace Ops::NN::OpTiling;

constexpr uint32_t BLOCK_SIZE      = 32;   // bytes per 32B block
constexpr uint32_t BUFFER_NUM      = 2;    // double-buffer
constexpr uint32_t WS_SYS_SIZE     = 512U;
// UB layout per tile element (worst case: float16/bfloat16, sizeof(T)=2):
//   3×VECIN double-buf × 2B  = 12B
//   2×VECOUT double-buf × 2B =  8B
//   4×VECCALC float32   × 4B = 16B
//   lrBuf (32B fixed, amortized ~0)
//   Total: 36B per element → factor = 36/sizeof(T=2) = 18
// For float32 (sizeof(T)=4): (3+2+1)×4 = 24B → factor = 6. Worst case = 18.
constexpr uint32_t UB_FACTOR       = 18;

struct ApplyAdagradDCompileInfo {};

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetShapeInfo(gert::TilingContext* context,
                                    int64_t& totalElems,
                                    ge::DataType& dataType,
                                    bool& updateSlots)
{
    // Total elements from var input (index 0)
    auto inputVar = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputVar);
    totalElems = inputVar->GetStorageShape().GetShapeSize();

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();

    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
    if (supportedDtype.count(dataType) == 0) {
        OP_LOGE(context, "ApplyAdagradD: unsupported dtype");
        return ge::GRAPH_FAILED;
    }

    // update_slots attribute (index 0), default true
    updateSlots = true;
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const bool* attrPtr = attrs->GetAttrPointer<bool>(0);
        if (attrPtr != nullptr) {
            updateSlots = *attrPtr;
        }
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE + sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ApplyAdagradDTilingFunc(gert::TilingContext* context)
{
    // 1. Platform info
    uint64_t ubSize = 0;
    int64_t  coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    // 2. Shape / attr info
    int64_t     totalElems  = 0;
    ge::DataType dataType;
    bool        updateSlots = true;
    OP_CHECK_IF(GetShapeInfo(context, totalElems, dataType, updateSlots) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetShapeInfo error"), return ge::GRAPH_FAILED);

    // Handle empty input
    if (totalElems <= 0) {
        ApplyAdagradDTilingData* tiling = context->GetTilingData<ApplyAdagradDTilingData>();
        OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
        memset_s(tiling, sizeof(ApplyAdagradDTilingData), 0, sizeof(ApplyAdagradDTilingData));
        context->SetBlockDim(1);
        context->SetTilingKey(GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0));
        return ge::GRAPH_SUCCESS;
    }

    // 3. Workspace
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    // 4. Compute tiling parameters (following celu_v2 style)
    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(dataType, typeLength);
    if (typeLength == 0) {
        OP_LOGE(context, "typeLength is 0");
        return ge::GRAPH_FAILED;
    }

    // tileDataNum: how many T-elements fit in one tile
    // ubSize / (BUFFER_NUM * UB_FACTOR * typeLength), rounded down to 32B block boundary
    uint64_t inputBytes        = static_cast<uint64_t>(typeLength);
    uint64_t tileBlockNum_ub   = ubSize / (static_cast<uint64_t>(BLOCK_SIZE) *
                                           static_cast<uint64_t>(BUFFER_NUM) *
                                           static_cast<uint64_t>(UB_FACTOR));
    uint32_t tileBlockNum = (tileBlockNum_ub == 0) ? 1U : static_cast<uint32_t>(tileBlockNum_ub);

    uint32_t tileDataNum = static_cast<uint32_t>(
        (static_cast<uint64_t>(tileBlockNum) * BLOCK_SIZE) / inputBytes);
    if (tileDataNum == 0U) tileDataNum = 1U;

    // Total 32-byte blocks in the input (var tensor)
    uint64_t inputLengthBytes = static_cast<uint64_t>(totalElems) * inputBytes;
    uint64_t blocksTotal      = (inputLengthBytes + BLOCK_SIZE - 1ULL) / BLOCK_SIZE;

    uint64_t coreNum64 = static_cast<uint64_t>(coreNum);
    if (coreNum64 > blocksTotal) coreNum64 = blocksTotal;
    if (coreNum64 == 0ULL)       coreNum64 = 1ULL;
    uint32_t finalCoreNum = static_cast<uint32_t>(coreNum64);

    uint64_t everyCoreBlocks = blocksTotal / coreNum64;
    uint32_t tailBlockNum    = static_cast<uint32_t>(blocksTotal % coreNum64);

    // small-core (gets everyCoreBlocks blocks)
    uint32_t smallCoreDataNum  = static_cast<uint32_t>(everyCoreBlocks * BLOCK_SIZE / inputBytes);
    uint32_t smallTileNum      = static_cast<uint32_t>(everyCoreBlocks / tileBlockNum);
    uint32_t finalSmallTileNum = ((everyCoreBlocks % tileBlockNum) == 0) ? smallTileNum : (smallTileNum + 1);
    int64_t  smallTail_i       = static_cast<int64_t>(smallCoreDataNum) -
                                  static_cast<int64_t>(tileDataNum) * static_cast<int64_t>(smallTileNum);
    uint32_t smallTailDataNum  = (smallTail_i <= 0) ? tileDataNum : static_cast<uint32_t>(smallTail_i);

    // big-core (gets everyCoreBlocks+1 blocks)
    uint64_t bigEveryBlocks   = everyCoreBlocks + 1ULL;
    uint32_t bigCoreDataNum   = static_cast<uint32_t>(bigEveryBlocks * BLOCK_SIZE / inputBytes);
    uint32_t bigTileNum       = static_cast<uint32_t>(bigEveryBlocks / tileBlockNum);
    uint32_t finalBigTileNum  = ((bigEveryBlocks % tileBlockNum) == 0) ? bigTileNum : (bigTileNum + 1);
    int64_t  bigTail_i        = static_cast<int64_t>(bigCoreDataNum) -
                                 static_cast<int64_t>(tileDataNum) * static_cast<int64_t>(bigTileNum);
    uint32_t bigTailDataNum   = (bigTail_i <= 0) ? tileDataNum : static_cast<uint32_t>(bigTail_i);

    // 5. Write tiling data
    ApplyAdagradDTilingData* tiling = context->GetTilingData<ApplyAdagradDTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(ApplyAdagradDTilingData), 0, sizeof(ApplyAdagradDTilingData)) != EOK,
                OP_LOGE(context, "memset tiling data error"), return ge::GRAPH_FAILED);

    tiling->smallCoreDataNum  = static_cast<int64_t>(smallCoreDataNum);
    tiling->bigCoreDataNum    = static_cast<int64_t>(bigCoreDataNum);
    tiling->tileDataNum       = static_cast<int64_t>(tileDataNum);
    tiling->smallTailDataNum  = static_cast<int64_t>(smallTailDataNum);
    tiling->bigTailDataNum    = static_cast<int64_t>(bigTailDataNum);
    tiling->finalSmallTileNum = static_cast<int64_t>(finalSmallTileNum);
    tiling->finalBigTileNum   = static_cast<int64_t>(finalBigTileNum);
    tiling->tailBlockNum      = static_cast<int64_t>(tailBlockNum);
    tiling->updateSlots       = updateSlots ? 1 : 0;
    tiling->totalElems        = totalElems;

    context->SetBlockDim(finalCoreNum);
    context->SetTilingKey(GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0));

    OP_LOGI(context, "ApplyAdagradD tiling: coreNum=%u tileDataNum=%u updateSlots=%d",
            finalCoreNum, tileDataNum, (int)updateSlots);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForApplyAdagradD([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ApplyAdagradD).Tiling(ApplyAdagradDTilingFunc).TilingParse<ApplyAdagradDCompileInfo>(TilingParseForApplyAdagradD);

} // namespace optiling
