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
 * \file apply_adam_w_tiling.cpp
 * \brief Tiling for ApplyAdamW
 */

#include "log/log.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../op_kernel/apply_adam_w_tiling_data.h"
#include "../op_kernel/apply_adam_w_tiling_key.h"

namespace optiling {

using namespace Ops::NN::OpTiling;

constexpr uint32_t BLOCK_SIZE  = 32;   // bytes per 32B block
constexpr uint32_t BUFFER_NUM  = 2;    // double-buffer
constexpr uint32_t WS_SYS_SIZE = 512U;

struct ApplyAdamWCompileInfo {};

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
                                    bool& amsgrad,
                                    bool& maximize)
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
        OP_LOGE(context, "ApplyAdamW: unsupported dtype");
        return ge::GRAPH_FAILED;
    }

    // Attributes: amsgrad (index 0), maximize (index 1)
    amsgrad  = false;
    maximize = false;
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const bool* amsgradPtr = attrs->GetAttrPointer<bool>(0);
        if (amsgradPtr != nullptr) {
            amsgrad = *amsgradPtr;
        }
        const bool* maximizePtr = attrs->GetAttrPointer<bool>(1);
        if (maximizePtr != nullptr) {
            maximize = *maximizePtr;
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

static ge::graphStatus ApplyAdamWTilingFunc(gert::TilingContext* context)
{
    // 1. Platform info
    uint64_t ubSize  = 0;
    int64_t  coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    // 2. Shape / attr info
    int64_t      totalElems = 0;
    ge::DataType dataType;
    bool         amsgrad  = false;
    bool         maximize = false;
    OP_CHECK_IF(GetShapeInfo(context, totalElems, dataType, amsgrad, maximize) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetShapeInfo error"), return ge::GRAPH_FAILED);

    // Handle empty input
    if (totalElems <= 0) {
        ApplyAdamWTilingData* tiling = context->GetTilingData<ApplyAdamWTilingData>();
        OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
        memset_s(tiling, sizeof(ApplyAdamWTilingData), 0, sizeof(ApplyAdamWTilingData));
        context->SetBlockDim(1);
        context->SetTilingKey(GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0));
        return ge::GRAPH_SUCCESS;
    }

    // 3. Workspace
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    // 4. Compute tiling parameters
    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(dataType, typeLength);
    if (typeLength == 0) {
        OP_LOGE(context, "typeLength is 0");
        return ge::GRAPH_FAILED;
    }

    // Compute UB memory layout per element
    uint32_t bytesPerElement = 0;

    // Queue tensors: 7 base (var, m, v, grad, var_out, m_out, v_out) + optional max_grad_norm
    uint32_t queueNum = 7 + (amsgrad ? 1 : 0);
    bytesPerElement += queueNum * BUFFER_NUM * typeLength;

    // Temp buffers: FP16/BF16 need 6 float32 buffers; FP32 needs 2
    if (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16) {
        bytesPerElement += 6 * sizeof(float);
    } else {
        bytesPerElement += 2 * typeLength;
    }

    // Tile size based on 32B block alignment
    uint32_t elemsPerBlock = BLOCK_SIZE / typeLength;
    uint32_t bytesPerBlock = bytesPerElement * elemsPerBlock;
    uint32_t tileBlockNum = static_cast<uint32_t>(ubSize / bytesPerBlock);
    if (tileBlockNum == 0) tileBlockNum = 1;
    uint32_t tileDataNum = tileBlockNum * elemsPerBlock;

    uint64_t inputBytes       = static_cast<uint64_t>(typeLength);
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
    uint64_t bigEveryBlocks  = everyCoreBlocks + 1ULL;
    uint32_t bigCoreDataNum  = static_cast<uint32_t>(bigEveryBlocks * BLOCK_SIZE / inputBytes);
    uint32_t bigTileNum      = static_cast<uint32_t>(bigEveryBlocks / tileBlockNum);
    uint32_t finalBigTileNum = ((bigEveryBlocks % tileBlockNum) == 0) ? bigTileNum : (bigTileNum + 1);
    int64_t  bigTail_i       = static_cast<int64_t>(bigCoreDataNum) -
                                static_cast<int64_t>(tileDataNum) * static_cast<int64_t>(bigTileNum);
    uint32_t bigTailDataNum  = (bigTail_i <= 0) ? tileDataNum : static_cast<uint32_t>(bigTail_i);

    // 5. Write tiling data
    ApplyAdamWTilingData* tiling = context->GetTilingData<ApplyAdamWTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(ApplyAdamWTilingData), 0, sizeof(ApplyAdamWTilingData)) != EOK,
                OP_LOGE(context, "memset tiling data error"), return ge::GRAPH_FAILED);

    tiling->totalElems        = static_cast<int64_t>(totalElems);
    tiling->smallCoreDataNum  = static_cast<int64_t>(smallCoreDataNum);
    tiling->bigCoreDataNum    = static_cast<int64_t>(bigCoreDataNum);
    tiling->tileDataNum       = static_cast<int64_t>(tileDataNum);
    tiling->smallTailDataNum  = static_cast<int64_t>(smallTailDataNum);
    tiling->bigTailDataNum    = static_cast<int64_t>(bigTailDataNum);
    tiling->finalSmallTileNum = static_cast<int64_t>(finalSmallTileNum);
    tiling->finalBigTileNum   = static_cast<int64_t>(finalBigTileNum);
    tiling->tailBlockNum      = static_cast<int64_t>(tailBlockNum);
    tiling->amsgrad           = amsgrad  ? 1 : 0;
    tiling->maximize          = maximize ? 1 : 0;

    context->SetBlockDim(finalCoreNum);
    context->SetTilingKey(GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0));

    OP_LOGI(context, "ApplyAdamW tiling: coreNum=%u tileDataNum=%u amsgrad=%d maximize=%d",
            finalCoreNum, tileDataNum, (int)amsgrad, (int)maximize);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForApplyAdamW([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ApplyAdamW).Tiling(ApplyAdamWTilingFunc).TilingParse<ApplyAdamWCompileInfo>(TilingParseForApplyAdamW);

} // namespace optiling