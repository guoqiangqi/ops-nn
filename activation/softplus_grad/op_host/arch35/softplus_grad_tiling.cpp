/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../op_kernel/arch35/softplus_grad_tiling_data.h"
#include "graph/utils/type_utils.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "op_common/log/log.h"

namespace optiling {
static const uint32_t BLOCK_SIZE = 512;
static const uint32_t COMPUTE_ALIGNMENT = 256;

struct SoftplusGradCompileInfo {};

static ge::graphStatus TilingParseForSoftplusGrad([[maybe_unused]] gert::TilingParseContext* context) {
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum) {
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetPlatformInfo());
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "SoftplusGrad: coreNum is 0"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "SoftplusGrad: ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context) {
    OP_CHECK_NULL_WITH_CONTEXT(context, context);

    size_t usrSize = COMPUTE_ALIGNMENT * 2;

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = usrSize;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SoftplusGradTilingFunc(gert::TilingContext* context) {
    OP_CHECK_IF(context == nullptr,
        OP_LOGE(context, "SoftplusGrad: tiling context is null"),
        return ge::GRAPH_FAILED);

    SoftplusGradTilingData* tiling = context->GetTilingData<SoftplusGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "SoftplusGrad: GetPlatformInfo failed"),
        return ge::GRAPH_FAILED);

    auto inputDesc0 = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc0);
    auto inputShape0 = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape0);

    auto dataType = inputDesc0->GetDataType();
    uint64_t inputNum = inputShape0->GetStorageShape().GetShapeSize();

    // Empty tensor: set blockDim=0 and return success
    if (inputNum == 0) {
        context->SetTilingKey(0);
        context->SetBlockDim(0);
        if (GetWorkspaceSize(context) != ge::GRAPH_SUCCESS) {
            OP_LOGE(context, "SoftplusGrad: GetWorkspaceSize failed for empty tensor");
            return ge::GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }

    uint32_t typeLength = 0;
    (void)ge::TypeUtils::GetDataTypeLength(dataType, typeLength);
    OP_CHECK_IF(typeLength == 0,
        OP_LOGE(context, "SoftplusGrad: GetDataTypeLength failed for dtype %d", static_cast<int>(dataType)),
        return ge::GRAPH_FAILED);

    uint32_t UB_DATA_NUMBER = 0;
    uint32_t computeAlign = 0;

    if (dataType == ge::DT_FLOAT16) {
        UB_DATA_NUMBER = 24;
        computeAlign = COMPUTE_ALIGNMENT / 2;
    } else if (dataType == ge::DT_FLOAT) {
        UB_DATA_NUMBER = 13;
        computeAlign = COMPUTE_ALIGNMENT / 4;
    } else if (dataType == ge::DT_BF16) {
        UB_DATA_NUMBER = 24;
        computeAlign = COMPUTE_ALIGNMENT / 2;
    } else {
        OP_LOGE(context, "SoftplusGrad: unsupported dtype %d", static_cast<int>(dataType));
        return ge::GRAPH_FAILED;
    }

    uint32_t tileBlockNum = (ubSize / BLOCK_SIZE) / UB_DATA_NUMBER;
    uint32_t tileDataNum = (tileBlockNum * BLOCK_SIZE) / typeLength;
    tileDataNum = (tileDataNum / computeAlign) * computeAlign;
    if (tileDataNum == 0) {
        tileDataNum = computeAlign;
    }

    if (tileDataNum >= inputNum) {
        coreNum = 1;
    } else {
        int64_t maxCores = static_cast<int64_t>(inputNum / tileDataNum);
        if (maxCores < 1) maxCores = 1;
        if (coreNum > maxCores) coreNum = maxCores;
    }

    // Adjust coreNum to ensure dataPerCore is aligned to computeAlign
    uint64_t dataPerCore = inputNum / coreNum;
    while (coreNum > 1 && (dataPerCore % computeAlign != 0)) {
        coreNum -= 1;
        dataPerCore = inputNum / coreNum;
    }

    // If still not aligned with multiple cores, use single core
    if (coreNum > 1 && (dataPerCore % computeAlign != 0)) {
        coreNum = 1;
        dataPerCore = inputNum;
    }

    uint64_t remainderCores = inputNum % coreNum;

    uint64_t smallActualCoreDataNum = dataPerCore;
    uint64_t bigActualCoreDataNum = (remainderCores > 0) ? (dataPerCore + 1) : dataPerCore;

    uint32_t smallTileNum = smallActualCoreDataNum / tileDataNum;
    uint32_t smallTailDataNum = smallActualCoreDataNum % tileDataNum;
    if (smallTailDataNum == 0 && smallTileNum > 0) {
        smallTailDataNum = tileDataNum;
        smallTileNum -= 1;
    }
    uint32_t finalSmallTileNum = smallTileNum + 1;

    uint32_t bigTileNum = bigActualCoreDataNum / tileDataNum;
    uint32_t bigTailDataNum = bigActualCoreDataNum % tileDataNum;
    if (bigTailDataNum == 0 && bigTileNum > 0) {
        bigTailDataNum = tileDataNum;
        bigTileNum -= 1;
    }
    uint32_t finalBigTileNum = bigTileNum + 1;

    uint32_t smallCoreDataNum = finalSmallTileNum * tileDataNum;
    uint32_t bigCoreDataNum = finalBigTileNum * tileDataNum;

    tiling->typeLength = typeLength;
    tiling->tileDataNum = tileDataNum;
    tiling->smallCoreDataNum = smallCoreDataNum;
    tiling->bigCoreDataNum = bigCoreDataNum;
    tiling->actualSmallCoreDataNum = smallActualCoreDataNum;
    tiling->actualBigCoreDataNum = bigActualCoreDataNum;
    tiling->smallTailDataNum = smallTailDataNum;
    tiling->bigTailDataNum = bigTailDataNum;
    tiling->finalSmallTileNum = finalSmallTileNum;
    tiling->finalBigTileNum = finalBigTileNum;
    tiling->tailBlockNum = remainderCores;
    tiling->smallprocessDataNum_computes = tileDataNum;
    tiling->bigprocessDataNum_computes = tileDataNum;

    // Align tail processDataNum_computes to computeAlign
    uint32_t alignedSmallTail = ((smallTailDataNum + computeAlign - 1) / computeAlign) * computeAlign;
    uint32_t alignedBigTail = ((bigTailDataNum + computeAlign - 1) / computeAlign) * computeAlign;
    tiling->tailsmallprocessDataNum_computes = alignedSmallTail;
    tiling->tailbigprocessDataNum_computes = alignedBigTail;

    // Set isSmallShape flag: true if any core's actual data is smaller than computeAlign
    uint64_t isSmallShape = 0;
    if (smallActualCoreDataNum < computeAlign || bigActualCoreDataNum < computeAlign) {
        isSmallShape = 1;
    }
    tiling->isSmallShape = isSmallShape;

    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "SoftplusGrad: GetWorkspaceSize failed"),
        return ge::GRAPH_FAILED);

    context->SetTilingKey(0);
    context->SetBlockDim(coreNum);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SoftplusGrad)
    .Tiling(SoftplusGradTilingFunc)
    .TilingParse<SoftplusGradCompileInfo>(TilingParseForSoftplusGrad);
}  // namespace optiling
