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
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    size_t usrSize = COMPUTE_ALIGNMENT * 2;

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = usrSize;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetDtypeConfig(ge::DataType dataType, uint32_t& ubDataNumber, uint32_t& computeAlign) {
    if (dataType == ge::DT_FLOAT16) {
        ubDataNumber = 24;
        computeAlign = COMPUTE_ALIGNMENT / 2;
    } else if (dataType == ge::DT_FLOAT) {
        ubDataNumber = 13;
        computeAlign = COMPUTE_ALIGNMENT / 4;
    } else if (dataType == ge::DT_BF16) {
        ubDataNumber = 24;
        computeAlign = COMPUTE_ALIGNMENT / 2;
    } else {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static uint32_t CalcTileDataNum(uint64_t ubSize, uint32_t ubDataNumber, uint32_t typeLength, uint32_t computeAlign) {
    uint32_t tileBlockNum = (ubSize / BLOCK_SIZE) / ubDataNumber;
    uint32_t tileDataNum = (tileBlockNum * BLOCK_SIZE) / typeLength;
    tileDataNum = (tileDataNum / computeAlign) * computeAlign;
    if (tileDataNum == 0) {
        tileDataNum = computeAlign;
    }
    return tileDataNum;
}

static void AdjustCoreNum(uint64_t inputNum, uint32_t tileDataNum, uint32_t computeAlign, int64_t& coreNum) {
    if (tileDataNum >= inputNum) {
        coreNum = 1;
        return;
    }
    
    int64_t maxCores = static_cast<int64_t>(inputNum / tileDataNum);
    if (maxCores < 1) {
        maxCores = 1;
    }
    if (coreNum > maxCores) {
        coreNum = maxCores;
    }
    
    uint64_t dataPerCore = inputNum / coreNum;
    while (coreNum > 1 && (dataPerCore % computeAlign != 0)) {
        coreNum -= 1;
        dataPerCore = inputNum / coreNum;
    }
    
    if (coreNum > 1 && (dataPerCore % computeAlign != 0)) {
        coreNum = 1;
    }
}

static void CalcTileParams(uint64_t actualCoreDataNum, uint32_t tileDataNum,
                           uint64_t& tileNum, uint32_t& tailDataNum, uint64_t& coreDataNum) {
    tileNum = actualCoreDataNum / tileDataNum;
    tailDataNum = actualCoreDataNum % tileDataNum;
    if (tailDataNum == 0 && tileNum > 0) {
        tailDataNum = tileDataNum;
        tileNum -= 1;
    }
    tileNum += 1;
    coreDataNum = tileNum * tileDataNum;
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

    if (inputNum == 0) {
        context->SetTilingKey(0);
        context->SetBlockDim(0);
        OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
            OP_LOGE(context, "SoftplusGrad: GetWorkspaceSize failed for empty tensor"),
            return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    }

    uint32_t typeLength = 0;
    ge::graphStatus dtypeRet = ge::TypeUtils::GetDataTypeLength(dataType, typeLength);
    if (dtypeRet != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SoftplusGrad: GetDataTypeLength returned error %d for dtype %d",
                static_cast<int>(dtypeRet), static_cast<int>(dataType));
    }
    OP_CHECK_IF(typeLength == 0,
        OP_LOGE(context, "SoftplusGrad: invalid typeLength for dtype %d", static_cast<int>(dataType)),
        return ge::GRAPH_FAILED);

    uint32_t ubDataNumber = 0;
    uint32_t computeAlign = 0;
    OP_CHECK_IF(GetDtypeConfig(dataType, ubDataNumber, computeAlign) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "SoftplusGrad: unsupported dtype %d", static_cast<int>(dataType)),
        return ge::GRAPH_FAILED);

    uint32_t tileDataNum = CalcTileDataNum(ubSize, ubDataNumber, typeLength, computeAlign);
    AdjustCoreNum(inputNum, tileDataNum, computeAlign, coreNum);

    uint64_t dataPerCore = inputNum / coreNum;
    uint64_t remainderCores = inputNum % coreNum;
    uint64_t smallActualCoreDataNum = dataPerCore;
    uint64_t bigActualCoreDataNum = (remainderCores > 0) ? (dataPerCore + 1) : dataPerCore;

    uint64_t smallTileNum, smallCoreDataNum;
    uint32_t smallTailDataNum;
    CalcTileParams(smallActualCoreDataNum, tileDataNum, smallTileNum, smallTailDataNum, smallCoreDataNum);

    uint64_t bigTileNum, bigCoreDataNum;
    uint32_t bigTailDataNum;
    CalcTileParams(bigActualCoreDataNum, tileDataNum, bigTileNum, bigTailDataNum, bigCoreDataNum);

    tiling->typeLength = typeLength;
    tiling->tileDataNum = tileDataNum;
    tiling->smallCoreDataNum = smallCoreDataNum;
    tiling->bigCoreDataNum = bigCoreDataNum;
    tiling->actualSmallCoreDataNum = smallActualCoreDataNum;
    tiling->actualBigCoreDataNum = bigActualCoreDataNum;
    tiling->smallTailDataNum = smallTailDataNum;
    tiling->bigTailDataNum = bigTailDataNum;
    tiling->finalSmallTileNum = smallTileNum;
    tiling->finalBigTileNum = bigTileNum;
    tiling->tailBlockNum = remainderCores;
    tiling->smallprocessDataNum_computes = tileDataNum;
    tiling->bigprocessDataNum_computes = tileDataNum;

    uint32_t alignedSmallTail = ((smallTailDataNum + computeAlign - 1) / computeAlign) * computeAlign;
    uint32_t alignedBigTail = ((bigTailDataNum + computeAlign - 1) / computeAlign) * computeAlign;
    tiling->tailsmallprocessDataNum_computes = alignedSmallTail;
    tiling->tailbigprocessDataNum_computes = alignedBigTail;

    uint64_t isSmallShape = (smallActualCoreDataNum < computeAlign || bigActualCoreDataNum < computeAlign) ? 1 : 0;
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
