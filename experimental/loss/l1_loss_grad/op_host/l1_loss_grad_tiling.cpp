/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file l1_loss_grad_tiling.cpp
 * \brief
 */
#include "log/log.h"
#include "tiling_base/tiling_util.h"
#include "tiling_base/tiling_templates_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "graph/utils/type_utils.h"
#include <cstring>
#include "../op_kernel/l1_loss_grad_tiling_data.h"
#include "../op_kernel/l1_loss_grad_tiling_key.h"

namespace optiling {

#define BLOCK_SIZE_32 32U
#define UB_BLOCK_NUM_FLOAT 12U
#define UB_BLOCK_NUM_NARROW 16U

struct L1LossGradCompileInfo {
    int32_t totalCoreNum = 0;
    int64_t ubSize = 0;
    bool isRegbase = false;
};

static ge::graphStatus TilingParseForL1LossGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CalculateCoreBlockNums(
    gert::TilingContext* context, uint64_t inputLengthAlgin, int64_t coreNum, uint64_t tileBlockNum,
    uint64_t inputBytes, uint64_t tileDataNum, uint64_t& smallCoreDataNum, uint64_t& bigCoreDataNum,
    uint64_t& smallTailDataNum, uint64_t& bigTailDataNum, uint64_t& finalSmallTileNum, uint64_t& finalBigTileNum,
    uint64_t& tailBlockNum)
{
    OP_CHECK_IF(
        context == nullptr || coreNum <= 0 || tileBlockNum == 0 || inputBytes == 0,
        OP_LOGE(
            context, "invalid params, coreNum=%ld tileBlockNum=%lu inputBytes=%lu", coreNum, tileBlockNum, inputBytes),
        return ge::GRAPH_FAILED);

    const uint64_t coreNumU64 = static_cast<uint64_t>(coreNum);
    uint64_t everyCoreInputBlockNum = inputLengthAlgin / BLOCK_SIZE_32 / coreNumU64;
    tailBlockNum = (inputLengthAlgin / BLOCK_SIZE_32) % coreNumU64;

    smallCoreDataNum = everyCoreInputBlockNum * BLOCK_SIZE_32 / inputBytes;
    uint64_t smallTileNum = everyCoreInputBlockNum / tileBlockNum;
    finalSmallTileNum = (everyCoreInputBlockNum % tileBlockNum) == 0 ? smallTileNum : smallTileNum + 1;
    smallTailDataNum = smallCoreDataNum - (tileDataNum * smallTileNum);
    smallTailDataNum = smallTailDataNum == 0 ? tileDataNum : smallTailDataNum;

    everyCoreInputBlockNum += 1;
    bigCoreDataNum = everyCoreInputBlockNum * BLOCK_SIZE_32 / inputBytes;
    uint64_t bigTileNum = everyCoreInputBlockNum / tileBlockNum;
    finalBigTileNum = (everyCoreInputBlockNum % tileBlockNum) == 0 ? bigTileNum : bigTileNum + 1;
    bigTailDataNum = bigCoreDataNum - tileDataNum * bigTileNum;
    bigTailDataNum = bigTailDataNum == 0 ? tileDataNum : bigTailDataNum;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus L1LossGradTilingFunc(gert::TilingContext* context)
{
    constexpr uint64_t RESERVED_UB_SIZE = 64U * 1024U;
    constexpr uint64_t FAST_PATH_BYTES = 64U * 1024U;
    OP_CHECK_IF(
        context == nullptr || context->GetInputShape(1) == nullptr, OP_LOGE(context, "context is nullptr"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        context->GetPlatformInfo() == nullptr, OP_LOGE(context, "context->GetPlatformInfo() is nullptr"),
        return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();

    uint64_t inputNum = context->GetInputShape(1)->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(inputNum == 0, OP_LOGE(context, "inputNum is 0"), return ge::GRAPH_FAILED);

    auto inputDataType = context->GetInputDesc(1)->GetDataType();
    uint32_t dtype = 0;
    uint64_t inputBytes = 0;
    uint32_t currentUbBlockNum = UB_BLOCK_NUM_FLOAT;
    if (inputDataType == ge::DT_FLOAT) {
        dtype = 0;
        inputBytes = sizeof(float);
        currentUbBlockNum = UB_BLOCK_NUM_FLOAT;
    } else if (inputDataType == ge::DT_FLOAT16) {
        dtype = 1;
        inputBytes = sizeof(uint16_t);
        currentUbBlockNum = UB_BLOCK_NUM_NARROW;
    } else if (inputDataType == ge::DT_BF16) {
        dtype = 2;
        inputBytes = sizeof(uint16_t);
        currentUbBlockNum = UB_BLOCK_NUM_NARROW;
    } else {
        OP_LOGE(context, "unsupported data type for L1LossGrad");
        return ge::GRAPH_FAILED;
    }

    uint64_t inputLength = inputNum * inputBytes;
    uint64_t inputLengthAlgin = ((inputLength + BLOCK_SIZE_32 - 1) / BLOCK_SIZE_32) * BLOCK_SIZE_32;

    bool isMeanReduction = true;
    auto* attrs = context->GetAttrs();
    if (attrs != nullptr && attrs->GetAttrNum() > 0) {
        const char* reductionStr = attrs->GetAttrPointer<char>(0);
        if (reductionStr != nullptr &&
            (std::strcmp(reductionStr, "sum") == 0 || std::strcmp(reductionStr, "none") == 0)) {
            isMeanReduction = false;
        }
    }
    float scaleValue = isMeanReduction ? (1.0f / static_cast<float>(inputNum)) : 1.0f;

    int64_t aivNum = ascendcPlatform.GetCoreNumAiv();
    if (aivNum == 0) {
        aivNum = ascendcPlatform.GetCoreNum();
    }
    OP_CHECK_IF(aivNum <= 0, OP_LOGE(context, "coreNum <= 0"), return ge::GRAPH_FAILED);

    int64_t optimalCoreNum = static_cast<int64_t>((inputNum + 1023) / 1024);
    if (optimalCoreNum == 0) {
        optimalCoreNum = 1;
    }

    uint64_t totalBlocks = inputLengthAlgin / BLOCK_SIZE_32;
    if (totalBlocks == 0) {
        totalBlocks = 1;
    }

    int64_t coreNum = (optimalCoreNum < aivNum) ? optimalCoreNum : aivNum;
    coreNum = (static_cast<uint64_t>(coreNum) < totalBlocks) ? coreNum : static_cast<int64_t>(totalBlocks);

    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(
        ubSize <= RESERVED_UB_SIZE,
        OP_LOGE(context, "ubSize is too small after reserving profile headroom, ubSize=%lu", ubSize),
        return ge::GRAPH_FAILED);
    ubSize -= RESERVED_UB_SIZE;

    uint64_t tileBlockNum = (ubSize / BLOCK_SIZE_32) / currentUbBlockNum;
    OP_CHECK_IF(tileBlockNum == 0, OP_LOGE(context, "tileBlockNum is 0"), return ge::GRAPH_FAILED);

    uint64_t tileDataNum = (tileBlockNum * BLOCK_SIZE_32) / inputBytes;
    OP_CHECK_IF(tileDataNum == 0, OP_LOGE(context, "tileDataNum is 0"), return ge::GRAPH_FAILED);

    uint64_t smallCoreDataNum = 0;
    uint64_t bigCoreDataNum = 0;
    uint64_t smallTailDataNum = 0;
    uint64_t bigTailDataNum = 0;
    uint64_t finalSmallTileNum = 0;
    uint64_t finalBigTileNum = 0;
    uint64_t tailBlockNum = 0;

    ge::graphStatus ret = CalculateCoreBlockNums(
        context, inputLengthAlgin, coreNum, tileBlockNum, inputBytes, tileDataNum, smallCoreDataNum, bigCoreDataNum,
        smallTailDataNum, bigTailDataNum, finalSmallTileNum, finalBigTileNum, tailBlockNum);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "CalculateCoreBlockNums failed"), return ge::GRAPH_FAILED);

    L1LossGradTilingData tiling;
    tiling.set_smallCoreDataNum(smallCoreDataNum);
    tiling.set_bigCoreDataNum(bigCoreDataNum);
    tiling.set_tileDataNum(tileDataNum);
    tiling.set_smallTailDataNum(smallTailDataNum);
    tiling.set_bigTailDataNum(bigTailDataNum);
    tiling.set_finalSmallTileNum(finalSmallTileNum);
    tiling.set_finalBigTileNum(finalBigTileNum);
    tiling.set_tailBlockNum(tailBlockNum);
    tiling.set_scaleValue(scaleValue);
    tiling.set_dtype(dtype);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    context->SetBlockDim(coreNum);
    uint64_t tilingKey = GET_TPL_TILING_KEY(0);
    context->SetTilingKey(tilingKey);

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace != nullptr) {
        if (inputLengthAlgin <= FAST_PATH_BYTES) {
            currentWorkspace[0] = sysWorkspaceSize;
        } else {
            currentWorkspace[0] = 16 * 1024 * 1024 + sysWorkspaceSize;
        }
    }

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(L1LossGrad).Tiling(L1LossGradTilingFunc).TilingParse<L1LossGradCompileInfo>(TilingParseForL1LossGrad);

} // namespace optiling