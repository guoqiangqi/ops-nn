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
 * \file threshold_grad_v2_d_tiling_arch35.cpp
 * \brief Tiling implementation for ThresholdGradV2D (iteration 3: precise byte-budget UB tiling)
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "graph/utils/type_utils.h"
#include "../../op_kernel/arch35/threshold_grad_v2_d_tiling_data.h"
#include "../../op_kernel/arch35/threshold_grad_v2_d_tiling_key.h"

namespace optiling {

#define BLOCK_SIZE 256U

struct ThresholdGradV2DCompileInfo {};

static ge::graphStatus TilingParseForThresholdGradV2D([[maybe_unused]] gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    size_t usrSize = 0;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = usrSize + sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

/**
 * Compute precise per-element byte budget for UB buffer allocation.
 *
 * Iteration 3 fix: The old UB_NUM equal-partition model assumed all buffers
 * are the same size per element.  That is wrong for Cast paths where float
 * intermediate buffers (4 B/elem) coexist with bf16 (2 B) or int8/uint8 (1 B)
 * input buffers. We now sum the actual bytes each buffer costs per element.
 *
 * Buffer layout per dtype (DoubleBuffer = 2):
 *   float32  : inG(2*4) + inF(2*4) + out(2*4) + mask(1*1) + nanMask(1*1) + isnanResult(1*4) = 30 B/elem
 *   float16  : inG(2*2) + inF(2*2) + out(2*2) + mask(1*1) + nanMask(1*1) + isnanResult(1*2) = 16 B/elem
 *   bfloat16 : inG(2*2) + inF(2*2) + out(2*2) + mask(1*1) + nanMask(1*1) + isnanResult(1*4) + tmpFloat(1*4) = 22 B/elem
 *   int32    : inG(2*4) + inF(2*4) + out(2*4) + mask(1*1) + tmpFloat(1*4) = 29 B/elem
 *   int8     : inG(2*1) + inF(2*1) + out(2*1) + mask(1*1) + tmpFloat(1*4) + tmpHalf(1*2) = 13 B/elem
 *   uint8    : same as int8 = 13 B/elem
 *
 * tileDataNum = floor(ubSize / bytesPerElem)  rounded down to BLOCK_SIZE / inputBytes alignment.
 */
static uint32_t GetTypeSizeBytes(ge::DataType dt)
{
    switch (dt) {
        case ge::DT_FLOAT:    return 4;
        case ge::DT_FLOAT16:  return 2;
        case ge::DT_BF16:     return 2;
        case ge::DT_INT32:    return 4;
        case ge::DT_INT8:     return 1;
        case ge::DT_UINT8:    return 1;
        default:              return 0;
    }
}

static uint64_t GetBytesPerElement(ge::DataType dt)
{
    switch (dt) {
        case ge::DT_FLOAT:    return 2U * 4 + 2 * 4 + 2 * 4 + 1 + 1 + 4;       // 30
        case ge::DT_FLOAT16:  return 2U * 2 + 2 * 2 + 2 * 2 + 1 + 1 + 2;       // 16
        case ge::DT_BF16:     return 2U * 2 + 2 * 2 + 2 * 2 + 1 + 1 + 4 + 4;   // 22
        case ge::DT_INT32:    return 2U * 4 + 2 * 4 + 2 * 4 + 1 + 4;           // 29
        case ge::DT_INT8:     // fall through
        case ge::DT_UINT8:    return 2U * 1 + 2 * 1 + 2 * 1 + 1 + 4 + 2;       // 13
        default:              return 0;
    }
}

static ge::graphStatus GetShapeAttrsInfo(
    gert::TilingContext* context, uint64_t ubSize, uint64_t& inputNum, uint64_t& inputBytes,
    uint64_t& tileBlockNum, uint64_t& tileDataNum, uint64_t& inputLengthAlgin)
{
    OP_CHECK_IF(
        context == nullptr || context->GetInputShape(0) == nullptr, OP_LOGE(context, "context is nullptr"),
        return ge::GRAPH_FAILED);
    inputNum = context->GetInputShape(0)->GetStorageShape().GetShapeSize();
    // Output (= broadcast) size drives tiling; grad may be scalar broadcast up to self.
    if (context->GetOutputShape(0) != nullptr) {
        uint64_t outNum = context->GetOutputShape(0)->GetStorageShape().GetShapeSize();
        if (outNum > inputNum) { inputNum = outNum; }
    }
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    uint32_t typeLength = GetTypeSizeBytes(inputDesc->GetDataType());
    OP_CHECK_IF(typeLength == 0, OP_LOGE(context, "unsupported dtype for typeLength"), return ge::GRAPH_FAILED);
    uint64_t inputLength = inputNum * typeLength;
    if (inputNum == 0) {
        OP_LOGE(context, "inputNum is 0");
        return ge::GRAPH_FAILED;
    }
    inputBytes = inputLength / inputNum;  // sizeof(dtype)

    // Precise byte-budget: compute how many elements fit in UB
    uint64_t bytesPerElem = GetBytesPerElement(inputDesc->GetDataType());
    OP_CHECK_IF(bytesPerElem == 0, OP_LOGE(context, "unsupported dtype"), return ge::GRAPH_FAILED);

    // Raw element capacity of UB
    uint64_t rawTileDataNum = ubSize / bytesPerElem;

    // Align down to BLOCK_SIZE / inputBytes boundary (256B alignment for DataCopy)
    uint64_t elemsPerBlock = BLOCK_SIZE / inputBytes;
    OP_CHECK_IF(elemsPerBlock == 0, OP_LOGE(context, "elemsPerBlock is 0"), return ge::GRAPH_FAILED);
    tileDataNum = (rawTileDataNum / elemsPerBlock) * elemsPerBlock;

    // tileBlockNum is the number of 256-byte blocks per tile (for core-split arithmetic)
    tileBlockNum = tileDataNum * inputBytes / BLOCK_SIZE;
    OP_CHECK_IF(tileBlockNum == 0, OP_LOGE(context, "tileBlockNum is 0"), return ge::GRAPH_FAILED);

    inputLengthAlgin = (((inputLength + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CalculateCoreBlockNums(
    gert::TilingContext* context, uint64_t inputLengthAlgin, int64_t coreNum, uint64_t tileBlockNum,
    uint64_t inputBytes, uint64_t tileDataNum,
    uint64_t& smallCoreDataNum, uint64_t& bigCoreDataNum, uint64_t& smallTailDataNum,
    uint64_t& bigTailDataNum, uint64_t& finalSmallTileNum, uint64_t& finalBigTileNum,
    uint64_t& tailBlockNum)
{
    if (0 == BLOCK_SIZE || 0 == coreNum || 0 == tileBlockNum || 0 == inputBytes) {
        OP_LOGE(context, "BLOCK_SIZE or coreNum or tileBlockNum or inputBytes is 0");
        return ge::GRAPH_FAILED;
    }
    uint64_t everyCoreInputBlockNum = inputLengthAlgin / BLOCK_SIZE / coreNum;
    tailBlockNum = (inputLengthAlgin / BLOCK_SIZE) % coreNum;
    smallCoreDataNum = everyCoreInputBlockNum * BLOCK_SIZE / inputBytes;
    uint64_t smallTileNum = everyCoreInputBlockNum / tileBlockNum;
    finalSmallTileNum = (everyCoreInputBlockNum % tileBlockNum) == 0 ? smallTileNum : smallTileNum + 1;
    smallTailDataNum = smallCoreDataNum - (tileDataNum * smallTileNum);
    smallTailDataNum = smallTailDataNum == 0 ? tileDataNum : smallTailDataNum;

    everyCoreInputBlockNum += 1;
    bigCoreDataNum = everyCoreInputBlockNum * BLOCK_SIZE / inputBytes;
    uint64_t bigTileNum = everyCoreInputBlockNum / tileBlockNum;
    finalBigTileNum = (everyCoreInputBlockNum % tileBlockNum) == 0 ? bigTileNum : bigTileNum + 1;
    bigTailDataNum = bigCoreDataNum - tileDataNum * bigTileNum;
    bigTailDataNum = bigTailDataNum == 0 ? tileDataNum : bigTailDataNum;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ThresholdGradV2DTilingFunc(gert::TilingContext* context)
{
    // 1. Get platform info
    uint64_t ubSize;
    int64_t coreNum;
    ge::graphStatus ret = GetPlatformInfo(context, ubSize, coreNum);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    // 2. Get shape and attribute info
    uint64_t inputNum, inputBytes, tileBlockNum, tileDataNum, inputLengthAlgin;
    ret = GetShapeAttrsInfo(context, ubSize, inputNum, inputBytes, tileBlockNum, tileDataNum, inputLengthAlgin);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);

    // 3. Get workspace size
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    // 4. Set tiling data
    ThresholdGradV2DTilingData* tiling = context->GetTilingData<ThresholdGradV2DTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(ThresholdGradV2DTilingData), 0, sizeof(ThresholdGradV2DTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    if (tileDataNum >= inputNum) {
        coreNum = 1;
    } else {
        coreNum = (static_cast<uint64_t>(coreNum) < inputLengthAlgin / BLOCK_SIZE)
            ? coreNum : inputLengthAlgin / BLOCK_SIZE;
    }

    // Calculate per-core data block numbers
    uint64_t smallCoreDataNum, bigCoreDataNum, smallTailDataNum, bigTailDataNum;
    uint64_t finalSmallTileNum, finalBigTileNum, tailBlockNum;
    ret = CalculateCoreBlockNums(
        context, inputLengthAlgin, coreNum, tileBlockNum, inputBytes, tileDataNum,
        smallCoreDataNum, bigCoreDataNum, smallTailDataNum, bigTailDataNum,
        finalSmallTileNum, finalBigTileNum, tailBlockNum);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "CalculateCoreBlockNums error"), return ge::GRAPH_FAILED);

    // Set tiling data fields
    tiling->smallCoreDataNum = smallCoreDataNum;
    tiling->bigCoreDataNum = bigCoreDataNum;
    tiling->tileDataNum = tileDataNum;
    tiling->smallTailDataNum = smallTailDataNum;
    tiling->bigTailDataNum = bigTailDataNum;
    tiling->finalSmallTileNum = finalSmallTileNum;
    tiling->finalBigTileNum = finalBigTileNum;
    tiling->tailBlockNum = tailBlockNum;
    tiling->gradBroadcast = 0U;

    // input_feature(self) 广播：grad/output 始终按 grad 元素数(inputNum)切分。
    //   featureBroadcast=0 形状一致; =1 单元素广播; =2 多轴广播(按 stride 逐元素 gather)
    uint64_t featureNum = inputNum;
    auto gradShape = context->GetInputShape(0);   // grad 形状
    auto selfShape = context->GetInputShape(1);
    if (selfShape != nullptr) {
        featureNum = selfShape->GetStorageShape().GetShapeSize();
    }
    uint64_t gradNum = gradShape->GetStorageShape().GetShapeSize();
    // grad 单元素广播到输出(=inputNum=max(grad,self))
    tiling->gradBroadcast = (gradNum == 1 && inputNum != 1) ? 1U : 0U;
    if (featureNum == 1 && inputNum != 1) {
        tiling->featureBroadcast = 1U;
    } else if (featureNum != inputNum) {
        // 多轴广播：对齐右端，self 各维若大小==grad 大小则 stride 连续，否则(大小1)stride=0
        tiling->featureBroadcast = 2U;
        const gert::Shape& gs = gradShape->GetStorageShape();
        const gert::Shape& ss = selfShape->GetStorageShape();
        size_t gn = gs.GetDimNum();
        size_t sn = ss.GetDimNum();
        uint64_t outD[8] = {1,1,1,1,1,1,1,1};
        uint64_t selfD[8] = {1,1,1,1,1,1,1,1};
        // 右对齐填充到 8 维
        for (size_t i = 0; i < gn && i < 8; i++) outD[8 - gn + i] = gs.GetDim(i);
        for (size_t i = 0; i < sn && i < 8; i++) selfD[8 - sn + i] = ss.GetDim(i);
        uint64_t st[8]; uint64_t acc = 1;
        for (int i = 7; i >= 0; i--) {
            st[i] = (selfD[i] == 1) ? 0U : acc;   // 广播维 stride=0
            acc *= selfD[i];
        }
        for (int i = 0; i < 8; i++) { tiling->outDim[i] = outD[i]; tiling->selfStride[i] = st[i]; }
    } else {
        tiling->featureBroadcast = 0U;
    }

    // Get threshold attribute
    float threshold = 1.0f;
    auto attrs = context->GetAttrs();
    if (attrs) {
        const float* attrS = attrs->GetFloat(0);
        if (attrS != nullptr) {
            threshold = *attrS;
        }
    }
    tiling->threshold = threshold;

    context->SetBlockDim(coreNum);
    uint64_t tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ThresholdGradV2D)
    .Tiling(ThresholdGradV2DTilingFunc)
    .TilingParse<ThresholdGradV2DCompileInfo>(TilingParseForThresholdGradV2D);
} // namespace optiling
