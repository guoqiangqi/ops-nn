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
 * \file prelu_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "prelu/op_kernel/prelu_tiling_data.h"
#include "prelu/op_kernel/prelu_tiling_key.h"

namespace optiling {

using namespace Ops::NN::OpTiling;
const uint32_t BLOCK_SIZE = 32;
const uint32_t BUFFER_NUM = 2;
const uint32_t WS_SYS_SIZE = 16U * 1024U * 1024U;

struct PreluCompileInfo {};

// 获取平台信息如ubSize, coreNum
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    // 获取ubsize coreNum
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// // 权重形状校验
// static ge::graphStatus GetWeightShapeInfo(gert::TilingContext* context, const ge::Shape& inputShapeX)
// {
//     // weight 是第二个输入 (index=1)
//     auto inputWeightDesc = context->GetInputDesc(1);
//     OP_CHECK_NULL_WITH_CONTEXT(context, inputWeightDesc);
//     auto weightShape = inputWeightDesc->GetShape();
//     auto weightStorageShape = weightShape.GetStorageShape();

//     // PReLU weight: 其维度数量必须与输入张量 x 的通道数保持一致
//     // 在 ND format 下，通道维度通常是第1维（index=1）
//     // weight 应该是 1D tensor，其 size 等于 x 的第1维维度
//     size_t weightDimNum = weightStorageShape.GetDimNum();
//     size_t xDimNum = inputShapeX.GetDimNum();

//     // weight 必须是 1D
//     if (weightDimNum != 1) {
//         OP_LOGE(context, "Prelu: weight must be 1D tensor! weight dim num=%zu", weightDimNum);
//         return ge::GRAPH_FAILED;
//     }

//     // x 的通道维度（第1维）必须与 weight 的维度大小一致
//     if (xDimNum < 2) {
//         OP_LOGE(context, "Prelu: input x dim num must be >= 2, got %zu", xDimNum);
//         return ge::GRAPH_FAILED;
//     }
//     int64_t xChannelDim = inputShapeX.GetDim(1);
//     int64_t weightSize = weightStorageShape.GetDim(0);
//     if (xChannelDim != weightSize) {
//         OP_LOGE(context, "Prelu: weight size must match x's channel dim! weight size=%lld, x channel dim=%lld",
//                 static_cast<long long>(weightSize), static_cast<long long>(xChannelDim));
//         return ge::GRAPH_FAILED;
//     }
//     return ge::GRAPH_SUCCESS;
// }

// 获取属性，shape信息
static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t& totalIdx, ge::DataType& dataType)
{
    // 获取输入shape信息
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    auto inputShapeX = inputX->GetStorageShape();

    auto outZ = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outZ);
    auto outShapeZ = outZ->GetStorageShape();

    // shape校验
    bool shapeMatch = true;
    // 校验维度数一致
    if (inputShapeX.GetDimNum() != outShapeZ.GetDimNum()) {
        shapeMatch = false;
    } else {
        // 校验每个维度的大小一致
        size_t dimNum = inputShapeX.GetDimNum();
        for (size_t i = 0; i < dimNum; i++) {
            if (inputShapeX.GetDim(i) != outShapeZ.GetDim(i)) {
                shapeMatch = false;
                break;
            }
        }
    }
    // 形状不匹配则报错
    OP_CHECK_IF(
        !shapeMatch,
        OP_LOGE(
            context, "Prelu: inputx,outputz shape not match! dim num: x=%zu,  z=%zu",
            inputShapeX.GetDimNum(), outShapeZ.GetDimNum()),
        return ge::GRAPH_FAILED);

    // // weight shape校验
    // OP_CHECK_IF(GetWeightShapeInfo(context, inputShapeX) != ge::GRAPH_SUCCESS,
    //             OP_LOGE(context, "GetWeightShapeInfo error"), return ge::GRAPH_FAILED);

    totalIdx = inputX->GetOriginShape().GetShapeSize();
    // dtype校验
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    if (supportedDtype.count(dataType) == 0) {
        OP_LOGE(context, "invalid dtype");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

// tiling 分发入口
static ge::graphStatus PreluTilingFunc(gert::TilingContext* context)
{
    // 1. platform
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    // 2. shapes & dtype
    int64_t totalIdx = 0;
    ge::DataType dataType;
    OP_CHECK_IF(GetShapeAttrsInfo(context, totalIdx, dataType) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);

    // 3. workspace
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    PreluTilingData* tiling = context->GetTilingData<PreluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(PreluTilingData), 0, sizeof(PreluTilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    // Get shape info for weight broadcasting
    auto inputX = context->GetInputShape(0);
    auto inputWeight = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputWeight);
    auto inputShapeX = inputX->GetStorageShape();
    auto inputShapeWeight = inputWeight->GetStorageShape();

    int64_t numshapes = inputShapeX.GetDimNum();
    tiling->numshapes = numshapes;

    int64_t weightChannel = inputShapeWeight.GetDim(0);
    if (weightChannel == 1) {
        context->SetTilingKey(GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_1));
    } else {
        context->SetTilingKey(GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0));
            for (int i = 0; i < numshapes; i++) {
               tiling->shape[i] = inputShapeX.GetDim(i);
                tiling->shape[64 + i] = (i == 1) ? weightChannel : 1;
            }

            for (int k = 0; k < numshapes; ++k) {
                // printf("shape[%d] = %ld\n", k, tiling->shape[k]);
                int64_t tmp = (tiling->shape[k] > tiling->shape[k + 64]) ? tiling->shape[k] : tiling->shape[k + 64];
                tiling->shapefull[k] = tmp;
                // printf("shapefull[%d] = %ld\n", k, tiling->shapefull[k]);
            }
    }
  

    // --- safer numeric types ---
    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(context->GetInputDesc(0)->GetDataType(), typeLength);
    if (typeLength == 0) {
        OP_LOGE(context, "typeLength is 0");
        return ge::GRAPH_FAILED;
    }
    uint64_t inputBytes = static_cast<uint64_t>(typeLength);
    uint64_t inputLengthBytes = static_cast<uint64_t>(totalIdx) * inputBytes;

    // --- calculate optimal tile size based on actual buffer byte requirements ---
    // For fp16/bf16 types, tmp buffers (tmpZero/tmpBufPos/tmpBufNeg/tmpBufXLocalFp32/tmpBufWLocalFp32/tmpBufYLocalFp32)
    // are float (4 bytes), while input/output queues are float16/bf16 (2 bytes).
    // For float type, all buffers are 4 bytes.
    bool isVectorPath = (weightChannel != 1);
    uint64_t totalBytesPerElement = 0;
    if (isVectorPath) {
        if (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16) {
            // PreluFp16: inputQueueX(2) + inputQueueW(2) + outputQueueZ(2) + tmpZero(4) + tmpBufPos(4) + tmpBufNeg(4) + tmpBufXLocalFp32(4) + tmpBufWLocalFp32(4) + tmpBufYLocalFp32(4) = 34 bytes/elem
            totalBytesPerElement = 2 + 2 + 2 + 4 + 4 + 4 + 4 + 4 + 4;
        } else {
            // Prelu: inputQueueX(4) + inputQueueW(4) + outputQueueZ(4) + tmpZero(4) + tmpBufPos(4) + tmpBufNeg(4) = 24 bytes/elem
            totalBytesPerElement = 4 * 6;
        }
    } else {
        if (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16) {
            // PreluScalarFp16: inputQueueX(2) + outputQueueZ(2) + tmpBufPos(4) + tmpBufNeg(4) + tmpBufXLocalFp32(4) + tmpBufYLocalFp32(4) = 20 bytes/elem
            totalBytesPerElement = 2 + 2 + 4 + 4 + 4 + 4;
        } else {
            // PreluScalar: inputQueueX(4) + outputQueueZ(4) + tmpBufPos(4) + tmpBufNeg(4) = 16 bytes/elem
            totalBytesPerElement = 4 * 4;
        }
    }
    totalBytesPerElement /= 2;

    // Calculate max tile data number that fits in UB (double buffering)
    uint64_t ubBytesPerSlot = ubSize / BUFFER_NUM;
    uint32_t ubDataNumber = static_cast<uint32_t>(ubBytesPerSlot / totalBytesPerElement);

    printf("PreluTilingFunc: ubSize=%llu, bufferNum=%u, ubBytesPerSlot=%llu, totalBytesPerElement=%llu, ubDataNumber=%u\n",
           ubSize, BUFFER_NUM, ubBytesPerSlot, totalBytesPerElement, ubDataNumber);

    // Clamp: at least 1 element, at most 128 (16 * BLOCK_SIZE / 4 bytes for float16)
    if (ubDataNumber == 0U) ubDataNumber = 1U;
    if (ubDataNumber > 128U) ubDataNumber = 128U;

    uint64_t tmp = (ubSize / BLOCK_SIZE / BUFFER_NUM);
    uint32_t tileBlockNum = 1U;
    if (tmp > 0) {
        uint64_t tb = tmp / ubDataNumber;
        tileBlockNum = (tb == 0) ? 1U : static_cast<uint32_t>(tb);
    }

    // 每个 tile 包含的元素数（至少 1）
    uint32_t tileDataNum = static_cast<uint32_t>((static_cast<uint64_t>(tileBlockNum) * BLOCK_SIZE) / inputBytes);
    if (tileDataNum == 0U) tileDataNum = 1U;

    // 总 block 数（向上取整）
    uint64_t blocksTotal = (inputLengthBytes + BLOCK_SIZE - 1ULL) / BLOCK_SIZE;
    uint64_t coreNum64 = static_cast<uint64_t>(coreNum);
    if (coreNum64 > blocksTotal){
        coreNum64 = blocksTotal;
    }
    if (coreNum64 == 0ULL) coreNum64 = 1ULL; // 最少 1 core
    uint32_t finalCoreNum = static_cast<uint32_t>(coreNum64);

    uint64_t everyCoreInputBlockNum = blocksTotal / coreNum64; // 基本块数
    uint32_t tailBlockNum = static_cast<uint32_t>(blocksTotal % coreNum64); // 前 tailBlockNum 个核是 big-core

    // small-core 数量（元素）
    uint64_t smallCoreDataNum_u = everyCoreInputBlockNum * BLOCK_SIZE / inputBytes;
    uint32_t smallCoreDataNum = static_cast<uint32_t>(smallCoreDataNum_u);

    uint32_t smallTileNum = static_cast<uint32_t>(everyCoreInputBlockNum / static_cast<uint64_t>(tileBlockNum));
    uint32_t finalSmallTileNum = ((everyCoreInputBlockNum % tileBlockNum) == 0) ? smallTileNum : (smallTileNum + 1);
    int64_t smallTailDataNum_i = static_cast<int64_t>(smallCoreDataNum) - static_cast<int64_t>(tileDataNum) * static_cast<int64_t>(smallTileNum);
    uint32_t smallTailDataNum = (smallTailDataNum_i <= 0) ? tileDataNum : static_cast<uint32_t>(smallTailDataNum_i);

    // big-core（每个多一个 block）
    uint64_t bigEveryCoreBlockNum = everyCoreInputBlockNum + 1ULL;
    uint64_t bigCoreDataNum_u = bigEveryCoreBlockNum * BLOCK_SIZE / inputBytes;
    uint32_t bigCoreDataNum = static_cast<uint32_t>(bigCoreDataNum_u);
    uint32_t bigTileNum = static_cast<uint32_t>(bigEveryCoreBlockNum / static_cast<uint64_t>(tileBlockNum));
    uint32_t finalBigTileNum = ((bigEveryCoreBlockNum % tileBlockNum) == 0) ? bigTileNum : (bigTileNum + 1);
    int64_t bigTailDataNum_i = static_cast<int64_t>(bigCoreDataNum) - static_cast<int64_t>(tileDataNum) * static_cast<int64_t>(bigTileNum);
    uint32_t bigTailDataNum = (bigTailDataNum_i <= 0) ? tileDataNum : static_cast<uint32_t>(bigTailDataNum_i);

    // write back
    tiling->smallCoreDataNum = static_cast<int64_t>(smallCoreDataNum);
    tiling->bigCoreDataNum = static_cast<int64_t>(bigCoreDataNum);
    tiling->tileDataNum = static_cast<int64_t>(tileDataNum);
    tiling->smallTailDataNum = static_cast<int64_t>(smallTailDataNum);
    tiling->bigTailDataNum = static_cast<int64_t>(bigTailDataNum);
    tiling->finalSmallTileNum = static_cast<int64_t>(finalSmallTileNum);
    tiling->finalBigTileNum = static_cast<int64_t>(finalBigTileNum);
    tiling->tailBlockNum = static_cast<int64_t>(tailBlockNum);

    context->SetBlockDim(finalCoreNum);
    return ge::GRAPH_SUCCESS;
}

// 获取属性，shape信息
static ge::graphStatus TilingParseForPrelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(Prelu).Tiling(PreluTilingFunc).TilingParse<PreluCompileInfo>(TilingParseForPrelu);
} // namespace optiling
