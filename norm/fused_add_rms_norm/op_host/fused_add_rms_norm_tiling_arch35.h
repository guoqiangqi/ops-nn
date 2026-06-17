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
 * \file fused_add_rms_norm_tiling_arch35.h
 * \brief
 */
#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_FUSED_ADD_RMS_NORM_ARCH35_H_
#define OPS_BUILT_IN_OP_TILING_RUNTIME_FUSED_ADD_RMS_NORM_ARCH35_H_

#include <iostream>
#include "fused_add_rms_norm_tiling.h"

namespace optiling {
namespace fusedAddRmsNormRegbase {
constexpr uint32_t DTYPE_KEY_FP16 = 1;
constexpr uint32_t DTYPE_KEY_FP32 = 2;
constexpr uint32_t DTYPE_KEY_BF16 = 3;
constexpr uint32_t FLOAT_BLOCK_ALIGN_NUM = 8;
constexpr uint32_t FLOAT_PER_REAPEAT = 64;
constexpr uint32_t BYTE_SIZE_2_BLOCK_ALIGN_NUM = 16;
constexpr uint32_t X_INDEX = 0;
constexpr uint32_t GAMMA_INDEX = 2;
constexpr uint32_t FLOAT_BYTE_SIZE = 4;
constexpr uint32_t UB_USED = 1024;
constexpr uint32_t KEY_WEIGHT = 1000;
constexpr uint32_t MODE_NORMAL = 0;
constexpr uint32_t MODE_SPLIT_D = 1;
constexpr uint32_t QUE_NUM = 5;

constexpr uint32_t ALING_FACTOR_512 = 512;
constexpr uint32_t RETAINED_SIZE = 5120;  // 256 * 5 * 4;
constexpr uint32_t LOG_2 = 2;
constexpr uint32_t DOUBLE_BUFFER_NUM = 2;
constexpr uint32_t MULTI_FACTOR_2 = 2;
constexpr uint32_t NUM_2 = 2;
constexpr uint32_t NDDMA_BETTER_STAGE = 512;

const std::map<ge::DataType, uint32_t> dTypeByteMap = {
    {ge::DT_FLOAT16, 2},
    {ge::DT_FLOAT, 4},
    {ge::DT_BF16, 2},
};

template <typename T>
auto CeilDiv(T x, T y) -> T
{
    return y == 0 ? x : (x + y - 1) / y;
}

void SetByDtype(ge::DataType dataType, uint32_t& dtypeKey, uint32_t& dataPerBlock)
{
    switch (dataType) {
        case ge::DT_FLOAT16:
            dtypeKey = DTYPE_KEY_FP16;
            dataPerBlock = BYTE_SIZE_2_BLOCK_ALIGN_NUM;
            break;
        case ge::DT_BF16:
            dtypeKey = DTYPE_KEY_BF16;
            dataPerBlock = BYTE_SIZE_2_BLOCK_ALIGN_NUM;
            break;
        default:
            dtypeKey = DTYPE_KEY_FP32;
            dataPerBlock = FLOAT_BLOCK_ALIGN_NUM;
            break;
    }
}

uint32_t ComputeTotalBufSize(uint32_t bufferNum, ge::DataType dtype, uint32_t dtypeSize, uint32_t length, bool split)
{
    uint32_t queBufSize = bufferNum * length * dtypeSize * QUE_NUM + FLOAT_PER_REAPEAT * bufferNum * FLOAT_BYTE_SIZE;
    uint32_t tmpBufSzie = 0;
    if (split) {
        tmpBufSzie = (dtype == ge::DT_FLOAT) ? 0 : length * FLOAT_BYTE_SIZE * NUM_2;
    } else {
        tmpBufSzie = length * FLOAT_BYTE_SIZE;
    }
    return queBufSize + tmpBufSzie + RETAINED_SIZE;
}

static void GetRegbaseCompileParameters(gert::TilingContext* context, uint32_t& numCore, uint64_t& ubSize)
{
    auto ptrCompileInfo = reinterpret_cast<const FusedAddRmsNormCompileInfo*>(context->GetCompileInfo());
    if (ptrCompileInfo == nullptr) {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        numCore = ascendcPlatform.GetCoreNumAiv();
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    } else {
        numCore = ptrCompileInfo->totalCoreNum;
        ubSize = ptrCompileInfo->totalUbSize;
    }
    ubSize -= UB_USED;
}

static ge::graphStatus GetRegbaseInputParameters(
    gert::TilingContext* context, uint32_t& numRow, uint32_t& numCol, float& avgFactor, float& epsilon,
    ge::DataType& dataType)
{
    const gert::Shape xShape = context->GetInputShape(X_INDEX)->GetStorageShape();
    const gert::Shape gammaShape = context->GetInputShape(GAMMA_INDEX)->GetStorageShape();
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* epsilonPtr = attrs->GetFloat(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, epsilonPtr);
    OP_CHECK_IF(*epsilonPtr < 0, OP_LOGE(context, "Epsilon less than zero, please check."), return ge::GRAPH_FAILED);

    epsilon = *epsilonPtr;
    numCol = gammaShape.GetShapeSize();
    avgFactor = (numCol == 0U) ? 0.0f : 1.0f / static_cast<float>(numCol);
    size_t xDimNum = xShape.GetDimNum();
    size_t gammaDimNum = gammaShape.GetDimNum();
    numRow = 1;
    for (size_t i = 0; i < xDimNum - gammaDimNum; i++) {
        numRow *= xShape.GetDim(i);
    }
    for (size_t i = 0; i < xDimNum; i++) {
        OP_LOGD(context, " TilingFusedAddRmsNormRegbase x shape:%ld", xShape.GetDim(i));
    }
    for (size_t i = 0; i < gammaDimNum; i++) {
        OP_LOGD(context, " TilingFusedAddRmsNormRegbase gama shape:%ld", gammaShape.GetDim(i));
    }
    dataType = context->GetInputDesc(0)->GetDataType();
    return ge::GRAPH_SUCCESS;
}

static void SetRegbaseWorkspace(gert::TilingContext* context)
{
    constexpr size_t usrSize = 256;
    constexpr size_t sysWorkspaceSize = 16UL * 1024UL * 1024UL;
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = usrSize + sysWorkspaceSize;
}

static ge::graphStatus GetDtypeByte(
    gert::TilingContext* context, ge::DataType dataType, uint32_t& curElementByte)
{
    auto dtypeByteIterator = dTypeByteMap.find(dataType);
    OP_CHECK_IF(
        dtypeByteIterator == dTypeByteMap.end(), OP_LOGE(context, "Fail to get dtype factor."),
        return ge::GRAPH_FAILED);
    curElementByte = dtypeByteIterator->second;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CalcRegbaseModeParameters(
    gert::TilingContext* context, ge::DataType dataType, uint32_t numCore, uint64_t ubSize, uint32_t numRow,
    uint32_t numCol, uint32_t& dtypeKey, uint32_t& numColAlign, uint32_t& blockFactor, uint32_t& rowFactor,
    uint32_t& ubFactor, uint32_t& ubLoop, uint32_t& colBuferLength, uint32_t& multiNNum, uint32_t& modeKey,
    uint32_t& isNddma)
{
    uint32_t dataPerBlock;
    SetByDtype(dataType, dtypeKey, dataPerBlock);
    numColAlign = CeilDiv(numCol, dataPerBlock) * dataPerBlock;
    rowFactor = FLOAT_PER_REAPEAT;

    blockFactor = CeilDiv(numRow, numCore);
    uint32_t useCoreNum = CeilDiv(numRow, blockFactor);
    context->SetBlockDim(useCoreNum);

    uint32_t curElementByte;
    if (GetDtypeByte(context, dataType, curElementByte) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    numColAlign = CeilDiv(numCol * curElementByte, ALING_FACTOR_512) * ALING_FACTOR_512 / curElementByte;
    uint32_t total = ComputeTotalBufSize(DOUBLE_BUFFER_NUM, dataType, curElementByte, numColAlign, false);
    modeKey = total < ubSize ? MODE_NORMAL : MODE_SPLIT_D;
    if (total == 0U) {
        OP_LOGE(context, "total is zero.");
        return ge::GRAPH_FAILED;
    }

    multiNNum = static_cast<uint32_t>(ubSize) / total;
    uint32_t powerFactor = std::floor(std::log(numColAlign) / std::log(2));
    powerFactor = std::pow(LOG_2, powerFactor);
    if (modeKey == MODE_NORMAL) {
        ubFactor = powerFactor;
        colBuferLength = numColAlign;
    } else {
        ubFactor = 1U;
        while (ComputeTotalBufSize(DOUBLE_BUFFER_NUM, dataType, curElementByte, ubFactor * MULTI_FACTOR_2, true) <
               ubSize) {
            ubFactor *= MULTI_FACTOR_2;
        }
        ubLoop = 1U;
        while (ubLoop * MULTI_FACTOR_2 * ubFactor <= numCol) {
            ubLoop *= MULTI_FACTOR_2;
        }
        colBuferLength = ubFactor;
    }
    isNddma = numCol >= NDDMA_BETTER_STAGE ? 0U : 1U;
    return ge::GRAPH_SUCCESS;
}

static void FillRegbaseTilingData(
    FusedAddRMSNormRegbaseTilingData& tiling, uint32_t numRow, uint32_t numCol, uint32_t numColAlign,
    uint32_t blockFactor, uint32_t rowFactor, uint32_t ubFactor, float epsilon, float avgFactor, uint32_t ubLoop,
    uint32_t colBuferLength, uint32_t multiNNum, uint32_t isNddma)
{
    tiling.set_numRow(numRow);
    tiling.set_numCol(numCol);
    tiling.set_numColAlign(numColAlign);
    tiling.set_blockFactor(blockFactor);
    tiling.set_rowFactor(rowFactor);
    tiling.set_ubFactor(ubFactor);
    tiling.set_epsilon(epsilon);
    tiling.set_avgFactor(avgFactor);
    tiling.set_ubLoop(ubLoop);
    tiling.set_colBuferLength(colBuferLength);
    tiling.set_multiNNum(multiNNum);
    tiling.set_isNddma(isNddma);
}

static void LogRegbaseTilingResults(
    gert::TilingContext* context, FusedAddRMSNormRegbaseTilingData& tiling, uint32_t numCore, uint64_t ubSize)
{
    OP_LOGI(
        context,
        "TilingData numCore: %u, ubSize: %lu, numRow: %u, numCol: %u, numColAlign: %u, colBuferLength: %u, "
        "blockFactor: %u, rowFactor: %u, ubFactor: %u, "
        "epsilon: %f, avgFactor: %f, ubLoop: %u, multiNNum: %u, isNddma: %u.",
        numCore, ubSize, tiling.get_numRow(), tiling.get_numCol(), tiling.get_numColAlign(),
        tiling.get_colBuferLength(), tiling.get_blockFactor(), tiling.get_rowFactor(), tiling.get_ubFactor(),
        tiling.get_epsilon(), tiling.get_avgFactor(), tiling.get_ubLoop(), tiling.get_multiNNum(),
        tiling.get_isNddma());
}

static void SaveRegbaseTilingData(gert::TilingContext* context, FusedAddRMSNormRegbaseTilingData& tiling)
{
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
}

ge::graphStatus TilingFusedAddRmsNormRegbase(gert::TilingContext* context)
{
    FusedAddRMSNormRegbaseTilingData tiling;
    OP_LOGD(context, " TilingFusedAddRmsNormRegbase");
    uint32_t numCore;
    uint64_t ubSize;
    GetRegbaseCompileParameters(context, numCore, ubSize);

    uint32_t numRow;
    uint32_t numCol;
    float avgFactor;
    float epsilon;
    ge::DataType dataType;
    if (GetRegbaseInputParameters(context, numRow, numCol, avgFactor, epsilon, dataType) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    SetRegbaseWorkspace(context);

    uint32_t dtypeKey = DTYPE_KEY_FP16;
    uint32_t numColAlign = 0;
    uint32_t blockFactor;
    uint32_t rowFactor;
    uint32_t ubFactor;
    uint32_t modeKey = MODE_NORMAL;
    uint32_t ubLoop{0};
    uint32_t colBuferLength{0};
    uint32_t multiNNum{0};
    uint32_t isNddma{0};
    if (CalcRegbaseModeParameters(
            context, dataType, numCore, ubSize, numRow, numCol, dtypeKey, numColAlign, blockFactor, rowFactor,
            ubFactor, ubLoop, colBuferLength, multiNNum, modeKey, isNddma) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    context->SetTilingKey(dtypeKey + KEY_WEIGHT * modeKey);
    FillRegbaseTilingData(
        tiling, numRow, numCol, numColAlign, blockFactor, rowFactor, ubFactor, epsilon, avgFactor, ubLoop,
        colBuferLength, multiNNum, isNddma);
    LogRegbaseTilingResults(context, tiling, numCore, ubSize);
    SaveRegbaseTilingData(context, tiling);
    return ge::GRAPH_SUCCESS;
}
}  // namespace fusedAddRmsNormRegbase
}  // namespace optiling

#endif  // OPS_BUILT_IN_OP_TILING_RUNTIME_FUSED_ADD_RMS_NORM_ARCH35_H_
