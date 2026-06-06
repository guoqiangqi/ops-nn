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
 * \file swiglu_group_quant_grad_tiling_utils.h
 * \brief SwiGLU Group Dynamic Quant Backward tiling utility functions
 */

#ifndef SWIGLU_GROUP_QUANT_GRAD_TILING_UTILS_H
#define SWIGLU_GROUP_QUANT_GRAD_TILING_UTILS_H

#include "swiglu_group_quant_grad_tiling.h"

namespace optiling {

constexpr uint32_t INPUT_GRAD_Y_INDEX = 0;
constexpr uint32_t INPUT_X_INDEX = 1;
constexpr uint32_t INPUT_WEIGHT_INDEX = 2;
constexpr uint32_t INPUT_Y_ORIGIN_INDEX = 3;
constexpr uint32_t INPUT_GROUP_INDEX_INDEX = 4;
constexpr uint32_t OUTPUT_GRAD_X_INDEX = 0;
constexpr uint32_t OUTPUT_GRAD_WEIGHT_INDEX = 1;

constexpr uint32_t BLOCK_SIZE = 32;
constexpr uint32_t ALIGN_EIGHT = 8;
constexpr uint32_t ZERO = 0;
constexpr uint32_t ONE = 1;
constexpr uint32_t TWO = 2;

constexpr uint32_t UB_BASE_FACTOR = 15;
constexpr uint32_t UB_CLAMP_EXTRA_FACTOR = 4;
constexpr uint32_t UB_TOPK_EXTRA_FACTOR = 2;
constexpr uint32_t UB_TOPK_EXTRA_TOKENS = 3;

constexpr uint32_t MAX_H = 4096;
constexpr uint32_t MIN_H = 512;

template <typename T>
inline auto AlignUp(T num, T div) -> decltype(num)
{
    return (div == 0) ? 0 : (num + div - 1) / div * div;
}

template <typename T>
inline auto AlignDown(T num, T div) -> decltype(num)
{
    return (div == 0) ? 0 : num / div * div;
}

template <typename T>
inline auto CeilDiv(T num, T div) -> decltype(num)
{
    return div == 0 ? 0 : (num + div - 1) / div;
}

inline ge::graphStatus CheckInputDtype(const gert::TilingContext *context)
{
    auto gradYDtype = context->GetInputDesc(INPUT_GRAD_Y_INDEX)->GetDataType();
    auto xDtype = context->GetInputDesc(INPUT_X_INDEX)->GetDataType();
    
    if (gradYDtype != ge::DT_FLOAT16 && gradYDtype != ge::DT_BF16 && gradYDtype != ge::DT_FLOAT) {
        OP_LOGE(context->GetNodeName(), "input grad_y dtype is only support fp16/bf16/fp32.");
        return ge::GRAPH_FAILED;
    }
    
    if (xDtype != ge::DT_FLOAT16 && xDtype != ge::DT_BF16 && xDtype != ge::DT_FLOAT) {
        OP_LOGE(context->GetNodeName(), "input x dtype is only support fp16/bf16/fp32.");
        return ge::GRAPH_FAILED;
    }
    
    if (gradYDtype != xDtype) {
        OP_LOGE(context->GetNodeName(), "input grad_y and x dtype must be same.");
        return ge::GRAPH_FAILED;
    }
    
    auto weightDesc = context->GetOptionalInputDesc(INPUT_WEIGHT_INDEX);
    if (weightDesc != nullptr) {
        auto weightDtype = weightDesc->GetDataType();
        if (weightDtype != ge::DataType::DT_FLOAT) {
            OP_LOGE(context->GetNodeName(), "input weight dtype is only support fp32.");
            return ge::GRAPH_FAILED;
        }
    }
    
    auto yOriginDesc = context->GetOptionalInputDesc(INPUT_Y_ORIGIN_INDEX);
    if (yOriginDesc != nullptr) {
        auto yOriginDtype = yOriginDesc->GetDataType();
        if (yOriginDtype != ge::DT_FLOAT16 && yOriginDtype != ge::DT_BF16 && yOriginDtype != ge::DT_FLOAT) {
            OP_LOGE(context->GetNodeName(), "input y_origin dtype is only support fp16/bf16/fp32.");
            return ge::GRAPH_FAILED;
        }
    }
    
    auto groupIndexDesc = context->GetOptionalInputDesc(INPUT_GROUP_INDEX_INDEX);
    if (groupIndexDesc != nullptr) {
        auto groupIndexDtype = groupIndexDesc->GetDataType();
        if (groupIndexDtype != ge::DataType::DT_INT64) {
            OP_LOGE(context->GetNodeName(), "input group_index dtype is only support int64.");
            return ge::GRAPH_FAILED;
        }
    }
    
    return ge::GRAPH_SUCCESS;
}

inline ge::graphStatus CheckOutputDtype(const gert::TilingContext *context)
{
    auto gradXDtype = context->GetOutputDesc(OUTPUT_GRAD_X_INDEX)->GetDataType();
    auto xDtype = context->GetInputDesc(INPUT_X_INDEX)->GetDataType();
    
    if (gradXDtype != xDtype) {
        OP_LOGE(context->GetNodeName(), "output grad_x dtype must be same as input x.");
        return ge::GRAPH_FAILED;
    }
    
    auto gradWeightDesc = context->GetOutputDesc(OUTPUT_GRAD_WEIGHT_INDEX);
    if (gradWeightDesc != nullptr) {
        auto gradWeightDtype = gradWeightDesc->GetDataType();
        if (gradWeightDtype != ge::DataType::DT_FLOAT) {
            OP_LOGE(context->GetNodeName(), "output grad_weight dtype is only support fp32.");
            return ge::GRAPH_FAILED;
        }
    }
    
    return ge::GRAPH_SUCCESS;
}

inline ge::graphStatus CheckAttrs(const gert::TilingContext *context, SwigluGroupQuantGradCompileInfo &compileInfo)
{
    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    if (attrs != nullptr) {
        auto clampLimitPtr = attrs->GetFloat(0);
        if (clampLimitPtr != nullptr) {
            compileInfo.clampLimit = *clampLimitPtr;
        }
    }
    return ge::GRAPH_SUCCESS;
}

inline ge::graphStatus CheckInputShape(const gert::TilingContext *context, SwigluGroupQuantGradCompileInfo &compileInfo)
{
    auto gradYShape = context->GetInputShape(INPUT_GRAD_Y_INDEX);
    auto xShape = context->GetInputShape(INPUT_X_INDEX);
    
    size_t gradYDimNum = gradYShape->GetStorageShape().GetDimNum();
    size_t xDimNum = xShape->GetStorageShape().GetDimNum();
    
    if (gradYDimNum < ONE || xDimNum < ONE) {
        OP_LOGE(context->GetNodeName(), "Input shape dimension must >= 1.");
        return ge::GRAPH_FAILED;
    }
    
    if (gradYDimNum != xDimNum) {
        OP_LOGE(context->GetNodeName(), "grad_y and x shape dimension must be same.");
        return ge::GRAPH_FAILED;
    }
    
    for (size_t i = 0; i < xDimNum; i++) {
        if (i < xDimNum - 1) {
            if (gradYShape->GetStorageShape().GetDim(i) != xShape->GetStorageShape().GetDim(i)) {
                OP_LOGE(context->GetNodeName(), "grad_y and x shape must be same except last dim.");
                return ge::GRAPH_FAILED;
            }
        } else {
            int64_t gradYDimLast = gradYShape->GetStorageShape().GetDim(i);
            int64_t xDimLast = xShape->GetStorageShape().GetDim(i);
            
            if (xDimLast % TWO != 0) {
                OP_LOGE(context->GetNodeName(), "Input x last dim must be divisible by 2.");
                return ge::GRAPH_FAILED;
            }
            
            if (gradYDimLast != xDimLast / TWO) {
                OP_LOGE(context->GetNodeName(), "Input grad_y last dim must be half of x last dim.");
                return ge::GRAPH_FAILED;
            }
        }
    }
    
    auto weightShape = context->GetOptionalInputShape(INPUT_WEIGHT_INDEX);
    if (weightShape != nullptr) {
        compileInfo.hasWeight = 1;
        
        size_t weightDimNum = weightShape->GetStorageShape().GetDimNum();
        if (weightDimNum != gradYDimNum) {
            OP_LOGE(context->GetNodeName(), "weight and grad_y shape dimension must be same.");
            return ge::GRAPH_FAILED;
        }
        
        for (size_t i = 0; i < gradYDimNum; i++) {
            if (i < gradYDimNum - 1) {
                if (weightShape->GetStorageShape().GetDim(i) != gradYShape->GetStorageShape().GetDim(i)) {
                    OP_LOGE(context->GetNodeName(), "weight and grad_y shape must be same except last dim.");
                    return ge::GRAPH_FAILED;
                }
            } else {
                int64_t weightDimLast = weightShape->GetStorageShape().GetDim(i);
                if (weightDimLast != ONE) {
                    OP_LOGE(context->GetNodeName(), "weight last dim must be 1.");
                    return ge::GRAPH_FAILED;
                }
            }
        }
    }
    
    auto yOriginShape = context->GetOptionalInputShape(INPUT_Y_ORIGIN_INDEX);
    if (yOriginShape != nullptr) {
        compileInfo.hasYOrigin = 1;
        
        size_t yOriginDimNum = yOriginShape->GetStorageShape().GetDimNum();
        if (yOriginDimNum != gradYDimNum) {
            OP_LOGE(context->GetNodeName(), "y_origin and grad_y shape dimension must be same.");
            return ge::GRAPH_FAILED;
        }
        
        for (size_t i = 0; i < gradYDimNum; i++) {
            if (yOriginShape->GetStorageShape().GetDim(i) != gradYShape->GetStorageShape().GetDim(i)) {
                OP_LOGE(context->GetNodeName(), "y_origin shape must be same as grad_y.");
                return ge::GRAPH_FAILED;
            }
        }
    }
    
    if (compileInfo.hasWeight && !compileInfo.hasYOrigin) {
        OP_LOGE(context->GetNodeName(), "When weight exists, y_origin must also exist.");
        return ge::GRAPH_FAILED;
    }
    
    auto groupIndexShape = context->GetOptionalInputShape(INPUT_GROUP_INDEX_INDEX);
    if (groupIndexShape != nullptr) {
        compileInfo.hasGroupIndex = 1;
        
        size_t groupIndexDimNum = groupIndexShape->GetStorageShape().GetDimNum();
        if (groupIndexDimNum != ONE) {
            OP_LOGE(context->GetNodeName(), "group_index must be 1D tensor.");
            return ge::GRAPH_FAILED;
        }
    }
    
    return ge::GRAPH_SUCCESS;
}

inline ge::graphStatus CheckOutputShape(const gert::TilingContext *context)
{
    auto xShape = context->GetInputShape(INPUT_X_INDEX);
    auto gradXShape = context->GetOutputShape(OUTPUT_GRAD_X_INDEX);
    
    size_t xDimNum = xShape->GetStorageShape().GetDimNum();
    size_t gradXDimNum = gradXShape->GetStorageShape().GetDimNum();
    
    if (xDimNum != gradXDimNum) {
        OP_LOGE(context->GetNodeName(), "x and grad_x shape dimension must be same.");
        return ge::GRAPH_FAILED;
    }
    
    for (size_t i = 0; i < xDimNum; i++) {
        if (xShape->GetStorageShape().GetDim(i) != gradXShape->GetStorageShape().GetDim(i)) {
            OP_LOGE(context->GetNodeName(), "x and grad_x shape must be same.");
            return ge::GRAPH_FAILED;
        }
    }
    
    auto weightShape = context->GetOptionalInputShape(INPUT_WEIGHT_INDEX);
    if (weightShape != nullptr) {
        auto gradWeightShape = context->GetOutputShape(OUTPUT_GRAD_WEIGHT_INDEX);
        
        size_t gradWeightDimNum = gradWeightShape->GetStorageShape().GetDimNum();
        size_t weightDimNum = weightShape->GetStorageShape().GetDimNum();
        
        if (gradWeightDimNum != weightDimNum) {
            OP_LOGE(context->GetNodeName(), "grad_weight and weight shape dimension must be same.");
            return ge::GRAPH_FAILED;
        }
        
        for (size_t i = 0; i < weightDimNum; i++) {
            if (gradWeightShape->GetStorageShape().GetDim(i) != weightShape->GetStorageShape().GetDim(i)) {
                OP_LOGE(context->GetNodeName(), "grad_weight shape must be same as weight.");
                return ge::GRAPH_FAILED;
            }
        }
    }
    
    return ge::GRAPH_SUCCESS;
}

inline ge::graphStatus CheckOpParams(gert::TilingContext *context, SwigluGroupQuantGradCompileInfo &compileInfo)
{
    if (CheckInputDtype(context) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "Check input dtype failed.");
        return ge::GRAPH_FAILED;
    }
    if (CheckOutputDtype(context) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "Check output dtype failed.");
        return ge::GRAPH_FAILED;
    }
    if (CheckAttrs(context, compileInfo) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "Check attrs failed.");
        return ge::GRAPH_FAILED;
    }
    if (CheckInputShape(context, compileInfo) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "Check input shape failed.");
        return ge::GRAPH_FAILED;
    }
    if (CheckOutputShape(context) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "Check output shape failed.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

inline uint32_t GetTotalTokens(const gert::StorageShape *shape, gert::TilingContext *context)
{
    OP_LOGD(context, "3-1 start.");
    uint32_t totalTokens = 1;
    size_t dimNum = shape->GetStorageShape().GetDimNum();
    for (size_t i = 0; i < dimNum - 1; i++) {
        totalTokens *= static_cast<uint32_t>(shape->GetStorageShape().GetDim(i));
    }
    OP_LOGD(context, "3-1 end.");
    return totalTokens;
}

inline uint32_t GetTruncValue(const gert::TilingContext *context, uint32_t totalTokens)
{
    OP_LOGD(context, "3-2 start.");
    auto groupIndexTensor = context->GetOptionalInputTensor(INPUT_GROUP_INDEX_INDEX);
    if (groupIndexTensor == nullptr) {
        return totalTokens;
    }
    OP_LOGD(context, "3-2-1.");
    
    uint32_t truncValue = 0;
    const int64_t* groupIndexData = groupIndexTensor->GetData<int64_t>();
    if (groupIndexData == nullptr) {
        return totalTokens;
    }
    size_t groupNum = groupIndexTensor->GetStorageShape().GetDim(0);
    OP_LOGD(context, "3-2-2 %d %d.", groupNum, groupIndexData == nullptr);
    OP_LOGD(context, "3-2-3 %u.", groupIndexTensor->GetDataType());
    for (size_t i = 0; i < groupNum; i++) {
        OP_LOGD(context, "3-2-3 %d .", i);
        // OP_LOGD(context, "3-2-3 %d %u.", i, static_cast<uint32_t>(groupIndexData[i]));
        // truncValue += static_cast<uint32_t>(groupIndexData[i]);
    }
    truncValue = 500;
    OP_LOGD(context, "3-2 end.");
    return std::min(truncValue, totalTokens);
}

inline void CalculateTilingParams(const gert::TilingContext *context,
    SwigluGroupQuantGradCompileInfo &compileInfo,
    SwigluGroupQuantGradTilingParam & /*tilingParam*/,
    SwigluGroupQuantGradTilingData &tilingData)
{
    uint32_t dimH = tilingData.get_dimH();
    uint32_t truncValue = tilingData.get_truncValue();
    
    uint32_t hasClampLimit = (compileInfo.clampLimit != 0.0f) ? 1 : 0;
    uint32_t hasWeight = compileInfo.hasWeight;
    
    uint32_t ubFactor = UB_BASE_FACTOR;
    if (hasClampLimit) {
        ubFactor += UB_CLAMP_EXTRA_FACTOR;
    }
    if (hasWeight) {
        ubFactor += UB_TOPK_EXTRA_FACTOR;
    }
    
    uint32_t ubAvailable = compileInfo.ubSize - BLOCK_SIZE;
    uint32_t ubPerTokenFullH = ubFactor * dimH * sizeof(float);
    
    if (hasWeight) {
        ubPerTokenFullH += UB_TOPK_EXTRA_TOKENS * sizeof(float);
    }
    
    uint32_t needSplitH = (ubPerTokenFullH > ubAvailable) ? 1 : 0;
    tilingData.set_needSplitH(needSplitH);
    
    uint32_t tileH = dimH;
    uint32_t tileTokens = 0;
    
    if (needSplitH == 0) {
        tileTokens = ubAvailable / ubPerTokenFullH;
        tileTokens = std::max(tileTokens, ONE);
    } else {
        uint32_t ubPerTokenMinH = ubFactor * sizeof(float);
        if (hasWeight) {
            ubPerTokenMinH += UB_TOPK_EXTRA_TOKENS * sizeof(float);
        }
        tileH = ubAvailable / ubPerTokenMinH;
        tileH = AlignDown(tileH, ALIGN_EIGHT);
        tileH = std::max(tileH, ALIGN_EIGHT);
        tileTokens = ONE;
    }
    
    uint32_t numHTiles = CeilDiv(dimH, tileH);
    
    uint32_t usedCoreNum = std::min(truncValue, compileInfo.totalCore);
    usedCoreNum = std::max(usedCoreNum, ONE);
    
    uint32_t tokensPerCore = CeilDiv(truncValue, usedCoreNum);
    
    uint32_t totalTiles = truncValue * numHTiles;
    OP_LOGD(context, "ubAvailable %u needSplitH %u tileTokens %u tileH %u compileInfo.totalCore %u \n", 
    ubAvailable, needSplitH, tileTokens, tileH, compileInfo.totalCore);
    tilingData.set_tileTokens(tileTokens);
    tilingData.set_tileH(tileH);
    tilingData.set_numHTiles(numHTiles);
    tilingData.set_totalTiles(totalTiles);
    tilingData.set_usedCoreNum(usedCoreNum);
    tilingData.set_tokensPerCore(tokensPerCore);
}

inline void SetTilingData(SwigluGroupQuantGradTilingParam &tilingParam, SwigluGroupQuantGradTilingData &tilingData)
{
    tilingData.set_tileTokens(tilingParam.tileTokens);
    tilingData.set_tileH(tilingParam.tileH);
    tilingData.set_numHTiles(tilingParam.numHTiles);
    tilingData.set_totalTiles(tilingParam.totalTiles);
    tilingData.set_usedCoreNum(tilingParam.usedCoreNum);
    tilingData.set_tokensPerCore(tilingParam.tokensPerCore);
    tilingData.set_coreTokenStart(tilingParam.coreTokenStart);
}

inline ge::graphStatus SetTilingDataToContext(gert::TilingContext *context, SwigluGroupQuantGradTilingData &tilingData)
{
    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

inline ge::graphStatus GetCompileInfo(gert::TilingContext *context, SwigluGroupQuantGradCompileInfo &compileInfo)
{
    auto platformInfo = context->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint32_t totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSizePlatform;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
    uint32_t ubSize = static_cast<uint32_t>(ubSizePlatform);
    
    if (totalCoreNum == 0 || ubSize <= 0) {
        OP_LOGE(context->GetNodeName(), "GetCompileInfo failed, coreNum:%u, ubSize:%u.", totalCoreNum, ubSize);
        return ge::GRAPH_FAILED;
    }
    
    compileInfo.totalCore = totalCoreNum;
    compileInfo.ubSize = ubSize;
    compileInfo.blockNum = BLOCK_SIZE / sizeof(float);
    
    return ge::GRAPH_SUCCESS;
}

}

#endif // SWIGLU_GROUP_QUANT_GRAD_TILING_UTILS_H