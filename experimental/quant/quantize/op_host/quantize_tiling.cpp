/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quantize_tiling.cpp
 * \brief Quantize算子Tiling策略实现
 *
 * Tiling策略:
 * - 根据UB容量计算每个tile的数据量
 * - 使用双缓冲(BUFFER_NUM=2)优化性能
 * - 根据数据总量动态分配AI Core数量
 * - 数据按256字节对齐
 */
#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "quantize/op_kernel/quantize_tiling_data.h"
#include "quantize/op_kernel/quantize_tiling_key.h"

namespace optiling {

static constexpr int32_t BUFFER_NUM = 2;
static constexpr int32_t ALIGN_NUM = 256;

constexpr size_t INPUT_X_INDEX = 0;
constexpr size_t INPUT_SCALES_INDEX = 1;
constexpr size_t INPUT_ZERO_POINTS_INDEX = 2;
constexpr size_t ATTR_DTYPE_INDEX = 0;
constexpr size_t ATTR_AXIS_INDEX = 1;

struct QuantizeCompileInfo {};

static ge::graphStatus TilingParseForQuantize([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus QuantizeTilingFunc(gert::TilingContext* context)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    int64_t coreNum = ascendcPlatform.GetCoreNum();

    auto* xShape = context->GetInputShape(0);
    int64_t totalLength = xShape->GetStorageShape().GetShapeSize();
    int64_t xRank = xShape->GetStorageShape().GetDimNum();

    int32_t inputDataType = context->GetInputDesc(0)->GetDataType();
    int32_t outputDataType = context->GetOutputDesc(0)->GetDataType();

    QuantizeTilingData* tiling = context->GetTilingData<QuantizeTilingData>();
    if (tiling == nullptr) {
        OP_LOGE(context, "GetTilingData failed");
        return ge::GRAPH_FAILED;
    }

    tiling->totalLength = totalLength;

    if (inputDataType == ge::DT_FLOAT) {
        tiling->inputDtype = 0;
    } else if (inputDataType == ge::DT_FLOAT16) {
        tiling->inputDtype = 1;
    } else {
        tiling->inputDtype = 2;
    }

    if (outputDataType == ge::DT_UINT8) {
        tiling->dtype = 1;
    } else if (outputDataType == ge::DT_INT32) {
        tiling->dtype = 2;
    } else {
        tiling->dtype = 0;
    }

    tiling->hasZeroPoints = (context->GetInputShape(2) != nullptr);

    auto* scalesShape = context->GetInputShape(1);
    int64_t scalesSize = scalesShape->GetStorageShape().GetShapeSize();
    tiling->isPerTensor = (scalesSize == 1);

    const auto* attrs = context->GetAttrs();
    int64_t axis = 1;
    if (attrs != nullptr) {
        const auto* axisAttr = attrs->GetAttrPointer<int64_t>(ATTR_AXIS_INDEX);
        if (axisAttr != nullptr) {
            axis = *axisAttr;
        }
    }
    if (axis < 0) {
        axis += xRank;
    }
    
    if (tiling->isPerTensor) {
        if (axis < 0 || axis >= xRank) {
            axis = xRank > 0 ? xRank - 1 : 0;
        }
    } else {
        if (axis < 0 || axis >= xRank) {
            OP_LOGE(context, "Axis %ld is out of valid range [0, %ld) for per-channel mode", axis, xRank);
            return ge::GRAPH_FAILED;
        }
    }
    
    tiling->axis = static_cast<int32_t>(axis);

    if (!tiling->isPerTensor && xRank > 0) {
        tiling->channelSize = xShape->GetStorageShape().GetDim(axis);
        
        if (tiling->channelSize <= 0) {
            OP_LOGE(context, "Channel size at axis %ld is invalid (value=%ld)", axis, tiling->channelSize);
            return ge::GRAPH_FAILED;
        }
        
        int64_t channelStride = 1;
        int64_t innerSize = 1;
        for (int64_t i = axis + 1; i < xRank; i++) {
            int64_t dimValue = xShape->GetStorageShape().GetDim(i);
            if (dimValue <= 0) {
                OP_LOGE(context, "Dimension at index %ld is invalid value=%ld", i, dimValue);
                return ge::GRAPH_FAILED;
            }
            channelStride *= dimValue;
            innerSize *= dimValue;
        }
        
        if (innerSize <= 0) {
            innerSize = 1;
        }
        
        tiling->channelStride = channelStride;
        tiling->innerSize = innerSize;
    } else {
        tiling->channelSize = 1;
        tiling->channelStride = totalLength;
        tiling->innerSize = totalLength > 0 ? totalLength : 1;
    }

    if (outputDataType == ge::DT_INT8) {
        tiling->minIntValue = -128;
        tiling->maxIntValue = 127;
    } else if (outputDataType == ge::DT_UINT8) {
        tiling->minIntValue = 0;
        tiling->maxIntValue = 255;
    } else {
        tiling->minIntValue = static_cast<int32_t>(-2147483648LL);
        tiling->maxIntValue = 2147483647;
    }

    int32_t inputBytes = sizeof(float);
    int32_t outputBytes = sizeof(int32_t);

    if (inputDataType == ge::DT_FLOAT16 || inputDataType == ge::DT_BF16) {
        inputBytes = 2;
    }

    if (outputDataType == ge::DT_INT8 || outputDataType == ge::DT_UINT8) {
        outputBytes = sizeof(int8_t);
    }

    int32_t queueBytesPerElement = 
        BUFFER_NUM * inputBytes +
        BUFFER_NUM * sizeof(float) +
        BUFFER_NUM * sizeof(float) +
        BUFFER_NUM * outputBytes;

    int32_t calcBufPerElement = 2 * sizeof(float);

    int32_t bytesPerElement = queueBytesPerElement + calcBufPerElement;

    int32_t estimatedTileDataNum = 2048;
    
    if (totalLength < estimatedTileDataNum) {
        estimatedTileDataNum = totalLength;
    }
    
    uint64_t calcBufSize = static_cast<uint64_t>(estimatedTileDataNum) * 2 * sizeof(float);
    uint64_t extSize = calcBufSize + 512;

    uint64_t usableSize = ubSize - extSize;

    int32_t tileDataNum = static_cast<int32_t>(usableSize / static_cast<uint64_t>(bytesPerElement) / BUFFER_NUM / ALIGN_NUM) * ALIGN_NUM;
    if (tileDataNum < ALIGN_NUM) {
        tileDataNum = ALIGN_NUM;
    }

    tileDataNum = std::min(tileDataNum, estimatedTileDataNum);
    
    if (totalLength < tileDataNum) {
        tileDataNum = totalLength;
    }
    
    tiling->tileDataNum = tileDataNum;

    int32_t useCoreNum = 1;
    if (totalLength > tileDataNum && coreNum > 1) {
        useCoreNum = std::min(static_cast<int32_t>((totalLength + tileDataNum - 1) / tileDataNum), static_cast<int32_t>(coreNum));
    }
    tiling->coreNum = useCoreNum;

    int64_t numEachCore;
    int64_t lastCoreNum;
    
    if (totalLength < ALIGN_NUM) {
        numEachCore = totalLength;
        lastCoreNum = 0;
    } else {
        numEachCore = (totalLength / useCoreNum / ALIGN_NUM) * ALIGN_NUM;
        if (numEachCore == 0) {
            numEachCore = ALIGN_NUM;
        }
        lastCoreNum = totalLength - numEachCore * useCoreNum;
        if (lastCoreNum < 0) {
            lastCoreNum = 0;
        }
    }
    
    tiling->numEachCore = numEachCore;
    tiling->lastCoreNum = lastCoreNum;

    int64_t tileNum = 0;
    if (numEachCore > 0 && tileDataNum > 0) {
        tileNum = (numEachCore + tileDataNum - 1) / tileDataNum;
    }
    tiling->tileNum = tileNum;

    context->SetBlockDim(useCoreNum);

    uint32_t schMode = QUANTIZE_TPL_SCH_MODE_FP32;
    if (inputDataType == ge::DT_FLOAT16) {
        schMode = QUANTIZE_TPL_SCH_MODE_FP16;
    } else if (inputDataType == ge::DT_BF16) {
        schMode = QUANTIZE_TPL_SCH_MODE_BF16;
    }

    uint32_t outMode = QUANTIZE_TPL_OUT_INT8;
    if (outputDataType == ge::DT_UINT8) {
        outMode = QUANTIZE_TPL_OUT_UINT8;
    } else if (outputDataType == ge::DT_INT32) {
        outMode = QUANTIZE_TPL_OUT_INT32;
    }

    uint64_t tilingKey = GET_TPL_TILING_KEY(schMode, outMode);
    context->SetTilingKey(tilingKey);

    OP_LOGI("QuantizeTiling", "totalLength=%ld, tileDataNum=%d, coreNum=%d, tileNum=%ld, isPerTensor=%d, axis=%d, channelSize=%ld, tilingKey=%lu, schMode=%u, outMode=%u",
            totalLength, tileDataNum, useCoreNum, tileNum, tiling->isPerTensor ? 1 : 0, axis, tiling->channelSize, tilingKey, schMode, outMode);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Quantize).Tiling(QuantizeTilingFunc).TilingParse<QuantizeCompileInfo>(TilingParseForQuantize);

} // namespace optiling
