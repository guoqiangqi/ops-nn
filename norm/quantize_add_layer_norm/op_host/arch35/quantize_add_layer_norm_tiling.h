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
 * \file quantize_add_layer_norm_tiling.cpp
 * \brief
 */
#ifndef QUANTIZE_ADD_LAYER_NORM_ARCH35_TILING_H_
#define QUANTIZE_ADD_LAYER_NORM_ARCH35_TILING_H_

#include "../quantize_add_layer_norm_tiling.h"

namespace optiling {
namespace arch35 {

static constexpr int64_t UB_RESERVED_BYTE = 256;
static constexpr int64_t BLOCK_SIZE = 32;
static constexpr int64_t BIG_N_MAX_D = 500;
static constexpr int64_t MAX_REPEAT_TIMES = 255;
static constexpr int64_t RESERVED_WORKSPACE_SIZE_910B = 16 * 1024 * 1024;
static constexpr int64_t AXIS_VALUE_FOR_PER_TENSOR = 65535;
static constexpr int64_t AXIS_VALUE_FOR_MUL_DIV_MODE = -65535;

static constexpr uint64_t TILING_DATATYPE_FP16 = 1000;
static constexpr uint64_t TILING_DATATYPE_FP32 = 2000;
static constexpr uint64_t TILING_DATATYPE_BF16 = 3000;
static constexpr uint64_t TILING_ADDITIONAL_OUTPUT = 100;
static constexpr uint64_t TILING_SLICED = 10;
static constexpr uint64_t TILING_SINGLE_ROW = 20;
static constexpr uint64_t TILING_SINGLE_ROW_EXT = 30;
static constexpr uint64_t TILING_NORMAL_BIG_N = 40;
static constexpr uint64_t TILING_SLICE_EXT = 50;
static constexpr uint64_t TILING_NORMAL_SPECIAL = 60;
static constexpr uint64_t TILING_PER_CHANNEL = 0;
static constexpr uint64_t TILING_PER_TENSOR = 1;
static constexpr uint64_t TILING_MUL_MODE = 2;
static constexpr uint64_t CONST_6 = 6;

const std::string OP_NAME = "QuantizeAddLayerNorm";

inline uint32_t CEIL_DIV(uint32_t x, uint32_t y)
{
    if (y > 0) {
        return (x + y - 1) / y;
    }
    return 0;
}

bool CheckUbLimit(uint64_t ubSize, int32_t numCol, int64_t axis, int32_t dtSize, int32_t quantDtSize)
{
    uint32_t ubRequired = 0;
    OP_CHECK_IF(dtSize == 0, OP_LOGE("QuantizeAddLayerNorm", "dtSize is zero."), return false);
    int32_t blockNum = BLOCK_SIZE / dtSize;
    int32_t numColAligned = CEIL_DIV(numCol, blockNum) * blockNum;
    if (axis == AXIS_VALUE_FOR_PER_TENSOR) {
        // 2 inQue, 1 outQue, 6 = 3 TBuf + 3 gammabetabias_TBuf
        ubRequired = (TILING_MUL_MODE + 1) * numColAligned * dtSize + numColAligned * sizeof(int8_t) +
                     CONST_6 * numColAligned * sizeof(float);
    } else {
        // rowOutQue stages quantization parameters; FP16 uses FP32 scales/offsets.
        ubRequired = numColAligned * (dtSize + quantDtSize) + numColAligned * sizeof(int8_t) +
                     TILING_MUL_MODE * numColAligned * sizeof(float) + TILING_MUL_MODE * numColAligned * dtSize;
    }
    OP_LOGI("CheckUbLimit", "maxUB: %lu, ubRequired: %u", ubSize, ubRequired);
    OP_CHECK_IF(ubRequired >= ubSize,
                OP_LOGW("QuantizeAddLayerNorm", "Reduce axis is too large, Tiling is not support."), return false);
    return true;
}

static inline uint64_t ComputeTilingKey(ge::DataType dataType, bool enableAdditionalOutput, int64_t axis)
{
    uint64_t tilingKey = 0;
    if (dataType == ge::DT_FLOAT16) {
        tilingKey = TILING_DATATYPE_FP16;
    } else if (dataType == ge::DT_FLOAT) {
        tilingKey = TILING_DATATYPE_FP32;
    } else if (dataType == ge::DT_BF16) {
        tilingKey = TILING_DATATYPE_BF16;
    }

    if (enableAdditionalOutput) {
        tilingKey += TILING_ADDITIONAL_OUTPUT;
    }

    if (axis == AXIS_VALUE_FOR_PER_TENSOR) {
        tilingKey += TILING_PER_TENSOR;
    } else if (axis == AXIS_VALUE_FOR_MUL_DIV_MODE) {
        tilingKey += TILING_MUL_MODE;
    }
    OP_LOGD("QuantizeAddLayerNorm", "tilingKey: %lu", tilingKey);
    return tilingKey;
}

static bool GetAndSetAttrs(gert::TilingContext* context, int64_t& qdtype, int64_t& axis, float& eps,
                           bool& enableAdditionalOutput)
{
    auto attrs = context->GetAttrs();
    OP_CHECK_IF(nullptr == attrs, OP_LOGE(context, "GetAttrs failed. "), return false);

    const int64_t* qdtypePtr = attrs->GetInt(0);
    OP_CHECK_IF(nullptr == qdtypePtr, OP_LOGE(context, "Get required attr qdtypePtr failed. "), return false);
    qdtype = *qdtypePtr;

    const int64_t* axisPtr = attrs->GetInt(1);
    OP_CHECK_IF(nullptr == axisPtr, OP_LOGE(context, "Get required attr axisPtr failed. "), return false);
    axis = *axisPtr;

    const float* epsPtr = attrs->GetFloat(2);
    OP_CHECK_IF(nullptr == epsPtr, OP_LOGE(context, "Get required attr epsPtr failed. "), return false);
    eps = *epsPtr;

    const bool* enableAdditionalOutputPtr = attrs->GetBool(3);
    OP_CHECK_IF(nullptr == enableAdditionalOutputPtr,
                OP_LOGE(context, "Get required attr enableAdditionalOutputPtr failed. "), return false);
    enableAdditionalOutput = *enableAdditionalOutputPtr;

    OP_LOGD("QuantizeAddLayerNorm", "eps: %f, x_out: %d, qdtype: %ld, axis: %ld", eps, enableAdditionalOutput, qdtype,
            axis);
    return true;
}

static bool IsLegacyQuantShape(const gert::StorageShape* shape, int64_t numCol, int64_t axis)
{
    if (shape == nullptr) {
        return false;
    }
    const auto& storage = shape->GetStorageShape();
    if (axis != AXIS_VALUE_FOR_PER_TENSOR) {
        return storage.GetDimNum() == 1 && storage.GetDim(0) == numCol;
    }
    for (size_t i = 0; i < storage.GetDimNum(); ++i) {
        if (storage.GetDim(i) != 1) {
            return false;
        }
    }
    return true;
}

// Keep the historical one-row kernels within their validated shape and dtype domain.
static bool CanUseLegacyTiling(gert::TilingContext* context)
{
    if (context == nullptr || context->GetPlatformInfo() == nullptr) {
        return false;
    }
    const auto attrs = context->GetAttrs();
    if (attrs == nullptr || attrs->GetInt(0) == nullptr || attrs->GetInt(1) == nullptr ||
        attrs->GetFloat(2) == nullptr || attrs->GetBool(3) == nullptr) {
        return false;
    }
    const int64_t axis = *attrs->GetInt(1);
    if (*attrs->GetInt(0) != ge::DT_INT8 ||
        (axis != -1 && axis != AXIS_VALUE_FOR_MUL_DIV_MODE && axis != AXIS_VALUE_FOR_PER_TENSOR)) {
        return false;
    }
    for (size_t i = 0; i <= SCALE_IDX; ++i) {
        if (context->GetInputShape(i) == nullptr || context->GetInputDesc(i) == nullptr) {
            return false;
        }
    }
    for (size_t i = 0; i <= X_OUT_IDX; ++i) {
        if (context->GetOutputShape(i) == nullptr || context->GetOutputDesc(i) == nullptr) {
            return false;
        }
    }
    const auto x1Shape = context->GetInputShape(X1_IDX);
    const auto& shape = x1Shape->GetStorageShape();
    if (shape.GetDimNum() == 0 || *x1Shape != *context->GetInputShape(X2_IDX) ||
        *x1Shape != *context->GetOutputShape(Y_IDX) || *x1Shape != *context->GetOutputShape(X_OUT_IDX)) {
        return false;
    }
    const int64_t numCol = shape.GetDim(shape.GetDimNum() - 1);
    constexpr int64_t maxRows = 2147483647;
    constexpr int64_t minCols = 32;
    constexpr int64_t maxCols = 16320;
    if (numCol < minCols || numCol > maxCols) {
        return false;
    }
    int64_t numRow = 1;
    for (size_t i = 0; i + 1 < shape.GetDimNum(); ++i) {
        const int64_t dim = shape.GetDim(i);
        if (dim <= 0 || dim > maxRows / numRow) {
            return false;
        }
        numRow *= dim;
    }
    const auto dtype = context->GetInputDesc(X1_IDX)->GetDataType();
    if (dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16 && dtype != ge::DT_FLOAT) {
        return false;
    }
    for (size_t i = X2_IDX; i <= BIAS_IDX; ++i) {
        if (context->GetInputDesc(i)->GetDataType() != dtype) {
            return false;
        }
        const auto& weightShape = context->GetInputShape(i)->GetStorageShape();
        if (i >= GAMMA_IDX && (weightShape.GetDimNum() != 1 || weightShape.GetDim(0) != numCol)) {
            return false;
        }
    }
    if (context->GetOutputDesc(Y_IDX)->GetDataType() != ge::DT_INT8 ||
        context->GetOutputDesc(X_OUT_IDX)->GetDataType() != dtype ||
        (axis == AXIS_VALUE_FOR_PER_TENSOR && dtype == ge::DT_BF16)) {
        return false;
    }
    const auto quantDtype = dtype == ge::DT_BF16 ? ge::DT_BF16 : ge::DT_FLOAT;
    if (context->GetInputDesc(SCALE_IDX)->GetDataType() != quantDtype ||
        !IsLegacyQuantShape(context->GetInputShape(SCALE_IDX), numCol, axis)) {
        return false;
    }
    const auto offsetShape = context->GetOptionalInputShape(ZERO_POINT_IDX);
    if (offsetShape != nullptr) {
        const auto offsetDesc = context->GetOptionalInputDesc(ZERO_POINT_IDX);
        if (offsetDesc == nullptr || offsetDesc->GetDataType() != quantDtype ||
            !IsLegacyQuantShape(offsetShape, numCol, axis)) {
            return false;
        }
    }
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    if (platform.GetCoreNumAiv() == 0) {
        return false;
    }
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    return ubSize > UB_RESERVED_BYTE &&
           CheckUbLimit(ubSize - UB_RESERVED_BYTE, static_cast<int32_t>(numCol), axis,
                        GetSizeByDataType(dtype), GetSizeByDataType(quantDtype));
}

static ge::graphStatus Tiling4QuantizeAddLayerNorm(gert::TilingContext* context)
{
    OP_LOGD("QuantizeAddLayerNorm", "Enter QuantizeAddLayerNorm tiling");

    QuantizeAddLayerNormTilingData tiling;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto dataType = context->GetInputDesc(0)->GetDataType();
    auto dataTypeSize = GetSizeByDataType(dataType);
    OP_LOGD("QuantizeAddLayerNorm", "dataTypeSize: %d", dataTypeSize);

    int64_t qdtype = 0;
    int64_t axis = 0;
    float eps = 0.00001;
    bool enableAdditionalOutput = false;
    bool res = GetAndSetAttrs(context, qdtype, axis, eps, enableAdditionalOutput);
    OP_CHECK_IF(!res, OP_LOGE("QuantizeAddLayerNorm", "GetAndSetAttrs Failed"), return ge::GRAPH_FAILED);

    auto maxCoreNum = ascendcPlatform.GetCoreNumAiv();
    int32_t numRow = 1;
    for (size_t i = 0; i < context->GetInputShape(0)->GetStorageShape().GetDimNum() - 1; i++) {
        numRow *= context->GetInputShape(0)->GetStorageShape().GetDim(i);
    }
    int32_t numCol = context->GetInputShape(0)->GetStorageShape().GetDim(
        context->GetInputShape(0)->GetStorageShape().GetDimNum() - 1);

    uint64_t ubSize = -1;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(!(CheckUbLimit(ubSize, numCol, axis, dataTypeSize,
                                GetSizeByDataType(context->GetInputDesc(5)->GetDataType()))),
                OP_LOGE("QuantizeAddLayerNorm", "CheckUbLimit Failed"), return ge::GRAPH_FAILED);

    auto firstdimPerCore = CEIL_DIV(numRow, maxCoreNum);
    uint32_t numCore = CEIL_DIV(numRow, firstdimPerCore);

    context->SetBlockDim(numCore);

    tiling.set_numFirstDim(numRow);
    tiling.set_numLastDim(numCol);
    tiling.set_numCore(numCore);

    auto rowFactor = CEIL_DIV(numRow, numCore);
    auto rowTail = numRow - rowFactor * (numCore - 1);

    tiling.set_firstDimPerCore(rowFactor);
    tiling.set_firstDimPerCoreTail(rowTail);
    tiling.set_firstDimPerTime(1);

    float tempAve = (numCol == 0) ? 0 : float(1.0 / numCol);
    tiling.set_eps(eps);
    tiling.set_aveFactor(tempAve);
    OP_LOGD("QuantizeAddLayerNorm",
            "numRow: %d, numCol: %d, numCore: %u, maxCoreNum: %u, firstDimPerCore: %u, firstDimPerCoreTail: %u, "
            "firstDimPerTime: %d, eps: %f, aveFactor: %f",
            numRow, numCol, numCore, maxCoreNum, rowFactor, rowTail, 1, eps, tempAve);

    uint64_t tilingKey = ComputeTilingKey(dataType, enableAdditionalOutput, axis);
    context->SetTilingKey(tilingKey);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t usrSize = numCore * numCol * sizeof(float) *
                     4; // useCore * column_size * sizeof(float32) * count(beta, gamma, scales, offsets)
    size_t sysWorkspaceSize = 16 * 1024 * 1024;
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = usrSize + sysWorkspaceSize;
    OP_LOGD("QuantizeAddLayerNorm", "usrSize: %zu", usrSize);
    OP_LOGD("QuantizeAddLayerNorm", "Successful QuantizeAddLayerNorm tiling");

    return ge::GRAPH_SUCCESS;
}

} // namespace arch35
} // namespace optiling

#endif // QUANTIZE_ADD_LAYER_NORM_ARCH35_TILING_H_
