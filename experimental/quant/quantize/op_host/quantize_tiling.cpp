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
 * \file quantize_tiling.cpp
 * \brief Quantize host tiling, ascend910b (DAV_2201) standard model.
 *
 * Folds x to [dimBefore, dimAxis, dimAfter] around the (already positive) axis.
 *   per-tensor  (scales.numel == 1): one scalar scale/offset over all elements; split total elements over cores.
 *   per-channel (scales.numel  > 1): scale[c] applies to axis-index c; rows = dimBefore*dimAxis, cols = dimAfter;
 *                                    row r uses channel = r % dimAxis; split rows over cores.
 */

#include "quantize_tiling.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

namespace {
constexpr uint64_t KEY_PER_CHANNEL = 0;
constexpr uint64_t KEY_PER_TENSOR = 1;

constexpr size_t INPUT_IDX_X = 0;
constexpr size_t INPUT_IDX_SCALES = 1;
constexpr size_t INPUT_IDX_ZERO_POINTS = 2;
constexpr size_t OUTPUT_IDX_Y = 0;
constexpr size_t ATTR_IDX_AXIS = 1;

constexpr int64_t RESERVE_UB = 16 * 1024;
constexpr int64_t ALIGN_ELEMS = 64;
constexpr int64_t BUFFER_NUM = 2;
constexpr int64_t CALC_BUF_BYTES_PER_ELEM = 4; // fp32 compute buffer
constexpr int64_t SCALE_BUF_BYTES_PER_ELEM = 4; // fp32 scale-broadcast buffer

inline int64_t CeilDiv(int64_t a, int64_t b)
{
    return (b == 0) ? 0 : (a + b - 1) / b;
}

inline int64_t FloorAlign(int64_t a, int64_t b)
{
    return (b == 0) ? a : (a / b) * b;
}

inline int64_t DtypeSize(ge::DataType dt)
{
    switch (dt) {
        case ge::DT_FLOAT:
        case ge::DT_INT32:
        case ge::DT_UINT32:
            return 4;
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
            return 2;
        case ge::DT_INT8:
        case ge::DT_UINT8:
            return 1;
        default:
            return 4;
    }
}
} // namespace

static ge::graphStatus Tiling4Quantize(gert::TilingContext* context)
{
    // 1. platform info (from compile info)
    auto compileInfo = context->GetCompileInfo<QuantizeCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    int64_t coreNum = compileInfo->coreNum;
    int64_t ubSize = static_cast<int64_t>(compileInfo->ubSize);
    OP_CHECK_IF((coreNum <= 0 || ubSize <= 0),
                OP_LOGE(context->GetNodeName(), "Quantize tiling: bad platform info coreNum=%ld ubSize=%ld", coreNum,
                        ubSize),
                return ge::GRAPH_FAILED);

    // 2. shapes / dtypes / attr
    auto xShapePtr = context->GetInputShape(INPUT_IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapePtr);
    const gert::Shape& xShape = xShapePtr->GetStorageShape();

    auto scalesShapePtr = context->GetInputShape(INPUT_IDX_SCALES);
    OP_CHECK_NULL_WITH_CONTEXT(context, scalesShapePtr);
    int64_t scalesSize = scalesShapePtr->GetStorageShape().GetShapeSize();

    auto zeroPointsShapePtr = context->GetOptionalInputShape(INPUT_IDX_ZERO_POINTS);
    bool hasZeroPoint = (zeroPointsShapePtr != nullptr);

    // Kernel selection keys on (x, scales, y) dtypes only; the optional zero_points dtype is not part
    // of the key, so the dispatched binary's compile-time zero_points type is unreliable. Carry the
    // real runtime zero_points dtype to the kernel so it reads the buffer with the correct element size.
    uint32_t zpDtype = 0;
    if (hasZeroPoint) {
        auto zeroPointsDesc = context->GetOptionalInputDesc(INPUT_IDX_ZERO_POINTS);
        if (zeroPointsDesc != nullptr) {
            zpDtype = static_cast<uint32_t>(zeroPointsDesc->GetDataType());
        }
    }

    auto xDesc = context->GetInputDesc(INPUT_IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    ge::DataType xDtype = xDesc->GetDataType();
    auto yDesc = context->GetOutputDesc(OUTPUT_IDX_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context, yDesc);
    ge::DataType yDtype = yDesc->GetDataType();

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* axisPtr = attrs->GetAttrPointer<int64_t>(ATTR_IDX_AXIS);
    int64_t axis = (axisPtr == nullptr) ? 1 : *axisPtr;

    // 3. fold x to [dimBefore, dimAxis, dimAfter]
    int64_t xRank = static_cast<int64_t>(xShape.GetDimNum());
    if (xRank <= 0) {
        xRank = 1;
    }
    if (axis < 0) {
        axis += xRank;
    }
    if (axis < 0) {
        axis = 0;
    }
    if (axis >= xRank) {
        axis = xRank - 1;
    }

    int64_t total = 1;
    int64_t dimBefore = 1;
    int64_t dimAxis = 1;
    int64_t dimAfter = 1;
    for (int64_t i = 0; i < static_cast<int64_t>(xShape.GetDimNum()); ++i) {
        int64_t d = xShape.GetDim(i);
        total *= d;
        if (i < axis) {
            dimBefore *= d;
        } else if (i == axis) {
            dimAxis = d;
        } else {
            dimAfter *= d;
        }
    }
    if (xShape.GetDimNum() == 0) {
        total = 1; // scalar x
    }

    // 4. UB tile length (elements): inX(bufNum*x) + outY(bufNum*y) + calc(fp32) + scaleBuf(fp32)
    int64_t xSize = DtypeSize(xDtype);
    int64_t ySize = DtypeSize(yDtype);
    int64_t perElemBytes =
        BUFFER_NUM * (xSize + ySize) + CALC_BUF_BYTES_PER_ELEM + SCALE_BUF_BYTES_PER_ELEM;
    int64_t available = ubSize - RESERVE_UB;
    int64_t baseLen = FloorAlign(available / perElemBytes, ALIGN_ELEMS);
    if (baseLen < ALIGN_ELEMS) {
        baseLen = ALIGN_ELEMS;
    }

    QuantizeTilingData tilingData;
    uint64_t tilingKey = KEY_PER_TENSOR;
    int64_t channelNum = 1;
    int64_t rowLen = 1;
    int64_t totalRows = 1;
    int64_t blockFactor = 0;
    int64_t blockTailFactor = 0;
    uint32_t numCore = 1;

    if (total == 0) {
        // empty tensor: launch a single no-op core
        tilingKey = KEY_PER_TENSOR;
        numCore = 1;
        blockFactor = 0;
        blockTailFactor = 0;
        channelNum = 1;
        rowLen = 1;
        totalRows = 1;
    } else if (scalesSize == 1) {
        // per-tensor: split total elements across cores
        tilingKey = KEY_PER_TENSOR;
        channelNum = 1;
        rowLen = 1;
        totalRows = 1;
        blockFactor = CeilDiv(total, coreNum);
        if (blockFactor <= 0) {
            blockFactor = total;
        }
        numCore = static_cast<uint32_t>(CeilDiv(total, blockFactor));
        blockTailFactor = total - blockFactor * (static_cast<int64_t>(numCore) - 1);
    } else {
        // per-channel: split rows (dimBefore*dimAxis) across cores
        tilingKey = KEY_PER_CHANNEL;
        channelNum = dimAxis;
        rowLen = dimAfter;
        totalRows = dimBefore * dimAxis;
        blockFactor = CeilDiv(totalRows, coreNum);
        if (blockFactor <= 0) {
            blockFactor = totalRows;
        }
        numCore = static_cast<uint32_t>(CeilDiv(totalRows, blockFactor));
        blockTailFactor = totalRows - blockFactor * (static_cast<int64_t>(numCore) - 1);
    }

    tilingData.set_numCore(numCore);
    tilingData.set_hasZeroPoint(hasZeroPoint ? 1U : 0U);
    tilingData.set_channelNum(channelNum);
    tilingData.set_rowLen(rowLen);
    tilingData.set_totalRows(totalRows);
    tilingData.set_totalElems(total);
    tilingData.set_blockFactor(blockFactor);
    tilingData.set_blockTailFactor(blockTailFactor);
    tilingData.set_baseLen(baseLen);
    tilingData.set_zpDtype(zpDtype);

    context->SetBlockDim(numCore);
    context->SetTilingKey(tilingKey);

    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = 0U;

    OP_LOGD(context->GetNodeName(),
            "Quantize tiling: key=%lu numCore=%u hasZp=%d channelNum=%ld rowLen=%ld totalRows=%ld total=%ld "
            "blockFactor=%ld blockTailFactor=%ld baseLen=%ld",
            tilingKey, numCore, static_cast<int>(hasZeroPoint), channelNum, rowLen, totalRows, total, blockFactor,
            blockTailFactor, baseLen);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParse4Quantize(gert::TilingParseContext* context)
{
    auto compileInfo = context->GetCompiledInfo<QuantizeCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    compileInfo->ubSize = ubSize;
    OP_CHECK_IF((compileInfo->coreNum <= 0 || compileInfo->ubSize <= 0),
                OP_LOGE(context->GetNodeName(), "Quantize TilingParse: bad platform coreNum=%ld ubSize=%lu",
                        compileInfo->coreNum, compileInfo->ubSize),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Quantize).Tiling(Tiling4Quantize).TilingParse<QuantizeCompileInfo>(TilingParse4Quantize);

} // namespace optiling
