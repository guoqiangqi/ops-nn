/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/pooling_tiling_data.h"
#include "../op_kernel/pooling_tiling_key.h"

namespace optiling {

namespace {

constexpr size_t IDX_MODE = 0;
constexpr size_t IDX_GLOBAL_POOLING = 1;
constexpr size_t IDX_WINDOW_H = 2;
constexpr size_t IDX_WINDOW_W = 3;
constexpr size_t IDX_STRIDE_H = 4;
constexpr size_t IDX_STRIDE_W = 5;
constexpr size_t IDX_PAD_LEFT = 6;
constexpr size_t IDX_PAD_RIGHT = 7;
constexpr size_t IDX_PAD_TOP = 8;
constexpr size_t IDX_PAD_BOTTOM = 9;
constexpr size_t IDX_CEIL_MODE = 10;
constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr uint32_t MAX_TILE_C = 8192U;

static uint32_t AlignUp(uint32_t value, uint32_t align)
{
    return (value + align - 1) / align * align;
}

static int64_t GetIntAttr(const gert::RuntimeAttrs* attrs, size_t idx, int64_t defaultValue)
{
    if (attrs == nullptr) {
        return defaultValue;
    }
    const int64_t* value = attrs->GetInt(idx);
    return (value == nullptr) ? defaultValue : *value;
}

static bool GetBoolAttr(const gert::RuntimeAttrs* attrs, size_t idx, bool defaultValue)
{
    if (attrs == nullptr) {
        return defaultValue;
    }
    const bool* value = attrs->GetBool(idx);
    return (value == nullptr) ? defaultValue : *value;
}

static int64_t CalcOutDim(int64_t input, int64_t padBefore, int64_t padAfter,
    int64_t window, int64_t stride, bool ceilMode)
{
    if (input <= 0 || window <= 0 || stride <= 0) {
        return 0;
    }
    int64_t numerator = input + padBefore + padAfter - window;
    if (numerator < 0) {
        return 0;
    }
    if (ceilMode) {
        return (numerator + stride - 1) / stride + 1;
    }
    return numerator / stride + 1;
}

static ge::graphStatus GetCoreNum(gert::TilingContext* context, uint32_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    int64_t aivCoreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(aivCoreNum <= 0, OP_LOGE(context, "Pooling coreNum is invalid"), return ge::GRAPH_FAILED);
    coreNum = static_cast<uint32_t>(aivCoreNum);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SetWorkspace(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

}  // namespace

static ge::graphStatus PoolingTilingFunc(gert::TilingContext* context)
{
    uint32_t coreNum = 1;
    OP_CHECK_IF(GetCoreNum(context, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "Pooling get core num failed"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(SetWorkspace(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "Pooling set workspace failed"), return ge::GRAPH_FAILED);

    const gert::StorageShape* xShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapePtr);
    const gert::Shape inputShape = xShapePtr->GetStorageShape();
    OP_CHECK_IF(inputShape.GetDimNum() != 4,
        OP_LOGE(context, "Pooling input must be 4D NHWC"), return ge::GRAPH_FAILED);

    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    const uint32_t batch = static_cast<uint32_t>(inputShape.GetDim(0));
    const uint32_t height = static_cast<uint32_t>(inputShape.GetDim(1));
    const uint32_t width = static_cast<uint32_t>(inputShape.GetDim(2));
    const uint32_t channels = static_cast<uint32_t>(inputShape.GetDim(3));

    const uint32_t mode = static_cast<uint32_t>(GetIntAttr(attrs, IDX_MODE, 0));
    const bool globalPoolingBool = GetBoolAttr(attrs, IDX_GLOBAL_POOLING, false);
    const uint32_t globalPooling = globalPoolingBool ? 1U : 0U;
    const uint32_t windowH = static_cast<uint32_t>(GetIntAttr(attrs, IDX_WINDOW_H, 3));
    const uint32_t windowW = static_cast<uint32_t>(GetIntAttr(attrs, IDX_WINDOW_W, 3));
    const uint32_t strideH = static_cast<uint32_t>(GetIntAttr(attrs, IDX_STRIDE_H, 2));
    const uint32_t strideW = static_cast<uint32_t>(GetIntAttr(attrs, IDX_STRIDE_W, 2));
    const uint32_t padLeft = static_cast<uint32_t>(GetIntAttr(attrs, IDX_PAD_LEFT, 0));
    const uint32_t padRight = static_cast<uint32_t>(GetIntAttr(attrs, IDX_PAD_RIGHT, 0));
    const uint32_t padTop = static_cast<uint32_t>(GetIntAttr(attrs, IDX_PAD_TOP, 0));
    const uint32_t padBottom = static_cast<uint32_t>(GetIntAttr(attrs, IDX_PAD_BOTTOM, 0));
    const bool ceilModeBool = GetBoolAttr(attrs, IDX_CEIL_MODE, false);
    const uint32_t ceilMode = ceilModeBool ? 1U : 0U;

    OP_CHECK_IF(mode > 1U, OP_LOGE(context, "Pooling only supports mode 0(max) and 1(avg)"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF((!globalPoolingBool) && (windowH == 0U || windowW == 0U || strideH == 0U || strideW == 0U),
        OP_LOGE(context, "Pooling window and stride must be positive"), return ge::GRAPH_FAILED);

    const uint32_t outH = globalPoolingBool ? 1U : static_cast<uint32_t>(
        CalcOutDim(height, padTop, padBottom, windowH, strideH, ceilModeBool));
    const uint32_t outW = globalPoolingBool ? 1U : static_cast<uint32_t>(
        CalcOutDim(width, padLeft, padRight, windowW, strideW, ceilModeBool));

    uint64_t totalTasks64 = static_cast<uint64_t>(batch) * outH * outW;
    OP_CHECK_IF(totalTasks64 > UINT32_MAX,
        OP_LOGE(context, "Pooling total tasks exceed uint32 range"), return ge::GRAPH_FAILED);
    const uint32_t totalTasks = static_cast<uint32_t>(totalTasks64);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType dataType = inputDesc->GetDataType();
    uint32_t dtypeSize = 2U;
    uint32_t tilingKey = POOLING_TPL_SCH_MODE_FP16;
    if (dataType == ge::DT_FLOAT) {
        dtypeSize = 4U;
        tilingKey = POOLING_TPL_SCH_MODE_FP32;
    } else if (dataType == ge::DT_INT8) {
        dtypeSize = 1U;
        tilingKey = POOLING_TPL_SCH_MODE_INT8;
    } else if (dataType != ge::DT_FLOAT16) {
        OP_LOGE(context, "Pooling unsupported dtype");
        return ge::GRAPH_FAILED;
    }

    const uint32_t elemAlign = 32U / dtypeSize;
    uint32_t tileC = AlignUp(channels == 0U ? 1U : channels, elemAlign);
    if (tileC > MAX_TILE_C) {
        tileC = MAX_TILE_C;
    }

    uint32_t usedCoreNum = 1U;
    uint32_t baseTasks = 0U;
    uint32_t pivot = 0U;
    if (totalTasks > 0U) {
        usedCoreNum = (totalTasks < coreNum) ? totalTasks : coreNum;
        baseTasks = totalTasks / usedCoreNum;
        pivot = totalTasks % usedCoreNum;
    }

    PoolingTilingData* tiling = context->GetTilingData<PoolingTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->batch = batch;
    tiling->height = height;
    tiling->width = width;
    tiling->channels = channels;
    tiling->outH = outH;
    tiling->outW = outW;
    tiling->mode = mode;
    tiling->globalPooling = globalPooling;
    tiling->windowH = windowH;
    tiling->windowW = windowW;
    tiling->strideH = strideH;
    tiling->strideW = strideW;
    tiling->padLeft = padLeft;
    tiling->padRight = padRight;
    tiling->padTop = padTop;
    tiling->padBottom = padBottom;
    tiling->ceilMode = ceilMode;
    tiling->tileC = tileC;
    tiling->baseTasks = baseTasks;
    tiling->pivot = pivot;

    const uint32_t denom = globalPoolingBool ? (height * width) : (windowH * windowW);
    tiling->windowRecip = (denom > 0U) ? (1.0f / static_cast<float>(denom)) : 0.0f;

    context->SetBlockDim(usedCoreNum);
    context->SetTilingKey(GET_TPL_TILING_KEY(tilingKey));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Pooling).Tiling(PoolingTilingFunc);

}  // namespace optiling
