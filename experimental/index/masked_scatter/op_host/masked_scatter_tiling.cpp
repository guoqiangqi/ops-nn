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
 * \file masked_scatter_tiling.cpp
 * \brief
 */
#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling_base/tiling_templates_registry.h"
#include "../op_kernel/masked_scatter_tiling_data.h"
#include "../op_kernel/masked_scatter_tiling_key.h"

namespace optiling {
using namespace Ops::NN::OpTiling;

struct MaskedScatterCompileInfo {};

constexpr int64_t MAX_VEC_PROCESS_NUM = 64;
constexpr int64_t TASK_ALIGN = 4096;

static int64_t MaskedScatterCeilDiv(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

static int64_t MaskedScatterAlignDiv(int64_t a, int64_t b)
{
    return MaskedScatterCeilDiv(a, b) * b;
}

static int64_t GetTaskBlockSize(int64_t numElemX, int64_t coreNum)
{
    int64_t blockSizeAligned = MAX_VEC_PROCESS_NUM;
    if (coreNum != 0) {
        int64_t blockSize = numElemX / coreNum;
        blockSizeAligned = MaskedScatterAlignDiv(blockSize, MAX_VEC_PROCESS_NUM);
    }
    if (numElemX >= coreNum * TASK_ALIGN) {
        blockSizeAligned = TASK_ALIGN;
    }
    if (numElemX <= MAX_VEC_PROCESS_NUM) {
        blockSizeAligned = MAX_VEC_PROCESS_NUM;
    }
    return blockSizeAligned;
}

static uint32_t GetActiveBlockDim(int64_t numElemX, int64_t coreNum)
{
    if (numElemX <= 0) {
        return 1;
    }
    int64_t taskBlockSize = GetTaskBlockSize(numElemX, coreNum);
    int64_t taskNum = MaskedScatterCeilDiv(numElemX, taskBlockSize);
    int64_t activeBlockDim = taskNum < coreNum ? taskNum : coreNum;
    return static_cast<uint32_t>(activeBlockDim);
}

// 获取平台信息如ubSize, coreNum
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 获取shape信息
static ge::graphStatus GetShapeInfo(gert::TilingContext* context, int64_t& numElemX, int64_t& numElemUpdates)
{
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    numElemX = inputX->GetStorageShape().GetShapeSize();

    auto inputUpdates = context->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputUpdates);
    numElemUpdates = inputUpdates->GetStorageShape().GetShapeSize();

    return ge::GRAPH_SUCCESS;
}

// 获取属性，shape信息
static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context)
{
    // dtype校验
    const std::set<ge::DataType> supportedDtype = {
        ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_UINT8, ge::DT_INT8,
        ge::DT_INT16, ge::DT_INT32, ge::DT_BOOL, ge::DT_BF16};
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dataType = inputDesc->GetDataType();
    if (supportedDtype.count(dataType) == 0) {
        OP_LOGE(context, "invalid dtype");
        return ge::GRAPH_FAILED;
    }

    // mask dtype校验
    auto maskDesc = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, maskDesc);
    if (maskDesc->GetDataType() != ge::DT_BOOL) {
        OP_LOGE(context, "mask dtype must be bool");
        return ge::GRAPH_FAILED;
    }

    // x, updates, y dtype一致性校验
    auto updatesDesc = context->GetInputDesc(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, updatesDesc);
    auto outputDesc = context->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputDesc);
    if (dataType != updatesDesc->GetDataType() || dataType != outputDesc->GetDataType()) {
        OP_LOGE(context, "x, updates and y must have the same dtype");
        return ge::GRAPH_FAILED;
    }

    // shape校验
    auto xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    auto maskShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, maskShape);
    auto yShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    if (xShape->GetStorageShape() != maskShape->GetStorageShape() ||
        xShape->GetStorageShape() != yShape->GetStorageShape()) {
        OP_LOGE(context, "x, mask and y must have the same shape");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

// tiling 分发入口
static ge::graphStatus MaskedScatterTilingFunc(gert::TilingContext* context)
{
    // 1. platform
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    // 2. shapes & dtype
    int64_t numElemX = 0;
    int64_t numElemUpdates = 0;
    OP_CHECK_IF(GetShapeInfo(context, numElemX, numElemUpdates) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetShapeInfo error"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetShapeAttrsInfo(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);

    // 3. write tiling data
    MaskedScatterTilingData* tiling = context->GetTilingData<MaskedScatterTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(MaskedScatterTilingData), 0, sizeof(MaskedScatterTilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    tiling->numElemX = numElemX;
    tiling->numElemMask = numElemX;
    tiling->numElemUpdates = numElemUpdates;
    tiling->tilingCoreNum = coreNum;

    context->SetBlockDim(GetActiveBlockDim(numElemX, coreNum));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForMaskedScatter([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MaskedScatter)
    .Tiling(MaskedScatterTilingFunc)
    .TilingParse<MaskedScatterCompileInfo>(TilingParseForMaskedScatter);
} // namespace optiling
