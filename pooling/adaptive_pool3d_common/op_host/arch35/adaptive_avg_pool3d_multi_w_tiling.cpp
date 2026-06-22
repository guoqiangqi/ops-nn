/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the software repository for the full text of the License.
 */

/*!\n * \file adaptive_avg_pool3d_multi_w_tiling.cpp
 * \brief
 */

#include <cstdint>
#include <algorithm>
#include "log/log.h"
#include "util/math_util.h"
#include "error_util.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_templates_registry.h"
#include "adaptive_avg_pool3d_multi_w_tiling.h"
#include "op_common/op_host/util/platform_util.h"
#include "platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "platform/platform_info.h"
#include "register/op_impl_registry.h"

namespace optiling {

static constexpr uint64_t RESERVED_UB_SIZE = 10UL * 1024UL;
static constexpr uint64_t INDEX_BUF_SIZE = 3UL * 1024UL;
static constexpr uint64_t INDEX_BUF_NUM = 6;
static constexpr uint64_t BLOCK_SIZE = 32;
static constexpr uint64_t MAX_INPUT_W_NUM = 4095;
static constexpr uint64_t BUFFER_NUM = 2;
static constexpr uint64_t UB_UTIL_RATE = 224 * 1024;

bool AdaptiveAvgPool3dMultiWTiling::IsCapable()
{
    OP_TILING_CHECK(
        GetAndCheckDataFormat() != ge::GRAPH_SUCCESS,
        VECTOR_INNER_ERR_REPORT_TILIING(context_, "GetAndCheckDataFormat fail."), return ge::GRAPH_FAILED);

    // multi_w template only supports NCDHW format
    if (input_.dataFormat != ge::Format::FORMAT_NCDHW) {
        OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dMultiWTiling only support attr data_format NCDHW");
        return false;
    }

    if (ge::GetSizeByDataType(input_.xDtype) == 0) {
        OP_LOGE_FOR_INVALID_DTYPE(
            "AdaptiveAvgPool3d", "x", "unknown/unsupported", "[DT_FLOAT, DT_FLOAT16, DT_BF16]");
        return false;
    }

    int32_t dataTypeSize = (input_.xDtype == ge::DT_FLOAT) ? 4 : 2;
    int32_t needCast = (input_.xDtype == ge::DT_FLOAT) ? 0 : 1;

    uint64_t maxWindowWLength = (input_.wOut + input_.wIn + input_.wOut - 1) / input_.wOut;
    uint64_t alignNum = BLOCK_SIZE / dataTypeSize;
    uint64_t alignC = (input_.cIn + alignNum - 1) / alignNum * alignNum;
    uint64_t doubleC = 2 * alignC;

    uint64_t availableUb = input_.ubSize - RESERVED_UB_SIZE - INDEX_BUF_SIZE;

    // check if C is too large to fit even one row
    uint64_t tileLen = availableUb /
        (2 * dataTypeSize + sizeof(float) * (1 + needCast)) / alignNum * alignNum;
    if (doubleC > tileLen) {
        OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dMultiWTiling: C too large for multi_w mode");
        return false;
    }

    // check if we can fit at least one windowWNum
    uint64_t inputTileNum = (availableUb / alignC - dataTypeSize -
                             sizeof(float) * (1 + needCast)) / dataTypeSize;
    if (inputTileNum < maxWindowWLength) {
        OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dMultiWTiling: inputTileNum too small");
        return false;
    }

    // check UB utilization
    uint64_t windowWNum = (availableUb / alignC - sizeof(float) * needCast) /
        ((maxWindowWLength + 1) * dataTypeSize + sizeof(float));
    windowWNum = windowWNum * maxWindowWLength < MAX_INPUT_W_NUM ?
        windowWNum : MAX_INPUT_W_NUM / maxWindowWLength;
    windowWNum = windowWNum < input_.wOut ? windowWNum : input_.wOut;

    if (windowWNum == 0) {
        OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dMultiWTiling: windowWNum is 0");
        return false;
    }

    // check if UB usage is efficient enough
    uint64_t ubUsed = windowWNum * maxWindowWLength * alignC * dataTypeSize +  // inputQueue
                       windowWNum * alignC * dataTypeSize +                       // outputQueue
                       windowWNum * alignC * sizeof(float) +                      // sumBuf
                       INDEX_BUF_SIZE;                                            // indexBuf
    bool ubUseEnough = ubUsed >= UB_UTIL_RATE;

    bool isCapable = ubUseEnough;
    OP_LOGD(context_->GetNodeName(),
            "AdaptiveAvgPool3dMultiWTiling IsCapable check: %s", isCapable ? "true" : "false");
    return isCapable;
}

void AdaptiveAvgPool3dMultiWTiling::DoBlockTiling()
{
    multiWInfo.totalIdx = input_.nIn * input_.cIn * input_.dOut * input_.hOut * input_.wOut;
    multiWInfo.blockFactor = multiWInfo.totalIdx / input_.coreNum;
    multiWInfo.blockTail = multiWInfo.totalIdx % input_.coreNum;

    if (multiWInfo.blockFactor == 0) {
        multiWInfo.coreNums = multiWInfo.totalIdx;
    } else {
        multiWInfo.coreNums = input_.coreNum;
    }
}

void AdaptiveAvgPool3dMultiWTiling::ComputeUBTilingStrategy()
{
    int32_t dataTypeSize = (input_.xDtype == ge::DT_FLOAT) ? 4 : 2;
    int32_t needCast = (input_.xDtype == ge::DT_FLOAT) ? 0 : 1;

    multiWInfo.maxWindowWLength = (input_.wOut + input_.wIn + input_.wOut - 1) / input_.wOut;

    uint64_t alignNum = BLOCK_SIZE / dataTypeSize;
    uint64_t alignC = (input_.cIn + alignNum - 1) / alignNum * alignNum;

    uint64_t availableUb = input_.ubSize - RESERVED_UB_SIZE - INDEX_BUF_SIZE;

    // compute windowWNum
    uint64_t windowWNum = (availableUb / alignC - sizeof(float) * needCast) /
        ((multiWInfo.maxWindowWLength + 1) * dataTypeSize + sizeof(float));
    windowWNum = windowWNum * multiWInfo.maxWindowWLength < MAX_INPUT_W_NUM ?
        windowWNum : MAX_INPUT_W_NUM / multiWInfo.maxWindowWLength;
    multiWInfo.windowWNum = windowWNum < input_.wOut ? windowWNum : input_.wOut;

    // compute indexBufLen
    multiWInfo.indexBufLen = INDEX_BUF_SIZE / INDEX_BUF_NUM / sizeof(int64_t);

    // compute cTileLength (aligned C length)
    multiWInfo.cTileLength = alignC;
}

void AdaptiveAvgPool3dMultiWTiling::SetTilingData()
{
    AdaptivePool3DTiling::AdaptivePool3dMultiWTilingData* tilingData =
        context_->GetTilingData<AdaptivePool3dMultiWTilingData>();
    OP_CHECK_IF(tilingData == nullptr, OP_LOGE(context_->GetNodeName(), "tilingData is null"), return);

    tilingData->nc = input_.nIn * input_.cIn;
    tilingData->dimC = input_.cIn;
    tilingData->dInDim = input_.dIn;
    tilingData->hInDim = input_.hIn;
    tilingData->wInDim = input_.wIn;
    tilingData->dOutDim = input_.dOut;
    tilingData->hOutDim = input_.hOut;
    tilingData->wOutDim = input_.wOut;
    tilingData->blockFactor = multiWInfo.blockFactor;
    tilingData->blockTail = multiWInfo.blockTail;
    tilingData->coreNums = multiWInfo.coreNums;
    tilingData->windowWNum = multiWInfo.windowWNum;
    tilingData->maxWindowWLength = multiWInfo.maxWindowWLength;
    tilingData->indexBufLen = multiWInfo.indexBufLen;
    tilingData->cTileLength = multiWInfo.cTileLength;
}

void AdaptiveAvgPool3dMultiWTiling::PrintTilingData() const
{
    std::ostringstream info;
    info << "nc: " << input_.nIn * input_.cIn;
    info << ", dimC: " << input_.cIn;
    info << ", dInDim: " << input_.dIn;
    info << ", hInDim: " << input_.hIn;
    info << ", wInDim: " << input_.wIn;
    info << ", dOutDim: " << input_.dOut;
    info << ", hOutDim: " << input_.hOut;
    info << ", wOutDim: " << input_.wOut;
    info << ", coreNums: " << multiWInfo.coreNums;
    info << ", blockFactor: " << multiWInfo.blockFactor;
    info << ", blockTail: " << multiWInfo.blockTail;
    info << ", windowWNum: " << multiWInfo.windowWNum;
    info << ", maxWindowWLength: " << multiWInfo.maxWindowWLength;
    info << ", indexBufLen: " << multiWInfo.indexBufLen;
    info << ", cTileLength: " << multiWInfo.cTileLength;
    info << std::endl;

    OP_LOGI("AdaptiveAvgPool3dMultiW", "%s", info.str().c_str());
}

ge::graphStatus AdaptiveAvgPool3dMultiWTiling::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dMultiWTiling DoOpTiling start.");
    DoBlockTiling();
    ComputeUBTilingStrategy();
    SetTilingData();
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

uint64_t AdaptiveAvgPool3dMultiWTiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(TPL_MODE_3, TPL_DTYPE_0, TPL_MULTI_MODE_0, TPL_DATA_FORMAT_MODE_0);
}

ge::graphStatus AdaptiveAvgPool3dMultiWTiling::PostTiling()
{
    context_->SetBlockDim(multiWInfo.coreNums);
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool3d, AdaptiveAvgPool3dMultiWTiling, 3);

} // namespace optiling