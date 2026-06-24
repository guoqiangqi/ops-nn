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
 * \file adaptive_avg_pool3d_split_tiling.cpp
 * \brief Tiling implementation for split_c/split_w/multi_w regbase kernels (NCDHW format)
 */

#include <cctype>
#include <algorithm>
#include <sstream>
#include "log/log.h"
#include "util/math_util.h"
#include "error_util.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_templates_registry.h"
#include "adaptive_avg_pool3d_split_tiling.h"
#include "op_common/op_host/util/platform_util.h"
#include "platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "platform/platform_info.h"
#include "register/op_impl_registry.h"

namespace optiling {

static constexpr int64_t SPLIT_RESERVED_UB_SIZE = 10 * 1024;
static constexpr int64_t SPLIT_BUFFER_NUM = 2;
static constexpr int64_t SPLIT_BATCH_OUT_SIZE = 1024;
static constexpr int64_t FLOAT32_BYTES = 4;
static constexpr int64_t FLOAT16_BYTES = 2;
static constexpr int64_t BLOCK_SIZE = 32;
static constexpr int64_t MAX_INPUT_TILE_NUM = 4095;
static constexpr int64_t MAX_INPUT_W_NUM = 4095;

static constexpr uint64_t MODE_SPLIT_C = 3;  // TPL_MODE_3
static constexpr uint64_t MODE_SPLIT_W = 4;  // TPL_MODE_4
static constexpr uint64_t MODE_MULTI_W = 5;  // TPL_MODE_5

bool AdaptiveAvgPool3dSplitTiling::IsCapable()
{
    OP_TILING_CHECK(
        GetAndCheckDataFormat() != ge::GRAPH_SUCCESS,
        VECTOR_INNER_ERR_REPORT_TILIING(context_, "GetAndCheckDataFormat fail."), return false);

    if (input_.dataFormat != ge::Format::FORMAT_NCDHW) {
        OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dSplitTiling only supports NCDHW format.");
        return false;
    }

    // This tiling handles cases where kernel size is small (< 350 threshold)
    // and the para_pool tiling is not suitable
    uint64_t kernelDMax = CalKernelSizeOneDimMax(input_.dIn, input_.dOut);
    uint64_t kernelHMax = CalKernelSizeOneDimMax(input_.hIn, input_.hOut);
    uint64_t kernelWMax = CalKernelSizeOneDimMax(input_.wIn, input_.wOut);
    uint64_t kernelMaxDHW = kernelDMax * kernelHMax * kernelWMax;

    // This is a fallback tiling: always capable for NCDHW format
    bool isCapable = true;
    OP_LOGD(
        context_->GetNodeName(), "AdaptiveAvgPool3dSplitTiling IsCapable: %s, kernelMaxDHW=%lu",
        isCapable ? "true" : "false", kernelMaxDHW);
    return isCapable;
}

void AdaptiveAvgPool3dSplitTiling::DoBlockTiling()
{
    int64_t totalOutput = input_.nIn * input_.dOut * input_.hOut * input_.wOut;
    splitInfo_.blockFactor = totalOutput / input_.coreNum;
    splitInfo_.blockTail = totalOutput % input_.coreNum;

    if (splitInfo_.blockFactor == 0) {
        splitInfo_.coreNums = totalOutput;
    } else {
        splitInfo_.coreNums = input_.coreNum;
    }
}

void AdaptiveAvgPool3dSplitTiling::ComputeUBStrategy()
{
    int64_t dataTypeSize = (input_.xDtype == ge::DT_FLOAT) ? FLOAT32_BYTES : FLOAT16_BYTES;

    int64_t ubAvailable = input_.ubSize - SPLIT_RESERVED_UB_SIZE -
                          SPLIT_BATCH_OUT_SIZE * dataTypeSize;

    int64_t alignNum = BLOCK_SIZE / dataTypeSize;
    int64_t alignC = Ops::Base::CeilAlign(static_cast<uint64_t>(input_.cIn), static_cast<uint64_t>(alignNum));

    // Max kernel W size
    splitInfo_.maxWindowWLength = (input_.wIn + input_.wOut - 1) / input_.wOut;
    int64_t kernelDMax = CalKernelSizeOneDimMax(input_.dIn, input_.dOut);
    int64_t kernelHMax = CalKernelSizeOneDimMax(input_.hIn, input_.hOut);

    // Calculate available UB for input+computation buffers
    // Buffers needed: inputQue (2 * cTile * maxSpatial * T), transUB/sumUB (cTile * float)
    int64_t maxSpatialPerTile = kernelDMax * kernelHMax * splitInfo_.maxWindowWLength;

    // Try to fit all channels with full spatial window
    int64_t tileLenPerC = SPLIT_BUFFER_NUM * maxSpatialPerTile * dataTypeSize +
                          maxSpatialPerTile * FLOAT32_BYTES +
                          FLOAT32_BYTES;

    int64_t cTileMax = ubAvailable / tileLenPerC;
    if (cTileMax < 1) cTileMax = 1;

    if (cTileMax < alignC) {
        // SPLIT_C mode: C doesn't fit in one tile
        splitInfo_.splitMode = MODE_SPLIT_C;
        splitInfo_.cTileLength = (cTileMax / alignNum) * alignNum;
        if (splitInfo_.cTileLength < 1) splitInfo_.cTileLength = 1;
        splitInfo_.maxCount = maxSpatialPerTile;
        OP_LOGD(context_->GetNodeName(), "Split mode: SPLIT_C, cTile=%ld", splitInfo_.cTileLength);
        return;
    }

    // C fits. Check if full spatial window fits
    int64_t fullSpatialSize = SPLIT_BUFFER_NUM * alignC * maxSpatialPerTile * dataTypeSize +
                              alignC * maxSpatialPerTile * FLOAT32_BYTES +
                              alignC * FLOAT32_BYTES;

    if (fullSpatialSize > ubAvailable) {
        // SPLIT_W mode: need to tile the W dimension
        splitInfo_.splitMode = MODE_SPLIT_W;
        splitInfo_.cTileLength = alignC;

        int64_t inputTileNum = (ubAvailable - alignC * FLOAT32_BYTES) /
                               (SPLIT_BUFFER_NUM * alignC * dataTypeSize + alignC * FLOAT32_BYTES);
        inputTileNum = inputTileNum / (kernelDMax * kernelHMax);
        if (inputTileNum < 1) inputTileNum = 1;
        if (inputTileNum > MAX_INPUT_TILE_NUM) inputTileNum = MAX_INPUT_TILE_NUM;

        splitInfo_.inputTileNum = inputTileNum;
        splitInfo_.maxCount = kernelDMax * kernelHMax * inputTileNum;
        OP_LOGD(context_->GetNodeName(), "Split mode: SPLIT_W, inputTileNum=%ld", splitInfo_.inputTileNum);
        return;
    }

    // Full spatial window fits. Check if multi-W is possible
    int64_t extraPerW = alignC * splitInfo_.maxWindowWLength * dataTypeSize * SPLIT_BUFFER_NUM +
                        alignC * FLOAT32_BYTES;
    int64_t remainUb = ubAvailable - fullSpatialSize;
    int64_t windowWNum = remainUb / extraPerW + 1;

    if (windowWNum > static_cast<int64_t>(input_.wOut)) windowWNum = input_.wOut;
    if (windowWNum * splitInfo_.maxWindowWLength > MAX_INPUT_W_NUM) {
        windowWNum = MAX_INPUT_W_NUM / splitInfo_.maxWindowWLength;
    }

    if (windowWNum > 1) {
        splitInfo_.splitMode = MODE_MULTI_W;
        splitInfo_.cTileLength = alignC;
        splitInfo_.windowWNum = windowWNum;
        splitInfo_.maxCount = maxSpatialPerTile;
        OP_LOGD(context_->GetNodeName(), "Split mode: MULTI_W, windowWNum=%ld", splitInfo_.windowWNum);
    } else {
        // Single window mode, effectively split_c with full C
        splitInfo_.splitMode = MODE_SPLIT_C;
        splitInfo_.cTileLength = alignC;
        splitInfo_.maxCount = maxSpatialPerTile;
        OP_LOGD(context_->GetNodeName(), "Split mode: SPLIT_C (full C), cTile=%ld", splitInfo_.cTileLength);
    }
}

void AdaptiveAvgPool3dSplitTiling::SetTilingData()
{
    AdaptivePool3DTiling::AdaptivePool3dSplitTilingData* tilingData =
        context_->GetTilingData<AdaptivePool3dSplitTilingData>();

    tilingData->dimN = input_.nIn;
    tilingData->dimC = input_.cIn;
    tilingData->inD = input_.dIn;
    tilingData->inH = input_.hIn;
    tilingData->inW = input_.wIn;
    tilingData->outD = input_.dOut;
    tilingData->outH = input_.hOut;
    tilingData->outW = input_.wOut;
    tilingData->coreNums = splitInfo_.coreNums;
    tilingData->blockFactor = splitInfo_.blockFactor;
    tilingData->blockTail = splitInfo_.blockTail;
    tilingData->cTileLength = splitInfo_.cTileLength;
    tilingData->maxCount = splitInfo_.maxCount;
    tilingData->windowWNum = splitInfo_.windowWNum;
    tilingData->maxWindowWLength = splitInfo_.maxWindowWLength;
    tilingData->inputTileNum = splitInfo_.inputTileNum;
    tilingData->splitMode = splitInfo_.splitMode;
}

void AdaptiveAvgPool3dSplitTiling::PrintTilingData() const
{
    std::ostringstream info;
    info << "dimN: " << input_.nIn;
    info << ", dimC: " << input_.cIn;
    info << ", inD: " << input_.dIn;
    info << ", inH: " << input_.hIn;
    info << ", inW: " << input_.wIn;
    info << ", outD: " << input_.dOut;
    info << ", outH: " << input_.hOut;
    info << ", outW: " << input_.wOut;
    info << ", coreNums: " << splitInfo_.coreNums;
    info << ", blockFactor: " << splitInfo_.blockFactor;
    info << ", blockTail: " << splitInfo_.blockTail;
    info << ", cTileLength: " << splitInfo_.cTileLength;
    info << ", maxCount: " << splitInfo_.maxCount;
    info << ", windowWNum: " << splitInfo_.windowWNum;
    info << ", maxWindowWLength: " << splitInfo_.maxWindowWLength;
    info << ", inputTileNum: " << splitInfo_.inputTileNum;
    info << ", splitMode: " << splitInfo_.splitMode;
    info << std::endl;

    OP_LOGI("AdaptiveAvgPool3dSplit", "%s", info.str().c_str());
}

ge::graphStatus AdaptiveAvgPool3dSplitTiling::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dSplitTiling DoOpTiling start.");
    DoBlockTiling();
    ComputeUBStrategy();
    SetTilingData();
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dSplitTiling::PostTiling()
{
    context_->SetBlockDim(splitInfo_.coreNums);
    return ge::GRAPH_SUCCESS;
}

uint64_t AdaptiveAvgPool3dSplitTiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(splitInfo_.splitMode, TPL_DTYPE_0, TPL_MULTI_MODE_0, TPL_DATA_FORMAT_MODE_0);
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool3d, AdaptiveAvgPool3dSplitTiling, 2);

} // namespace optiling
