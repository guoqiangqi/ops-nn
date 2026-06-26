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
 * \file adaptive_avg_pool3d_split_w_tiling.cpp
 * \brief
 */

#include <cstdint>
#include <sstream>
#include "adaptive_avg_pool3d_split_w_tiling.h"

namespace optiling {

constexpr uint64_t SPLIT_W_RESERVE_UB_SIZE = 10UL * 1024UL;
constexpr uint64_t SPLIT_W_MAX_INPUT_TILE_NUM = 4095;
// UB size cap for template selection compatibility with 910 (128KB UB)
constexpr uint64_t SPLIT_W_COMPAT_UB_CAP = 128UL * 1024UL;
constexpr uint64_t SPLIT_W_COMPAT_INDEX_BUF_SIZE = 3UL * 1024UL;

bool AdaptiveAvgPool3dSplitWTiling::IsCapable()
{
    OP_TILING_CHECK(
        GetAndCheckDataFormat() != ge::GRAPH_SUCCESS,
        VECTOR_INNER_ERR_REPORT_TILIING(context_, "GetAndCheckDataFormat fail."), return false);
    if (input_.dataFormat != ge::Format::FORMAT_NDHWC) {
        OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dSplitWTiling only support NDHWC format");
        return false;
    }

    if (ge::GetSizeByDataType(input_.xDtype) == 0) {
        return false;
    }

    splitWInfo_.alignNum = Ops::Base::GetUbBlockSize(context_) / ge::GetSizeByDataType(input_.xDtype);
    uint64_t cappedUbSize = input_.ubSize > SPLIT_W_COMPAT_UB_CAP ? SPLIT_W_COMPAT_UB_CAP : input_.ubSize;
    splitWInfo_.availableUbSize = cappedUbSize - SPLIT_W_RESERVE_UB_SIZE - SPLIT_W_COMPAT_INDEX_BUF_SIZE;

    int32_t dataTypeSize = ge::GetSizeByDataType(input_.xDtype);
    int32_t needCast = (input_.xDtype == ge::DT_FLOAT) ? 0 : 1;

    uint64_t alignC = Ops::Base::CeilAlign(input_.cIn, splitWInfo_.alignNum);

    // Check that C fits in UB (not split_c mode)
    uint64_t tileLen =
        splitWInfo_.availableUbSize /
        (2UL * static_cast<uint64_t>(dataTypeSize) + sizeof(float) * static_cast<uint64_t>(1 + needCast)) /
        splitWInfo_.alignNum * splitWInfo_.alignNum;

    uint64_t doubleC = 2UL * alignC;
    if (doubleC > tileLen) {
        OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dSplitWTiling: C too large, use split_c mode");
        return false;
    }

    splitWInfo_.maxWindowWLength = (input_.wOut + input_.wIn + input_.wOut - 1UL) / input_.wOut;

    // split_w: can hold inputTileNum copies of alignC in input buffer
    // Need: input (inputTileNum * alignC * dataTypeSize) + output (alignC * dataTypeSize) +
    //        sum (alignC * float) + cast (alignC * float * needCast)
    uint64_t inputTileNum = (splitWInfo_.availableUbSize / alignC -
                              static_cast<uint64_t>(dataTypeSize) -
                              sizeof(float) * static_cast<uint64_t>(1 + needCast)) /
                             static_cast<uint64_t>(dataTypeSize);

    if (inputTileNum == 0UL) {
        OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dSplitWTiling: UB too small");
        return false;
    }

    // split_w is used when inputTileNum < maxWindowWLength (can't fit all W inputs at once)
    if (inputTileNum >= splitWInfo_.maxWindowWLength) {
        OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dSplitWTiling: enough UB for multi_w mode");
        return false;
    }

    splitWInfo_.inputTileNum = inputTileNum < SPLIT_W_MAX_INPUT_TILE_NUM ?
        inputTileNum : SPLIT_W_MAX_INPUT_TILE_NUM;

    bool isCapable = splitWInfo_.inputTileNum > 0;
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dSplitWTiling IsCapable: %s", isCapable ? "true" : "false");
    return isCapable;
}

void AdaptiveAvgPool3dSplitWTiling::ComputeCoreTiling()
{
    uint64_t outputNum = input_.nIn * input_.dOut * input_.hOut * input_.wOut;
    if (outputNum <= input_.coreNum) {
        splitWInfo_.formerNum = outputNum;
        splitWInfo_.formerLength = 1UL;
        splitWInfo_.tailLength = 0UL;
        splitWInfo_.useCoreNum = outputNum;
    } else if (outputNum % input_.coreNum == 0UL) {
        splitWInfo_.formerNum = input_.coreNum;
        splitWInfo_.formerLength = outputNum / input_.coreNum;
        splitWInfo_.tailLength = 0UL;
        splitWInfo_.useCoreNum = input_.coreNum;
    } else {
        splitWInfo_.formerNum = outputNum % input_.coreNum;
        splitWInfo_.formerLength = outputNum / input_.coreNum + 1UL;
        splitWInfo_.tailLength = outputNum / input_.coreNum;
        splitWInfo_.useCoreNum = input_.coreNum;
    }
}

void AdaptiveAvgPool3dSplitWTiling::ComputeUBTiling()
{
    // inputTileNum already computed in IsCapable
}

void AdaptiveAvgPool3dSplitWTiling::SetTilingData()
{
    AdaptivePool3DTiling::AdaptivePool3dSplitWTilingData* tilingData =
        context_->GetTilingData<AdaptivePool3dSplitWTilingData>();
    OP_CHECK_IF(tilingData == nullptr, OP_LOGE(context_->GetNodeName(), "tilingData is null"), return);

    tilingData->dimC = input_.cIn;
    tilingData->inD = input_.dIn;
    tilingData->inH = input_.hIn;
    tilingData->inW = input_.wIn;
    tilingData->outD = input_.dOut;
    tilingData->outH = input_.hOut;
    tilingData->outW = input_.wOut;
    tilingData->formerLength = splitWInfo_.formerLength;
    tilingData->formerNum = splitWInfo_.formerNum;
    tilingData->tailLength = splitWInfo_.tailLength;
    tilingData->inputTileNum = splitWInfo_.inputTileNum;
    tilingData->useCoreNum = splitWInfo_.useCoreNum;
}

void AdaptiveAvgPool3dSplitWTiling::PrintTilingData() const
{
    std::ostringstream info;
    info << "dimC: " << input_.cIn;
    info << ", inputTileNum: " << splitWInfo_.inputTileNum;
    info << ", useCoreNum: " << splitWInfo_.useCoreNum;
    info << ", inD: " << input_.dIn;
    info << ", inH: " << input_.hIn;
    info << ", inW: " << input_.wIn;
    info << ", outD: " << input_.dOut;
    info << ", outH: " << input_.hOut;
    info << ", outW: " << input_.wOut;
    info << ", formerLength: " << splitWInfo_.formerLength;
    info << ", formerNum: " << splitWInfo_.formerNum;
    info << ", tailLength: " << splitWInfo_.tailLength;
    info << std::endl;

    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

ge::graphStatus AdaptiveAvgPool3dSplitWTiling::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dSplitWTiling DoOpTiling start.");
    ComputeCoreTiling();
    SetTilingData();
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

uint64_t AdaptiveAvgPool3dSplitWTiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(TPL_MODE_5, TPL_DTYPE_0, TPL_MULTI_MODE_0, TPL_DATA_FORMAT_MODE_0);
}

ge::graphStatus AdaptiveAvgPool3dSplitWTiling::PostTiling()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dSplitWTiling PostTiling start.");
    context_->SetBlockDim(splitWInfo_.useCoreNum);
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool3d, AdaptiveAvgPool3dSplitWTiling, 4);
} // namespace optiling
