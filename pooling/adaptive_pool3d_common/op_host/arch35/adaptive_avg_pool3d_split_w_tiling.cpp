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

constexpr uint64_t SPLIT_W_RESERVE_UB_SIZE = 0;
constexpr uint64_t SPLIT_W_TRANS_ADDR_LEN = 16;
constexpr uint64_t SPLIT_W_DOUBLE = 2;
constexpr uint64_t SPLIT_W_MAX_INPUT_TILE_NUM = 4095;

namespace optiling {

bool AdaptiveAvgPool3dSplitWTiling::IsCapable()
{
    OP_TILING_CHECK(
        GetAndCheckDataFormat() != ge::GRAPH_SUCCESS,
        VECTOR_INNER_ERR_REPORT_TILIING(context_, "GetAndCheckDataFormat fail."), return false);
    if (input_.dataFormat != ge::Format::FORMAT_NCDHW) {
        OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dSplitWTiling only support NCDHW");
        return false;
    }
    if (ge::GetSizeByDataType(input_.xDtype) == 0) {
        return false;
    }

    splitWInfo_.vfLen = Ops::Base::GetVRegSize(context_) / ge::GetSizeByDataType(input_.xDtype);
    splitWInfo_.alignNum = Ops::Base::GetUbBlockSize(context_) / ge::GetSizeByDataType(input_.xDtype);
    splitWInfo_.availableUbSize = input_.ubSize - SPLIT_W_RESERVE_UB_SIZE;
    splitWInfo_.ncFactor = splitWInfo_.vfLen;

    bool isNcLenEnough = input_.nIn * input_.cIn >= (splitWInfo_.vfLen / SPLIT_W_DOUBLE);
    if (!isNcLenEnough) {
        OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dSplitWTiling: NC too small for transpose");
        return false;
    }

    splitWInfo_.maxWindowWLength = CalKernelSizeOneDimMax(input_.wIn, input_.wOut);

    uint64_t vlNum = splitWInfo_.vfLen;
    uint64_t dtSize = ge::GetSizeByDataType(input_.xDtype);

    uint64_t fixedSize = vlNum * sizeof(float) +
                         vlNum * SPLIT_W_TRANS_ADDR_LEN * SPLIT_W_DOUBLE * sizeof(float);
    if (fixedSize >= splitWInfo_.availableUbSize) {
        OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dSplitWTiling: UB cannot fit fixed buffers");
        return false;
    }

    uint64_t perTileSize = vlNum * splitWInfo_.alignNum * (dtSize + SPLIT_W_DOUBLE * sizeof(float));
    uint64_t inputTileNum = (splitWInfo_.availableUbSize - fixedSize) / perTileSize;
    if (inputTileNum < 1) {
        OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dSplitWTiling: UB cannot fit even 1 W tile");
        return false;
    }

    if (inputTileNum >= splitWInfo_.maxWindowWLength) {
        OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dSplitWTiling: full W fits, not split_w case");
        return false;
    }

    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dSplitWTiling IsCapable: true");
    return true;
}

void AdaptiveAvgPool3dSplitWTiling::ComputeInputTileNum()
{
    uint64_t vlNum = splitWInfo_.vfLen;
    uint64_t dtSize = ge::GetSizeByDataType(input_.xDtype);

    uint64_t fixedSize = vlNum * sizeof(float) +
                         vlNum * SPLIT_W_TRANS_ADDR_LEN * SPLIT_W_DOUBLE * sizeof(float);
    uint64_t perTileSize = vlNum * splitWInfo_.alignNum * (dtSize + SPLIT_W_DOUBLE * sizeof(float));
    uint64_t inputTileNum = (splitWInfo_.availableUbSize - fixedSize) / perTileSize;

    if (inputTileNum > SPLIT_W_MAX_INPUT_TILE_NUM) {
        inputTileNum = SPLIT_W_MAX_INPUT_TILE_NUM;
    }
    if (inputTileNum == 0) {
        inputTileNum = 1;
    }

    splitWInfo_.inputTileNum = inputTileNum;
    splitWInfo_.maxInputSize = vlNum * Ops::Base::CeilAlign(inputTileNum, splitWInfo_.alignNum);
}

void AdaptiveAvgPool3dSplitWTiling::ComputeCoreDistribution()
{
    uint64_t totalSpatialPoints = input_.dOut * input_.hOut * input_.wOut;

    if (totalSpatialPoints <= input_.coreNum) {
        splitWInfo_.formerNum = totalSpatialPoints;
        splitWInfo_.formerLength = 1;
        splitWInfo_.tailLength = 0;
        splitWInfo_.useCoreNum = totalSpatialPoints;
    } else if (totalSpatialPoints % input_.coreNum == 0) {
        splitWInfo_.formerNum = input_.coreNum;
        splitWInfo_.formerLength = totalSpatialPoints / input_.coreNum;
        splitWInfo_.tailLength = 0;
        splitWInfo_.useCoreNum = input_.coreNum;
    } else {
        splitWInfo_.formerNum = totalSpatialPoints % input_.coreNum;
        splitWInfo_.formerLength = totalSpatialPoints / input_.coreNum + 1;
        splitWInfo_.tailLength = totalSpatialPoints / input_.coreNum;
        splitWInfo_.useCoreNum = input_.coreNum;
    }
}

ge::graphStatus AdaptiveAvgPool3dSplitWTiling::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dSplitWTiling DoOpTiling start.");

    splitWInfo_.ncOuter = Ops::Base::CeilDiv(input_.nIn * input_.cIn, splitWInfo_.ncFactor);
    splitWInfo_.ncTail = input_.nIn * input_.cIn - (splitWInfo_.ncOuter - 1) * splitWInfo_.ncFactor;

    ComputeInputTileNum();
    ComputeCoreDistribution();
    SetTilingData();
    PrintTilingData();

    return ge::GRAPH_SUCCESS;
}

void AdaptiveAvgPool3dSplitWTiling::SetTilingData()
{
    AdaptivePool3DTiling::AdaptivePool3dSplitWTilingData* tilingData =
        context_->GetTilingData<AdaptivePool3dSplitWTilingData>();
    OP_CHECK_IF(tilingData == nullptr, OP_LOGE(context_->GetNodeName(), "tilingData is null"), return);

    tilingData->dIn = input_.dIn;
    tilingData->hIn = input_.hIn;
    tilingData->wIn = input_.wIn;
    tilingData->dOut = input_.dOut;
    tilingData->hOut = input_.hOut;
    tilingData->wOut = input_.wOut;
    tilingData->useCoreNum = splitWInfo_.useCoreNum;
    tilingData->formerLength = splitWInfo_.formerLength;
    tilingData->formerNum = splitWInfo_.formerNum;
    tilingData->tailLength = splitWInfo_.tailLength;
    tilingData->ncFactor = splitWInfo_.ncFactor;
    tilingData->ncOuter = splitWInfo_.ncOuter;
    tilingData->ncTail = splitWInfo_.ncTail;
    tilingData->maxInputSize = splitWInfo_.maxInputSize;
    tilingData->inputTileNum = splitWInfo_.inputTileNum;
}

void AdaptiveAvgPool3dSplitWTiling::PrintTilingData() const
{
    std::ostringstream info;
    info << "nc: " << input_.nIn * input_.cIn;
    info << ", useCoreNum: " << splitWInfo_.useCoreNum;
    info << ", dIn: " << input_.dIn;
    info << ", hIn: " << input_.hIn;
    info << ", wIn: " << input_.wIn;
    info << ", dOut: " << input_.dOut;
    info << ", hOut: " << input_.hOut;
    info << ", wOut: " << input_.wOut;
    info << ", formerLength: " << splitWInfo_.formerLength;
    info << ", formerNum: " << splitWInfo_.formerNum;
    info << ", tailLength: " << splitWInfo_.tailLength;
    info << ", ncFactor: " << splitWInfo_.ncFactor;
    info << ", ncOuter: " << splitWInfo_.ncOuter;
    info << ", ncTail: " << splitWInfo_.ncTail;
    info << ", maxInputSize: " << splitWInfo_.maxInputSize;
    info << ", inputTileNum: " << splitWInfo_.inputTileNum;
    info << std::endl;

    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

uint64_t AdaptiveAvgPool3dSplitWTiling::GetTilingKey() const
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dSplitWTiling GetTilingKey start.");
    return GET_TPL_TILING_KEY(TPL_MODE_0, TPL_DTYPE_0, TPL_MULTI_MODE_3, TPL_DATA_FORMAT_MODE_0);
}

ge::graphStatus AdaptiveAvgPool3dSplitWTiling::PostTiling()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dSplitWTiling PostTiling start.");
    context_->SetBlockDim(splitWInfo_.useCoreNum);
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool3d, AdaptiveAvgPool3dSplitWTiling, 5);
} // namespace optiling
