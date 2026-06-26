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
 * \file adaptive_avg_pool3d_split_c_tiling.cpp
 * \brief
 */

#include <cstdint>
#include <sstream>
#include "adaptive_avg_pool3d_split_c_tiling.h"

constexpr uint64_t SPLIT_C_RESERVE_UB_SIZE = 0;
constexpr uint64_t SPLIT_C_TRANS_ADDR_LEN = 16;
constexpr uint64_t SPLIT_C_DOUBLE = 2;

namespace optiling {

bool AdaptiveAvgPool3dSplitCTiling::IsCapable()
{
    OP_TILING_CHECK(
        GetAndCheckDataFormat() != ge::GRAPH_SUCCESS,
        VECTOR_INNER_ERR_REPORT_TILIING(context_, "GetAndCheckDataFormat fail."), return false);
    if (input_.dataFormat != ge::Format::FORMAT_NCDHW) {
        OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dSplitCTiling only support NCDHW");
        return false;
    }
    if (ge::GetSizeByDataType(input_.xDtype) == 0) {
        return false;
    }

    splitCInfo_.vfLen = Ops::Base::GetVRegSize(context_) / ge::GetSizeByDataType(input_.xDtype);
    splitCInfo_.alignNum = Ops::Base::GetUbBlockSize(context_) / ge::GetSizeByDataType(input_.xDtype);
    splitCInfo_.availableUbSize = input_.ubSize - SPLIT_C_RESERVE_UB_SIZE;
    splitCInfo_.ncFactor = splitCInfo_.vfLen;

    bool isNcLenEnough = input_.nIn * input_.cIn >= (splitCInfo_.vfLen / SPLIT_C_DOUBLE);
    if (!isNcLenEnough) {
        OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dSplitCTiling: NC too small for transpose");
        return false;
    }

    uint64_t vlNum = splitCInfo_.vfLen;
    uint64_t dtSize = ge::GetSizeByDataType(input_.xDtype);
    uint64_t onePointSize = vlNum * splitCInfo_.alignNum * (dtSize + SPLIT_C_DOUBLE * sizeof(float)) +
                            vlNum * sizeof(float);
    if (onePointSize > splitCInfo_.availableUbSize) {
        OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dSplitCTiling: UB cannot fit single point");
        return false;
    }

    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dSplitCTiling IsCapable: true");
    return true;
}

void AdaptiveAvgPool3dSplitCTiling::ComputeCoreDistribution()
{
    uint64_t totalSpatialPoints = input_.dOut * input_.hOut * input_.wOut;

    if (totalSpatialPoints <= input_.coreNum) {
        splitCInfo_.formerNum = totalSpatialPoints;
        splitCInfo_.formerLength = 1;
        splitCInfo_.tailLength = 0;
        splitCInfo_.useCoreNum = totalSpatialPoints;
    } else if (totalSpatialPoints % input_.coreNum == 0) {
        splitCInfo_.formerNum = input_.coreNum;
        splitCInfo_.formerLength = totalSpatialPoints / input_.coreNum;
        splitCInfo_.tailLength = 0;
        splitCInfo_.useCoreNum = input_.coreNum;
    } else {
        splitCInfo_.formerNum = totalSpatialPoints % input_.coreNum;
        splitCInfo_.formerLength = totalSpatialPoints / input_.coreNum + 1;
        splitCInfo_.tailLength = totalSpatialPoints / input_.coreNum;
        splitCInfo_.useCoreNum = input_.coreNum;
    }
}

ge::graphStatus AdaptiveAvgPool3dSplitCTiling::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dSplitCTiling DoOpTiling start.");

    splitCInfo_.ncOuter = Ops::Base::CeilDiv(input_.nIn * input_.cIn, splitCInfo_.ncFactor);
    splitCInfo_.ncTail = input_.nIn * input_.cIn - (splitCInfo_.ncOuter - 1) * splitCInfo_.ncFactor;

    splitCInfo_.maxInputSize = splitCInfo_.vfLen * splitCInfo_.alignNum;

    ComputeCoreDistribution();
    SetTilingData();
    PrintTilingData();

    return ge::GRAPH_SUCCESS;
}

void AdaptiveAvgPool3dSplitCTiling::SetTilingData()
{
    AdaptivePool3DTiling::AdaptivePool3dSplitCTilingData* tilingData =
        context_->GetTilingData<AdaptivePool3dSplitCTilingData>();
    OP_CHECK_IF(tilingData == nullptr, OP_LOGE(context_->GetNodeName(), "tilingData is null"), return);

    tilingData->dIn = input_.dIn;
    tilingData->hIn = input_.hIn;
    tilingData->wIn = input_.wIn;
    tilingData->dOut = input_.dOut;
    tilingData->hOut = input_.hOut;
    tilingData->wOut = input_.wOut;
    tilingData->useCoreNum = splitCInfo_.useCoreNum;
    tilingData->formerLength = splitCInfo_.formerLength;
    tilingData->formerNum = splitCInfo_.formerNum;
    tilingData->tailLength = splitCInfo_.tailLength;
    tilingData->ncFactor = splitCInfo_.ncFactor;
    tilingData->ncOuter = splitCInfo_.ncOuter;
    tilingData->ncTail = splitCInfo_.ncTail;
    tilingData->maxInputSize = splitCInfo_.maxInputSize;
}

void AdaptiveAvgPool3dSplitCTiling::PrintTilingData() const
{
    std::ostringstream info;
    info << "nc: " << input_.nIn * input_.cIn;
    info << ", useCoreNum: " << splitCInfo_.useCoreNum;
    info << ", dIn: " << input_.dIn;
    info << ", hIn: " << input_.hIn;
    info << ", wIn: " << input_.wIn;
    info << ", dOut: " << input_.dOut;
    info << ", hOut: " << input_.hOut;
    info << ", wOut: " << input_.wOut;
    info << ", formerLength: " << splitCInfo_.formerLength;
    info << ", formerNum: " << splitCInfo_.formerNum;
    info << ", tailLength: " << splitCInfo_.tailLength;
    info << ", ncFactor: " << splitCInfo_.ncFactor;
    info << ", ncOuter: " << splitCInfo_.ncOuter;
    info << ", ncTail: " << splitCInfo_.ncTail;
    info << ", maxInputSize: " << splitCInfo_.maxInputSize;
    info << std::endl;

    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

uint64_t AdaptiveAvgPool3dSplitCTiling::GetTilingKey() const
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dSplitCTiling GetTilingKey start.");
    return GET_TPL_TILING_KEY(TPL_MODE_0, TPL_DTYPE_0, TPL_MULTI_MODE_2, TPL_DATA_FORMAT_MODE_0);
}

ge::graphStatus AdaptiveAvgPool3dSplitCTiling::PostTiling()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dSplitCTiling PostTiling start.");
    context_->SetBlockDim(splitCInfo_.useCoreNum);
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool3d, AdaptiveAvgPool3dSplitCTiling, 4);
} // namespace optiling
