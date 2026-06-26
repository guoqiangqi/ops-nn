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
 * \file adaptive_avg_pool3d_multi_w_tiling.cpp
 * \brief
 */

#include <cstdint>
#include <sstream>
#include "adaptive_avg_pool3d_multi_w_tiling.h"

constexpr uint64_t MULTI_W_RESERVE_UB_SIZE = 0;
constexpr uint64_t MULTI_W_TRANS_ADDR_LEN = 16;
constexpr uint64_t MULTI_W_DOUBLE = 2;
constexpr uint64_t MULTI_W_MAX_WINDOW_NUM = 4095;

namespace optiling {

uint64_t AdaptiveAvgPool3dMultiWTiling::CalOccupySize(uint64_t windowWNum)
{
    uint64_t maxWindowWLength = multiWInfo_.maxWindowWLength;
    uint64_t vlNum = multiWInfo_.vfLen;
    uint64_t alignNum = multiWInfo_.alignNum;

    uint64_t maxInputWAlign = Ops::Base::CeilAlign(windowWNum * maxWindowWLength, alignNum);
    uint64_t windowWNumAlign16 = Ops::Base::CeilAlign(windowWNum, MULTI_W_TRANS_ADDR_LEN);

    uint64_t maxInputSize = vlNum * maxInputWAlign;
    uint64_t outputFloatSize = vlNum * windowWNumAlign16;

    uint64_t inputQueSize = maxInputSize * ge::GetSizeByDataType(input_.xDtype);
    uint64_t avgQueSize = std::max(maxInputSize * ge::GetSizeByDataType(input_.xDtype),
                                    outputFloatSize * ge::GetSizeByDataType(ge::DT_FLOAT));
    uint64_t avgTransQueSize = avgQueSize;
    uint64_t sumBufSize = windowWNumAlign16 * vlNum * ge::GetSizeByDataType(ge::DT_FLOAT);

    multiWInfo_.maxInputSize = std::max(maxInputSize, outputFloatSize);

    return inputQueSize + avgQueSize + avgTransQueSize + sumBufSize;
}

void AdaptiveAvgPool3dMultiWTiling::ComputeWindowWNum()
{
    uint64_t vlNum = multiWInfo_.vfLen;
    uint64_t alignNum = multiWInfo_.alignNum;
    uint64_t maxWL = multiWInfo_.maxWindowWLength;
    uint64_t dtSize = ge::GetSizeByDataType(input_.xDtype);
    uint64_t availUB = multiWInfo_.availableUbSize;

    uint64_t denominator = vlNum * (maxWL * (dtSize + 2 * sizeof(float)) + sizeof(float));
    uint64_t windowWNum = denominator > 0 ? availUB / denominator : 1;

    if (windowWNum > MULTI_W_MAX_WINDOW_NUM / maxWL) {
        windowWNum = MULTI_W_MAX_WINDOW_NUM / maxWL;
    }
    if (windowWNum > input_.wOut) {
        windowWNum = input_.wOut;
    }

    while (windowWNum > 1 && CalOccupySize(windowWNum) > availUB) {
        windowWNum--;
    }

    if (windowWNum == 0) {
        windowWNum = 1;
    }

    CalOccupySize(windowWNum);
    multiWInfo_.windowWNum = windowWNum;
}

void AdaptiveAvgPool3dMultiWTiling::ComputeCoreDistribution()
{
    uint64_t totalSpatialPoints = input_.dOut * input_.hOut * input_.wOut;

    if (totalSpatialPoints <= input_.coreNum) {
        multiWInfo_.formerNum = totalSpatialPoints;
        multiWInfo_.formerLength = 1;
        multiWInfo_.tailLength = 0;
        multiWInfo_.useCoreNum = totalSpatialPoints;
    } else if (totalSpatialPoints % input_.coreNum == 0) {
        multiWInfo_.formerNum = input_.coreNum;
        multiWInfo_.formerLength = totalSpatialPoints / input_.coreNum;
        multiWInfo_.tailLength = 0;
        multiWInfo_.useCoreNum = input_.coreNum;
    } else {
        multiWInfo_.formerNum = totalSpatialPoints % input_.coreNum;
        multiWInfo_.formerLength = totalSpatialPoints / input_.coreNum + 1;
        multiWInfo_.tailLength = totalSpatialPoints / input_.coreNum;
        multiWInfo_.useCoreNum = input_.coreNum;
    }
}

bool AdaptiveAvgPool3dMultiWTiling::IsCapable()
{
    OP_TILING_CHECK(
        GetAndCheckDataFormat() != ge::GRAPH_SUCCESS,
        VECTOR_INNER_ERR_REPORT_TILIING(context_, "GetAndCheckDataFormat fail."), return false);
    if (input_.dataFormat != ge::Format::FORMAT_NCDHW) {
        OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dMultiWTiling only support NCDHW");
        return false;
    }
    if (ge::GetSizeByDataType(input_.xDtype) == 0) {
        return false;
    }

    multiWInfo_.vfLen = Ops::Base::GetVRegSize(context_) / ge::GetSizeByDataType(input_.xDtype);
    multiWInfo_.alignNum = Ops::Base::GetUbBlockSize(context_) / ge::GetSizeByDataType(input_.xDtype);
    multiWInfo_.availableUbSize = input_.ubSize - MULTI_W_RESERVE_UB_SIZE;
    multiWInfo_.ncFactor = multiWInfo_.vfLen;

    bool isNcLenEnough = input_.nIn * input_.cIn >= (multiWInfo_.vfLen / MULTI_W_DOUBLE);
    if (!isNcLenEnough) {
        OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dMultiWTiling: NC too small for transpose");
        return false;
    }

    multiWInfo_.maxWindowWLength = CalKernelSizeOneDimMax(input_.wIn, input_.wOut);

    if (CalOccupySize(1) > multiWInfo_.availableUbSize) {
        OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dMultiWTiling: UB cannot fit even windowWNum=1");
        return false;
    }

    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dMultiWTiling IsCapable: true");
    return true;
}

ge::graphStatus AdaptiveAvgPool3dMultiWTiling::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dMultiWTiling DoOpTiling start.");

    multiWInfo_.ncOuter = Ops::Base::CeilDiv(input_.nIn * input_.cIn, multiWInfo_.ncFactor);
    multiWInfo_.ncTail = input_.nIn * input_.cIn - (multiWInfo_.ncOuter - 1) * multiWInfo_.ncFactor;

    ComputeWindowWNum();
    ComputeCoreDistribution();
    SetTilingData();
    PrintTilingData();

    return ge::GRAPH_SUCCESS;
}

void AdaptiveAvgPool3dMultiWTiling::SetTilingData()
{
    AdaptivePool3DTiling::AdaptivePool3dMultiWTilingData* tilingData =
        context_->GetTilingData<AdaptivePool3dMultiWTilingData>();
    OP_CHECK_IF(tilingData == nullptr, OP_LOGE(context_->GetNodeName(), "tilingData is null"), return);

    tilingData->dIn = input_.dIn;
    tilingData->hIn = input_.hIn;
    tilingData->wIn = input_.wIn;
    tilingData->dOut = input_.dOut;
    tilingData->hOut = input_.hOut;
    tilingData->wOut = input_.wOut;
    tilingData->useCoreNum = multiWInfo_.useCoreNum;
    tilingData->formerLength = multiWInfo_.formerLength;
    tilingData->formerNum = multiWInfo_.formerNum;
    tilingData->tailLength = multiWInfo_.tailLength;
    tilingData->windowWNum = multiWInfo_.windowWNum;
    tilingData->maxWindowWLength = multiWInfo_.maxWindowWLength;
    tilingData->ncFactor = multiWInfo_.ncFactor;
    tilingData->ncOuter = multiWInfo_.ncOuter;
    tilingData->ncTail = multiWInfo_.ncTail;
    tilingData->maxInputSize = multiWInfo_.maxInputSize;
}

void AdaptiveAvgPool3dMultiWTiling::PrintTilingData() const
{
    std::ostringstream info;
    info << "nc: " << input_.nIn * input_.cIn;
    info << ", useCoreNum: " << multiWInfo_.useCoreNum;
    info << ", dIn: " << input_.dIn;
    info << ", hIn: " << input_.hIn;
    info << ", wIn: " << input_.wIn;
    info << ", dOut: " << input_.dOut;
    info << ", hOut: " << input_.hOut;
    info << ", wOut: " << input_.wOut;
    info << ", formerLength: " << multiWInfo_.formerLength;
    info << ", formerNum: " << multiWInfo_.formerNum;
    info << ", tailLength: " << multiWInfo_.tailLength;
    info << ", windowWNum: " << multiWInfo_.windowWNum;
    info << ", maxWindowWLength: " << multiWInfo_.maxWindowWLength;
    info << ", ncFactor: " << multiWInfo_.ncFactor;
    info << ", ncOuter: " << multiWInfo_.ncOuter;
    info << ", ncTail: " << multiWInfo_.ncTail;
    info << ", maxInputSize: " << multiWInfo_.maxInputSize;
    info << std::endl;

    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

uint64_t AdaptiveAvgPool3dMultiWTiling::GetTilingKey() const
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dMultiWTiling GetTilingKey start.");
    return GET_TPL_TILING_KEY(TPL_MODE_0, TPL_DTYPE_0, TPL_MULTI_MODE_1, TPL_DATA_FORMAT_MODE_0);
}

ge::graphStatus AdaptiveAvgPool3dMultiWTiling::PostTiling()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dMultiWTiling PostTiling start.");
    context_->SetBlockDim(multiWInfo_.useCoreNum);
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool3d, AdaptiveAvgPool3dMultiWTiling, 3);
} // namespace optiling
