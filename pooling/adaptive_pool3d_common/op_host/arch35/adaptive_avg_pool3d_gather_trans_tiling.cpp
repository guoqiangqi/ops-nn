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
 * \file adaptive_avg_pool3d_gather_trans_tiling.cpp
 * \brief
 */

#include <cstdint>
#include "adaptive_avg_pool3d_gather_trans_tiling.h"

constexpr uint64_t GT_KERNEL_SIZE_LIMIT = 350;
constexpr uint64_t GT_RESERVE_UB_SIZE = 0;
constexpr uint64_t GT_INT32_MAX_VALUE = 2147483647UL;
constexpr uint64_t GT_DOUBLE = 2;

namespace optiling {

uint64_t AdaptiveAvgPool3dGatherTransTiling::CalOccupySize()
{
    uint64_t dtypeSize = ge::GetSizeByDataType(input_.xDtype);
    uint64_t fp32Size = ge::GetSizeByDataType(ge::DT_FLOAT);
    uint64_t blockSize = Ops::Base::GetUbBlockSize(context_);
    uint64_t fp32AlignNum = blockSize / fp32Size;

    gtInfo_.spatialIn = input_.dIn * input_.hIn * input_.wIn;
    gtInfo_.outDHW = input_.dOut * input_.hOut * input_.wOut;
    gtInfo_.outDHWAlign = Ops::Base::CeilAlign(gtInfo_.outDHW, fp32AlignNum);

    // inQue: [ncFactor, spatialIn] of T
    uint64_t inQueSize = gtInfo_.ncFactor * gtInfo_.spatialIn * dtypeSize;
    // transBuf: [spatialIn, vfLen] of T
    uint64_t transBufSize = gtInfo_.spatialIn * gtInfo_.vfLen * dtypeSize;
    // outBuf: [outDHW, vfLen] of float
    uint64_t outBufSize = gtInfo_.outDHW * gtInfo_.vfLen * fp32Size;
    // yTransBuf: [vfLen, outDHWAlign] of float
    uint64_t yTransBufSize = gtInfo_.vfLen * gtInfo_.outDHWAlign * fp32Size;
    // outQue: [vfLen, outDHWAlign] of T
    uint64_t outQueSize = gtInfo_.vfLen * gtInfo_.outDHWAlign * dtypeSize;
    // idxBuf: max(vfLen, outDHW) int32
    uint64_t idxCnt = std::max(gtInfo_.vfLen, gtInfo_.outDHW);
    uint64_t idxBufSize = Ops::Base::CeilAlign(idxCnt * ge::GetSizeByDataType(ge::DT_INT32), blockSize);

    return inQueSize + transBufSize + outBufSize + yTransBufSize + outQueSize + idxBufSize;
}

void AdaptiveAvgPool3dGatherTransTiling::CalBlockFactor()
{
    uint64_t nc = input_.nIn * input_.cIn;
    gtInfo_.ncFactor = gtInfo_.vfLen;
    gtInfo_.ncOuter = Ops::Base::CeilDiv(nc, gtInfo_.ncFactor);
    gtInfo_.ncTail = nc - (gtInfo_.ncOuter - 1) * gtInfo_.ncFactor;

    gtInfo_.blockFactor = Ops::Base::CeilDiv(gtInfo_.ncOuter, input_.coreNum);
    gtInfo_.useCoreNum = Ops::Base::CeilDiv(gtInfo_.ncOuter, gtInfo_.blockFactor);
    gtInfo_.blockTail = gtInfo_.ncOuter - (gtInfo_.useCoreNum - 1) * gtInfo_.blockFactor;

    gtInfo_.maxInputSize = gtInfo_.ncFactor * gtInfo_.spatialIn;
    gtInfo_.maxTransSize = gtInfo_.spatialIn * gtInfo_.vfLen;
    gtInfo_.maxDimOut = gtInfo_.outDHW;
}

bool AdaptiveAvgPool3dGatherTransTiling::IsCapable()
{
    OP_TILING_CHECK(GetAndCheckDataFormat() != ge::GRAPH_SUCCESS,
                    VECTOR_INNER_ERR_REPORT_TILIING(context_, "GetAndCheckDataFormat fail."), return ge::GRAPH_FAILED);
    if (input_.dataFormat != ge::Format::FORMAT_NCDHW) {
        OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dGatherTransTiling only support attr data_format NCDHW");
        return false;
    }
    if (ge::GetSizeByDataType(input_.xDtype) == 0) {
        OP_LOGE_FOR_INVALID_DTYPE("AdaptiveAvgPool3d", "x", "unknown/unsupported", "[DT_FLOAT, DT_FLOAT16, DT_BF16]");
        return false;
    }

    gtInfo_.vfLen = Ops::Base::GetVRegSize(context_) / ge::GetSizeByDataType(input_.xDtype);
    gtInfo_.alignNum = Ops::Base::GetUbBlockSize(context_) / ge::GetSizeByDataType(input_.xDtype);
    gtInfo_.availableUbSize = input_.ubSize - GT_RESERVE_UB_SIZE;

    gtInfo_.kernelDMax = CalKernelSizeOneDimMax(input_.dIn, input_.dOut);
    gtInfo_.kernelHMax = CalKernelSizeOneDimMax(input_.hIn, input_.hOut);
    gtInfo_.kernelWMax = CalKernelSizeOneDimMax(input_.wIn, input_.wOut);

    // 目标画像：小 ksize（窗口小） + 大 NC
    bool isKernelSizeMeet = (gtInfo_.kernelDMax * gtInfo_.kernelHMax * gtInfo_.kernelWMax < GT_KERNEL_SIZE_LIMIT);
    bool isNcLenEnough = input_.nIn * input_.cIn >= (gtInfo_.vfLen / GT_DOUBLE);

    gtInfo_.ncFactor = gtInfo_.vfLen;
    CalBlockFactor();
    bool isUbSizeEnough = (CalOccupySize() <= gtInfo_.availableUbSize);

    bool isCapable = isKernelSizeMeet && isNcLenEnough && isUbSizeEnough;
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dGatherTransTiling IsCapable check: %s",
            isCapable ? "true" : "false");
    return isCapable;
}

ge::graphStatus AdaptiveAvgPool3dGatherTransTiling::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dGatherTransTiling DoOpTiling start.");
    CalBlockFactor();
    SetTilingData();
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

void AdaptiveAvgPool3dGatherTransTiling::SetTilingData()
{
    AdaptivePool3DTiling::AdaptivePool3dGatherTransTilingData*
        tilingData = context_->GetTilingData<AdaptivePool3dGatherTransTilingData>();
    OP_CHECK_IF(tilingData == nullptr, OP_LOGE(context_->GetNodeName(), "tilingData is null"), return);

    tilingData->dIn = input_.dIn;
    tilingData->hIn = input_.hIn;
    tilingData->wIn = input_.wIn;
    tilingData->dOut = input_.dOut;
    tilingData->hOut = input_.hOut;
    tilingData->wOut = input_.wOut;
    tilingData->useCoreNum = gtInfo_.useCoreNum;
    tilingData->blockFactor = gtInfo_.blockFactor;
    tilingData->blockTail = gtInfo_.blockTail;
    tilingData->ncFactor = gtInfo_.ncFactor;
    tilingData->ncOuter = gtInfo_.ncOuter;
    tilingData->ncTail = gtInfo_.ncTail;
    tilingData->maxInputSize = gtInfo_.maxInputSize;
    tilingData->maxTransSize = gtInfo_.maxTransSize;
    tilingData->maxDimOut = gtInfo_.maxDimOut;
}

void AdaptiveAvgPool3dGatherTransTiling::PrintTilingData() const
{
    std::ostringstream info;
    info << "nc: " << input_.nIn * input_.cIn;
    info << ", useCoreNum: " << gtInfo_.useCoreNum;
    info << ", dInDim: " << input_.dIn;
    info << ", hInDim: " << input_.hIn;
    info << ", wInDim: " << input_.wIn;
    info << ", dOutDim: " << input_.dOut;
    info << ", hOutDim: " << input_.hOut;
    info << ", wOutDim: " << input_.wOut;
    info << ", blockFactor: " << gtInfo_.blockFactor;
    info << ", blockTail: " << gtInfo_.blockTail;
    info << ", ncFactor: " << gtInfo_.ncFactor;
    info << ", ncOuter: " << gtInfo_.ncOuter;
    info << ", ncTail: " << gtInfo_.ncTail;
    info << ", maxInputSize: " << gtInfo_.maxInputSize;
    info << ", maxTransSize: " << gtInfo_.maxTransSize;
    info << ", maxDimOut: " << gtInfo_.maxDimOut;
    info << std::endl;

    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

uint64_t AdaptiveAvgPool3dGatherTransTiling::GetTilingKey() const
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dGatherTransTiling GetTilingKey start.");
    int64_t maxIdxValue = std::max({input_.dIn * input_.dOut, input_.hIn * input_.hOut, input_.wIn * input_.wOut});
    uint64_t idxTypeMode = static_cast<uint64_t>(maxIdxValue) < GT_INT32_MAX_VALUE ? TPL_INT32_UINT32 :
                                                                                     TPL_INT64_UINT64;

    return GET_TPL_TILING_KEY(TPL_MODE_0, idxTypeMode, TPL_MULTI_MODE_1, TPL_DATA_FORMAT_MODE_0);
}

ge::graphStatus AdaptiveAvgPool3dGatherTransTiling::PostTiling()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dGatherTransTiling PostTiling start.");
    context_->SetBlockDim(gtInfo_.useCoreNum);
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool3d, AdaptiveAvgPool3dGatherTransTiling, 0);
} // namespace optiling
