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
 * \file adaptive_avg_pool3d_transpose_c_tiling.cpp
 * \brief TransposeC tiling: core-split on N*outD*outH*outW, UB-split on C
 */

#include <cstdint>
#include <sstream>
#include "adaptive_avg_pool3d_transpose_c_tiling.h"

constexpr uint64_t TC_RESERVED_UB_SIZE = 10U * 1024U;
constexpr uint64_t TC_TRANS_ALIGN = 16;
constexpr uint64_t TC_INT32_MAX_VALUE = 2147483647UL;

namespace optiling {

bool AdaptiveAvgPool3dTransposeCTiling::IsCapable()
{
    OP_TILING_CHECK(
        GetAndCheckDataFormat() != ge::GRAPH_SUCCESS,
        VECTOR_INNER_ERR_REPORT_TILIING(context_, "GetAndCheckDataFormat fail."), return false);
    if (input_.dataFormat != ge::Format::FORMAT_NCDHW) {
        OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dTransposeCTiling only support NCDHW");
        return false;
    }
    if (ge::GetSizeByDataType(input_.xDtype) == 0) {
        return false;
    }

    uint64_t dataSize = ge::GetSizeByDataType(input_.xDtype);
    vfLen_ = Ops::Base::GetVRegSize(context_) / dataSize;
    alignNum_ = Ops::Base::GetUbBlockSize(context_) / dataSize;

    // NC must be >= vfLen/2 for transpose to be meaningful
    bool isNcLenEnough = input_.nIn * input_.cIn >= (vfLen_ / 2);
    if (!isNcLenEnough) {
        OP_LOGD(context_->GetNodeName(), "TransposeC: NC too small for transpose");
        return false;
    }

    // Compute max kernel window size
    auto kernelDMax = CalKernelSizeOneDimMax(input_.dIn, input_.dOut);
    auto kernelHMax = CalKernelSizeOneDimMax(input_.hIn, input_.hOut);
    auto kernelWMax = CalKernelSizeOneDimMax(input_.wIn, input_.wOut);
    maxWindowDHW_ = kernelDMax * kernelHMax * kernelWMax;

    // Check that at least one cTile (= vfLen) + its window data fits in UB
    uint64_t ubSize = input_.ubSize - TC_RESERVED_UB_SIZE;
    uint64_t minCTile = vfLen_;
    // Buffer: input [cTile, maxWindowDHW] as T + transposed [maxWindowDHW_align, cTile] as float * 2
    uint64_t maxWindowDHWAlign = Ops::Base::CeilAlign(maxWindowDHW_, TC_TRANS_ALIGN);
    uint64_t minOccupy = minCTile * maxWindowDHWAlign * dataSize +
                         minCTile * maxWindowDHWAlign * sizeof(float) * 2;
    if (minOccupy > ubSize) {
        OP_LOGD(context_->GetNodeName(), "TransposeC: UB too small even for one cTile");
        return false;
    }

    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dTransposeCTiling IsCapable: true");
    return true;
}

ge::graphStatus AdaptiveAvgPool3dTransposeCTiling::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dTransposeCTiling DoOpTiling start.");

    uint64_t dataSize = ge::GetSizeByDataType(input_.xDtype);
    uint64_t ubSize = input_.ubSize - TC_RESERVED_UB_SIZE;

    // --- Core split: N * outD * outH * outW output points ---
    uint64_t outputNum = input_.nIn * input_.dOut * input_.hOut * input_.wOut;
    if (outputNum <= input_.coreNum) {
        formerNum_ = outputNum;
        tailNum_ = 0;
        formerLength_ = 1;
        tailLength_ = 0;
        useCoreNum_ = outputNum;
    } else if (outputNum % input_.coreNum == 0) {
        formerNum_ = input_.coreNum;
        tailNum_ = 0;
        formerLength_ = outputNum / input_.coreNum;
        tailLength_ = 0;
        useCoreNum_ = input_.coreNum;
    } else {
        formerNum_ = outputNum % input_.coreNum;
        tailNum_ = input_.coreNum - formerNum_;
        formerLength_ = outputNum / input_.coreNum + 1;
        tailLength_ = outputNum / input_.coreNum;
        useCoreNum_ = input_.coreNum;
    }

    // --- UB split: determine cTileLength ---
    // Per output point, we need to load maxWindowDHW input elements for each C chunk,
    // transpose, compute, transpose back.
    // Buffers needed per cTile:
    //   inputQue:    cTile * maxWindowDHW_align * sizeof(T)
    //   avgQue:      cTile * maxWindowDHW_align * sizeof(float)  (transposed input as float)
    //   avgTransQue: cTile * maxWindowDHW_align * sizeof(float)  (output before trans-back)
    uint64_t maxWindowDHWAlign = Ops::Base::CeilAlign(maxWindowDHW_, TC_TRANS_ALIGN);
    uint64_t perCElement = maxWindowDHWAlign * dataSize + maxWindowDHWAlign * sizeof(float) * 2;

    uint64_t maxCTile = ubSize / perCElement;
    // Align down to vfLen (transpose requires vfLen-aligned C dimension)
    maxCTile = (maxCTile / vfLen_) * vfLen_;
    if (maxCTile == 0) {
        maxCTile = vfLen_;
    }

    uint64_t dimC = input_.nIn * input_.cIn;  // Actually just C in NCDHW, N is in output points
    // In NCDHW format, for each output point (n, od, oh, ow), we process C channels
    dimC = input_.cIn;
    uint64_t alignC = Ops::Base::CeilAlign(dimC, vfLen_);
    cTileLength_ = (alignC <= maxCTile) ? alignC : maxCTile;

    SetTilingData();
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

void AdaptiveAvgPool3dTransposeCTiling::SetTilingData()
{
    AdaptivePool3DTiling::AdaptivePool3dTransposeCTilingData* tilingData =
        context_->GetTilingData<AdaptivePool3dTransposeCTilingData>();
    OP_CHECK_IF(tilingData == nullptr, OP_LOGE(context_->GetNodeName(), "tilingData is null"), return);

    tilingData->dIn = input_.dIn;
    tilingData->hIn = input_.hIn;
    tilingData->wIn = input_.wIn;
    tilingData->dOut = input_.dOut;
    tilingData->hOut = input_.hOut;
    tilingData->wOut = input_.wOut;
    tilingData->dimC = input_.cIn;
    tilingData->useCoreNum = useCoreNum_;
    tilingData->formerLength = formerLength_;
    tilingData->formerNum = formerNum_;
    tilingData->tailLength = tailLength_;
    tilingData->tailNum = tailNum_;
    tilingData->cTileLength = cTileLength_;
    tilingData->maxWindowDHW = maxWindowDHW_;
}

void AdaptiveAvgPool3dTransposeCTiling::PrintTilingData() const
{
    std::ostringstream info;
    info << "TransposeC tiling:";
    info << " C=" << input_.cIn;
    info << ", cTile=" << cTileLength_;
    info << ", useCoreNum=" << useCoreNum_;
    info << ", formerLen=" << formerLength_;
    info << ", formerNum=" << formerNum_;
    info << ", tailLen=" << tailLength_;
    info << ", tailNum=" << tailNum_;
    info << ", maxWindowDHW=" << maxWindowDHW_;
    info << std::endl;
    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

uint64_t AdaptiveAvgPool3dTransposeCTiling::GetTilingKey() const
{
    int64_t maxIdxValue = std::max({input_.dIn * input_.dOut, input_.hIn * input_.hOut, input_.wIn * input_.wOut});
    uint64_t idxTypeMode = static_cast<uint64_t>(maxIdxValue) < TC_INT32_MAX_VALUE ? TPL_INT32_UINT32 : TPL_INT64_UINT64;
    return GET_TPL_TILING_KEY(TPL_MODE_3, idxTypeMode, TPL_MULTI_MODE_0, TPL_DATA_FORMAT_MODE_0);
}

ge::graphStatus AdaptiveAvgPool3dTransposeCTiling::PostTiling()
{
    context_->SetBlockDim(useCoreNum_);
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool3d, AdaptiveAvgPool3dTransposeCTiling, 0);
} // namespace optiling
