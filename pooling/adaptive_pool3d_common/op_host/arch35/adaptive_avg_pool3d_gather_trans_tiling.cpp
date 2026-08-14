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

#include <algorithm>
#include <cstdint>
#include "adaptive_avg_pool3d_gather_trans_tiling.h"

constexpr uint64_t GT_KERNEL_SIZE_LIMIT = 4;
constexpr uint64_t GT_NC_SIZE_LIMIT = 32000;
constexpr uint64_t GT_RESERVE_UB_SIZE = 0;
constexpr uint64_t GT_INT32_MAX_VALUE = 2147483647UL;
constexpr uint64_t GT_DOUBLE = 2;
// DataCopyExtParams::blockCount is uint16_t, so one batched CopyOut can carry at most this many rows.
constexpr uint64_t GT_MAX_BLOCK_COUNT = 65535;

namespace optiling {

// UB layout of one tile after P0-1/P0-2 (scatter fusion + packed output):
//   shareBuf     max of the two stages below                -- single allocation
//     CopyIn     [ncBatch * ncFactor, spatialIn]  of T      -- one batched CopyIn
//     output     [ncBatch * ncFactor, outDHW]     of float  -- whole tile, scattered directly (packed)
//   transBuf     [ncBatch, spatialIn, vfLen]      of T      -- whole tile transposed, reused as cast dst
//   idxChBuf     [vfLen]                          of int32  -- GatherTranspose indices
//   idxScatterBuf[vfLen]                          of int32  -- Scatter indices (c * outDHW)
// Two buffer pairs overlap in this template and each is sized by the larger of its two uses:
//   - shareBuf: the staged input is fully consumed by GatherTranspose before the first scatter writes
//     the output, so the CopyIn staging area and the packed output never coexist.
//   - transBuf: it is dead after the last group's Compute and the cast destination is only written
//     afterwards.
uint64_t AdaptiveAvgPool3dGatherTransTiling::CalOccupySize(uint64_t ncBatch) const
{
    uint64_t dtypeSize = ge::GetSizeByDataType(input_.xDtype);
    uint64_t fp32Size = ge::GetSizeByDataType(ge::DT_FLOAT);
    uint64_t int32Size = ge::GetSizeByDataType(ge::DT_INT32);
    uint64_t blockSize = Ops::Base::GetUbBlockSize(context_);
    uint64_t ncTotal = ncBatch * gtInfo_.ncFactor;

    uint64_t inQueSize = ncTotal * gtInfo_.spatialIn * dtypeSize;
    // the whole tile is gather-transposed in one pass, so every group needs its own slice
    uint64_t transBufSize = ncBatch * gtInfo_.spatialIn * gtInfo_.vfLen * dtypeSize;
    if (input_.xDtype != ge::DT_FLOAT) {
        // non-fp32 needs a cast destination; fp32 copies straight out of yTransBuf
        transBufSize = std::max(transBufSize, ncTotal * gtInfo_.outDHW * dtypeSize);
    }
    // yTransBuf: always fp32 -- vscatter has no f16 overload on this arch, so Compute scatters in
    // fp32 and CopyOut casts the whole tile down to T once (into the reused transBuf).
    uint64_t yTransBufSize = ncTotal * gtInfo_.outDHW * fp32Size;
    uint64_t idxChBufSize = Ops::Base::CeilAlign(gtInfo_.vfLen * int32Size, blockSize);
    uint64_t idxScatterBufSize = Ops::Base::CeilAlign(gtInfo_.vfLen * int32Size, blockSize);
    // one allocation covers both stages, so it only has to fit the larger of them
    uint64_t shareBufSize = std::max(inQueSize, yTransBufSize);
    uint64_t allBufSize = shareBufSize + transBufSize + idxChBufSize + idxScatterBufSize;
    std::cout << "============wsunmoon allBufferSzie==============" << allBufSize << std::endl;
    std::cout << "============wsunmoon inQueSize==============" << inQueSize << std::endl;
    std::cout << "============wsunmoon yTransBufSize==============" << yTransBufSize << std::endl;
    std::cout << "============wsunmoon idxChBufSize==============" << idxChBufSize << std::endl;
    std::cout << "============wsunmoon idxScatterBufSize==============" << idxScatterBufSize << std::endl;

    return allBufSize;
}

void AdaptiveAvgPool3dGatherTransTiling::CalBlockFactor()
{
    uint64_t nc = input_.nIn * input_.cIn;
    gtInfo_.ncOuter = Ops::Base::CeilDiv(nc, gtInfo_.ncFactor);
    gtInfo_.ncTail = nc - (gtInfo_.ncOuter - 1) * gtInfo_.ncFactor;

    // Upper bound on the batch size: (1) never merge so many groups that cores would starve,
    // (2) one CopyOut must stay within the uint16 blockCount of DataCopyExtParams.
    uint64_t hi = Ops::Base::CeilDiv(gtInfo_.ncOuter, input_.coreNum);
    hi = std::min(hi, GT_MAX_BLOCK_COUNT / gtInfo_.ncFactor);
    hi = std::max(hi, static_cast<uint64_t>(1));
    // CalOccupySize is monotonically increasing in ncBatch, so binary search the largest feasible one.
    uint64_t lo = 1;
    while (lo < hi) {
        uint64_t mid = lo + (hi - lo + 1) / GT_DOUBLE;
        if (CalOccupySize(mid) <= gtInfo_.availableUbSize) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    gtInfo_.ncBatch = lo;

    gtInfo_.tileNum = Ops::Base::CeilDiv(gtInfo_.ncOuter, gtInfo_.ncBatch);
    gtInfo_.blockFactor = Ops::Base::CeilDiv(gtInfo_.tileNum, input_.coreNum);
    gtInfo_.useCoreNum = Ops::Base::CeilDiv(gtInfo_.tileNum, gtInfo_.blockFactor);
    gtInfo_.blockTail = gtInfo_.tileNum - (gtInfo_.useCoreNum - 1) * gtInfo_.blockFactor;

    gtInfo_.maxInputSize = gtInfo_.ncBatch * gtInfo_.ncFactor * gtInfo_.spatialIn;
    gtInfo_.maxTransSize = gtInfo_.ncBatch * gtInfo_.spatialIn * gtInfo_.vfLen;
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

    uint64_t dtypeSize = ge::GetSizeByDataType(input_.xDtype);
    uint64_t fp32Size = ge::GetSizeByDataType(ge::DT_FLOAT);
    uint64_t blockSize = Ops::Base::GetUbBlockSize(context_);
    gtInfo_.vfLen = Ops::Base::GetVRegSize(context_) / dtypeSize;
    gtInfo_.ncFactor = gtInfo_.vfLen;
    gtInfo_.alignNum = blockSize / dtypeSize;
    gtInfo_.availableUbSize = input_.ubSize - GT_RESERVE_UB_SIZE;

    gtInfo_.spatialIn = input_.dIn * input_.hIn * input_.wIn;
    gtInfo_.outDHW = input_.dOut * input_.hOut * input_.wOut;

    gtInfo_.kernelDMax = CalKernelSizeOneDimMax(input_.dIn, input_.dOut);
    gtInfo_.kernelHMax = CalKernelSizeOneDimMax(input_.hIn, input_.hOut);
    gtInfo_.kernelWMax = CalKernelSizeOneDimMax(input_.wIn, input_.wOut);

    // 目标画像：小 ksize（窗口小） + 大 NC
    bool isKernelSizeMeet = (gtInfo_.kernelDMax * gtInfo_.kernelHMax * gtInfo_.kernelWMax < GT_KERNEL_SIZE_LIMIT);
    bool isNcLenEnough = input_.nIn * input_.cIn >= GT_NC_SIZE_LIMIT;

    CalBlockFactor();
    // even a single group per tile must fit in UB, otherwise fall back to another template
    bool isUbSizeEnough = (CalOccupySize(1) <= gtInfo_.availableUbSize);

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
    tilingData->ncBatch = gtInfo_.ncBatch;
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
    info << ", ncBatch: " << gtInfo_.ncBatch;
    info << ", tileNum: " << gtInfo_.tileNum;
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
