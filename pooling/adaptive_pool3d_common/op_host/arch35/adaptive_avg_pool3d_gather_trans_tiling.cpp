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
constexpr uint64_t GT_RESERVE_UB_SIZE = 0;
constexpr uint64_t GT_INT32_MAX_VALUE = 2147483647UL;
constexpr uint64_t GT_DOUBLE = 2;
constexpr uint64_t GT_NC_SIZE_LIMIT = 32000;
// DataCopyExtParams::blockCount is uint16_t with a hardware cap of 4095. In the split-dOut path one
// strided CopyIn/CopyOut carries ncTotal rows (one per channel), so ncTotal must stay within it.
constexpr uint64_t GT_MAX_BLOCK_COUNT = 4095;
// b16 gather index is stored as uint16 (IdxType_ == uint16), so idx[c] = c * spatialBlock must stay
// within the uint16 range. Above this, the dOut axis is split until the block fits.
constexpr uint64_t GT_B16_IDX_MAX = 65535;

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
    // block-level spatial: the dOut axis is split, so each task only stages one dOut block worth of
    // input (maxDInBlock d-planes) and produces one dOut block worth of output (maxDoBlock d-points).
    uint64_t spatialBlock = gtInfo_.maxDInBlock * gtInfo_.inHW;
    uint64_t outBlock = gtInfo_.maxDoBlock * gtInfo_.outHW;
    // In the split path each channel's row in UB is padded to a 32B boundary (the strided DataCopyPad
    // aligns every block), so the staging buffers are sized by these aligned row lengths. When dOut
    // is not split, doOuter == 1 and the kernel keeps the compact contiguous layout instead; sizing
    // by the aligned rows is a safe upper bound either way.
    uint64_t spatialRow = Ops::Base::CeilAlign(spatialBlock * dtypeSize, blockSize) / dtypeSize;
    uint64_t outRowFp32 = Ops::Base::CeilAlign(outBlock * fp32Size, blockSize) / fp32Size;
    uint64_t outRowT = Ops::Base::CeilAlign(outBlock * dtypeSize, blockSize) / dtypeSize;

    uint64_t inQueSize = ncTotal * spatialRow * dtypeSize;
    // the whole tile is gather-transposed in one pass, so every group needs its own slice (compact)
    uint64_t transBufSize = ncBatch * spatialBlock * gtInfo_.vfLen * dtypeSize;
    if (input_.xDtype != ge::DT_FLOAT) {
        // non-fp32 needs a cast destination; fp32 copies straight out of yTransBuf
        transBufSize = std::max(transBufSize, ncTotal * outRowT * dtypeSize);
    }
    // yTransBuf: always fp32 -- vscatter has no f16 overload on this arch, so Compute scatters in
    // fp32 and CopyOut casts the whole tile down to T once (into the reused transBuf).
    uint64_t yTransBufSize = ncTotal * outRowFp32 * fp32Size;
    uint64_t idxChBufSize = Ops::Base::CeilAlign(gtInfo_.vfLen * int32Size, blockSize);
    uint64_t idxScatterBufSize = Ops::Base::CeilAlign(gtInfo_.vfLen * int32Size, blockSize);
    // one allocation covers both stages, so it only has to fit the larger of them
    uint64_t shareBufSize = std::max(inQueSize, yTransBufSize);
    uint64_t allBufSize = shareBufSize + transBufSize + idxChBufSize + idxScatterBufSize;

    return allBufSize;
}

// Largest input-D span produced by splitting dOut into blocks of doFactor. adaptive windows advance
// monotonically, so a dOut block [odStart, odEnd) maps to input range [dLo, dHi) with
// dLo = odStart*dIn/dOut, dHi = ceil(odEnd*dIn/dOut). Adjacent blocks may share one boundary plane.
void AdaptiveAvgPool3dGatherTransTiling::CalMaxDInBlock(uint64_t doFactor)
{
    uint64_t dIn = input_.dIn;
    uint64_t dOut = input_.dOut;
    uint64_t doOuter = Ops::Base::CeilDiv(dOut, doFactor);
    uint64_t maxDInBlock = 0;
    uint64_t maxDoBlock = 0;
    for (uint64_t b = 0; b < doOuter; ++b) {
        uint64_t odStart = b * doFactor;
        uint64_t odEnd = std::min(odStart + doFactor, dOut);
        uint64_t dLo = odStart * dIn / dOut;
        uint64_t dHi = (odEnd * dIn + dOut - 1) / dOut;
        maxDInBlock = std::max(maxDInBlock, dHi - dLo);
        maxDoBlock = std::max(maxDoBlock, odEnd - odStart);
    }
    gtInfo_.maxDInBlock = maxDInBlock;
    gtInfo_.maxDoBlock = maxDoBlock;
}

void AdaptiveAvgPool3dGatherTransTiling::SetDoBlockInfo(uint64_t doFactor)
{
    gtInfo_.doFactor = doFactor;
    gtInfo_.doOuter = Ops::Base::CeilDiv(input_.dOut, doFactor);
    gtInfo_.doTail = input_.dOut - (gtInfo_.doOuter - 1) * doFactor;
    CalMaxDInBlock(doFactor);
}

// b16 gather index (idx[c] = c * spatialBlock) is stored as uint16, so the largest index across the
// widest group must stay within the uint16 range. fp32 uses an int32 index and is always in range.
bool AdaptiveAvgPool3dGatherTransTiling::IsIndexInRange() const
{
    if (input_.xDtype == ge::DT_FLOAT) {
        return true;
    }
    uint64_t maxIdx = (gtInfo_.ncFactor - 1) * gtInfo_.maxDInBlock * gtInfo_.inHW;
    return maxIdx <= GT_B16_IDX_MAX;
}

// Shrink doFactor from dOut down until one group (ncBatch = 1) fits in UB *and* the b16 index no
// longer wraps. Both constraints are monotone in doFactor, so a linear walk from the largest feasible
// value is enough; the loop stops at the first doFactor that satisfies both (or 1 as a floor).
void AdaptiveAvgPool3dGatherTransTiling::CalDoFactor()
{
    uint64_t doFactor = input_.dOut;
    SetDoBlockInfo(doFactor);
    while (doFactor > 1 && (CalOccupySize(1) > gtInfo_.availableUbSize || !IsIndexInRange())) {
        --doFactor;
        SetDoBlockInfo(doFactor);
    }
}


void AdaptiveAvgPool3dGatherTransTiling::CalBlockFactor()
{
    uint64_t nc = input_.nIn * input_.cIn;
    gtInfo_.ncOuter = Ops::Base::CeilDiv(nc, gtInfo_.ncFactor);
    gtInfo_.ncTail = nc - (gtInfo_.ncOuter - 1) * gtInfo_.ncFactor;

    // Upper bound on the batch size: (1) never merge so many groups that cores would starve,
    // (2) in the split-dOut path one strided CopyIn/CopyOut carries ncTotal = ncBatch*ncFactor rows,
    //     which must stay within DataCopyExtParams::blockCount (4095). The non-split path keeps
    //     blockCount=1, so it is unconstrained here.
    uint64_t hi = Ops::Base::CeilDiv(gtInfo_.ncOuter, input_.coreNum);
    if (gtInfo_.doOuter > 1) {
        hi = std::min(hi, GT_MAX_BLOCK_COUNT / gtInfo_.ncFactor);
    }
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
    // (dOut block) x (nc tile) are flattened into one task list so the extra dOut axis feeds the cores
    // when nc tiles alone cannot fill them.
    uint64_t totalTasks = gtInfo_.doOuter * gtInfo_.tileNum;
    gtInfo_.blockFactor = Ops::Base::CeilDiv(totalTasks, input_.coreNum);
    gtInfo_.useCoreNum = Ops::Base::CeilDiv(totalTasks, gtInfo_.blockFactor);
    gtInfo_.blockTail = totalTasks - (gtInfo_.useCoreNum - 1) * gtInfo_.blockFactor;

    // block-level buffer bounds (widest nc tile x widest dOut block)
    gtInfo_.maxInputSize = gtInfo_.ncBatch * gtInfo_.ncFactor * gtInfo_.maxDInBlock * gtInfo_.inHW;
    gtInfo_.maxTransSize = gtInfo_.ncBatch * gtInfo_.maxDInBlock * gtInfo_.inHW * gtInfo_.vfLen;
    gtInfo_.maxDimOut = gtInfo_.maxDoBlock * gtInfo_.outHW;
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
    gtInfo_.inHW = input_.hIn * input_.wIn;
    gtInfo_.outHW = input_.hOut * input_.wOut;

    gtInfo_.kernelDMax = CalKernelSizeOneDimMax(input_.dIn, input_.dOut);
    gtInfo_.kernelHMax = CalKernelSizeOneDimMax(input_.hIn, input_.hOut);
    gtInfo_.kernelWMax = CalKernelSizeOneDimMax(input_.wIn, input_.wOut);

    // 目标画像：小 ksize（窗口小） + 大 NC
    bool isKernelSizeMeet = (gtInfo_.kernelDMax * gtInfo_.kernelHMax * gtInfo_.kernelWMax <= GT_KERNEL_SIZE_LIMIT);
    bool isNcLenEnough = input_.nIn * input_.cIn >= GT_NC_SIZE_LIMIT;

    // split dOut until one group fits in UB and the b16 index no longer wraps, then decide feasibility
    CalDoFactor();
    CalBlockFactor();
    // even a single group per tile must fit in UB and keep the index in range, otherwise fall back to
    // another template
    bool isUbSizeEnough = (CalOccupySize(1) <= gtInfo_.availableUbSize) && IsIndexInRange();

    bool isCapable = isKernelSizeMeet && isNcLenEnough && isUbSizeEnough;
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dGatherTransTiling IsCapable check: %s",
            isCapable ? "true" : "false");
    return isCapable;
}

ge::graphStatus AdaptiveAvgPool3dGatherTransTiling::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dGatherTransTiling DoOpTiling start.");
    CalDoFactor();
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
    tilingData->doFactor = gtInfo_.doFactor;
    tilingData->doOuter = gtInfo_.doOuter;
    tilingData->doTail = gtInfo_.doTail;
    tilingData->maxDInBlock = gtInfo_.maxDInBlock;
    tilingData->maxDoBlock = gtInfo_.maxDoBlock;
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
    info << ", doFactor: " << gtInfo_.doFactor;
    info << ", doOuter: " << gtInfo_.doOuter;
    info << ", doTail: " << gtInfo_.doTail;
    info << ", maxDInBlock: " << gtInfo_.maxDInBlock;
    info << ", maxDoBlock: " << gtInfo_.maxDoBlock;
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

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool3d, AdaptiveAvgPool3dGatherTransTiling, 1);
} // namespace optiling
