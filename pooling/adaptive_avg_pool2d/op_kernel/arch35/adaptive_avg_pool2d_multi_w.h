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
 * \file adaptive_avg_pool2d_multi_w.h
 * \brief MultiW template: optimized for wIn small + wOut large (W upsampling)
 *        Loads entire input W row once per Hi, batch-processes all Wo outputs.
 */

#ifndef ADAPTIVE_AVG_POOL2D_MULTI_W_H_
#define ADAPTIVE_AVG_POOL2D_MULTI_W_H_

#include "kernel_operator.h"
#include "../inc/kernel_utils.h"
#include "../inc/platform.h"
#include "../inc/load_store_utils.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adaptive_avg_pool2d_struct.h"
#include "adaptive_avg_pool2d_pooling_base.h"

namespace AdaptivePool2dMultiWNamespace {
using namespace AscendC;
using namespace ops;
using namespace AdaptiveAvgPool2dOp;

constexpr static uint64_t MW_TRANS_ADDR_LEN = 16;
constexpr static uint32_t MW_UB_BLOCK_SIZE = platform::GetUbBlockSize();
constexpr static uint32_t MW_V_REG_SIZE = platform::GetVRegSize();

// (ncIdx, hoIdx) block descriptor: aliased to the shared base type.
using MultiWBlockParam = AdaptiveAvgPool2dPoolingBaseNs::BlockParam;

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
class AdaptiveAvgPool2dMultiW
    : public AdaptiveAvgPool2dPoolingBaseNs::AdaptiveAvgPool2dPoolingBase<T, ID_T, NC_FACTOR,
             AdaptivePool2dMultiWTilingData> {
public:
    using BaseT = AdaptiveAvgPool2dPoolingBaseNs::AdaptiveAvgPool2dPoolingBase<T, ID_T, NC_FACTOR,
                  AdaptivePool2dMultiWTilingData>;
    __aicore__ inline AdaptiveAvgPool2dMultiW(const AdaptivePool2dMultiWTilingData* tilingData, TPipe* pipe)
        : BaseT(tilingData, pipe) {};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y);
    __aicore__ inline void Process();

private:
    // Inherited members / helpers accessed by the kept functions below. The
    // `using` declarations resolve dependent-base two-phase name lookup while
    // keeping the kept function bodies byte-identical to the pre-refactor code.
    using BaseT::pipe_;
    using BaseT::inputQue_;
    using BaseT::resQue1_;
    using BaseT::resQue2_;
    using BaseT::transBuf_;
    using BaseT::sumBuf_;
    using BaseT::outBuf_;
    using BaseT::wStartBuf_;
    using BaseT::wKerSizeBuf_;
    using BaseT::xGm_;
    using BaseT::yGm_;
    using BaseT::inHW_;
    using BaseT::outHW_;
    using BaseT::startBlockIdx_;
    using BaseT::endBlockIdx_;
    using BaseT::vlNum_;
    using BaseT::ubAlignNum_;
    using BaseT::wInAlign_;
    using BaseT::wOutAlign_;
    using BaseT::tilingData_;
    using BaseT::CalBlockPara;
    using BaseT::CopyInputBatch;
    using BaseT::TransInputBatch;
    using BaseT::ClearOutBuf;
    using BaseT::CalWKernelInfo;
    using BaseT::CalAvgOneHo;
    using BaseT::TransOut;
    using BaseT::CopyOut;

    __aicore__ inline void AccumulateW(int64_t rowOffset, int64_t hoLocal);
    __aicore__ inline void WReduceAndScatter(int64_t rowOffset, int64_t hoStart, int64_t hoCount);
    __aicore__ inline void ProcessOneBlock(const MultiWBlockParam& blockPara);
};

// =============================================================================
// Init
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dMultiW<T, ID_T, NC_FACTOR>::Init(GM_ADDR x, GM_ADDR y)
{
    if (GetBlockIdx() >= tilingData_->useCoreNum) {
        return;
    }
    inHW_ = tilingData_->hIn * tilingData_->wIn;
    outHW_ = tilingData_->hOut * tilingData_->wOut;

    vlNum_ = tilingData_->ncFactor;
    ubAlignNum_ = MW_UB_BLOCK_SIZE / sizeof(T);
    wInAlign_ = ops::CeilAlign(static_cast<uint32_t>(tilingData_->wIn), ubAlignNum_);
    wOutAlign_ = ops::CeilAlign(static_cast<uint32_t>(tilingData_->wOut), ubAlignNum_);

    int64_t curHandleBlockNum = tilingData_->blockFactor;
    if (GetBlockIdx() == tilingData_->useCoreNum - 1) {
        curHandleBlockNum = tilingData_->blockTail;
    }
    startBlockIdx_ = GetBlockIdx() * tilingData_->blockFactor;
    endBlockIdx_ = startBlockIdx_ + curHandleBlockNum;

    xGm_.SetGlobalBuffer((__gm__ T*)x);
    yGm_.SetGlobalBuffer((__gm__ T*)y);

    uint64_t dataBlock = MW_UB_BLOCK_SIZE;
    uint64_t wBufSize = ops::CeilAlign(static_cast<uint64_t>(tilingData_->wOut) * sizeof(int32_t), dataBlock);
    // transBuf holds a whole batched H window: [hiFactor*wInAlign, VL] T, rowNum 16-aligned
    uint64_t transRowAlign = ops::CeilAlign(
        static_cast<uint64_t>(tilingData_->hiFactor) * wInAlign_, static_cast<uint64_t>(MW_TRANS_ADDR_LEN));
    uint64_t transBufSize = transRowAlign * vlNum_ * sizeof(T);
    uint64_t sumBufSize = static_cast<uint64_t>(wOutAlign_) * vlNum_ * sizeof(float);
    uint64_t outRowAlign = ops::CeilAlign(
        static_cast<uint64_t>(tilingData_->hoFactor) * wOutAlign_, static_cast<uint64_t>(MW_TRANS_ADDR_LEN));
    uint64_t outBufSize = outRowAlign * vlNum_ * sizeof(float);

    pipe_->InitBuffer(inputQue_, 1, tilingData_->inputQueSize);
    pipe_->InitBuffer(resQue1_, 1, tilingData_->resQue1Size);
    pipe_->InitBuffer(resQue2_, 1, tilingData_->resQue2Size);
    pipe_->InitBuffer(transBuf_, transBufSize);
    pipe_->InitBuffer(sumBuf_, sumBufSize);
    pipe_->InitBuffer(outBuf_, outBufSize);
    pipe_->InitBuffer(wStartBuf_, wBufSize);
    pipe_->InitBuffer(wKerSizeBuf_, wBufSize);
}

// =============================================================================
// AccumulateW: for one transposed H row (at rowOffset = hi*wInAlign), for each wo
//   sum input[rowOffset + wStart : +wEnd] into outBuf[hoLocal segment][wo*VL].
// Input: transBuf_ has [hiBatch*wInAlign, VL] in T (batched, transposed)
// Output: outBuf_ [hoNum*wOutAlign, VL] float; segment hoLocal is this Ho's
//   accumulator (accumulated across all input rows covering it by the caller).
// =============================================================================
// Accumulate: for each Wo, sum its W window into outBuf segment. Scalar W-kernel
// indices are read directly from UB pointers inside __VEC_SCOPE__ (legal,
// mirroring SmallKernel CalAvg's hKerSizeAddr[idx] usage). Stack-array dynamic
// indexing is NOT allowed in the scope (causes "Unsupported Inst must be hoisted").
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dMultiW<T, ID_T, NC_FACTOR>::AccumulateW(int64_t rowOffset, int64_t hoLocal)
{
    LocalTensor<T> transLocal = transBuf_.Get<T>();
    LocalTensor<float> outLocal = outBuf_.Get<float>();
    LocalTensor<int32_t> wStartLocal = wStartBuf_.Get<int32_t>();
    LocalTensor<int32_t> wKerSizeLocal = wKerSizeBuf_.Get<int32_t>();

    __ubuf__ T* inputAddr = (__ubuf__ T*)transLocal.GetPhyAddr();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
    __ubuf__ int32_t* wStartAddr = (__ubuf__ int32_t*)wStartLocal.GetPhyAddr();
    __ubuf__ int32_t* wKerSizeAddr = (__ubuf__ int32_t*)wKerSizeLocal.GetPhyAddr();

    uint32_t vfLenFp32 = MW_V_REG_SIZE / sizeof(float);
    uint32_t rowBase = static_cast<uint32_t>(rowOffset);
    uint32_t outBase = static_cast<uint32_t>(hoLocal) * wOutAlign_ * vlNum_;
    uint16_t woNum = static_cast<uint16_t>(tilingData_->wOut);

    // Scalar W-kernel indices are read directly from UB pointers inside the
    // vector scope (legal, mirroring SmallKernel CalAvg). The V_S sync between
    // CalWKernelInfo and this loop is done once in ProcessOneBlock. One scope
    // covers all Wo to amortize scope start/stop overhead.
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> inputReg;
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

        for (uint16_t wo = 0; wo < woNum; wo++) {
            uint32_t baseOffset = (rowBase + static_cast<uint32_t>(wStartAddr[wo])) * vlNum_;
            uint16_t kernelW = static_cast<uint16_t>(wKerSizeAddr[wo]);
            uint32_t sumOffset = outBase + static_cast<uint32_t>(wo) * vlNum_;

            // Load current accumulator and add kernelW W-window elements
            MicroAPI::DataCopy(sumReg, outAddr + sumOffset);
            for (uint16_t k = 0; k < kernelW; k++) {
                uint32_t inputOffset = baseOffset + static_cast<uint32_t>(k) * vlNum_;
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffset);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
            }
            MicroAPI::DataCopy(outAddr + sumOffset, sumReg, preg);

            // Handle NC_FACTOR_128 (fp16/bf16 with double VL): second half-register
            if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                MicroAPI::DataCopy(sumReg, outAddr + sumOffset + vfLenFp32);
                for (uint16_t k = 0; k < kernelW; k++) {
                    uint32_t inputOffset = baseOffset + static_cast<uint32_t>(k) * vlNum_ + vfLenFp32;
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffset);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                }
                MicroAPI::DataCopy(outAddr + sumOffset + vfLenFp32, sumReg, preg);
            }
        }
    }
}

// =============================================================================
// WReduceAndScatter: fused W pre-reduction + scatter to multiple Ho.
//   For each wo, compute W-reduction in register, then immediately scatter
//   to all hoCount Ho outputs starting from hoStart. Keeps sumReg in register
//   across Ho iterations, eliminating redundant LoadOneTensorForDtypeT calls
//   when multiple Ho share the same input row (H upsampling).
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dMultiW<T, ID_T, NC_FACTOR>::WReduceAndScatter(
    int64_t rowOffset, int64_t hoStart, int64_t hoCount)
{
    LocalTensor<T> transLocal = transBuf_.Get<T>();
    LocalTensor<float> outLocal = outBuf_.Get<float>();
    LocalTensor<int32_t> wStartLocal = wStartBuf_.Get<int32_t>();
    LocalTensor<int32_t> wKerSizeLocal = wKerSizeBuf_.Get<int32_t>();

    __ubuf__ T* inputAddr = (__ubuf__ T*)transLocal.GetPhyAddr();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
    __ubuf__ int32_t* wStartAddr = (__ubuf__ int32_t*)wStartLocal.GetPhyAddr();
    __ubuf__ int32_t* wKerSizeAddr = (__ubuf__ int32_t*)wKerSizeLocal.GetPhyAddr();

    uint32_t vfLenFp32 = MW_V_REG_SIZE / sizeof(float);
    uint32_t rowBase = static_cast<uint32_t>(rowOffset);
    uint16_t woNum = static_cast<uint16_t>(tilingData_->wOut);
    uint16_t hoCnt = static_cast<uint16_t>(hoCount);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> inputReg;
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::RegTensor<float> outReg;
        MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

        for (uint16_t wo = 0; wo < woNum; wo++) {
            uint32_t baseOffset = (rowBase + static_cast<uint32_t>(wStartAddr[wo])) * vlNum_;
            uint16_t kernelW = static_cast<uint16_t>(wKerSizeAddr[wo]);

            // W-reduction: sum kernelW input elements into sumReg
            MicroAPI::Duplicate(sumReg, 0.0f);
            for (uint16_t k = 0; k < kernelW; k++) {
                uint32_t inputOffset = baseOffset + static_cast<uint32_t>(k) * vlNum_;
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffset);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
            }

            // Scatter: add sumReg (kept in register) to all Ho positions
            for (uint16_t j = 0; j < hoCnt; j++) {
                uint32_t outOffset = (static_cast<uint32_t>(hoStart) + static_cast<uint32_t>(j)) *
                                     wOutAlign_ * vlNum_ + static_cast<uint32_t>(wo) * vlNum_;
                MicroAPI::DataCopy(outReg, outAddr + outOffset);
                MicroAPI::Add(outReg, outReg, sumReg, preg);
                MicroAPI::DataCopy(outAddr + outOffset, outReg, preg);
            }

            if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                MicroAPI::Duplicate(sumReg, 0.0f);
                for (uint16_t k = 0; k < kernelW; k++) {
                    uint32_t inputOffset = baseOffset + static_cast<uint32_t>(k) * vlNum_ + vfLenFp32;
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffset);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                }
                for (uint16_t j = 0; j < hoCnt; j++) {
                    uint32_t outOffset = (static_cast<uint32_t>(hoStart) + static_cast<uint32_t>(j)) *
                                         wOutAlign_ * vlNum_ + static_cast<uint32_t>(wo) * vlNum_ + vfLenFp32;
                    MicroAPI::DataCopy(outReg, outAddr + outOffset);
                    MicroAPI::Add(outReg, outReg, sumReg, preg);
                    MicroAPI::DataCopy(outAddr + outOffset, outReg, preg);
                }
            }
        }
    }
}

// =============================================================================
// ProcessOneBlock: process one (ncIdx, hoIdx) block.
//   hi-outer loop: each input H-row in the block's covered range is CopyIn'd
//   exactly once (no repeated loads for H-upsampling), and its W-reduced
//   contribution is accumulated into outBuf segment(s) for every Ho whose H
//   window covers that row. A sliding hoCursor keeps the row->Ho mapping at
//   O(hiRange + hoNum) using the monotonicity of StartIndex/EndIndex.
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dMultiW<T, ID_T, NC_FACTOR>::ProcessOneBlock(
    const MultiWBlockParam& blockPara)
{
    int64_t ncIdx = blockPara.ncIdx;
    int64_t ncNum = blockPara.ncNum;
    int64_t hoGlobalStart = blockPara.hoIdx * tilingData_->hoFactor;
    int64_t hoNum = blockPara.hoNum;
    int64_t hIn = tilingData_->hIn;
    int64_t hOut = tilingData_->hOut;

    // W kernel info is W-only (independent of ncIdx/hoIdx), computed once in
    // Process() before the block loop. Clear all per-Ho accumulators in outBuf.
    ClearOutBuf();

    // H-row range covered by this block's Ho outputs (StartIndex of first Ho .. EndIndex of last Ho).
    int64_t hiMin = (hoGlobalStart * hIn) / hOut;
    int64_t hiMax = ((hoGlobalStart + hoNum) * hIn + hOut - 1) / hOut;  // exclusive

    // Sliding lower bound of Ho that may still cover the current input row.
    int64_t hoCursor = 0;

    for (int64_t hiBase = hiMin; hiBase < hiMax; hiBase += tilingData_->hiFactor) {
        int64_t hiBatch = tilingData_->hiFactor;
        if (hiBase + hiBatch > hiMax) {
            hiBatch = hiMax - hiBase;
        }
        CopyInputBatch(ncIdx, ncNum, hiBase, hiBatch);
        TransInputBatch(hiBatch);

        for (int64_t hiOff = 0; hiOff < hiBatch; hiOff++) {
            int64_t hi = hiBase + hiOff;

            // Drop Ho whose H window has fully ended at or before hi (monotonic, permanent).
            while (hoCursor < hoNum) {
                int64_t hoGlobal = hoGlobalStart + hoCursor;
                int64_t hEnd = ((hoGlobal + 1) * hIn + hOut - 1) / hOut;
                if (hEnd <= hi) {
                    hoCursor++;
                } else {
                    break;
                }
            }

            // Accumulate this row into every Ho (from hoCursor) whose window starts at/before hi.
            // For ho >= hoCursor, hEnd(ho) > hi already holds, so hStart(ho) <= hi means coverage.
            // When H upsampling (hOut>hIn), multiple Ho share the same hi; use WReduceAndScatter
            // to do W-reduction once and scatter the result, avoiding redundant fp16/bf16->fp32 casts.
            int64_t hoScatterStart = hoCursor;
            int64_t hoScatterCount = 0;
            for (int64_t hoLocal = hoCursor; hoLocal < hoNum; hoLocal++) {
                int64_t hoGlobal = hoGlobalStart + hoLocal;
                int64_t hStart = (hoGlobal * hIn) / hOut;
                if (hStart <= hi) {
                    hoScatterCount++;
                } else {
                    break;
                }
            }
            if (hoScatterCount > 1) {
                WReduceAndScatter(hiOff * wInAlign_, hoScatterStart, hoScatterCount);
            } else if (hoScatterCount == 1) {
                AccumulateW(hiOff * wInAlign_, hoScatterStart);
            }
        }
    }

    // Compute average in-place for each Ho segment of outBuf.
    for (int64_t hoLocal = 0; hoLocal < hoNum; hoLocal++) {
        int64_t hoGlobal = hoGlobalStart + hoLocal;
        int64_t hStart = (hoGlobal * hIn) / hOut;
        int64_t hEnd = ((hoGlobal + 1) * hIn + hOut - 1) / hOut;
        int64_t kernelH = hEnd - hStart;
        CalAvgOneHo(kernelH, hoLocal);
    }

    // Transpose and CopyOut all hoNum rows at once
    TransOut(hoNum);
    CopyOut(ncIdx, ncNum, hoGlobalStart, hoNum);
}

// =============================================================================
// Process: main entry point
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dMultiW<T, ID_T, NC_FACTOR>::Process()
{
    if (GetBlockIdx() >= tilingData_->useCoreNum) {
        return;
    }

    // W kernel info (wStart/wKerSize) depends only on wIn/wOut, not on the block
    // index, so compute it once here before the block loop. The single V_S sync
    // makes the vector-written indices visible to the scalar reads in
    // AccumulateW/CalAvgOneHo for all blocks (which only read these buffers).
    CalWKernelInfo();
    event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIdVToS);
    WaitFlag<HardEvent::V_S>(eventIdVToS);

    MultiWBlockParam blockPara;
    for (int64_t curIdx = startBlockIdx_; curIdx < endBlockIdx_; curIdx++) {
        CalBlockPara(curIdx, blockPara);
        ProcessOneBlock(blockPara);
    }
}

} // namespace AdaptivePool2dMultiWNamespace
#endif // ADAPTIVE_AVG_POOL2D_MULTI_W_H_
