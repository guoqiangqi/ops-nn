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
 * \file adaptive_avg_pool3d_split_c_regbase.h
 * \brief AdaptiveAvgPool3d split_c regbase implementation.
 *
 * Data flow per UB tile:
 *   1. CopyIn  : read [ncFactor × diLen × hiLen × wiLen] from NCDHW global memory
 *   2. TransIn : TransposeB16/B32  →  [diLen×hiLen×wiLen × ncFactor] (NDHWC view)
 *   3. Compute : for each output (od,oh,ow), accumulate pooling window with MicroAPI RegTensor
 *   4. TransOut: TransposeB32      →  [ncFactor × doFactor×hoFactor×woFactor] (NCDHW view)
 *   5. CopyOut : write result to NCDHW global memory
 */

#ifndef ADAPTIVE_AVG_POOL3D_SPLIT_C_REGBASE_H_
#define ADAPTIVE_AVG_POOL3D_SPLIT_C_REGBASE_H_

#include "kernel_operator.h"
#include "adaptive_pool3d_tiling_struct.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "../inc/load_store_utils.h"

namespace AdaptivePool3d {
using namespace AscendC;

constexpr uint64_t SC_RB_TRANS_ADDR_LEN = 16;
constexpr uint64_t SC_RB_TRANS_LEN_B32  = 8;

constexpr MicroAPI::CastTrait SC_RB_CASTB4TOB2 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
                                                   MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr MicroAPI::CastTrait SC_RB_CASTB2TOB4 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
                                                   MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

template <typename T>
class AdaptiveAvgPool3dSplitCRegbase {
public:
    __aicore__ inline AdaptiveAvgPool3dSplitCRegbase(
        const AdaptivePool3DTiling::AdaptivePool3dSplitCRegbaseTilingData& tilingData, TPipe& pipe)
        : tilingData_(tilingData), pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y);
    __aicore__ inline void Process();

private:
    __aicore__ inline int64_t StartIndex(int64_t idx, int64_t osize, int64_t isize)
    {
        return (idx / osize) * isize + ((idx % osize) * isize) / osize;
    }

    __aicore__ inline int64_t EndIndex(int64_t idx, int64_t osize, int64_t isize)
    {
        return 1 + ((idx + 1) * isize - 1) / osize;
    }

    __aicore__ inline void TransposeB16(
        LocalTensor<T> dst, LocalTensor<T> src, uint32_t rowNum, uint32_t colNum);

    template <typename U>
    __aicore__ inline void TransposeB32(
        LocalTensor<U> dst, LocalTensor<U> src, uint32_t rowNum, uint32_t colNum);

    // Copy ncFactor channels of one spatial point from transposed NDHWC buffer (sumAddr)
    // to a single float reg and accumulate into outSumAddr.
    __aicore__ inline void AccumulateSpatialPoint(
        __local_mem__ float* outSumAddr, __local_mem__ float* transAddr,
        int64_t spatialOffset, uint32_t ncNum);

    __aicore__ inline void CopyIn(int64_t ncIdx, int64_t ncNum,
                                  int64_t diStart, int64_t diLen,
                                  int64_t hiStart, int64_t hiLen,
                                  int64_t wiStart, int64_t wiLen);

    __aicore__ inline void TransIn(uint32_t diLen, uint32_t hiLen, uint32_t wiLen, uint32_t ncNum);

    __aicore__ inline void Compute(int64_t doIdx, int64_t doNum,
                                   int64_t hoIdx, int64_t hoNum,
                                   int64_t woIdx, int64_t woNum,
                                   int64_t diStart, int64_t diLen,
                                   int64_t hiStart, int64_t hiLen,
                                   int64_t wiStart, int64_t wiLen,
                                   uint32_t ncNum);

    __aicore__ inline void TransOut(int64_t doNum, int64_t hoNum, int64_t woNum, uint32_t ncNum);

    __aicore__ inline void CopyOut(int64_t ncIdx, int64_t ncNum,
                                   int64_t doIdx, int64_t doNum,
                                   int64_t hoIdx, int64_t hoNum,
                                   int64_t woIdx, int64_t woNum);

    __aicore__ inline void ProcessBlock(int64_t blockIdx);

    TPipe pipe_;
    TQue<QuePosition::VECIN,  1> inputQue_;   // ncFactor × diLen×hiLen×wiLen  (type T)
    TQue<QuePosition::VECOUT, 1> transQue_;   // same size, transposed to NDHWC
    TQue<QuePosition::VECOUT, 1> avgQue_;     // doFactor×hoFactor×woFactor × ncFactor (float)

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;

    const AdaptivePool3DTiling::AdaptivePool3dSplitCRegbaseTilingData tilingData_;

    int64_t inDHW_;
    int64_t inHW_;
    int64_t outDHW_;
    int64_t outHW_;
    uint32_t vlNum_;        // vector register elements for type T
    uint32_t vlNumFloat_;   // vector register elements for float
    uint32_t ubBlockSize_;
    uint32_t ubAlignNum_;   // alignment in elements of type T
};

// ---- Init -------------------------------------------------------------------

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitCRegbase<T>::Init(GM_ADDR x, GM_ADDR y)
{
    xGm_.SetGlobalBuffer((__gm__ T*)x);
    yGm_.SetGlobalBuffer((__gm__ T*)y);

    vlNum_       = platform::GetVRegSize() / sizeof(T);
    vlNumFloat_  = platform::GetVRegSize() / sizeof(float);
    ubBlockSize_ = platform::GetUbBlockSize();
    ubAlignNum_  = ubBlockSize_ / sizeof(T);

    inDHW_  = tilingData_.dIn  * tilingData_.hIn  * tilingData_.wIn;
    inHW_   = tilingData_.hIn  * tilingData_.wIn;
    outDHW_ = tilingData_.dOut * tilingData_.hOut * tilingData_.wOut;
    outHW_  = tilingData_.hOut * tilingData_.wOut;

    uint32_t maxInputSize = static_cast<uint32_t>(tilingData_.maxInputSize);
    pipe_.InitBuffer(inputQue_, 1, maxInputSize * sizeof(T));
    pipe_.InitBuffer(transQue_, 1, maxInputSize * sizeof(T));
    pipe_.InitBuffer(avgQue_,   1, maxInputSize * sizeof(float));
}

// ---- Transpose helpers (mirrors parall_pool) ---------------------------------

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitCRegbase<T>::TransposeB16(
    LocalTensor<T> dst, LocalTensor<T> src, uint32_t rowNum, uint32_t colNum)
{
    uint64_t dstList[SC_RB_TRANS_ADDR_LEN];
    uint64_t srcList[SC_RB_TRANS_ADDR_LEN];
    TransDataTo5HDParams params;
    params.dstHighHalf = false;
    params.srcHighHalf = false;

    uint64_t tAlign = ubAlignNum_;
    if (colNum == tAlign) {
        params.repeatTimes  = rowNum / SC_RB_TRANS_ADDR_LEN;
        params.dstRepStride = SC_RB_TRANS_ADDR_LEN * sizeof(T) / ubBlockSize_;
        params.srcRepStride = SC_RB_TRANS_ADDR_LEN;
        for (int32_t i = 0; i < (int32_t)SC_RB_TRANS_ADDR_LEN; i++) {
            srcList[i] = static_cast<uint64_t>(src[i * tAlign].GetPhyAddr());
            dstList[i] = static_cast<uint64_t>(dst[i * rowNum].GetPhyAddr());
        }
        if (params.repeatTimes == 1) {
            params.srcRepStride = 0;
            params.dstRepStride = 0;
        }
        TransDataTo5HD<T>(dstList, srcList, params);
    } else {
        params.repeatTimes  = colNum / tAlign;
        params.dstRepStride = rowNum;
        params.srcRepStride = 1;
        for (int32_t rowLoop = 0; rowLoop < (int32_t)(rowNum / SC_RB_TRANS_ADDR_LEN); rowLoop++) {
            for (int32_t i = 0; i < (int32_t)SC_RB_TRANS_ADDR_LEN; i++) {
                srcList[i] = static_cast<uint64_t>(
                    src[rowLoop * SC_RB_TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
                dstList[i] = static_cast<uint64_t>(
                    dst[rowLoop * SC_RB_TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
            }
            TransDataTo5HD<T>(dstList, srcList, params);
        }
    }
}

template <typename T>
template <typename U>
__aicore__ inline void AdaptiveAvgPool3dSplitCRegbase<T>::TransposeB32(
    LocalTensor<U> dst, LocalTensor<U> src, uint32_t rowNum, uint32_t colNum)
{
    uint64_t dstList[SC_RB_TRANS_ADDR_LEN];
    uint64_t srcList[SC_RB_TRANS_ADDR_LEN];
    TransDataTo5HDParams params;
    params.dstHighHalf = false;
    params.srcHighHalf = false;

    uint64_t tAlign = ubBlockSize_ / sizeof(U);
    if (colNum == tAlign) {
        params.repeatTimes  = rowNum / SC_RB_TRANS_ADDR_LEN;
        params.dstRepStride = SC_RB_TRANS_ADDR_LEN * sizeof(int32_t) / ubBlockSize_;
        params.srcRepStride = SC_RB_TRANS_ADDR_LEN;
        for (int32_t i = 0; i < (int32_t)SC_RB_TRANS_ADDR_LEN; i++) {
            srcList[i] = static_cast<uint64_t>(src[i * tAlign].GetPhyAddr());
        }
        for (int32_t i = 0; i < (int32_t)SC_RB_TRANS_LEN_B32; i++) {
            dstList[i * 2]     = static_cast<uint64_t>(dst[i * rowNum].GetPhyAddr());
            dstList[i * 2 + 1] = static_cast<uint64_t>(dst[i * rowNum + tAlign].GetPhyAddr());
        }
        if (params.repeatTimes == 1) {
            params.srcRepStride = 0;
            params.dstRepStride = 0;
        }
        TransDataTo5HD<U>(dstList, srcList, params);
    } else {
        params.repeatTimes  = colNum / tAlign;
        params.dstRepStride = rowNum;
        params.srcRepStride = 1;
        for (int32_t rowLoop = 0; rowLoop < (int32_t)(rowNum / SC_RB_TRANS_ADDR_LEN); rowLoop++) {
            for (int32_t i = 0; i < (int32_t)SC_RB_TRANS_ADDR_LEN; i++) {
                srcList[i] = static_cast<uint64_t>(
                    src[rowLoop * SC_RB_TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
            }
            for (int32_t i = 0; i < (int32_t)SC_RB_TRANS_LEN_B32; i++) {
                dstList[i * 2]     = static_cast<uint64_t>(
                    dst[rowLoop * SC_RB_TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
                dstList[i * 2 + 1] = static_cast<uint64_t>(
                    dst[rowLoop * SC_RB_TRANS_ADDR_LEN + i * rowNum + tAlign].GetPhyAddr());
            }
            TransDataTo5HD<U>(dstList, srcList, params);
        }
    }
}

// ---- CopyIn ------------------------------------------------------------------

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitCRegbase<T>::CopyIn(
    int64_t ncIdx, int64_t ncNum,
    int64_t diStart, int64_t diLen,
    int64_t hiStart, int64_t hiLen,
    int64_t wiStart, int64_t wiLen)
{
    // NCDHW layout: x[nc][d][h][w]  stride per d-row = hIn*wIn
    uint32_t wiLenAlign = ops::CeilAlign(static_cast<uint32_t>(wiLen), ubAlignNum_);
    LocalTensor<T> xLocal = inputQue_.AllocTensor<T>();

    int64_t xOffset = ncIdx * inDHW_ + diStart * inHW_ + hiStart * tilingData_.wIn + wiStart;

    DataCopyExtParams paramsIn = {
        static_cast<uint16_t>(hiLen),
        static_cast<uint32_t>(wiLen * sizeof(T)),
        static_cast<uint32_t>((tilingData_.wIn - wiLen) * sizeof(T)),
        0, 0};
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};

    LoopModeParams loopParams;
    loopParams.loop1Size     = static_cast<int64_t>(diLen);
    loopParams.loop2Size     = static_cast<int64_t>(ncNum);
    loopParams.loop1SrcStride = inHW_ * sizeof(T);
    loopParams.loop2SrcStride = inDHW_ * sizeof(T);
    loopParams.loop1DstStride = hiLen * wiLenAlign * sizeof(T);
    loopParams.loop2DstStride = diLen * hiLen * wiLenAlign * sizeof(T);

    SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
    DataCopyPad(xLocal, xGm_[xOffset], paramsIn, padParams);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    inputQue_.EnQue(xLocal);
}

// ---- TransIn -----------------------------------------------------------------

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitCRegbase<T>::TransIn(
    uint32_t diLen, uint32_t hiLen, uint32_t wiLen, uint32_t ncNum)
{
    uint32_t wiLenAlign = ops::CeilAlign(wiLen, ubAlignNum_);
    uint32_t dhwLen     = diLen * hiLen * wiLenAlign;

    LocalTensor<T> xLocal     = inputQue_.DeQue<T>();
    LocalTensor<T> xTransLocal = transQue_.AllocTensor<T>();

    if constexpr (IsSameType<T, float>::value) {
        TransposeB32<T>(xTransLocal, xLocal, ncNum, dhwLen);
    } else {
        TransposeB16(xTransLocal, xLocal, ncNum, dhwLen);
    }

    inputQue_.FreeTensor(xLocal);
    transQue_.EnQue(xTransLocal);
}

// ---- Compute -----------------------------------------------------------------
// After TransIn the layout in transQue_ is [dhwAlign × ncFactor].
// For each output point (od, oh, ow), we accumulate over its pooling window,
// then write the average into avgQue_ at position [(od*hoFactor*woFactor + oh*woFactor + ow) × ncFactor].

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitCRegbase<T>::Compute(
    int64_t doIdx, int64_t doNum,
    int64_t hoIdx, int64_t hoNum,
    int64_t woIdx, int64_t woNum,
    int64_t diStart, int64_t diLen,
    int64_t hiStart, int64_t hiLen,
    int64_t wiStart, int64_t wiLen,
    uint32_t ncNum)
{
    uint32_t wiLenAlign = ops::CeilAlign(static_cast<uint32_t>(wiLen), ubAlignNum_);
    uint32_t hiWiAlign  = static_cast<uint32_t>(hiLen) * wiLenAlign;
    uint32_t woNumAlign = ops::CeilAlign(static_cast<uint32_t>(woNum), ubAlignNum_);

    LocalTensor<T>     xTransLocal = transQue_.DeQue<T>();
    LocalTensor<float> avgLocal    = avgQue_.AllocTensor<float>();

    __local_mem__ T*     transAddr = (__local_mem__ T*)xTransLocal.GetPhyAddr();
    __local_mem__ float* avgAddr   = (__local_mem__ float*)avgLocal.GetPhyAddr();

    // MaskReg for vlNum_ elements
    MicroAPI::MaskReg calMask = MicroAPI::CreateMask<int32_t>();

    uint16_t vfLen = static_cast<uint16_t>(vlNum_);

    for (int64_t di = 0; di < doNum; di++) {
        int64_t odGlobal  = doIdx * tilingData_.doFactor + di;
        int64_t dstart    = StartIndex(odGlobal, tilingData_.dOut, tilingData_.dIn);
        int64_t dend      = EndIndex(odGlobal, tilingData_.dOut, tilingData_.dIn);
        // dstart/dend are global; offset relative to diStart
        int64_t dLocalStart = dstart - diStart;
        int64_t dLocalEnd   = dend   - diStart;

        for (int64_t hi = 0; hi < hoNum; hi++) {
            int64_t ohGlobal  = hoIdx * tilingData_.hoFactor + hi;
            int64_t hstart    = StartIndex(ohGlobal, tilingData_.hOut, tilingData_.hIn);
            int64_t hend      = EndIndex(ohGlobal, tilingData_.hOut, tilingData_.hIn);
            int64_t hLocalStart = hstart - hiStart;
            int64_t hLocalEnd   = hend   - hiStart;

            for (int64_t wi = 0; wi < woNum; wi++) {
                int64_t owGlobal  = woIdx * tilingData_.woFactor + wi;
                int64_t wstart    = StartIndex(owGlobal, tilingData_.wOut, tilingData_.wIn);
                int64_t wend      = EndIndex(owGlobal, tilingData_.wOut, tilingData_.wIn);
                int64_t wLocalStart = wstart - wiStart;
                int64_t wLocalEnd   = wend   - wiStart;

                int64_t windowSize = (dend - dstart) * (hend - hstart) * (wend - wstart);
                float   factor     = 1.0f / static_cast<float>(windowSize);

                // Output position in avgLocal: layout [doNum×hoNum×woNumAlign × ncFactor]
                // But we use the same maxInputSize buffer, so output layout is
                // [doNum × hoNum × woNumAlign × vlNum_]
                int64_t outOffset = (di * hoNum * woNumAlign + hi * woNumAlign + wi) * vlNum_;
                __local_mem__ float* outPtr = avgAddr + outOffset;

                // Initialize accumulator to 0
                __VEC_SCOPE__
                {
                    MicroAPI::RegTensor<float> zeroReg;
                    MicroAPI::Duplicate(zeroReg, 0.0f);
                    MicroAPI::DataCopy(outPtr, zeroReg, calMask);
                }
                MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_LOAD, MicroAPI::MemType::VEC_STORE>();

                // Accumulate pooling window
                for (int64_t id = dLocalStart; id < dLocalEnd; id++) {
                    for (int64_t ih = hLocalStart; ih < hLocalEnd; ih++) {
                        for (int64_t iw = wLocalStart; iw < wLocalEnd; iw++) {
                            // transposed layout: [dhwAlign × vlNum_]
                            // position of (id, ih, iw) in transposed buffer:
                            int64_t spatialIdx = id * hiWiAlign + ih * wiLenAlign + iw;
                            __local_mem__ T* srcPtr = transAddr + spatialIdx * vlNum_;

                            __VEC_SCOPE__
                            {
                                MicroAPI::RegTensor<float> sumReg;
                                MicroAPI::RegTensor<float> valReg;

                                if constexpr (IsSameType<T, float>::value) {
                                    MicroAPI::DataCopy(valReg, (__local_mem__ float*)srcPtr);
                                } else if constexpr (IsSameType<T, half>::value) {
                                    MicroAPI::RegTensor<half> halfReg;
                                    MicroAPI::AddrReg srcAddrReg = MicroAPI::CreateAddrReg<half>(0, vlNum_);
                                    MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
                                        halfReg, (__local_mem__ half*)srcPtr, srcAddrReg);
                                    MicroAPI::Cast<float, half, SC_RB_CASTB2TOB4>(valReg, halfReg, calMask);
                                } else {
                                    MicroAPI::RegTensor<bfloat16_t> bf16Reg;
                                    MicroAPI::AddrReg srcAddrReg = MicroAPI::CreateAddrReg<bfloat16_t>(0, vlNum_);
                                    MicroAPI::DataCopy<bfloat16_t, MicroAPI::LoadDist::DIST_UNPACK_B16>(
                                        bf16Reg, (__local_mem__ bfloat16_t*)srcPtr, srcAddrReg);
                                    MicroAPI::Cast<float, bfloat16_t, SC_RB_CASTB2TOB4>(valReg, bf16Reg, calMask);
                                }
                                MicroAPI::DataCopy(sumReg, outPtr);
                                MicroAPI::Add(sumReg, sumReg, valReg, calMask);
                                MicroAPI::DataCopy(outPtr, sumReg, calMask);
                            }
                            MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_LOAD, MicroAPI::MemType::VEC_STORE>();
                        }
                    }
                }

                // Multiply by 1/windowSize
                __VEC_SCOPE__
                {
                    MicroAPI::RegTensor<float> sumReg;
                    MicroAPI::RegTensor<float> factorReg;
                    MicroAPI::RegTensor<float> resReg;
                    MicroAPI::Duplicate(factorReg, factor);
                    MicroAPI::DataCopy(sumReg, outPtr);
                    MicroAPI::Mul(resReg, sumReg, factorReg, calMask);
                    MicroAPI::DataCopy(outPtr, resReg, calMask);
                }
                MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_LOAD, MicroAPI::MemType::VEC_STORE>();
            }
        }
    }

    transQue_.FreeTensor(xTransLocal);
    avgQue_.EnQue(avgLocal);
}

// ---- TransOut ----------------------------------------------------------------
// avgQue_ layout: [doNum×hoNum×woNumAlign × vlNum_]  (float)
// After TransposeB32: [vlNum_ × doNum×hoNum×woNumAlign]  → NCDHW view

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitCRegbase<T>::TransOut(
    int64_t doNum, int64_t hoNum, int64_t woNum, uint32_t ncNum)
{
    uint32_t woNumAlign  = ops::CeilAlign(static_cast<uint32_t>(woNum), ubAlignNum_);
    int64_t  dhwOut      = doNum * hoNum * woNumAlign;
    uint32_t dhwOutAlign = static_cast<uint32_t>(
        ops::CeilAlign(dhwOut, static_cast<int64_t>(SC_RB_TRANS_ADDR_LEN)));

    LocalTensor<float> avgLocal  = avgQue_.DeQue<float>();
    LocalTensor<float> outLocal  = transQue_.AllocTensor<float>();

    TransposeB32<float>(outLocal, avgLocal, dhwOutAlign, ncNum);

    avgQue_.FreeTensor(avgLocal);
    transQue_.EnQue(outLocal);
}

// ---- CopyOut -----------------------------------------------------------------

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitCRegbase<T>::CopyOut(
    int64_t ncIdx, int64_t ncNum,
    int64_t doIdx, int64_t doNum,
    int64_t hoIdx, int64_t hoNum,
    int64_t woIdx, int64_t woNum)
{
    uint32_t woNumAlign  = ops::CeilAlign(static_cast<uint32_t>(woNum), ubAlignNum_);
    int64_t  dhwOut      = doNum * hoNum * woNumAlign;
    uint32_t dhwOutAlign = static_cast<uint32_t>(
        ops::CeilAlign(dhwOut, static_cast<int64_t>(SC_RB_TRANS_ADDR_LEN)));

    int64_t yOffset = ncIdx * outDHW_ +
                      doIdx * tilingData_.doFactor * outHW_ +
                      hoIdx * tilingData_.hoFactor * tilingData_.wOut +
                      woIdx * tilingData_.woFactor;

    DataCopyExtParams valueParams;
    valueParams.blockCount = static_cast<uint16_t>(hoNum);
    valueParams.blockLen   = static_cast<uint32_t>(woNum * sizeof(T));
    valueParams.srcStride  = 0;
    valueParams.dstStride  = static_cast<uint32_t>((tilingData_.wOut - woNum) * sizeof(T));

    LoopModeParams loopParams;
    loopParams.loop1Size     = doNum;
    loopParams.loop2Size     = ncNum;
    loopParams.loop1SrcStride = hoNum * woNumAlign * sizeof(T);
    loopParams.loop2SrcStride = static_cast<int64_t>(dhwOutAlign) * sizeof(T);
    loopParams.loop1DstStride = outHW_ * sizeof(T);
    loopParams.loop2DstStride = outDHW_ * sizeof(T);

    LocalTensor<float> outFloatLocal = transQue_.DeQue<float>();

    SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);
    if constexpr (IsSameType<T, float>::value) {
        DataCopyPad(yGm_[yOffset], outFloatLocal, valueParams);
    } else {
        // avgQue_ reused as cast buffer
        LocalTensor<T> castLocal = avgQue_.AllocTensor<T>();
        if constexpr (IsSameType<T, half>::value) {
            Cast(castLocal, outFloatLocal, RoundMode::CAST_NONE,
                 static_cast<uint64_t>(ncNum * dhwOutAlign));
        } else {
            Cast(castLocal, outFloatLocal, RoundMode::CAST_RINT,
                 static_cast<uint64_t>(ncNum * dhwOutAlign));
        }
        avgQue_.EnQue(castLocal);
        castLocal = avgQue_.DeQue<T>();
        DataCopyPad(yGm_[yOffset], castLocal, valueParams);
        avgQue_.FreeTensor(castLocal);
    }
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);

    transQue_.FreeTensor(outFloatLocal);
}

// ---- ProcessBlock ------------------------------------------------------------

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitCRegbase<T>::ProcessBlock(int64_t blockIdx)
{
    // Decode (ncOuter, doOuter, hoOuter, woOuter) from flat blockIdx
    int64_t dhwOuter = tilingData_.doOuter * tilingData_.hoOuter * tilingData_.woOuter;
    int64_t hwOuter  = tilingData_.hoOuter * tilingData_.woOuter;

    int64_t ncIdx  = blockIdx / dhwOuter;
    int64_t dhwRem = blockIdx % dhwOuter;
    int64_t doIdx  = dhwRem / hwOuter;
    int64_t hwRem  = dhwRem % hwOuter;
    int64_t hoIdx  = hwRem / tilingData_.woOuter;
    int64_t woIdx  = hwRem % tilingData_.woOuter;

    int64_t ncNum = (ncIdx == tilingData_.ncOuter - 1) ? tilingData_.ncTail : tilingData_.ncFactor;
    int64_t doNum = (doIdx == tilingData_.doOuter - 1) ? tilingData_.doTail : tilingData_.doFactor;
    int64_t hoNum = (hoIdx == tilingData_.hoOuter - 1) ? tilingData_.hoTail : tilingData_.hoFactor;
    int64_t woNum = (woIdx == tilingData_.woOuter - 1) ? tilingData_.woTail : tilingData_.woFactor;

    // Global output index range → input window range
    int64_t odStart = doIdx * tilingData_.doFactor;
    int64_t odEnd   = odStart + doNum;
    int64_t ohStart = hoIdx * tilingData_.hoFactor;
    int64_t ohEnd   = ohStart + hoNum;
    int64_t owStart = woIdx * tilingData_.woFactor;
    int64_t owEnd   = owStart + woNum;

    int64_t diStart = StartIndex(odStart, tilingData_.dOut, tilingData_.dIn);
    int64_t diEnd   = EndIndex(odEnd - 1, tilingData_.dOut, tilingData_.dIn);
    int64_t hiStart = StartIndex(ohStart, tilingData_.hOut, tilingData_.hIn);
    int64_t hiEnd   = EndIndex(ohEnd - 1, tilingData_.hOut, tilingData_.hIn);
    int64_t wiStart = StartIndex(owStart, tilingData_.wOut, tilingData_.wIn);
    int64_t wiEnd   = EndIndex(owEnd - 1, tilingData_.wOut, tilingData_.wIn);

    int64_t diLen = diEnd - diStart;
    int64_t hiLen = hiEnd - hiStart;
    int64_t wiLen = wiEnd - wiStart;

    CopyIn(ncIdx * tilingData_.ncFactor, ncNum, diStart, diLen, hiStart, hiLen, wiStart, wiLen);
    TransIn(static_cast<uint32_t>(diLen), static_cast<uint32_t>(hiLen),
            static_cast<uint32_t>(wiLen), static_cast<uint32_t>(ncNum));
    Compute(doIdx, doNum, hoIdx, hoNum, woIdx, woNum,
            diStart, diLen, hiStart, hiLen, wiStart, wiLen,
            static_cast<uint32_t>(ncNum));
    TransOut(doNum, hoNum, woNum, static_cast<uint32_t>(ncNum));
    CopyOut(ncIdx * tilingData_.ncFactor, ncNum,
            doIdx, doNum, hoIdx, hoNum, woIdx, woNum);
}

// ---- Process ----------------------------------------------------------------

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitCRegbase<T>::Process()
{
    if (GetBlockIdx() >= tilingData_.useCoreNum) {
        return;
    }
    int64_t curBlockNum = (GetBlockIdx() == tilingData_.useCoreNum - 1)
                              ? tilingData_.blockTail
                              : tilingData_.blockFactor;
    int64_t blockStart  = GetBlockIdx() * tilingData_.blockFactor;

    for (int64_t i = 0; i < curBlockNum; i++) {
        ProcessBlock(blockStart + i);
    }
}

} // namespace AdaptivePool3d

#endif // ADAPTIVE_AVG_POOL3D_SPLIT_C_REGBASE_H_
