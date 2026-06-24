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
 * \file adaptive_avg_pool3d_split_w_rb.h
 * \brief RegBase implementation of split_w template for adaptive_avg_pool3d (NCDHW format)
 *
 * Data flow: GM(NCDHW) -> CopyIn(NCDHW) -> Transpose(NDHWC) -> Compute -> Transpose(NCDHW) -> CopyOut(GM)
 * When the full pooling window (kD*kH*kW) doesn't fit in UB, the W dimension is tiled.
 */

#ifndef ADAPTIVE_AVG_POOL3D_SPLIT_W_RB_H_
#define ADAPTIVE_AVG_POOL3D_SPLIT_W_RB_H_

#include <type_traits>
#include "kernel_operator.h"
#include "adaptive_pool3d_tiling_struct.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"

namespace AdaptivePool3d {
using namespace AscendC;

constexpr int32_t SPLIT_W_RB_BUFFER_NUM = 2;
constexpr int32_t SPLIT_W_RB_BATCH_OUT = 1024;
constexpr int32_t SPLIT_W_RB_ALIGN = 32;

template <typename T>
class AdaptiveAvgPool3dSplitWRB {
public:
    __aicore__ inline AdaptiveAvgPool3dSplitWRB(
        const AdaptivePool3DTiling::AdaptivePool3dSplitTilingData& tilingData, TPipe& pipe)
        : tilingData_(tilingData), pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y);
    __aicore__ inline void Process();

private:
    __aicore__ inline int64_t CalStartIdx(int64_t idx, int64_t inLen, int64_t outLen)
    {
        return static_cast<int64_t>(ops::FloorDiv(static_cast<int32_t>(idx * inLen), static_cast<int32_t>(outLen)));
    }

    __aicore__ inline int64_t CalEndIdx(int64_t idx, int64_t inLen, int64_t outLen)
    {
        return static_cast<int64_t>(ops::CeilDiv(static_cast<int32_t>((idx + 1) * inLen), static_cast<int32_t>(outLen)));
    }

    __aicore__ inline void CalcWindowSize(int64_t spatialIdx);
    __aicore__ inline void CopyInTile(int64_t nIdx, int64_t cOffset, int64_t cLen,
                                       int64_t dStart, int64_t kD, int64_t hStart, int64_t kH,
                                       int64_t wStart, int64_t tileW);
    __aicore__ inline void TransposeAndAccum(int64_t cLen, int64_t spatialLen);
    __aicore__ inline void ComputeAvgAndStore(int64_t windowSize, int64_t cLen, int64_t outBufOffset);
    __aicore__ inline void CopyOutNCDHW(int64_t nIdx, int64_t cOffset, int64_t cLen,
                                         int64_t od, int64_t oh, int64_t ow);
    __aicore__ inline void InitSumBuffer(int64_t cLen);

    TPipe pipe_;
    TQue<QuePosition::VECIN, SPLIT_W_RB_BUFFER_NUM> inputQue_;
    TBuf<QuePosition::VECCALC> transUB_;
    TBuf<QuePosition::VECCALC> sumUB_;
    TBuf<QuePosition::VECCALC> outputUB_;
    GlobalTensor<T> xGm_, yGm_;
    const AdaptivePool3DTiling::AdaptivePool3dSplitTilingData tilingData_;

    int64_t inHW_ = 1;
    int64_t inDHW_ = 1;
    int64_t outHW_ = 1;
    int64_t outDHW_ = 1;
    int64_t curNIdx_ = 0;
    int64_t curOd_ = 0, curOh_ = 0, curOw_ = 0;
    int64_t curkD_ = 1, curkH_ = 1, curkW_ = 1;
    int64_t curDstart_ = 0, curHstart_ = 0, curWstart_ = 0;
    int64_t inputTileNum_ = 1;
};

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitWRB<T>::Init(GM_ADDR x, GM_ADDR y)
{
    inHW_ = tilingData_.inH * tilingData_.inW;
    inDHW_ = tilingData_.inD * inHW_;
    outHW_ = tilingData_.outH * tilingData_.outW;
    outDHW_ = tilingData_.outD * outHW_;
    inputTileNum_ = tilingData_.inputTileNum;

    xGm_.SetGlobalBuffer((__gm__ T*)x);
    yGm_.SetGlobalBuffer((__gm__ T*)y);

    int64_t cTile = tilingData_.cTileLength;
    int64_t maxSpatial = tilingData_.maxCount;

    pipe_.InitBuffer(inputQue_, SPLIT_W_RB_BUFFER_NUM, cTile * maxSpatial * sizeof(T));
    pipe_.InitBuffer(transUB_, cTile * maxSpatial * sizeof(float));
    pipe_.InitBuffer(sumUB_, cTile * sizeof(float));
    pipe_.InitBuffer(outputUB_, SPLIT_W_RB_BATCH_OUT * sizeof(T));
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitWRB<T>::CalcWindowSize(int64_t spatialIdx)
{
    int64_t nOutDHW = tilingData_.outD * outHW_;
    curNIdx_ = static_cast<int64_t>(ops::FloorDiv(static_cast<int32_t>(spatialIdx), static_cast<int32_t>(nOutDHW)));
    int64_t rem = spatialIdx - curNIdx_ * nOutDHW;
    curOd_ = static_cast<int64_t>(ops::FloorDiv(static_cast<int32_t>(rem), static_cast<int32_t>(outHW_)));
    rem = rem - curOd_ * outHW_;
    curOh_ = static_cast<int64_t>(ops::FloorDiv(static_cast<int32_t>(rem), static_cast<int32_t>(tilingData_.outW)));
    curOw_ = rem - curOh_ * tilingData_.outW;

    curDstart_ = CalStartIdx(curOd_, tilingData_.inD, tilingData_.outD);
    curHstart_ = CalStartIdx(curOh_, tilingData_.inH, tilingData_.outH);
    curWstart_ = CalStartIdx(curOw_, tilingData_.inW, tilingData_.outW);
    curkD_ = CalEndIdx(curOd_, tilingData_.inD, tilingData_.outD) - curDstart_;
    curkH_ = CalEndIdx(curOh_, tilingData_.inH, tilingData_.outH) - curHstart_;
    curkW_ = CalEndIdx(curOw_, tilingData_.inW, tilingData_.outW) - curWstart_;
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitWRB<T>::CopyInTile(
    int64_t nIdx, int64_t cOffset, int64_t cLen,
    int64_t dStart, int64_t kD, int64_t hStart, int64_t kH,
    int64_t wStart, int64_t tileW)
{
    LocalTensor<T> xLocal = inputQue_.AllocTensor<T>();

    int64_t tileWAligned = static_cast<int64_t>(ops::CeilAlign(static_cast<int32_t>(tileW), static_cast<int32_t>(SPLIT_W_RB_ALIGN / sizeof(T))));

    int64_t gmOffset = nIdx * tilingData_.dimC * inDHW_ + cOffset * inDHW_ +
                       dStart * inHW_ + hStart * tilingData_.inW + wStart;

    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = kD;
    loopModeParams.loop2Size = cLen;
    loopModeParams.loop1SrcStride = inHW_ * sizeof(T);
    loopModeParams.loop2SrcStride = inDHW_ * sizeof(T);
    loopModeParams.loop1DstStride = kH * tileWAligned * sizeof(T);
    loopModeParams.loop2DstStride = kD * kH * tileWAligned * sizeof(T);

    DataCopyPadExtParams<T> padParams =
        DataCopyPadExtParams<T>(true, 0, static_cast<uint8_t>(tileWAligned - tileW), static_cast<T>(0));

    DataCopyExtParams copyParams;
    copyParams.blockCount = kH;
    copyParams.blockLen = tileW * sizeof(T);
    copyParams.srcStride = (tilingData_.inW - tileW) * sizeof(T);
    copyParams.dstStride = 0;

    SetLoopModePara(loopModeParams, DataCopyMVType::OUT_TO_UB);
    DataCopyPad(xLocal, xGm_[gmOffset], copyParams, padParams);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    inputQue_.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitWRB<T>::TransposeAndAccum(
    int64_t cLen, int64_t spatialLen)
{
    // Accumulate spatial values into sum buffer for each channel
    // Input layout in inputQue_: [cLen][spatialLen] (NCDHW order per tile)
    // Sum layout in sumUB_: [cLen] accumulated values (float)
    // For each channel c: sum[c] += sum_over_s(src[c * spatialLen + s])

    LocalTensor<T> xLocal = inputQue_.DeQue<T>();
    LocalTensor<float> sumLocal = sumUB_.Get<float>();
    __local_mem__ T* srcAddr = (__local_mem__ T*)xLocal.GetPhyAddr();
    __local_mem__ float* sumAddr = (__local_mem__ float*)sumLocal.GetPhyAddr();

    __VEC_SCOPE__
    {
        MicroAPI::MaskReg maskOne = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();

        for (uint16_t c = 0; c < static_cast<uint16_t>(cLen); c++) {
            for (uint16_t s = 0; s < static_cast<uint16_t>(spatialLen); s++) {
                MicroAPI::RegTensor<float> valReg;

                if constexpr (IsSameType<T, float>::value) {
                    MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(
                        valReg, srcAddr + c * spatialLen + s);
                } else {
                    if constexpr (IsSameType<T, half>::value) {
                        MicroAPI::RegTensor<half> tmpReg;
                        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
                            tmpReg,
                            (__local_mem__ half*)(srcAddr + c * spatialLen + s));
                        MicroAPI::Cast<float, half, CASTB2TOB4>(valReg, tmpReg, maskOne);
                    } else {
                        MicroAPI::RegTensor<bfloat16_t> tmpReg;
                        MicroAPI::DataCopy<bfloat16_t, MicroAPI::LoadDist::DIST_UNPACK_B16>(
                            tmpReg,
                            (__local_mem__ bfloat16_t*)(srcAddr + c * spatialLen + s));
                        MicroAPI::Cast<float, bfloat16_t, CASTB2TOB4>(valReg, tmpReg, maskOne);
                    }
                }

                MicroAPI::RegTensor<float> curSum;
                MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(
                    curSum, sumAddr + c);
                MicroAPI::Add(curSum, curSum, valReg, maskOne);
                MicroAPI::DataCopy<float, MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B32>(
                    sumAddr + c, curSum, maskOne);
            }
        }
    }
    inputQue_.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitWRB<T>::InitSumBuffer(int64_t cLen)
{
    LocalTensor<float> sumLocal = sumUB_.Get<float>();
    __local_mem__ float* sumAddr = (__local_mem__ float*)sumLocal.GetPhyAddr();
    uint32_t vfLen = platform::GetVRegSize() / sizeof(float);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> zeroReg;
        MicroAPI::Duplicate(zeroReg, 0.0f);
        uint32_t cRemain = cLen;
        uint16_t cLoops = ops::CeilDiv(static_cast<uint32_t>(cLen), vfLen);
        for (uint16_t ci = 0; ci < cLoops; ci++) {
            MicroAPI::MaskReg mask = MicroAPI::UpdateMask<float>(cRemain);
            MicroAPI::AddrReg addrOfs = MicroAPI::CreateAddrReg<float>(ci, vfLen);
            MicroAPI::DataCopy(sumAddr, zeroReg, addrOfs, mask);
        }
    }
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitWRB<T>::ComputeAvgAndStore(
    int64_t windowSize, int64_t cLen, int64_t outBufOffset)
{
    LocalTensor<float> sumLocal = sumUB_.Get<float>();
    LocalTensor<T> outputLocal = outputUB_.Get<T>();
    __local_mem__ float* sumAddr = (__local_mem__ float*)sumLocal.GetPhyAddr();
    __local_mem__ T* outAddr = (__local_mem__ T*)outputLocal.GetPhyAddr();

    uint32_t vfLen = platform::GetVRegSize() / sizeof(float);
    float divVal = static_cast<float>(windowSize);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::RegTensor<float> divReg;
        MicroAPI::Duplicate(divReg, divVal);

        uint32_t cRemain = cLen;
        uint16_t cLoops = ops::CeilDiv(static_cast<uint32_t>(cLen), vfLen);

        for (uint16_t ci = 0; ci < cLoops; ci++) {
            MicroAPI::MaskReg mask = MicroAPI::UpdateMask<float>(cRemain);
            MicroAPI::AddrReg addrOfs = MicroAPI::CreateAddrReg<float>(ci, vfLen);

            MicroAPI::DataCopy(sumReg, sumAddr, addrOfs);
            MicroAPI::Div(sumReg, sumReg, divReg, mask);

            if constexpr (IsSameType<T, float>::value) {
                MicroAPI::DataCopy(outAddr + outBufOffset, sumReg,
                    MicroAPI::CreateAddrReg<float>(ci, vfLen), mask);
            } else {
                if constexpr (IsSameType<T, half>::value) {
                    MicroAPI::RegTensor<half> outReg;
                    MicroAPI::Cast<half, float, CASTB4TOB2>(outReg, sumReg, mask);
                    MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B16>(
                        (__local_mem__ half*)(outAddr + outBufOffset) + ci * vfLen, outReg, mask);
                } else {
                    MicroAPI::RegTensor<bfloat16_t> outReg;
                    MicroAPI::Cast<bfloat16_t, float, CASTB4TOB2>(outReg, sumReg, mask);
                    MicroAPI::DataCopy<bfloat16_t, MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B16>(
                        (__local_mem__ bfloat16_t*)(outAddr + outBufOffset) + ci * vfLen, outReg, mask);
                }
            }
        }
    }
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitWRB<T>::CopyOutNCDHW(
    int64_t nIdx, int64_t cOffset, int64_t cLen,
    int64_t od, int64_t oh, int64_t ow)
{
    event_t eventIdVtoMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventIdVtoMTE3);
    WaitFlag<HardEvent::V_MTE3>(eventIdVtoMTE3);

    LocalTensor<T> outputLocal = outputUB_.Get<T>();

    int64_t gmBase = nIdx * tilingData_.dimC * outDHW_ + cOffset * outDHW_ +
                     od * outHW_ + oh * tilingData_.outW + ow;

    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = 1;
    loopModeParams.loop2Size = cLen;
    loopModeParams.loop1SrcStride = 0;
    loopModeParams.loop2SrcStride = sizeof(T);
    loopModeParams.loop1DstStride = 0;
    loopModeParams.loop2DstStride = outDHW_ * sizeof(T);

    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    SetLoopModePara(loopModeParams, DataCopyMVType::UB_TO_OUT);
    DataCopyPad(yGm_[gmBase], outputLocal, copyParams);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitWRB<T>::Process()
{
    int64_t totalSpatialPoints = tilingData_.dimN * outDHW_;
    int64_t beginIdx = 0;
    int64_t endIdx = 0;

    if (GetBlockIdx() < tilingData_.blockTail) {
        beginIdx = GetBlockIdx() * (tilingData_.blockFactor + 1);
        endIdx = beginIdx + tilingData_.blockFactor + 1;
    } else {
        beginIdx = GetBlockIdx() * tilingData_.blockFactor + tilingData_.blockTail;
        endIdx = beginIdx + tilingData_.blockFactor;
    }

    if (endIdx > totalSpatialPoints) {
        endIdx = totalSpatialPoints;
    }

    int64_t cTile = tilingData_.cTileLength;

    for (int64_t spatialIdx = beginIdx; spatialIdx < endIdx; spatialIdx++) {
        CalcWindowSize(spatialIdx);

        int64_t windowSize = curkD_ * curkH_ * curkW_;

        for (int64_t cOffset = 0; cOffset < tilingData_.dimC; cOffset += cTile) {
            int64_t cLen = (cOffset + cTile <= tilingData_.dimC) ? cTile : (tilingData_.dimC - cOffset);

            // Initialize sum buffer to zero
            InitSumBuffer(cLen);

            // Tile the W dimension of the pooling window
            int64_t wLoop = static_cast<int64_t>(ops::CeilDiv(static_cast<int32_t>(curkW_), static_cast<int32_t>(inputTileNum_)));
            for (int64_t wi = 0; wi < wLoop; wi++) {
                int64_t wTileStart = curWstart_ + wi * inputTileNum_;
                int64_t tileW = (wi < wLoop - 1) ? inputTileNum_ : curkW_ - wi * inputTileNum_;

                int64_t tileSpatialLen = curkD_ * curkH_ * tileW;

                // Step 1: CopyIn NCDHW data for cLen channels, tileW width
                CopyInTile(curNIdx_, cOffset, cLen,
                           curDstart_, curkD_, curHstart_, curkH_,
                           wTileStart, tileW);

                // Step 2: Transpose and accumulate into sum buffer
                TransposeAndAccum(cLen, tileSpatialLen);
            }

            // Step 3: Compute average and store
            ComputeAvgAndStore(windowSize, cLen, 0);

            // Step 4: CopyOut NCDHW
            CopyOutNCDHW(curNIdx_, cOffset, cLen, curOd_, curOh_, curOw_);
        }
    }
}

} // namespace AdaptivePool3d
#endif // ADAPTIVE_AVG_POOL3D_SPLIT_W_RB_H_
