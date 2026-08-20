/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file avg_pool3_d_grad_ksize_one_kernel.h
 * \brief KsizeOne kernel for 3D average pooling backward (arch35).
 *        When kD=kH=kW=1: read grads (pooled) compactly via DataCopyPad, Div by divisor,
 *        scatter to output (original) at stride-strided positions via NDDMA.
 *        Per-tile zero bounding box eliminates SyncAll.
 */

#ifndef AVG_POOL3_D_GRAD_KSIZE_ONE_KERNEL_H_
#define AVG_POOL3_D_GRAD_KSIZE_ONE_KERNEL_H_

#include "kernel_operator.h"
#include "../inc/platform.h"
#include "avg_pool3_d_grad_base.h"
#include "avg_pool3_d_grad_tiling_data.h"

namespace AvgPool3DGradKsizeOneNameSpace {
using namespace AscendC;
using namespace AvgPool3DGrad;

constexpr int64_t ZERO_BUF_BYTES = 8192;
constexpr int64_t ZERO_OUTPUT_LOOP_ELEMS = 512;

struct ShapeInfo {
    uint32_t n = 0;
    uint32_t depth = 0;
    uint32_t height = 0;
    uint32_t width = 0;
    uint32_t channel = 0;
};

template <typename T>
class AvgPool3DGradKsizeOne {
public:
    __aicore__ inline AvgPool3DGradKsizeOne(TPipe* pipe, const AvgPool3DGradKsizeOneTilingData* __restrict tiling)
        : pipe_(pipe), tilingData_(tiling)
    {}
    __aicore__ inline void Init(GM_ADDR grads, GM_ADDR output);
    __aicore__ inline void Process();

private:
    __aicore__ inline void FillZeroBuffer();
    __aicore__ inline void ZeroTileOutput(int64_t nStart, int64_t nEnd, int64_t dStart, int64_t dEnd, int64_t hStart,
                                          int64_t hEnd, int64_t wStart, int64_t wEnd);
    __aicore__ inline void CopyInMultiRows(int64_t offset, const ShapeInfo& inputInfo);
    __aicore__ inline void CopyOut(int64_t baseOffset, const ShapeInfo& tileInfo);
    __aicore__ inline void Compute(uint32_t datalen);
    __aicore__ inline void ComputeAvg(uint32_t datalen);

    TPipe* pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;
    TBuf<QuePosition::VECCALC> zeroBuf_;
    GlobalTensor<T> gradGm_;
    GlobalTensor<T> yGm_;
    const AvgPool3DGradKsizeOneTilingData* tilingData_;
    int64_t alignedCol_ = 1;
};

template <typename T>
__aicore__ inline void AvgPool3DGradKsizeOne<T>::Init(GM_ADDR grads, GM_ADDR output)
{
    gradGm_.SetGlobalBuffer((__gm__ T*)grads);
    yGm_.SetGlobalBuffer((__gm__ T*)output);
    pipe_->InitBuffer(inputQue_, BUFFER_NUM, tilingData_->inUbSize * sizeof(T));
    pipe_->InitBuffer(outputQue_, BUFFER_NUM, tilingData_->inUbSize * sizeof(T));
    pipe_->InitBuffer(zeroBuf_, ZERO_BUF_BYTES);
    int64_t ubBlockNum = static_cast<int64_t>(platform::GetUbBlockSize() / sizeof(T));
    alignedCol_ = ops::CeilAlign(tilingData_->channel, ubBlockNum);
    FillZeroBuffer();
}

template <typename T>
__aicore__ inline void AvgPool3DGradKsizeOne<T>::FillZeroBuffer()
{
    LocalTensor<T> zeroLocal = zeroBuf_.Get<T>();
    __local_mem__ T* zeroAddr = (__local_mem__ T*)zeroLocal.GetPhyAddr();
    uint16_t repeatElm = platform::GetVRegSize() / sizeof(float32_t);
    uint16_t bufElems = static_cast<uint16_t>(ZERO_BUF_BYTES / sizeof(T));
    uint16_t repeatTimes = ops::CeilDiv(bufElems, repeatElm);
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<T> zeroReg;
        MicroAPI::Duplicate(zeroReg, static_cast<T>(0));
        uint32_t sreg = bufElems;
        for (uint16_t i = 0; i < repeatTimes; i++) {
            MicroAPI::AddrReg addr = MicroAPI::CreateAddrReg<T>(i, repeatElm);
            MicroAPI::MaskReg mask = MicroAPI::UpdateMask<float32_t>(sreg);
            if constexpr (std::is_same<T, float32_t>::value) {
                MicroAPI::DataCopy(zeroAddr, zeroReg, addr, mask);
            } else {
                MicroAPI::DataCopy<T, MicroAPI::StoreDist::DIST_PACK_B32>(zeroAddr, zeroReg, addr, mask);
            }
            sreg -= (sreg > repeatElm) ? repeatElm : sreg;
        }
    }
    event_t eventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventID);
    WaitFlag<HardEvent::V_MTE3>(eventID);
}

template <typename T>
__aicore__ inline void AvgPool3DGradKsizeOne<T>::ZeroTileOutput(int64_t nStart, int64_t nEnd, int64_t dStart,
                                                                int64_t dEnd, int64_t hStart, int64_t hEnd,
                                                                int64_t wStart, int64_t wEnd)
{
    int64_t channel = tilingData_->channel;
    int64_t wOutDim = tilingData_->wOutDim;
    int64_t hOutDim = tilingData_->hOutDim;
    int64_t dOutDim = tilingData_->dOutDim;
    int64_t nPlaneOut = dOutDim * hOutDim * wOutDim * channel;
    int64_t dPlaneOut = hOutDim * wOutDim * channel;
    int64_t hRowOut = wOutDim * channel;
    int64_t zeroLen = (wEnd - wStart) * channel;
    LocalTensor<T> zeroLocal = zeroBuf_.Get<T>();
    const int64_t loopElems = ZERO_OUTPUT_LOOP_ELEMS;

    for (int64_t n = nStart; n < nEnd; n++) {
        int64_t nBase = n * nPlaneOut;
        for (int64_t d = dStart; d < dEnd; d++) {
            int64_t dBase = nBase + d * dPlaneOut;
            for (int64_t h = hStart; h < hEnd; h++) {
                int64_t gmBase = dBase + h * hRowOut + wStart * channel;
                for (int64_t off = 0; off < zeroLen; off += loopElems) {
                    int64_t chunkLen = (off + loopElems > zeroLen) ? (zeroLen - off) : loopElems;
                    DataCopyExtParams extParams;
                    extParams.blockCount = 1;
                    extParams.blockLen = static_cast<uint32_t>(chunkLen * sizeof(T));
                    extParams.srcStride = 0;
                    extParams.dstStride = 0;
                    extParams.rsv = 0;
                    DataCopyPad<T>(yGm_[gmBase + off], zeroLocal, extParams);
                }
            }
        }
    }
    event_t eventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
    SetFlag<HardEvent::MTE3_MTE2>(eventID);
    WaitFlag<HardEvent::MTE3_MTE2>(eventID);
}

template <typename T>
__aicore__ inline void AvgPool3DGradKsizeOne<T>::Process()
{
    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx >= tilingData_->usedCoreNum) {
        return;
    }

    int64_t startIdx = 0;
    int64_t endIdx = 0;
    if (blockIdx < tilingData_->blockTail) {
        startIdx = blockIdx * (tilingData_->blockFactor + 1);
        endIdx = startIdx + tilingData_->blockFactor + 1;
    } else {
        startIdx = blockIdx * tilingData_->blockFactor + tilingData_->blockTail;
        endIdx = startIdx + tilingData_->blockFactor;
    }
    int64_t dhwLoop = tilingData_->dLoop * tilingData_->hLoop * tilingData_->wLoop;
    int64_t hwLoop = tilingData_->hLoop * tilingData_->wLoop;
    for (int64_t idx = startIdx; idx < endIdx; idx++) {
        int64_t nIdx = idx / dhwLoop;
        int64_t tmpIdx = idx - nIdx * dhwLoop;
        int64_t dIdx = tmpIdx / hwLoop;
        int64_t hIdx = (tmpIdx - dIdx * hwLoop) / tilingData_->wLoop;
        int64_t wIdx = tmpIdx % tilingData_->wLoop;

        uint32_t n = (nIdx == tilingData_->nLoop - 1) ?
                         static_cast<uint32_t>(tilingData_->nOutDim - nIdx * tilingData_->ubFactorN) :
                         static_cast<uint32_t>(tilingData_->ubFactorN);

        // srcOffset: grad GM, contiguous
        int64_t srcOffset = nIdx * tilingData_->ubFactorN * tilingData_->dInDim * tilingData_->hInDim *
                                tilingData_->wInDim +
                            dIdx * tilingData_->outUbFactorD * tilingData_->hInDim * tilingData_->wInDim +
                            hIdx * tilingData_->outUbFactorH * tilingData_->wInDim + wIdx * tilingData_->outUbFactorW;
        srcOffset *= tilingData_->channel;

        // dstOffset: output GM, strided positions
        int64_t depthStart = dIdx * tilingData_->sD * tilingData_->outUbFactorD;
        int64_t rowStart = hIdx * tilingData_->sH * tilingData_->outUbFactorH;
        int64_t colStart = wIdx * tilingData_->sW * tilingData_->outUbFactorW;
        int64_t dstOffset = nIdx * tilingData_->ubFactorN * tilingData_->dOutDim * tilingData_->hOutDim *
                                tilingData_->wOutDim +
                            depthStart * tilingData_->hOutDim * tilingData_->wOutDim + rowStart * tilingData_->wOutDim +
                            colStart;
        dstOffset *= tilingData_->channel;

        uint32_t depths = (dIdx == tilingData_->dLoop - 1) ?
                              static_cast<uint32_t>(tilingData_->dInDim - dIdx * tilingData_->outUbFactorD) :
                              static_cast<uint32_t>(tilingData_->outUbFactorD);
        uint32_t rows = (hIdx == tilingData_->hLoop - 1) ?
                            static_cast<uint32_t>(tilingData_->hInDim - hIdx * tilingData_->outUbFactorH) :
                            static_cast<uint32_t>(tilingData_->outUbFactorH);
        uint32_t cols = (wIdx == tilingData_->wLoop - 1) ?
                            static_cast<uint32_t>(tilingData_->wInDim - wIdx * tilingData_->outUbFactorW) :
                            static_cast<uint32_t>(tilingData_->outUbFactorW);

        // Zero tile output bounding box (output coords)
        int64_t nActStart = nIdx * tilingData_->ubFactorN;
        int64_t nActEnd = (nActStart + tilingData_->ubFactorN > tilingData_->nOutDim) ?
                              tilingData_->nOutDim :
                              nActStart + tilingData_->ubFactorN;
        int64_t dActStart = depthStart;
        int64_t dActEnd = (dActStart + tilingData_->sD * tilingData_->outUbFactorD > tilingData_->dOutDim) ?
                              tilingData_->dOutDim :
                              dActStart + tilingData_->sD * tilingData_->outUbFactorD;
        int64_t hActStart = rowStart;
        int64_t hActEnd = (hActStart + tilingData_->sH * tilingData_->outUbFactorH > tilingData_->hOutDim) ?
                              tilingData_->hOutDim :
                              hActStart + tilingData_->sH * tilingData_->outUbFactorH;
        int64_t wActStart = colStart;
        int64_t wActEnd = (wActStart + tilingData_->sW * tilingData_->outUbFactorW > tilingData_->wOutDim) ?
                              tilingData_->wOutDim :
                              wActStart + tilingData_->sW * tilingData_->outUbFactorW;
        ZeroTileOutput(nActStart, nActEnd, dActStart, dActEnd, hActStart, hActEnd, wActStart, wActEnd);

        ShapeInfo tensorInfo = {n, depths, rows, cols, static_cast<uint32_t>(tilingData_->channel)};
        uint32_t totalNum = n * depths * rows * cols * static_cast<uint32_t>(alignedCol_);

        CopyInMultiRows(srcOffset, tensorInfo);
        Compute(totalNum);
        CopyOut(dstOffset, tensorInfo);
    }
}

template <typename T>
__aicore__ inline void AvgPool3DGradKsizeOne<T>::CopyInMultiRows(int64_t offset, const ShapeInfo& inputInfo)
{
    LocalTensor<T> xLocal = inputQue_.AllocTensor<T>();
    if (tilingData_->dataFormat == FORMAT_NCDHW) {
        // NCDHW: grad layout [N, C, D, H, W], C=1, contiguous in DHW
        // Use DataCopyPad to read grad tile row by row
        int64_t srcHStride = tilingData_->wInDim;
        int64_t srcDStride = tilingData_->hInDim * tilingData_->wInDim;
        int64_t srcNStride = tilingData_->dInDim * tilingData_->hInDim * tilingData_->wInDim;
        for (uint32_t nIdx = 0; nIdx < inputInfo.n; nIdx++) {
            for (uint32_t dIdx = 0; dIdx < inputInfo.depth; dIdx++) {
                for (uint32_t hIdx = 0; hIdx < inputInfo.height; hIdx++) {
                    DataCopyExtParams extParams;
                    extParams.blockCount = 1;
                    extParams.blockLen = static_cast<uint32_t>(inputInfo.width * sizeof(T));
                    extParams.srcStride = 0;
                    extParams.dstStride = 0;
                    extParams.rsv = 0;
                    int64_t srcOff = offset + nIdx * srcNStride + dIdx * srcDStride + hIdx * srcHStride;
                    int64_t dstOff = nIdx * inputInfo.depth * inputInfo.height * alignedCol_ +
                                     dIdx * inputInfo.height * alignedCol_ + hIdx * alignedCol_;
                    DataCopyPad<T>(xLocal[dstOff], gradGm_[srcOff], extParams);
                }
            }
        }
    } else {
        // NDHWC: grad layout [N, D, H, W, C], contiguous in WC
        int64_t srcWStride = tilingData_->channel;
        int64_t srcHStride = tilingData_->wInDim * tilingData_->channel;
        int64_t srcDStride = tilingData_->hInDim * tilingData_->wInDim * tilingData_->channel;
        int64_t srcNStride = tilingData_->dInDim * tilingData_->hInDim * tilingData_->wInDim * tilingData_->channel;
        for (uint32_t nIdx = 0; nIdx < inputInfo.n; nIdx++) {
            for (uint32_t dIdx = 0; dIdx < inputInfo.depth; dIdx++) {
                for (uint32_t hIdx = 0; hIdx < inputInfo.height; hIdx++) {
                    DataCopyExtParams extParams;
                    extParams.blockCount = 1;
                    extParams.blockLen = static_cast<uint32_t>(inputInfo.width * inputInfo.channel * sizeof(T));
                    extParams.srcStride = 0;
                    extParams.dstStride = 0;
                    extParams.rsv = 0;
                    int64_t srcOff = offset + nIdx * srcNStride + dIdx * srcDStride + hIdx * srcHStride;
                    int64_t dstOff = nIdx * inputInfo.depth * inputInfo.height * inputInfo.width * alignedCol_ +
                                     dIdx * inputInfo.height * inputInfo.width * alignedCol_ +
                                     hIdx * inputInfo.width * alignedCol_;
                    DataCopyPad<T>(xLocal[dstOff], gradGm_[srcOff], extParams);
                }
            }
        }
    }
    inputQue_.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void AvgPool3DGradKsizeOne<T>::CopyOut(int64_t baseOffset, const ShapeInfo& tileInfo)
{
    LocalTensor<T> yLocal = outputQue_.DeQue<T>();
    int64_t channel = tilingData_->channel;
    int64_t wOutDim = tilingData_->wOutDim;
    int64_t hOutDim = tilingData_->hOutDim;
    int64_t dOutDim = tilingData_->dOutDim;
    int64_t sW = tilingData_->sW;
    int64_t sH = tilingData_->sH;
    int64_t sD = tilingData_->sD;

    int64_t dPlaneOut = hOutDim * wOutDim * channel;
    int64_t hRowOut = wOutDim * channel;

    int64_t dPlaneUb = tileInfo.height * tileInfo.width * alignedCol_;
    int64_t hRowUb = tileInfo.width * alignedCol_;

    // NDDMA only for W+H stride (small values), D and N use loop
    for (uint32_t n = 0; n < tileInfo.n; n++) {
        int64_t nDst = baseOffset + n * (dOutDim * hOutDim * wOutDim * channel);
        int64_t nSrc = n * (tileInfo.depth * dPlaneUb);
        for (uint32_t d = 0; d < tileInfo.depth; d++) {
            int64_t dDst = nDst + d * sD * dPlaneOut;
            int64_t dSrc = nSrc + d * dPlaneUb;
            if (tilingData_->dataFormat == FORMAT_NCDHW) {
                MultiCopyLoopInfo<DIGIT_TWO> loopInfo;
                loopInfo.loopSize[ZERO] = tileInfo.width;
                loopInfo.loopSize[DIGIT_ONE] = tileInfo.height;
                loopInfo.loopSrcStride[ZERO] = 1;
                loopInfo.loopSrcStride[DIGIT_ONE] = static_cast<uint64_t>(hRowUb);
                loopInfo.loopDstStride[ZERO] = static_cast<uint32_t>(sW);
                loopInfo.loopDstStride[DIGIT_ONE] = static_cast<uint32_t>(sH * hRowOut);
                static constexpr MultiCopyConfig config = {false};
                MultiCopyParams<T, DIGIT_TWO> paramsMain = {loopInfo};
                DataCopy<T, DIGIT_TWO, config>(yGm_[dDst], yLocal[dSrc], paramsMain);
            } else {
                MultiCopyLoopInfo<DIGIT_THREE> loopInfo;
                loopInfo.loopSize[ZERO] = tileInfo.channel;
                loopInfo.loopSize[DIGIT_ONE] = tileInfo.width;
                loopInfo.loopSize[DIGIT_TWO] = tileInfo.height;
                loopInfo.loopSrcStride[ZERO] = 1;
                loopInfo.loopSrcStride[DIGIT_ONE] = static_cast<uint64_t>(alignedCol_);
                loopInfo.loopSrcStride[DIGIT_TWO] = static_cast<uint64_t>(hRowUb);
                loopInfo.loopDstStride[ZERO] = 1;
                loopInfo.loopDstStride[DIGIT_ONE] = static_cast<uint32_t>(sW * channel);
                loopInfo.loopDstStride[DIGIT_TWO] = static_cast<uint32_t>(sH * hRowOut);
                static constexpr MultiCopyConfig config = {false};
                MultiCopyParams<T, DIGIT_THREE> paramsMain = {loopInfo};
                DataCopy<T, DIGIT_THREE, config>(yGm_[dDst], yLocal[dSrc], paramsMain);
            }
        }
    }
    event_t eventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
    SetFlag<HardEvent::MTE3_S>(eventID);
    WaitFlag<HardEvent::MTE3_S>(eventID);
    outputQue_.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void AvgPool3DGradKsizeOne<T>::Compute(uint32_t datalen)
{
    ComputeAvg(datalen);
}

template <typename T>
__aicore__ inline void AvgPool3DGradKsizeOne<T>::ComputeAvg(uint32_t datalen)
{
    LocalTensor<T> yLocal = outputQue_.AllocTensor<T>();
    LocalTensor<T> xLocal = inputQue_.DeQue<T>();

    __local_mem__ T* srcAddr = (__local_mem__ T*)xLocal.GetPhyAddr();
    __local_mem__ T* dstAddr = (__local_mem__ T*)yLocal.GetPhyAddr();

    uint32_t repeatElm = platform::GetVRegSize() / sizeof(float32_t);
    uint16_t loopNum = static_cast<uint16_t>(ops::CeilDiv(datalen, repeatElm));
    float32_t divisor = static_cast<float32_t>(tilingData_->divisor);
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<T> src;
        MicroAPI::RegTensor<float32_t> div;
        MicroAPI::RegTensor<float32_t> tmp;
        MicroAPI::RegTensor<T> res;
        MicroAPI::Duplicate(div, divisor);
        uint32_t sreg = datalen;
        for (uint16_t i = 0; i < loopNum; i++) {
            MicroAPI::AddrReg srcOff = MicroAPI::CreateAddrReg<T>(i, repeatElm);
            MicroAPI::AddrReg dstOff = MicroAPI::CreateAddrReg<T>(i, repeatElm);
            uint32_t remaining = (i == loopNum - 1) ? (datalen - i * repeatElm) : repeatElm;
            MicroAPI::MaskReg pMask = MicroAPI::UpdateMask<float32_t>(remaining);

            if constexpr (std::is_same<T, float32_t>::value) {
                MicroAPI::DataCopy(src, srcAddr, srcOff);
                MicroAPI::Div(res, src, div, pMask);
                MicroAPI::DataCopy(dstAddr, res, dstOff, pMask);
            } else {
                MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_UNPACK_B16>(src, srcAddr, srcOff);
                MicroAPI::Cast<float32_t, T, castTraitT1ComputeType>(tmp, src, pMask);
                MicroAPI::Div(tmp, tmp, div, pMask);
                MicroAPI::Cast<T, float32_t, castTraitB32ToB16>(res, tmp, pMask);
                MicroAPI::DataCopy<T, MicroAPI::StoreDist::DIST_PACK_B32>(dstAddr, res, dstOff, pMask);
            }
        }
    }
    inputQue_.FreeTensor(xLocal);
    outputQue_.EnQue(yLocal);
}

} // namespace AvgPool3DGradKsizeOneNameSpace
#endif // AVG_POOL3_D_GRAD_KSIZE_ONE_KERNEL_H_
