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
 *        When kD=kH=kW=1: read grads (pooled) compactly, Div by divisor,
 *        scatter to output (original) at stride-strided positions.
 *        Output GM is zeroed first, then grad values are scattered via DataCopyPad.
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

struct KsizeOneShapeInfo {
    uint32_t n = 0;
    uint32_t depth = 0;
    uint32_t height = 0;
    uint32_t width = 0;
    uint32_t channel = 0;
};

template <typename T, bool IS_NCDHW>
class AvgPool3DGradKsizeOne {
public:
    __aicore__ inline AvgPool3DGradKsizeOne(TPipe* pipe, const AvgPool3DGradKsizeOneTilingData* __restrict tiling)
        : pipe_(pipe), tilingData_(tiling)
    {}
    __aicore__ inline void Init(GM_ADDR grads, GM_ADDR output);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ZeroOutputByNdRange(int64_t ndStart, int64_t ndEnd);
    __aicore__ inline void FillZeroBuffer();
    __aicore__ inline void CopyInMultiRows(int64_t offset, const KsizeOneShapeInfo& inputInfo);
    __aicore__ inline void CopyOutStrided(int64_t baseOffset, const KsizeOneShapeInfo& tileInfo);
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

template <typename T, bool IS_NCDHW>
__aicore__ inline void AvgPool3DGradKsizeOne<T, IS_NCDHW>::Init(GM_ADDR grads, GM_ADDR output)
{
    gradGm_.SetGlobalBuffer((__gm__ T*)grads);
    yGm_.SetGlobalBuffer((__gm__ T*)output);
    pipe_->InitBuffer(inputQue_, BUFFER_NUM, tilingData_->inUbSize * sizeof(T));
    pipe_->InitBuffer(outputQue_, BUFFER_NUM, tilingData_->inUbSize * sizeof(T));
    pipe_->InitBuffer(zeroBuf_, ZERO_BUF_BYTES);
    if constexpr (IS_NCDHW) {
        if (tilingData_->sW == 1) {
            alignedCol_ = 1;
        } else {
            int64_t ubBlockNum = static_cast<int64_t>(platform::GetUbBlockSize() / sizeof(T));
            alignedCol_ = ops::CeilAlign(tilingData_->channel, ubBlockNum);
        }
    } else {
        int64_t ubBlockNum = static_cast<int64_t>(platform::GetUbBlockSize() / sizeof(T));
        alignedCol_ = ops::CeilAlign(tilingData_->channel, ubBlockNum);
    }
    FillZeroBuffer();
}

template <typename T, bool IS_NCDHW>
__aicore__ inline void AvgPool3DGradKsizeOne<T, IS_NCDHW>::FillZeroBuffer()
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

template <typename T, bool IS_NCDHW>
__aicore__ inline void AvgPool3DGradKsizeOne<T, IS_NCDHW>::ZeroOutputByNdRange(int64_t ndStart, int64_t ndEnd)
{
    if (ndStart >= ndEnd) {
        return;
    }
    int64_t nPlaneOut = tilingData_->dOutDim * tilingData_->hOutDim * tilingData_->wOutDim * tilingData_->channel;
    int64_t dPlaneOut = tilingData_->hOutDim * tilingData_->wOutDim * tilingData_->channel;
    LocalTensor<T> zeroLocal = zeroBuf_.Get<T>();
    const int64_t loopElems = ZERO_OUTPUT_LOOP_ELEMS;

    for (int64_t ndIdx = ndStart; ndIdx < ndEnd; ndIdx++) {
        int64_t nIdx = ndIdx / tilingData_->dLoop;
        int64_t dIdx = ndIdx % tilingData_->dLoop;

        int64_t nActualStart = nIdx * tilingData_->ubFactorN;
        int64_t nActualEnd = std::min(nActualStart + tilingData_->ubFactorN, tilingData_->nOutDim);

        int64_t dDepthStart = dIdx * tilingData_->sD * tilingData_->outUbFactorD;
        int64_t dDepthEnd = std::min(dDepthStart + tilingData_->sD * tilingData_->outUbFactorD, tilingData_->dOutDim);

        int64_t zeroLen = (dDepthEnd - dDepthStart) * dPlaneOut;
        for (int64_t n = nActualStart; n < nActualEnd; n++) {
            int64_t gmBase = n * nPlaneOut + dDepthStart * dPlaneOut;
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
    event_t eventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
    SetFlag<HardEvent::MTE3_S>(eventID);
    WaitFlag<HardEvent::MTE3_S>(eventID);
}

template <typename T, bool IS_NCDHW>
__aicore__ inline void AvgPool3DGradKsizeOne<T, IS_NCDHW>::Process()
{
    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx >= tilingData_->usedCoreNum) {
        return;
    }

    int64_t ndStart = 0;
    int64_t ndEnd = 0;
    if (blockIdx < tilingData_->blockTail) {
        ndStart = blockIdx * (tilingData_->blockFactor + 1);
        ndEnd = ndStart + tilingData_->blockFactor + 1;
    } else {
        ndStart = blockIdx * tilingData_->blockFactor + tilingData_->blockTail;
        ndEnd = ndStart + tilingData_->blockFactor;
    }

    ZeroOutputByNdRange(ndStart, ndEnd);

    int64_t hwLoop = tilingData_->hLoop * tilingData_->wLoop;
    for (int64_t ndIdx = ndStart; ndIdx < ndEnd; ndIdx++) {
        int64_t nIdx = ndIdx / tilingData_->dLoop;
        int64_t dIdx = ndIdx % tilingData_->dLoop;
        for (int64_t hwIdx = 0; hwIdx < hwLoop; hwIdx++) {
            int64_t hIdx = hwIdx / tilingData_->wLoop;
            int64_t wIdx = hwIdx % tilingData_->wLoop;

            uint32_t n = (nIdx == tilingData_->nLoop - 1) ?
                             static_cast<uint32_t>(tilingData_->nOutDim - nIdx * tilingData_->ubFactorN) :
                             static_cast<uint32_t>(tilingData_->ubFactorN);

            int64_t srcOffset = nIdx * tilingData_->ubFactorN * tilingData_->dInDim * tilingData_->hInDim *
                                    tilingData_->wInDim +
                                dIdx * tilingData_->outUbFactorD * tilingData_->hInDim * tilingData_->wInDim +
                                hIdx * tilingData_->outUbFactorH * tilingData_->wInDim +
                                wIdx * tilingData_->outUbFactorW;
            srcOffset *= tilingData_->channel;

            int64_t depthStart = dIdx * tilingData_->sD * tilingData_->outUbFactorD;
            int64_t rowStart = hIdx * tilingData_->sH * tilingData_->outUbFactorH;
            int64_t colStart = wIdx * tilingData_->sW * tilingData_->outUbFactorW;
            int64_t dstOffset = nIdx * tilingData_->ubFactorN * tilingData_->dOutDim * tilingData_->hOutDim *
                                    tilingData_->wOutDim +
                                depthStart * tilingData_->hOutDim * tilingData_->wOutDim +
                                rowStart * tilingData_->wOutDim + colStart;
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

            KsizeOneShapeInfo tileInfo = {n, depths, rows, cols, static_cast<uint32_t>(tilingData_->channel)};
            uint32_t totalNumAlign;
            if constexpr (IS_NCDHW) {
                if (tilingData_->sW == 1) {
                    int64_t ubBlockNum = static_cast<int64_t>(platform::GetUbBlockSize() / sizeof(T));
                    int64_t widthAligned = ops::CeilAlign(static_cast<int64_t>(cols), ubBlockNum);
                    totalNumAlign = static_cast<uint32_t>(n * depths * rows * static_cast<uint32_t>(widthAligned));
                } else {
                    totalNumAlign = n * depths * rows * cols * static_cast<uint32_t>(alignedCol_);
                }
            } else {
                totalNumAlign = n * depths * rows * cols * static_cast<uint32_t>(alignedCol_);
            }

            CopyInMultiRows(srcOffset, tileInfo);
            ComputeAvg(totalNumAlign);
            CopyOutStrided(dstOffset, tileInfo);
        }
    }
}

template <typename T, bool IS_NCDHW>
__aicore__ inline void AvgPool3DGradKsizeOne<T, IS_NCDHW>::CopyInMultiRows(int64_t offset,
                                                                           const KsizeOneShapeInfo& inputInfo)
{
    LocalTensor<T> xLocal = inputQue_.AllocTensor<T>();
    if constexpr (IS_NCDHW) {
        if (tilingData_->sW == 1) {
            int64_t ubBlockNum = static_cast<int64_t>(platform::GetUbBlockSize() / sizeof(T));
            int64_t widthAligned = ops::CeilAlign(static_cast<int64_t>(inputInfo.width), ubBlockNum);
            MultiCopyLoopInfo<DIGIT_FOUR> loopInfo;
            loopInfo.loopSize[ZERO] = inputInfo.width;
            loopInfo.loopSize[DIGIT_ONE] = inputInfo.height;
            loopInfo.loopSize[DIGIT_TWO] = inputInfo.depth;
            loopInfo.loopSize[DIGIT_THREE] = inputInfo.n;
            loopInfo.loopSrcStride[ZERO] = 1;
            loopInfo.loopSrcStride[DIGIT_ONE] = tilingData_->wInDim;
            loopInfo.loopSrcStride[DIGIT_TWO] = tilingData_->hInDim * tilingData_->wInDim;
            loopInfo.loopSrcStride[DIGIT_THREE] = tilingData_->dInDim * tilingData_->hInDim * tilingData_->wInDim;
            loopInfo.loopDstStride[ZERO] = 1;
            loopInfo.loopDstStride[DIGIT_ONE] = static_cast<uint32_t>(widthAligned);
            loopInfo.loopDstStride[DIGIT_TWO] = static_cast<uint32_t>(inputInfo.height * widthAligned);
            loopInfo.loopDstStride[DIGIT_THREE] = static_cast<uint32_t>(inputInfo.depth * inputInfo.height *
                                                                        widthAligned);
            loopInfo.loopLpSize[ZERO] = 0;
            loopInfo.loopRpSize[ZERO] = static_cast<uint8_t>(widthAligned - inputInfo.width);
            static constexpr MultiCopyConfig config = {false};
            MultiCopyParams<T, DIGIT_FOUR> paramsMain = {loopInfo};
            DataCopy<T, DIGIT_FOUR, config>(xLocal, gradGm_[offset], paramsMain);
        } else {
            MultiCopyLoopInfo<DIGIT_FOUR> loopInfo;
            loopInfo.loopSize[ZERO] = inputInfo.width;
            loopInfo.loopSize[DIGIT_ONE] = inputInfo.height;
            loopInfo.loopSize[DIGIT_TWO] = inputInfo.depth;
            loopInfo.loopSize[DIGIT_THREE] = inputInfo.n;
            loopInfo.loopSrcStride[ZERO] = 1;
            loopInfo.loopSrcStride[DIGIT_ONE] = tilingData_->wInDim;
            loopInfo.loopSrcStride[DIGIT_TWO] = tilingData_->hInDim * tilingData_->wInDim;
            loopInfo.loopSrcStride[DIGIT_THREE] = tilingData_->dInDim * tilingData_->hInDim * tilingData_->wInDim;
            loopInfo.loopDstStride[ZERO] = alignedCol_;
            loopInfo.loopDstStride[DIGIT_ONE] = inputInfo.width * alignedCol_;
            loopInfo.loopDstStride[DIGIT_TWO] = inputInfo.width * inputInfo.height * alignedCol_;
            loopInfo.loopDstStride[DIGIT_THREE] = inputInfo.width * inputInfo.height * inputInfo.depth * alignedCol_;
            static constexpr MultiCopyConfig config = {false};
            MultiCopyParams<T, DIGIT_FOUR> paramsMain = {loopInfo};
            DataCopy<T, DIGIT_FOUR, config>(xLocal, gradGm_[offset], paramsMain);
        }
    } else {
        MultiCopyLoopInfo<DIGIT_FIVE> loopInfo;
        loopInfo.loopSize[ZERO] = inputInfo.channel;
        loopInfo.loopSize[DIGIT_ONE] = inputInfo.width;
        loopInfo.loopSize[DIGIT_TWO] = inputInfo.height;
        loopInfo.loopSize[DIGIT_THREE] = inputInfo.depth;
        loopInfo.loopSize[DIGIT_FOUR] = inputInfo.n;
        loopInfo.loopSrcStride[ZERO] = 1;
        loopInfo.loopSrcStride[DIGIT_ONE] = tilingData_->channel;
        loopInfo.loopSrcStride[DIGIT_TWO] = tilingData_->wInDim * tilingData_->channel;
        loopInfo.loopSrcStride[DIGIT_THREE] = tilingData_->hInDim * tilingData_->wInDim * tilingData_->channel;
        loopInfo.loopSrcStride[DIGIT_FOUR] = tilingData_->dInDim * tilingData_->hInDim * tilingData_->wInDim *
                                             tilingData_->channel;
        loopInfo.loopDstStride[ZERO] = 1;
        loopInfo.loopDstStride[DIGIT_ONE] = alignedCol_;
        loopInfo.loopDstStride[DIGIT_TWO] = inputInfo.width * alignedCol_;
        loopInfo.loopDstStride[DIGIT_THREE] = inputInfo.width * inputInfo.height * alignedCol_;
        loopInfo.loopDstStride[DIGIT_FOUR] = inputInfo.depth * inputInfo.height * inputInfo.width * alignedCol_;
        static constexpr MultiCopyConfig config = {false};
        MultiCopyParams<T, DIGIT_FIVE> paramsMain = {loopInfo};
        DataCopy<T, DIGIT_FIVE, config>(xLocal, gradGm_[offset], paramsMain);
    }
    inputQue_.EnQue(xLocal);
}

template <typename T, bool IS_NCDHW>
__aicore__ inline void AvgPool3DGradKsizeOne<T, IS_NCDHW>::CopyOutStrided(int64_t baseOffset,
                                                                          const KsizeOneShapeInfo& tileInfo)
{
    LocalTensor<T> yLocal = outputQue_.DeQue<T>();
    int64_t channel = tilingData_->channel;
    int64_t wOutDim = tilingData_->wOutDim;
    int64_t hOutDim = tilingData_->hOutDim;
    int64_t dOutDim = tilingData_->dOutDim;
    int64_t sW = tilingData_->sW;
    int64_t sH = tilingData_->sH;
    int64_t sD = tilingData_->sD;

    int64_t nPlaneOut = dOutDim * hOutDim * wOutDim * channel;
    int64_t dPlaneOut = hOutDim * wOutDim * channel;
    int64_t hRowOut = wOutDim * channel;

    int64_t nPlaneUb;
    int64_t dPlaneUb;
    int64_t hRowUb;
    if constexpr (IS_NCDHW) {
        if (sW == 1) {
            int64_t ubBlockNum = static_cast<int64_t>(platform::GetUbBlockSize() / sizeof(T));
            int64_t widthAligned = ops::CeilAlign(static_cast<int64_t>(tileInfo.width), ubBlockNum);
            hRowUb = widthAligned;
            dPlaneUb = static_cast<int64_t>(tileInfo.height) * widthAligned;
            nPlaneUb = static_cast<int64_t>(tileInfo.depth) * dPlaneUb;
        } else {
            hRowUb = tileInfo.width * alignedCol_;
            dPlaneUb = tileInfo.height * hRowUb;
            nPlaneUb = tileInfo.depth * dPlaneUb;
        }
    } else {
        hRowUb = tileInfo.width * alignedCol_;
        dPlaneUb = tileInfo.height * hRowUb;
        nPlaneUb = tileInfo.depth * dPlaneUb;
    }

    for (uint32_t n = 0; n < tileInfo.n; n++) {
        int64_t nDst = baseOffset + n * nPlaneOut;
        int64_t nSrc = n * nPlaneUb;
        for (uint32_t d = 0; d < tileInfo.depth; d++) {
            int64_t dDst = nDst + d * sD * dPlaneOut;
            int64_t dSrc = nSrc + d * dPlaneUb;
            for (uint32_t h = 0; h < tileInfo.height; h++) {
                int64_t hDst = dDst + h * sH * hRowOut;
                int64_t hSrc = dSrc + h * hRowUb;
                if constexpr (IS_NCDHW) {
                    if (sW == 1) {
                        DataCopyExtParams extParams;
                        extParams.blockCount = 1;
                        extParams.blockLen = static_cast<uint32_t>(tileInfo.width * sizeof(T));
                        extParams.srcStride = 0;
                        extParams.dstStride = 0;
                        extParams.rsv = 0;
                        DataCopyPad<T>(yGm_[hDst], yLocal[hSrc], extParams);
                    } else {
                        for (uint32_t w = 0; w < tileInfo.width; w++) {
                            DataCopyExtParams extParams;
                            extParams.blockCount = 1;
                            extParams.blockLen = static_cast<uint32_t>(channel * sizeof(T));
                            extParams.srcStride = 0;
                            extParams.dstStride = 0;
                            extParams.rsv = 0;
                            DataCopyPad<T>(yGm_[hDst + w * sW * channel], yLocal[hSrc + w * alignedCol_], extParams);
                        }
                    }
                } else {
                    for (uint32_t w = 0; w < tileInfo.width; w++) {
                        DataCopyExtParams extParams;
                        extParams.blockCount = 1;
                        extParams.blockLen = static_cast<uint32_t>(channel * sizeof(T));
                        extParams.srcStride = 0;
                        extParams.dstStride = 0;
                        extParams.rsv = 0;
                        DataCopyPad<T>(yGm_[hDst + w * sW * channel], yLocal[hSrc + w * alignedCol_], extParams);
                    }
                }
            }
        }
    }
    outputQue_.FreeTensor(yLocal);
}

template <typename T, bool IS_NCDHW>
__aicore__ inline void AvgPool3DGradKsizeOne<T, IS_NCDHW>::ComputeAvg(uint32_t datalen)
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
