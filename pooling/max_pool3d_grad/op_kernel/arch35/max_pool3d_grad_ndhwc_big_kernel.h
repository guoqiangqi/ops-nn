/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool3d_grad_ndhwc_big_kernel.h
 * \brief NDHWC vector big-kernel for MaxPool3DGrad.
 *
 * Algorithm (mirrors the SIMT fallback, vectorized over the innermost C dim):
 *  phase 1 (ComputeArgmax): for each output window, stream the window row-by-row
 *           (a row = contiguous W-span in NDHWC), keep running per-channel
 *           (maxVal, maxIdx) in UB, strict-GT + NaN-wins so ties keep the first
 *           hit (same semantics as the SIMT CycleUpdate); write argmax
 *           (DHW-flat input offset per channel, int32) to workspace.
 *  phase 2 (ComputeGrad):  for each input position, iterate its covering windows,
 *           copy the window's argmax/grads C-chunk from GM, accumulate grads
 *           where argmax == own DHW-flat offset, write the y C-chunk once.
 */

#ifndef MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_H_
#define MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "max_pool3d_grad_struct.h"

namespace MaxPool3DGrad {

using namespace AscendC;
using namespace Pool3DGradNameSpace;

constexpr uint32_t NDBIG_BUFFER_NUM = 2;
constexpr int64_t NDBIG_INT32_MAX = 2147483647;

constexpr AscendC::Reg::CastTrait castTraitValueToFloat = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN};

template <typename VALUE_T, typename INDICES_T>
class MaxPool3DGradNDHWCBigKernel {
public:
    constexpr static int32_t V_REG_BYTES = platform::GetVRegSize();
    constexpr static uint16_t vRegLen_ = platform::GetVRegSize() / sizeof(VALUE_T);

    __aicore__ inline MaxPool3DGradNDHWCBigKernel(TPipe* pipe, const MaxPool3DGradNDHWCBigKernelTilingData* tiling)
        : pipe_(pipe), tilingData_(tiling)
    {}

    __aicore__ inline void Init(GM_ADDR orig_x, GM_ADDR orig_y, GM_ADDR grads, GM_ADDR y, GM_ADDR workspace)
    {
        (void)orig_y;
        origXGm_.SetGlobalBuffer((__gm__ VALUE_T*)orig_x);
        gradsGm_.SetGlobalBuffer((__gm__ VALUE_T*)grads);
        yGm_.SetGlobalBuffer((__gm__ VALUE_T*)y);
        argmaxGm_.SetGlobalBuffer((__gm__ INDICES_T*)GetUserWorkspace(workspace));
        cDim_ = tilingData_->cDim;
        cAlign_ = (cDim_ + static_cast<int64_t>(vRegLen_) - 1) / static_cast<int64_t>(vRegLen_) *
                  static_cast<int64_t>(vRegLen_);
        wFactor_ = tilingData_->wFactor > 0 ? tilingData_->wFactor : 1;
        hFactor_ = tilingData_->hFactor > 0 ? tilingData_->hFactor : 1;
        stageCnt_ = 0;
        stageBase_ = 0;
        int64_t tileBytes = hFactor_ * wFactor_ * cAlign_ * static_cast<int64_t>(sizeof(VALUE_T));
        int64_t argmaxBytes = cAlign_ * static_cast<int64_t>(sizeof(int32_t));
        pipe_->InitBuffer(inQue_, NDBIG_BUFFER_NUM, tileBytes > argmaxBytes ? tileBytes : argmaxBytes);
        pipe_->InitBuffer(outQue_, 1, argmaxBytes);
        pipe_->InitBuffer(maxValBuf_, cAlign_ * sizeof(VALUE_T));
        pipe_->InitBuffer(maxIdxBuf_, cAlign_ * sizeof(INDICES_T));
        pipe_->InitBuffer(accBuf_, cAlign_ * sizeof(float));
        pipe_->InitBuffer(argmaxStaging_, tilingData_->onceArgmaxCnt * cDim_ * sizeof(int32_t));
    }

    __aicore__ inline void Process()
    {
        ComputeArgmax();
        SyncAll();
        ComputeGrad();
    }

private:
    __aicore__ inline void GetCoreRange(int64_t blockIdx, int64_t blockFactor, int64_t blockTail, int64_t& begin,
                                        int64_t& end) const
    {
        if (blockIdx < blockTail) {
            begin = (blockFactor + 1) * blockIdx;
            end = begin + blockFactor + 1;
        } else {
            begin = blockFactor * blockIdx + blockTail;
            end = begin + blockFactor;
        }
    }

    __aicore__ inline int64_t WindowStart(int64_t size, int64_t pad, int64_t kernel, int64_t stride) const
    {
        if (size + pad < kernel) {
            return 0;
        }
        return (size + pad - kernel) / stride + 1;
    }

    __aicore__ inline int64_t WindowEnd(int64_t size, int64_t pad, int64_t poolSize, int64_t stride) const
    {
        int64_t pEnd = (size + pad) / stride + 1;
        return (pEnd > poolSize) ? poolSize : pEnd;
    }

    __aicore__ inline void FlushStaging()
    {
        if (stageCnt_ == 0) {
            return;
        }
        LocalTensor<int32_t> staging = argmaxStaging_.Get<int32_t>();
        event_t eventIdVtoMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventIdVtoMte3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVtoMte3);
        DataCopyExtParams params{1, static_cast<uint32_t>(stageCnt_ * cDim_ * sizeof(int32_t)), 0, 0, 0};
        DataCopyPad(argmaxGm_[stageBase_ * cDim_], staging, params);
        event_t eventIdMte3toV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(eventIdMte3toV);
        WaitFlag<HardEvent::MTE3_V>(eventIdMte3toV);
        stageCnt_ = 0;
    }

    __aicore__ inline void StageArgmax(int64_t outFlat, LocalTensor<INDICES_T>& src)
    {
        if (stageCnt_ == 0) {
            stageBase_ = outFlat;
        }
        LocalTensor<int32_t> staging = argmaxStaging_.Get<int32_t>();
        DataCopy(staging[stageCnt_ * cDim_], src, static_cast<uint16_t>(cDim_));
        stageCnt_++;
        if (stageCnt_ >= tilingData_->onceArgmaxCnt) {
            FlushStaging();
        }
    }

    __aicore__ inline void UpdateMaxFromTile(LocalTensor<VALUE_T>& tile, int64_t hCnt, int64_t wCnt, int64_t dIdx,
                                             int64_t h0, int64_t w0, LocalTensor<VALUE_T>& maxVal,
                                             LocalTensor<INDICES_T>& maxIdx)
    {
        constexpr int32_t idxChunk = vRegLen_ * sizeof(VALUE_T) / sizeof(int32_t);
        for (int64_t c0 = 0; c0 < cDim_; c0 += idxChunk) {
            int32_t vc = static_cast<int32_t>((cDim_ - c0) < idxChunk ? (cDim_ - c0) : idxChunk);
            __VEC_SCOPE__
            {
                uint32_t maskCount = static_cast<uint32_t>(vc);
                Reg::MaskReg mask = Reg::UpdateMask<VALUE_T>(maskCount);
                Reg::RegTensor<VALUE_T> xReg, maxReg;
                Reg::RegTensor<int32_t> idxReg, candReg;
                Reg::MaskReg gtMask, neMask, updMask;
                __local_mem__ VALUE_T* xp = (__local_mem__ VALUE_T*)tile.GetPhyAddr() + c0;
                __local_mem__ VALUE_T* mp = (__local_mem__ VALUE_T*)maxVal.GetPhyAddr() + c0;
                __local_mem__ int32_t* ip = (__local_mem__ int32_t*)maxIdx.GetPhyAddr() + c0;
                Reg::LoadAlign(maxReg, mp);
                Reg::LoadAlign(idxReg, ip);
                for (uint16_t h = 0; h < static_cast<uint16_t>(hCnt); h++) {
                    for (uint16_t w = 0; w < static_cast<uint16_t>(wCnt); w++) {
                        Reg::LoadAlign(xReg, xp + (h * wFactor_ + w) * cAlign_);
                        Reg::Compare<VALUE_T, CMPMODE::GT>(gtMask, xReg, maxReg, mask);
                        Reg::Compare<VALUE_T, CMPMODE::NE>(neMask, xReg, xReg, mask);
                        Reg::MaskOr(updMask, gtMask, neMask, mask);
                        Reg::Select(maxReg, xReg, maxReg, updMask);
                        Reg::Duplicate(
                            candReg,
                            static_cast<int32_t>((dIdx * tilingData_->hInDim + h0 + h) * tilingData_->wInDim + w0 + w));
                        Reg::Select(idxReg, candReg, idxReg, updMask);
                    }
                }
                Reg::StoreAlign(mp, maxReg, mask);
                Reg::StoreAlign(ip, idxReg, mask);
            }
        }
    }

    __aicore__ inline void ComputeArgmax()
    {
        if (static_cast<int64_t>(GetBlockIdx()) >= tilingData_->argmaxCoreNum) {
            return;
        }
        int64_t begin = 0;
        int64_t end = 0;
        GetCoreRange(static_cast<int64_t>(GetBlockIdx()), tilingData_->argmaxBlockFactor, tilingData_->argmaxBlockTail,
                     begin, end);
        stageCnt_ = 0;
        int64_t hwOut = tilingData_->hOutDim * tilingData_->wOutDim;
        int64_t dhwOut = tilingData_->dOutDim * hwOut;
        for (int64_t idx = begin; idx < end; idx++) {
            int64_t nIdx = idx / dhwOut;
            int64_t rem = idx - nIdx * dhwOut;
            int64_t pd = rem / hwOut;
            rem -= pd * hwOut;
            int64_t ph = rem / tilingData_->wOutDim;
            int64_t pw = rem - ph * tilingData_->wOutDim;

            int64_t dStart = pd * tilingData_->stridesD - tilingData_->padD;
            int64_t dLo = dStart > 0 ? dStart : 0;
            int64_t dHi = dStart + tilingData_->kSizeD < tilingData_->dInDim ? dStart + tilingData_->kSizeD :
                                                                               tilingData_->dInDim;
            int64_t hStart = ph * tilingData_->stridesH - tilingData_->padH;
            int64_t hLo = hStart > 0 ? hStart : 0;
            int64_t hHi = hStart + tilingData_->kSizeH < tilingData_->hInDim ? hStart + tilingData_->kSizeH :
                                                                               tilingData_->hInDim;
            int64_t wStart = pw * tilingData_->stridesW - tilingData_->padW;
            int64_t wLo = wStart > 0 ? wStart : 0;
            int64_t wHi = wStart + tilingData_->kSizeW < tilingData_->wInDim ? wStart + tilingData_->kSizeW :
                                                                               tilingData_->wInDim;

            int64_t outFlat = (nIdx * dhwOut) + (pd * hwOut) + (ph * tilingData_->wOutDim) + pw;
            if (dLo >= dHi || hLo >= hHi || wLo >= wHi) {
                int64_t dc = dStart < 0 ? 0 : (dStart < tilingData_->dInDim ? dStart : tilingData_->dInDim - 1);
                int64_t hc = hStart < 0 ? 0 : (hStart < tilingData_->hInDim ? hStart : tilingData_->hInDim - 1);
                int64_t wc = wStart < 0 ? 0 : (wStart < tilingData_->wInDim ? wStart : tilingData_->wInDim - 1);
                LocalTensor<INDICES_T> outIdx = maxIdxBuf_.Get<INDICES_T>();
                Duplicate<INDICES_T>(outIdx,
                                     static_cast<INDICES_T>((dc * tilingData_->hInDim + hc) * tilingData_->wInDim + wc),
                                     static_cast<uint16_t>(cAlign_));
                StageArgmax(outFlat, outIdx);
                continue;
            }

            int64_t baseFlat = (dLo * tilingData_->hInDim + hLo) * tilingData_->wInDim + wLo;
            LocalTensor<VALUE_T> maxVal = maxValBuf_.Get<VALUE_T>();
            LocalTensor<INDICES_T> maxIdx = maxIdxBuf_.Get<INDICES_T>();
            Duplicate<VALUE_T>(maxVal, AscendC::NumericLimits<VALUE_T>::NegativeInfinity(),
                               static_cast<uint16_t>(cAlign_));
            Duplicate<INDICES_T>(maxIdx, static_cast<INDICES_T>(baseFlat), static_cast<uint16_t>(cAlign_));

            int64_t nElemOff = nIdx * tilingData_->dInDim * tilingData_->hInDim * tilingData_->wInDim * cDim_;
            for (int64_t d = dLo; d < dHi; d++) {
                for (int64_t h0 = hLo; h0 < hHi; h0 += hFactor_) {
                    int64_t hCnt = (hHi - h0) < hFactor_ ? (hHi - h0) : hFactor_;
                    for (int64_t w0 = wLo; w0 < wHi; w0 += wFactor_) {
                        int64_t wCnt = (wHi - w0) < wFactor_ ? (wHi - w0) : wFactor_;
                        int64_t gmElemOff = nElemOff +
                                            ((d * tilingData_->hInDim + h0) * tilingData_->wInDim + w0) * cDim_;
                        LocalTensor<VALUE_T> tile = inQue_.template AllocTensor<VALUE_T>();
                        DataCopyExtParams inParams{
                            static_cast<uint16_t>(wCnt), static_cast<uint32_t>(cDim_ * sizeof(VALUE_T)), 0,
                            static_cast<uint32_t>((cAlign_ - cDim_) * sizeof(VALUE_T) / platform::GetUbBlockSize()), 0};
                        DataCopyPadExtParams<VALUE_T> padParams{false, 0, 0, 0};
                        LoopModeParams loopParams;
                        loopParams.loop2Size = 1;
                        loopParams.loop1Size = static_cast<uint32_t>(hCnt);
                        loopParams.loop1SrcStride = static_cast<uint32_t>(tilingData_->wInDim * cDim_ *
                                                                          sizeof(VALUE_T));
                        loopParams.loop1DstStride = static_cast<uint32_t>(wFactor_ * cAlign_ * sizeof(VALUE_T));
                        loopParams.loop2SrcStride = 0;
                        loopParams.loop2DstStride = 0;
                        SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
                        DataCopyPad<VALUE_T, PaddingMode::Compact>(tile, origXGm_[gmElemOff], inParams, padParams);
                        ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
                        inQue_.template EnQue<VALUE_T>(tile);
                        tile = inQue_.template DeQue<VALUE_T>();
                        UpdateMaxFromTile(tile, hCnt, wCnt, d, h0, w0, maxVal, maxIdx);
                        inQue_.template FreeTensor(tile);
                    }
                }
            }
            StageArgmax(outFlat, maxIdx);
        }
        FlushStaging();
    }

    __aicore__ inline void AccumulateWindow(LocalTensor<INDICES_T>& argmaxChunk, LocalTensor<VALUE_T>& gradChunk,
                                            int64_t posFlat, LocalTensor<float>& acc)
    {
        constexpr int32_t chChunk = vRegLen_ * sizeof(VALUE_T) / sizeof(int32_t);
        for (int64_t c0 = 0; c0 < cDim_; c0 += chChunk) {
            int32_t vc = static_cast<int32_t>((cDim_ - c0) < chChunk ? (cDim_ - c0) : chChunk);
            if constexpr (std::is_same<VALUE_T, float>::value) {
                __VEC_SCOPE__
                {
                    uint32_t maskCount = static_cast<uint32_t>(vc);
                    Reg::MaskReg mask = Reg::UpdateMask<int32_t>(maskCount);
                    Reg::RegTensor<float> gReg, selReg, accReg;
                    Reg::RegTensor<int32_t> aReg, flatReg;
                    Reg::MaskReg eqMask;
                    Reg::Duplicate(flatReg, static_cast<int32_t>(posFlat));
                    __local_mem__ int32_t* ap = (__local_mem__ int32_t*)argmaxChunk.GetPhyAddr() + c0;
                    __local_mem__ float* gp = (__local_mem__ float*)gradChunk.GetPhyAddr() + c0;
                    __local_mem__ float* cp = (__local_mem__ float*)acc.GetPhyAddr() + c0;
                    Reg::LoadAlign(aReg, ap);
                    Reg::Compare<int32_t, CMPMODE::EQ>(eqMask, aReg, flatReg, mask);
                    Reg::LoadAlign(gReg, gp);
                    Reg::Duplicate(selReg, 0.0f);
                    Reg::Select(selReg, gReg, selReg, eqMask);
                    Reg::LoadAlign(accReg, cp);
                    Reg::Add(accReg, accReg, selReg, eqMask);
                    Reg::StoreAlign(cp, accReg, eqMask);
                }
            } else {
                __VEC_SCOPE__
                {
                    uint32_t maskCount = static_cast<uint32_t>(vc);
                    Reg::MaskReg mask = Reg::UpdateMask<int32_t>(maskCount);
                    Reg::RegTensor<VALUE_T> gReg, selReg;
                    Reg::RegTensor<float> selF32Reg, accReg;
                    Reg::RegTensor<int32_t> aReg, flatReg;
                    Reg::MaskReg eqMask;
                    Reg::Duplicate(flatReg, static_cast<int32_t>(posFlat));
                    __local_mem__ int32_t* ap = (__local_mem__ int32_t*)argmaxChunk.GetPhyAddr() + c0;
                    __local_mem__ VALUE_T* gp = (__local_mem__ VALUE_T*)gradChunk.GetPhyAddr() + c0;
                    __local_mem__ float* cp = (__local_mem__ float*)acc.GetPhyAddr() + c0;
                    Reg::LoadAlign(aReg, ap);
                    Reg::Compare<int32_t, CMPMODE::EQ>(eqMask, aReg, flatReg, mask);
                    Reg::LoadAlign(gReg, gp);
                    Reg::Duplicate(selReg, static_cast<VALUE_T>(0));
                    Reg::Select(selReg, gReg, selReg, eqMask);
                    Reg::Cast<float, VALUE_T, castTraitValueToFloat>(selF32Reg, selReg, mask);
                    Reg::LoadAlign(accReg, cp);
                    Reg::Add(accReg, accReg, selF32Reg, eqMask);
                    Reg::StoreAlign(cp, accReg, eqMask);
                }
            }
        }
    }

    __aicore__ inline void ComputeGrad()
    {
        if (static_cast<int64_t>(GetBlockIdx()) >= tilingData_->gradCoreNum) {
            return;
        }
        int64_t begin = 0;
        int64_t end = 0;
        GetCoreRange(static_cast<int64_t>(GetBlockIdx()), tilingData_->gradBlockFactor, tilingData_->gradBlockTail,
                     begin, end);
        int64_t hwIn = tilingData_->hInDim * tilingData_->wInDim;
        int64_t dhwIn = tilingData_->dInDim * hwIn;
        for (int64_t idx = begin; idx < end; idx++) {
            int64_t nIdx = idx / dhwIn;
            int64_t rem = idx - nIdx * dhwIn;
            int64_t d = rem / hwIn;
            rem -= d * hwIn;
            int64_t h = rem / tilingData_->wInDim;
            int64_t w = rem - h * tilingData_->wInDim;
            int64_t posFlat = (d * tilingData_->hInDim + h) * tilingData_->wInDim + w;
            int64_t nElemOff = nIdx * tilingData_->dInDim * tilingData_->hInDim * tilingData_->wInDim * cDim_;

            int64_t pdLo = WindowStart(d, tilingData_->padD, tilingData_->kSizeD, tilingData_->stridesD);
            int64_t pdHi = WindowEnd(d, tilingData_->padD, tilingData_->dOutDim, tilingData_->stridesD);
            int64_t phLo = WindowStart(h, tilingData_->padH, tilingData_->kSizeH, tilingData_->stridesH);
            int64_t phHi = WindowEnd(h, tilingData_->padH, tilingData_->hOutDim, tilingData_->stridesH);
            int64_t pwLo = WindowStart(w, tilingData_->padW, tilingData_->kSizeW, tilingData_->stridesW);
            int64_t pwHi = WindowEnd(w, tilingData_->padW, tilingData_->wOutDim, tilingData_->stridesW);

            LocalTensor<float> acc = accBuf_.Get<float>();
            Duplicate<float>(acc, 0.0f, static_cast<uint16_t>(cAlign_));
            for (int64_t pd = pdLo; pd < pdHi; pd++) {
                for (int64_t ph = phLo; ph < phHi; ph++) {
                    for (int64_t pw = pwLo; pw < pwHi; pw++) {
                        int64_t outFlat = ((nIdx * tilingData_->dOutDim + pd) * tilingData_->hOutDim + ph) *
                                              tilingData_->wOutDim +
                                          pw;
                        LocalTensor<INDICES_T> aChunk = inQue_.template AllocTensor<INDICES_T>();
                        DataCopyExtParams aParams{1, static_cast<uint32_t>(cDim_ * sizeof(int32_t)), 0, 0, 0};
                        DataCopyPadExtParams<INDICES_T> aPad{false, 0, 0, 0};
                        DataCopyPad(aChunk, argmaxGm_[outFlat * cDim_], aParams, aPad);
                        inQue_.template EnQue<INDICES_T>(aChunk);
                        aChunk = inQue_.template DeQue<INDICES_T>();

                        LocalTensor<VALUE_T> gChunk = inQue_.template AllocTensor<VALUE_T>();
                        DataCopyExtParams gParams{1, static_cast<uint32_t>(cDim_ * sizeof(VALUE_T)), 0, 0, 0};
                        DataCopyPadExtParams<VALUE_T> gPad{false, 0, 0, 0};
                        DataCopyPad(gChunk, gradsGm_[outFlat * cDim_], gParams, gPad);
                        inQue_.template EnQue<VALUE_T>(gChunk);
                        gChunk = inQue_.template DeQue<VALUE_T>();

                        AccumulateWindow(aChunk, gChunk, posFlat, acc);
                        inQue_.template FreeTensor(aChunk);
                        inQue_.template FreeTensor(gChunk);
                    }
                }
            }
            LocalTensor<VALUE_T> outLocal = outQue_.template AllocTensor<VALUE_T>();
            if constexpr (std::is_same<VALUE_T, float>::value) {
                DataCopy(outLocal, acc, static_cast<uint16_t>(cDim_));
            } else {
                Cast(outLocal, acc, RoundMode::CAST_RINT, static_cast<uint16_t>(cDim_));
            }
            outQue_.template EnQue<VALUE_T>(outLocal);
            outLocal = outQue_.template DeQue<VALUE_T>();
            DataCopyExtParams outParams{1, static_cast<uint32_t>(cDim_ * sizeof(VALUE_T)), 0, 0, 0};
            DataCopyPad(yGm_[nElemOff + posFlat * cDim_], outLocal, outParams);
            outQue_.template FreeTensor(outLocal);
        }
    }

    TPipe* pipe_;
    const MaxPool3DGradNDHWCBigKernelTilingData* tilingData_;
    GlobalTensor<VALUE_T> origXGm_;
    GlobalTensor<VALUE_T> gradsGm_;
    GlobalTensor<VALUE_T> yGm_;
    GlobalTensor<INDICES_T> argmaxGm_;
    TQue<QuePosition::VECIN, NDBIG_BUFFER_NUM> inQue_;
    TQue<QuePosition::VECOUT, 1> outQue_;
    TBuf<QuePosition::VECCALC> maxValBuf_;
    TBuf<QuePosition::VECCALC> maxIdxBuf_;
    TBuf<QuePosition::VECCALC> accBuf_;
    TBuf<QuePosition::VECCALC> argmaxStaging_;
    int64_t cDim_ = 0;
    int64_t cAlign_ = 0;
    int64_t wFactor_ = 1;
    int64_t hFactor_ = 1;
    int64_t stageCnt_ = 0;
    int64_t stageBase_ = 0;
};
} // namespace MaxPool3DGrad
#endif // MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_H_
