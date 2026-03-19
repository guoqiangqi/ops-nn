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
 * \file adaptive_max_pool3d_big_kernel.h
 * \brief
 */
#ifndef ADAPTIVE_MAX_POOL3D_BIG_KERNEL_H_
#define ADAPTIVE_MAX_POOL3D_BIG_KERNEL_H_

#include "adaptive_pool3d_big_kernel.h"
#include "adaptive_pool3d_common.h"

namespace AdaptivePool3d{
using namespace AscendC;

template <typename T, typename TINDEX, uint64_t IS_MULTI>
class AdaptiveMaxPool3dBigKernel : public AdaptivePool3dBigKernel<T>
{
public:
    __aicore__ inline AdaptiveMaxPool3dBigKernel(const AdaptivePool3DTiling::AdaptivePool3dBigKernelTilingData &tilingData, TPipe &pipe) :
        AdaptivePool3dBigKernel<T>(tilingData, pipe) {};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR indices);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessSingle(int64_t beginIdx, int64_t endIdx);
    __aicore__ inline void ProcessMulti(int64_t beginIdx, int64_t endIdx);
    __aicore__ inline void InitOutputBuffer();
    __aicore__ inline void BaseCompute(int64_t curIdx);
    __aicore__ inline void MultiCompute(int64_t curIdx, int64_t batchCount);
    __aicore__ inline void NoSplitProcess(int64_t curIdx);
    __aicore__ inline void SplitProcess(int64_t curIdx);
    __aicore__ inline void ComputeSplitD(int64_t curIdx);
    __aicore__ inline void ComputeSplitH(int64_t curIdx);
    __aicore__ inline void ComputeSplitW(int64_t curIdx);
    template <int32_t SPLIT_MODE, typename U, typename UINDEX>
    __aicore__ inline void ComputeMax(LocalTensor<T> xLocal, int64_t localCurIdx, int64_t dataCount,
                                      int64_t curOffset);
    __aicore__ inline void CopyOutIndices(int64_t copyCount, int64_t offset);

    // indices need
    TBuf<> indicesUB_;
    GlobalTensor<TINDEX> indicesGm_;
};

template <typename T, typename TINDEX, uint64_t IS_MULTI>
__aicore__ inline void AdaptiveMaxPool3dBigKernel<T, TINDEX, IS_MULTI>::InitOutputBuffer()
{
    event_t eventIdMTE3toV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    SetFlag<HardEvent::MTE3_V>(eventIdMTE3toV);
    WaitFlag<HardEvent::MTE3_V>(eventIdMTE3toV);
    LocalTensor<T> maxOutLocal = this->maxUB_.template Get<T>();
    __local_mem__ T* maxOutAddr = (__local_mem__ T*)maxOutLocal.GetPhyAddr();
    LocalTensor<TINDEX> idxOutLocal = indicesUB_.Get<TINDEX>();
    __local_mem__ TINDEX* idxOutAddr = (__local_mem__ TINDEX*)idxOutLocal.GetPhyAddr();

    uint32_t maxOutCount = BATCH_COPYOUT_COUNT;
    uint32_t maxVfCount = platform::GetVRegSize() / sizeof(T);
    uint16_t repeatMaxTimes = ops::CeilDiv(static_cast<uint32_t>(maxOutCount), maxVfCount);
    uint32_t idxVfCount = platform::GetVRegSize() / sizeof(TINDEX);
    uint32_t idxOutCount = BATCH_COPYOUT_COUNT;
    uint16_t repeatIdxTimes = ops::CeilDiv(static_cast<uint32_t>(maxOutCount), maxVfCount);

    T maxDefaultValue = this->minValue_;
    TINDEX idxDefaultValue = -1;
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<T> maxReg;
        MicroAPI::Duplicate(maxReg, maxDefaultValue);
        for (uint16_t i = 0; i < repeatMaxTimes; i++) {
            MicroAPI::MaskReg maxMask = MicroAPI::UpdateMask<T>(maxOutCount);
            MicroAPI::AddrReg offsetReg = MicroAPI::CreateAddrReg<T>(i, maxVfCount);
            MicroAPI::DataCopy(maxOutAddr, maxReg, offsetReg, maxMask);
        }
        MicroAPI::RegTensor<TINDEX> idxReg;
        MicroAPI::Duplicate(idxReg, idxDefaultValue);
        for (uint16_t i = 0; i < repeatIdxTimes; i++) {
            MicroAPI::MaskReg idxMask = MicroAPI::UpdateMask<TINDEX>(idxOutCount);
            MicroAPI::AddrReg offsetReg = MicroAPI::CreateAddrReg<TINDEX>(i, idxVfCount);
            MicroAPI::DataCopy(idxOutAddr, idxReg, offsetReg, idxMask);
        }
    }
}

template <typename T, typename TINDEX, uint64_t IS_MULTI>
__aicore__ inline void AdaptiveMaxPool3dBigKernel<T, TINDEX, IS_MULTI>::CopyOutIndices(int64_t copyCount, int64_t offset)
{
    event_t eventIdVtoMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventIdVtoMTE3);
    WaitFlag<HardEvent::V_MTE3>(eventIdVtoMTE3);
    LocalTensor<TINDEX> indicesLocal = indicesUB_.Get<TINDEX>();
    DataCopyExtParams indicesExtParams;
    indicesExtParams.blockCount = DIGHT1;
    indicesExtParams.blockLen = copyCount * sizeof(TINDEX);
    indicesExtParams.srcStride = 0;
    indicesExtParams.dstStride = 0;
    DataCopyPad(indicesGm_[offset], indicesLocal, indicesExtParams);
}

template <typename T, typename TINDEX, uint64_t IS_MULTI>
template <int32_t SPLIT_MODE, typename U, typename UINDEX, bool MULTIW = false>
__aicore__ inline void AdaptiveMaxPool3dBigKernel<T, TINDEX, MULTI_MODE>::ComputeMax(
    LocalTensor<T> xLocal, int64_t localCurIdx, int64_t dataCount, int64_t curOffset)
{
    LocalTensor<T> maxLocal = this->maxUB_.template Get<T>();
    LocalTensor<TINDEX> indicesLocal = indicesUB_.Get<TINDEX>();
    __local_mem__ T* xLocalAddr = (__local_mem__ T*)xLocal.GetPhyAddr();
    __local_mem__ T* dstLocalAddr = (__local_mem__ T*)maxLocal.GetPhyAddr();
    __local_mem__ TINDEX* indicesLocalAddr = (__local_mem__ TINDEX*)indicesLocal.GetPhyAddr();
    
    T minValue = this->minValue_;
    U uMinValue = AdaptivePool3dBigKernel<T>::template GetDtypeMinValue<U>();
    UINDEX idxDefaultValue = -1;
    uint32_t repeatItems = platform::GetVRegSize() / sizeof(U);
    uint32_t curkSize = dataCount;
    uint16_t repeatTimes = ops::CeilDiv(curkSize, repeatItems);
    uint32_t totalNum = repeatTimes * repeatItems;
    uint32_t fillNum = totalNum - dataCount;
    curOffset = curOffset - this->curNc_ * this->inDHW_;
    TINDEX inHW = this->inHW_;
    TINDEX wInDim = this->tilingData_.wInDim;
    TINDEX curkHW = this->curkHW_;
    TINDEX curkW = this->curkW_;
    TINDEX multiCurkW = this->multiCurkW_;
    TINDEX curkWoffset = this->curkWstartIdx_ - this->multiWstartWIdx_;
    uint16_t wloop = ops::CeilDiv(repeatItems, static_cast<uint32_t>(curkW));

    __VEC_SCOPE__
    {
        if constexpr (!MULTI_MODE) {
            PadInfToLocalMem<T>(xLocalAddr, fillNum, dataCount, minValue);
        }
        MicroAPI::RegTensor<U> vd0;
        MicroAPI::RegTensor<U> res;
        MicroAPI::RegTensor<UINDEX> resIndex;
        MicroAPI::RegTensor<UINDEX> dstIndex;
        MicroAPI::RegTensor<UINDEX> gOffReg;
        MicroAPI::RegTensor<UINDEX> gIdxReg;
        MicroAPI::RegTensor<UINDEX> gStepArangeReg;
        MicroAPI::RegTensor<TINDEX> realResIndex;
        MicroAPI::MaskReg cmpMaskNanReg;
        MicroAPI::MaskReg cmpMaskReg;
        MicroAPI::MaskReg maskRegAll = MicroAPI::CreateMask<U, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg maskRegMax = MicroAPI::CreateMask<U, MicroAPI::MaskPattern::VL1>();
        MicroAPI::MaskReg maskRegIdx = MicroAPI::CreateMask<UINDEX, MicroAPI::MaskPattern::VL1>();  

        MicroAPI::Duplicate(resIndex, idxDefaultValue);
        MicroAPI::Duplicate(res, uMinValue);
        MicroAPI::Duplicate(gOffReg, 0);
        MicroAPI::Duplicate(gIdxReg, 0);
        MicroAPI::Arange(dstIndex, 0);
        MicroAPI::Arange(gStepArangeReg, 0);
        // copyin xLocal to reg, calc max reg and index
        for (uint16_t i = 0; i < repeatTimes; i++) {
            if constexpr (MULTI_MODE) {
                MicroAPI::MaskReg preg = MicroAPI::UpdateMask<U>(curkSize);
                MicroAPI::Add(gIdxReg, gIdxReg, gStepArangeReg, maskRegAll);
                CalGatherIdx<UINDEX, MULTIW>(gIdxReg, gOffReg, curkW, multiCurkW - curkW, wloop, curkWoffset);
                GatherLoadXLocalToReg<T, U, UINDEX>(xLocalAddr, vd0, gIdxReg, preg, uMinValue);
                CalGatherBaseInfo<UINDEX>(gOffReg, gIdxReg, curkW, multiCurkW, repeatItems, i, wloop);
            } else {
                MicroAPI::MaskReg p0 = MicroAPI::UpdateMask<U>(totalNum);
                MicroAPI::AddrReg offset = MicroAPI::CreateAddrReg<T>(i, repeatItems);
                LoadXLocalToReg<T, U>(xLocalAddr, vd0, p0, offset);
            }
            MicroAPI::Compare<U, CMPMODE::NE>(cmpMaskNanReg, vd0, vd0, maskRegAll);
            MicroAPI::Compare<U, CMPMODE::GT>(cmpMaskReg, vd0, res, maskRegAll);
            MicroAPI::MaskXor(cmpMaskReg, cmpMaskReg, cmpMaskNanReg, maskRegAll);
            MicroAPI::Select(res, vd0, res, cmpMaskReg);
            MicroAPI::Select(resIndex, dstIndex, resIndex, cmpMaskReg);
            MicroAPI::Adds(dstIndex, dstIndex, repeatItems, maskRegAll);
        }
        // calc max value and temp index
        CalcMaxAndIndex<U, UINDEX>(res, dstIndex, res, resIndex, idxDefaultValue);
        // calc real indexa
        CalcRealIndex<TINDEX, UINDEX, SPLIT_MODE>(realResIndex, dstIndex, wInDim, inHW, curkW, curkHW, curOffset);
        // no split need compare maxUB value and current value
        if constexpr (SPLIT_MODE != NO_SPLIT) {
            UpdateMaxAndIndex<T, U, TINDEX>(res, realResIndex, dstLocalAddr, indicesLocalAddr, localCurIdx, idxDefaultValue);
        }

        StoreOneValue<T, U>(dstLocalAddr, res, maskRegMax, localCurIdx);
        StoreOneValue<TINDEX, TINDEX>(indicesLocalAddr, realResIndex, maskRegIdx, localCurIdx);
    }
    // this->inputQue_.template FreeTensor<T>(xLocal);
}

template <typename T, typename TINDEX, uint64_t IS_MULTI>
__aicore__ inline void AdaptiveMaxPool3dBigKernel<T, TINDEX, IS_MULTI>::ComputeSplitD(int64_t curIdx)
{
    int64_t dFactor = this->tilingData_.maxCount / this->curkHW_;
    int64_t dLoops = ops::CeilDiv(this->curkD_, dFactor);
    int64_t dTail = this->curkD_ - (dLoops - DIGHT1) * dFactor;
    int64_t inputOffset = this->curInOffset_;
    for (int64_t dLoop = 0; dLoop < dLoops; dLoop++) {
        int32_t curDFactor = dLoop == (dLoops - 1) ? dTail : dFactor;
        AdaptivePool3dBigKernel<T>::CopyIn(inputOffset, this->curkW_, this->curkH_, curDFactor);
        LocalTensor<T> xLocal = this->inputQue_.template DeQue<T>();
        if constexpr (IsSameType<T, half>::value) {
            ComputeMax<SPLIT_D, half, int16_t>(xLocal, curIdx, this->curkHW_ * curDFactor, inputOffset);
        } else {
            ComputeMax<SPLIT_D, float, int32_t>(xLocal, curIdx, this->curkHW_ * curDFactor, inputOffset);
        }
        inputOffset += curDFactor * this->inHW_;
        this->inputQue_.template FreeTensor<T>(xLocal);
    }
}

template <typename T, typename TINDEX, uint64_t IS_MULTI>
__aicore__ inline void AdaptiveMaxPool3dBigKernel<T, TINDEX, IS_MULTI>::ComputeSplitH(int64_t curIdx)
{
    int64_t hFactor = this->tilingData_.maxCount / this->curkW_;
    int64_t hLoops = ops::CeilDiv(this->curkH_, hFactor);
    int64_t hTail = this->curkH_ - (hLoops - DIGHT1) * hFactor;
    for (int64_t dLoop = 0; dLoop < this->curkD_; dLoop++) {
        int64_t inputOffset = this->curInOffset_ + dLoop * this->inHW_;
        for (int64_t hLoop = 0; hLoop < hLoops; hLoop++) {
            int64_t curHFactor = hLoop == (hLoops - 1) ? hTail : hFactor;
            AdaptivePool3dBigKernel<T>::CopyIn(inputOffset, this->curkW_, curHFactor, DIGHT1);
            LocalTensor<T> xLocal = this->inputQue_.template DeQue<T>();
            if constexpr (IsSameType<T, half>::value) {
                ComputeMax<SPLIT_H, half, int16_t>(xLocal, curIdx, this->curkW_ * curHFactor, inputOffset);
            } else {
                ComputeMax<SPLIT_H, float, int32_t>(xLocal, curIdx, this->curkW_ * curHFactor, inputOffset);
            }
            inputOffset += hFactor * this->tilingData_.wInDim;
            this->inputQue_.template FreeTensor<T>(xLocal);
        }
    }
}

template <typename T, typename TINDEX, uint64_t IS_MULTI>
__aicore__ inline void AdaptiveMaxPool3dBigKernel<T, TINDEX, IS_MULTI>::ComputeSplitW(int64_t curIdx)
{
    int64_t wFactor = this->tilingData_.maxCount;
    int64_t wLoops = ops::CeilDiv(this->curkW_, wFactor);
    int64_t wTail = this->curkW_ - (wLoops - DIGHT1) * wFactor;
    for (int64_t dLoop = 0; dLoop < this->curkD_; dLoop++) {
        int64_t dOffset = this->curInOffset_ + dLoop * this->inHW_;
        for (int64_t hLoop = 0; hLoop < this->curkH_; hLoop++) {
            int64_t inputOffset = dOffset + hLoop * this->tilingData_.wInDim;
            for (int64_t wLoop = 0; wLoop < wLoops; wLoop++) {
                int64_t curWFactor = wLoop == (wLoops - 1) ? wTail : wFactor;
                AdaptivePool3dBigKernel<T>::CopyIn(inputOffset, curWFactor, DIGHT1, DIGHT1);
                LocalTensor<T> xLocal = this->inputQue_.template DeQue<T>();
                if constexpr (IsSameType<T, half>::value) {
                    ComputeMax<SPLIT_W, half, int16_t>(xLocal, curIdx, curWFactor, inputOffset);
                } else {
                    ComputeMax<SPLIT_W, float, int32_t>(xLocal, curIdx, curWFactor, inputOffset);
                }
                inputOffset += curWFactor;
                this->inputQue_.template FreeTensor<T>(xLocal);
            }
        }
    }
}

template <typename T, typename TINDEX, uint64_t IS_MULTI>
__aicore__ inline void AdaptiveMaxPool3dBigKernel<T, TINDEX, IS_MULTI>::NoSplitProcess(int64_t curIdx)
{
    AdaptivePool3dBigKernel<T>::CopyIn(this->curInOffset_, this->curkW_, this->curkH_, this->curkD_);
    LocalTensor<T> xLocal = this->inputQue_.template DeQue<T>();
    if constexpr (IsSameType<T, half>::value) {
        ComputeMax<NO_SPLIT, half, int16_t>(xLocal, curIdx, this->curkDHW_, this->curInOffset_);
    } else {
        ComputeMax<NO_SPLIT, float, int32_t>(xLocal, curIdx, this->curkDHW_, this->curInOffset_);
    }
    this->inputQue_.template FreeTensor<T>(xLocal);
}

template <typename T, typename TINDEX, uint64_t IS_MULTI>
__aicore__ inline void AdaptiveMaxPool3dBigKernel<T, TINDEX, IS_MULTI>::SplitProcess(int64_t curIdx)
{
    if (this->curkHW_ <= this->tilingData_.maxCount) {
        ComputeSplitD(curIdx);
    } else if (this->curkW_ <= this->tilingData_.maxCount) {
        ComputeSplitH(curIdx);
    } else {
        ComputeSplitW(curIdx);
    }
}

template <typename T, typename TINDEX, uint64_t IS_MULTI>
__aicore__ inline void AdaptiveMaxPool3dBigKernel<T, TINDEX, IS_MULTI>::BaseCompute(int64_t curIdx)
{
    if (this->curkDHW_ <= this->tilingData_.maxCount) {
        NoSplitProcess(curIdx);
    } else {
        SplitProcess(curIdx);
    }
}

template <typename T, typename TINDEX, uint64_t IS_MULTI>
__aicore__ inline void AdaptiveMaxPool3dBigKernel<T, TINDEX, IS_MULTI>::MultiCompute(int64_t curIdx, int64_t batchCount)
{
    AdaptivePool3dBigKernel<T>::CopyIn(this->curInOffset_, this->curkW_, this->curkH_, this->curkD_);
    LocalTensor<T> xLocal = this->inputQue_.template DeQue<T>();
    for (int64_t curOutIdx = curIdx; curOutIdx < curIdx + batchCount; curOutIdx++) {
        AdaptivePool3dBigKernel<T>::CalcWindowSize(curOutIdx);
        if constexpr (IsSameType<T, half>::value) {
            int64_t vRegCount = platform::GetVRegSize() / sizeof(half);
            if (vRegCount > this->curkW_) {
                ComputeMax<half, int16_t, true>(xLocal, curOutIdx - curIdx, this->curkDHW_, this->curInOffset_);
            } else {
                ComputeMax<half, int16_t, false>(xLocal, curOutIdx - curIdx, this->curkDHW_, this->curInOffset_);
            }
        } else {
            int64_t vRegCount = platform::GetVRegSize() / sizeof(float);
            if (vRegCount > this->curkW_) {
                ComputeMax<float, int32_t, true>(xLocal, curOutIdx - curIdx, this->curkDHW_, this->curInOffset_);
            } else {
                ComputeMax<float, int32_t, false>(xLocal, curOutIdx - curIdx, this->curkDHW_, this->curInOffset_);
            }
        }
    }
    this->inputQue_.template FreeTensor<T>(xLocal);
}

template <typename T, typename TINDEX, uint64_t IS_MULTI>
__aicore__ inline void AdaptiveMaxPool3dBigKernel<T, TINDEX, IS_MULTI>::Init(
    GM_ADDR x, GM_ADDR y, GM_ADDR indices)
{
    // AdaptivePool3dBigKernel init
    AdaptivePool3dBigKernel<T>::Init(x, y);

    // indices init
    indicesGm_.SetGlobalBuffer((__gm__ TINDEX*)indices);
    this->pipe_.InitBuffer(indicesUB_, BATCH_COPYOUT_COUNT * sizeof(TINDEX));

    // set half overflow
    if constexpr (IsSameType<T, half>::value) {
        SetCtrlSpr<HALF_OVERFLOW_MODE_CTRL, HALF_OVERFLOW_MODE_CTRL>(1);
    }
}

template <typename T, typename TINDEX, uint64_t IS_MULTI>
__aicore__ inline void AdaptiveMaxPool3dBigKernel<T, TINDEX, IS_MULTI>::Process()
{
    int64_t beginIdx = 0;
    int64_t endIdx = 0;
    if (GetBlockIdx() < this->tilingData_.blockTail) {
        beginIdx = GetBlockIdx() * (this->tilingData_.blockFactor + 1);
        endIdx = beginIdx + this->tilingData_.blockFactor + 1;
    } else {
        beginIdx = GetBlockIdx() * this->tilingData_.blockFactor + this->tilingData_.blockTail;
        endIdx = beginIdx + this->tilingData_.blockFactor;
    }
    // init output buffer
    InitOutputBuffer();

    if constexpr (IS_MULTI == 1) {
        ProcessMulti(beginIdx, endIdx);
    } else {
        ProcessSingle(beginIdx, endIdx);
    }
}

template <typename T, typename TINDEX, uint64_t IS_MULTI>
__aicore__ inline void AdaptiveMaxPool3dBigKernel<T, TINDEX, IS_MULTI>::ProcessSingle(int64_t beginIdx, int64_t endIdx)
{
    int64_t curLocalIdx = 0;
    int64_t outputOffset = beginIdx;
    for (int64_t outIdx = beginIdx; outIdx < endIdx; outIdx++) {
        AdaptivePool3dBigKernel<T>::CalcWindowSize(outIdx);
        BaseCompute(curLocalIdx);
        curLocalIdx++;
        if (curLocalIdx == BATCH_COPYOUT_COUNT) {
            AdaptivePool3dBigKernel<T>::CopyOut(curLocalIdx, outputOffset);
            CopyOutIndices(curLocalIdx, outputOffset);
            InitOutputBuffer();
            outputOffset = outIdx + 1;
            curLocalIdx = 0;
        }
    }
    if (curLocalIdx != 0) {
        AdaptivePool3dBigKernel<T>::CopyOut(curLocalIdx, outputOffset);
        CopyOutIndices(curLocalIdx, outputOffset);
    }
}

template <typename T, typename TINDEX, uint64_t IS_MULTI>
__aicore__ inline void AdaptiveMaxPool3dBigKernel<T, TINDEX, IS_MULTI>::ProcessMulti(int64_t beginIdx, int64_t endIdx)
{
    int64_t curLocalIdx = 0;
    int64_t curLocalOutIdx = beginIdx;
    int64_t startHIdx = beginIdx / this->tilingData_.wOutDim;
    int64_t multiCopyCount = this->tilingData_.batchCount;
    while (curLocalOutIdx < endIdx) {
        int64_t curHIdx = (beginIdx + this->tilingData_.batchCount) / this->tilingData_.wOutDim;
        int64_t multiCopyCount = curHIdx > startHIdx ? (curHIdx * this->tilingData_.wOutDim - curLocalOutIdx)
                                    : this->tilingData_.batchCount;
        if (curLocalIdx + multiCopyCount > BATCH_COPYOUT_COUNT) {
            AdaptivePool3dBigKernel<T>::CopyOut(curLocalIdx, curLocalOutIdx);
            CopyOutIndices(curLocalIdx, curLocalOutIdx);
            InitOutputBuffer();
            curLocalIdx = 0;
        }
        AdaptivePool3dBigKernel<T>::CalcWindowSize(curLocalOutIdx, multiCopyCount);
        MultiCompute(curLocalOutIdx, multiCopyCount);
        startHIdx = curHIdx;
        curLocalOutIdx += multiCopyCount;
        curLocalIdx += multiCopyCount;
    }

    if (curLocalIdx != 0) {
        AdaptivePool3dBigKernel<T>::CopyOut(curLocalIdx, outputOffset);
        CopyOutIndices(curLocalIdx, outputOffset);
    }
}
} // namespace AdaptivePool3d
#endif // ADAPTIVE_MAX_POOL3D_BIG_KERNEL_H