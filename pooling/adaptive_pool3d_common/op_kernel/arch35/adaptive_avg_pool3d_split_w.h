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
 * \file adaptive_avg_pool3d_split_w.h
 * \brief regbase split_w kernel for adaptive_avg_pool3d (NCDHW format)
 */

#ifndef ADAPTIVE_AVG_POOL3D_SPLIT_W_REGBASE_H_
#define ADAPTIVE_AVG_POOL3D_SPLIT_W_REGBASE_H_

#include "kernel_operator.h"
#include "../inc/kernel_utils.h"
#include "../inc/platform.h"
#include "../inc/load_store_utils.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adaptive_pool3d_tiling_struct.h"

namespace AdaptivePool3d {
using namespace AscendC;
using namespace ops;

template <typename T>
class AdaptiveAvgPool3dSplitW {
public:
    __aicore__ inline AdaptiveAvgPool3dSplitW(
        const AdaptivePool3DTiling::AdaptivePool3dSplitWTilingData& tilingData, TPipe& pipe)
        : tilingData_(tilingData), pipe_(pipe) {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y);
    __aicore__ inline void Process();

private:
    static constexpr uint64_t TRANS_ALIGN = 16;
    static constexpr uint64_t TRANS_B32_LEN = 8;

    static constexpr AscendC::MicroAPI::CastTrait kCastI32ToFp32 = {
        AscendC::MicroAPI::RegLayout::UNKNOWN,
        AscendC::MicroAPI::SatMode::UNKNOWN,
        AscendC::MicroAPI::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT,
    };

    static __aicore__ inline int64_t StartIdx(int64_t idx, int64_t osize, int64_t isize)
    {
        return static_cast<int32_t>(idx * isize) / static_cast<int32_t>(osize);
    }

    static __aicore__ inline int64_t EndIdx(int64_t idx, int64_t osize, int64_t isize)
    {
        return 1 + static_cast<int32_t>((idx + 1) * isize - 1) / static_cast<int32_t>(osize);
    }

    __aicore__ inline void DoTransposeB16(
        LocalTensor<T> dst, LocalTensor<T> src, uint32_t rowNum, uint32_t colNum);
    template <typename U>
    __aicore__ inline void DoTransposeB32(
        LocalTensor<U> dst, LocalTensor<U> src, uint32_t rowNum, uint32_t colNum);

    __aicore__ inline void CopyIn(
        int64_t ncOffset, int64_t ncNum, int64_t dIdx, int64_t hIdx,
        int64_t wStart, int64_t wLen);
    __aicore__ inline void TransInput(int64_t wLen);
    __aicore__ inline void ZeroSum();
    __aicore__ inline void AccumulateSum(int64_t wLen);
    __aicore__ inline void CalAvg(int64_t kerSize);
    __aicore__ inline void TransOutput();
    __aicore__ inline void CopyOut(
        int64_t ncOffset, int64_t ncNum, int64_t od, int64_t oh, int64_t ow);

    TPipe& pipe_;
    TQue<QuePosition::VECIN, 1> inputQue;
    TQue<QuePosition::VECOUT, 1> avgQue;
    TQue<QuePosition::VECOUT, 1> avgTransQue;
    TBuf<TPosition::VECCALC> sumBuf;

    GlobalTensor<T> xGm, yGm;

    int64_t inDHW_, inHW_;
    int64_t outDHW_, outHW_;
    int64_t spatialPointNum_;
    int64_t spatialPointOffset_;
    uint32_t vlNum_;
    uint32_t ubBlockSize_;
    uint32_t ubAlignNum_;

    const AdaptivePool3DTiling::AdaptivePool3dSplitWTilingData tilingData_;
};

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitW<T>::Init(GM_ADDR x, GM_ADDR y)
{
    if (GetBlockIdx() >= tilingData_.useCoreNum) {
        return;
    }
    inDHW_ = tilingData_.dIn * tilingData_.hIn * tilingData_.wIn;
    inHW_ = tilingData_.hIn * tilingData_.wIn;
    outDHW_ = tilingData_.dOut * tilingData_.hOut * tilingData_.wOut;
    outHW_ = tilingData_.hOut * tilingData_.wOut;

    vlNum_ = platform::GetVRegSize() / sizeof(T);
    ubBlockSize_ = platform::GetUbBlockSize();
    ubAlignNum_ = ubBlockSize_ / sizeof(T);

    spatialPointNum_ = (GetBlockIdx() < tilingData_.formerNum) ?
        tilingData_.formerLength : tilingData_.tailLength;
    spatialPointOffset_ = (GetBlockIdx() < tilingData_.formerNum) ?
        GetBlockIdx() * tilingData_.formerLength :
        tilingData_.formerNum * tilingData_.formerLength +
        tilingData_.tailLength * (GetBlockIdx() - tilingData_.formerNum);

    xGm.SetGlobalBuffer((__gm__ T*)x);
    yGm.SetGlobalBuffer((__gm__ T*)y);

    pipe_.InitBuffer(inputQue, 1, tilingData_.maxInputSize * sizeof(T));
    pipe_.InitBuffer(avgQue, 1, tilingData_.maxInputSize * sizeof(float));
    pipe_.InitBuffer(avgTransQue, 1, tilingData_.maxInputSize * sizeof(float));
    pipe_.InitBuffer(sumBuf, vlNum_ * sizeof(float));
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitW<T>::CopyIn(
    int64_t ncOffset, int64_t ncNum, int64_t dIdx, int64_t hIdx,
    int64_t wStart, int64_t wLen)
{
    LocalTensor<T> xLocal = inputQue.AllocTensor<T>();

    uint32_t wLenAlign = ops::CeilAlign(static_cast<uint32_t>(wLen), ubAlignNum_);
    DataCopyExtParams paramsIn = {
        1, static_cast<uint32_t>(wLen * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};

    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = ncNum;
    loopModeParams.loop2Size = 1;
    loopModeParams.loop1SrcStride = inDHW_ * sizeof(T);
    loopModeParams.loop2SrcStride = 0;
    loopModeParams.loop1DstStride = wLenAlign * sizeof(T);
    loopModeParams.loop2DstStride = 0;

    int64_t gmOffset = ncOffset * inDHW_ + dIdx * inHW_ + hIdx * tilingData_.wIn + wStart;
    SetLoopModePara(loopModeParams, DataCopyMVType::OUT_TO_UB);
    DataCopyPad(xLocal, xGm[gmOffset], paramsIn, padParams);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);

    inputQue.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitW<T>::TransInput(int64_t wLen)
{
    uint32_t wLenAlign = ops::CeilAlign(static_cast<uint32_t>(wLen), ubAlignNum_);
    LocalTensor<T> xLocal = inputQue.DeQue<T>();
    LocalTensor<T> xTransLocal = avgQue.AllocTensor<T>();

    if constexpr (IsSameType<T, float>::value) {
        DoTransposeB32<T>(xTransLocal, xLocal, vlNum_, wLenAlign);
    } else {
        DoTransposeB16(xTransLocal, xLocal, vlNum_, wLenAlign);
    }

    inputQue.FreeTensor(xLocal);
    avgQue.EnQue(xTransLocal);
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitW<T>::ZeroSum()
{
    __ubuf__ float* sumAddr = (__ubuf__ float*)sumBuf.Get<float>().GetPhyAddr();
    int64_t vfLenFp32 = platform::GetVRegSize() / sizeof(float);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> zeroReg;
        MicroAPI::MaskReg calMask = MicroAPI::CreateMask<int32_t>();
        MicroAPI::Duplicate(zeroReg, 0.0f);
        MicroAPI::DataCopy(sumAddr, zeroReg, calMask);
        if constexpr (!IsSameType<T, float>::value) {
            MicroAPI::DataCopy(sumAddr + vfLenFp32, zeroReg, calMask);
        }
    }
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitW<T>::AccumulateSum(int64_t wLen)
{
    LocalTensor<T> transLocal = avgQue.DeQue<T>();
    __ubuf__ T* srcAddr = (__ubuf__ T*)transLocal.GetPhyAddr();
    __ubuf__ float* sumAddr = (__ubuf__ float*)sumBuf.Get<float>().GetPhyAddr();

    int64_t vfLenFp32 = platform::GetVRegSize() / sizeof(float);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> inputReg;
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::MaskReg calMask = MicroAPI::CreateMask<int32_t>();

        MicroAPI::DataCopy(sumReg, sumAddr);
        for (uint16_t iw = 0; iw < static_cast<uint16_t>(wLen); ++iw) {
            ops::LoadOneTensorForDtypeT<T>(srcAddr + iw * vlNum_, inputReg, calMask, 0);
            MicroAPI::Add(sumReg, inputReg, sumReg, calMask);
        }
        MicroAPI::DataCopy(sumAddr, sumReg, calMask);

        if constexpr (!IsSameType<T, float>::value) {
            MicroAPI::DataCopy(sumReg, sumAddr + vfLenFp32);
            for (uint16_t iw = 0; iw < static_cast<uint16_t>(wLen); ++iw) {
                ops::LoadOneTensorForDtypeT<T>(srcAddr + iw * vlNum_, inputReg, calMask, vfLenFp32);
                MicroAPI::Add(sumReg, inputReg, sumReg, calMask);
            }
            MicroAPI::DataCopy(sumAddr + vfLenFp32, sumReg, calMask);
        }
    }
    avgQue.FreeTensor(transLocal);
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitW<T>::CalAvg(int64_t kerSize)
{
    __ubuf__ float* sumAddr = (__ubuf__ float*)sumBuf.Get<float>().GetPhyAddr();
    int64_t vfLenFp32 = platform::GetVRegSize() / sizeof(float);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::RegTensor<float> avgReg;
        MicroAPI::RegTensor<float> cntReg;
        MicroAPI::RegTensor<int32_t> cntRegInt;
        MicroAPI::MaskReg calMask = MicroAPI::CreateMask<int32_t>();

        MicroAPI::Duplicate(cntRegInt, static_cast<int32_t>(kerSize));
        MicroAPI::Cast<float, int32_t, kCastI32ToFp32>(cntReg, cntRegInt, calMask);

        MicroAPI::DataCopy(sumReg, sumAddr);
        MicroAPI::Div(avgReg, sumReg, cntReg, calMask);
        MicroAPI::DataCopy(sumAddr, avgReg, calMask);

        if constexpr (!IsSameType<T, float>::value) {
            MicroAPI::DataCopy(sumReg, sumAddr + vfLenFp32);
            MicroAPI::Div(avgReg, sumReg, cntReg, calMask);
            MicroAPI::DataCopy(sumAddr + vfLenFp32, avgReg, calMask);
        }
    }
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitW<T>::TransOutput()
{
    uint64_t align16 = ops::CeilAlign(static_cast<uint64_t>(1), TRANS_ALIGN);
    LocalTensor<float> sumLocal = sumBuf.Get<float>();
    LocalTensor<float> avgOutLocal = avgQue.AllocTensor<float>();

    DoTransposeB32<float>(avgOutLocal, sumLocal, align16, vlNum_);

    avgQue.EnQue(avgOutLocal);
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitW<T>::CopyOut(
    int64_t ncOffset, int64_t ncNum, int64_t od, int64_t oh, int64_t ow)
{
    uint64_t align16 = ops::CeilAlign(static_cast<uint64_t>(1), TRANS_ALIGN);
    LocalTensor<float> avgOutLocal = avgQue.DeQue<float>();
    int64_t yGmOffset = ncOffset * outDHW_ + od * outHW_ + oh * tilingData_.wOut + ow;

    DataCopyExtParams valueParams;
    valueParams.blockCount = 1;
    valueParams.srcStride = 0;
    valueParams.dstStride = 0;

    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = ncNum;
    loopModeParams.loop2Size = 1;
    loopModeParams.loop2SrcStride = 0;
    loopModeParams.loop2DstStride = 0;
    loopModeParams.loop1DstStride = outDHW_ * sizeof(T);

    if constexpr (IsSameType<T, float>::value) {
        valueParams.blockLen = 1 * sizeof(float);
        loopModeParams.loop1SrcStride = align16 * sizeof(float);
        SetLoopModePara(loopModeParams, DataCopyMVType::UB_TO_OUT);
        DataCopyPad(yGm[yGmOffset], avgOutLocal, valueParams);
        ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    } else {
        auto castLen = vlNum_ * align16;
        LocalTensor<T> castOutLocal = avgTransQue.AllocTensor<T>();
        if constexpr (IsSameType<T, half>::value) {
            Cast(castOutLocal, avgOutLocal, RoundMode::CAST_NONE, castLen);
        } else {
            Cast(castOutLocal, avgOutLocal, RoundMode::CAST_RINT, castLen);
        }
        avgTransQue.EnQue(castOutLocal);
        castOutLocal = avgTransQue.DeQue<T>();

        valueParams.blockLen = 1 * sizeof(T);
        loopModeParams.loop1SrcStride = align16 * sizeof(T);
        SetLoopModePara(loopModeParams, DataCopyMVType::UB_TO_OUT);
        DataCopyPad(yGm[yGmOffset], castOutLocal, valueParams);
        ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
        avgTransQue.FreeTensor(castOutLocal);
    }
    avgQue.FreeTensor(avgOutLocal);
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitW<T>::Process()
{
    if (GetBlockIdx() >= tilingData_.useCoreNum) {
        return;
    }

    int64_t inputTileNum = tilingData_.inputTileNum;

    for (int64_t ptIdx = 0; ptIdx < spatialPointNum_; ++ptIdx) {
        int64_t globalPtIdx = spatialPointOffset_ + ptIdx;
        int64_t od = static_cast<int32_t>(globalPtIdx) / static_cast<int32_t>(outHW_);
        int64_t oh = (static_cast<int32_t>(globalPtIdx) % static_cast<int32_t>(outHW_)) /
            static_cast<int32_t>(tilingData_.wOut);
        int64_t ow = static_cast<int32_t>(globalPtIdx) % static_cast<int32_t>(tilingData_.wOut);

        int64_t dstart = StartIdx(od, tilingData_.dOut, tilingData_.dIn);
        int64_t dend = EndIdx(od, tilingData_.dOut, tilingData_.dIn);
        int64_t hstart = StartIdx(oh, tilingData_.hOut, tilingData_.hIn);
        int64_t hend = EndIdx(oh, tilingData_.hOut, tilingData_.hIn);
        int64_t wstart = StartIdx(ow, tilingData_.wOut, tilingData_.wIn);
        int64_t wend = EndIdx(ow, tilingData_.wOut, tilingData_.wIn);

        int64_t kerSize = (dend - dstart) * (hend - hstart) * (wend - wstart);
        int64_t kW = wend - wstart;

        for (int64_t ncIdx = 0; ncIdx < tilingData_.ncOuter; ++ncIdx) {
            int64_t ncOffset = ncIdx * tilingData_.ncFactor;
            int64_t ncNum = (ncIdx == tilingData_.ncOuter - 1) ?
                tilingData_.ncTail : tilingData_.ncFactor;

            ZeroSum();

            for (int64_t id = dstart; id < dend; ++id) {
                for (int64_t ih = hstart; ih < hend; ++ih) {
                    int64_t wLoop = (kW + inputTileNum - 1) / inputTileNum;
                    for (int64_t wi = 0, iw = wstart; wi < wLoop; ++wi) {
                        int64_t tileNum = (wi < wLoop - 1) ? inputTileNum : kW - (wLoop - 1) * inputTileNum;
                        CopyIn(ncOffset, ncNum, id, ih, iw, tileNum);
                        TransInput(tileNum);
                        AccumulateSum(tileNum);
                        iw += tileNum;
                    }
                }
            }

            CalAvg(kerSize);
            TransOutput();
            CopyOut(ncOffset, ncNum, od, oh, ow);
        }
    }
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitW<T>::DoTransposeB16(
    LocalTensor<T> xLocalTrans, LocalTensor<T> xLocal, uint32_t rowNum, uint32_t colNum)
{
    uint64_t dstList[TRANS_ALIGN];
    uint64_t srcList[TRANS_ALIGN];

    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;

    uint64_t transPoseAlign = ubAlignNum_;
    if (colNum == transPoseAlign) {
        transDataParams.repeatTimes = rowNum / TRANS_ALIGN;
        transDataParams.dstRepStride = TRANS_ALIGN * sizeof(T) / ubBlockSize_;
        transDataParams.srcRepStride = TRANS_ALIGN;
        for (uint32_t i = 0; i < TRANS_ALIGN; i++) {
            srcList[i] = static_cast<uint64_t>(xLocal[i * transPoseAlign].GetPhyAddr());
            dstList[i] = static_cast<uint64_t>(xLocalTrans[i * rowNum].GetPhyAddr());
        }
        if (transDataParams.repeatTimes == 1) {
            transDataParams.srcRepStride = 0;
            transDataParams.dstRepStride = 0;
        }
        TransDataTo5HD<T>(dstList, srcList, transDataParams);
    } else {
        transDataParams.repeatTimes = colNum / transPoseAlign;
        transDataParams.dstRepStride = rowNum;
        transDataParams.srcRepStride = 1;
        for (uint32_t rowLoopIdx = 0; rowLoopIdx < rowNum / TRANS_ALIGN; rowLoopIdx++) {
            for (uint32_t i = 0; i < TRANS_ALIGN; i++) {
                srcList[i] = static_cast<uint64_t>(
                    xLocal[rowLoopIdx * TRANS_ALIGN * colNum + i * colNum].GetPhyAddr());
                dstList[i] = static_cast<uint64_t>(
                    xLocalTrans[rowLoopIdx * TRANS_ALIGN + i * rowNum].GetPhyAddr());
            }
            TransDataTo5HD<T>(dstList, srcList, transDataParams);
        }
    }
}

template <typename T>
template <typename U>
__aicore__ inline void AdaptiveAvgPool3dSplitW<T>::DoTransposeB32(
    LocalTensor<U> xLocalTrans, LocalTensor<U> xLocal, uint32_t rowNum, uint32_t colNum)
{
    uint64_t dstList[TRANS_ALIGN];
    uint64_t srcList[TRANS_ALIGN];

    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;
    uint64_t transPoseAlign = ubBlockSize_ / sizeof(U);

    if (colNum == transPoseAlign) {
        transDataParams.repeatTimes = rowNum / TRANS_ALIGN;
        transDataParams.dstRepStride = TRANS_ALIGN * sizeof(int32_t) / ubBlockSize_;
        transDataParams.srcRepStride = TRANS_ALIGN;

        for (uint32_t i = 0; i < TRANS_ALIGN; i++) {
            srcList[i] = static_cast<uint64_t>(xLocal[i * transPoseAlign].GetPhyAddr());
        }
        for (uint32_t i = 0; i < TRANS_B32_LEN; i++) {
            dstList[i * 2] = static_cast<uint64_t>(xLocalTrans[i * rowNum].GetPhyAddr());
            dstList[i * 2 + 1] = static_cast<uint64_t>(xLocalTrans[i * rowNum + transPoseAlign].GetPhyAddr());
        }
        if (transDataParams.repeatTimes == 1) {
            transDataParams.srcRepStride = 0;
            transDataParams.dstRepStride = 0;
        }
        TransDataTo5HD<U>(dstList, srcList, transDataParams);
    } else {
        transDataParams.repeatTimes = colNum / transPoseAlign;
        transDataParams.dstRepStride = rowNum;
        transDataParams.srcRepStride = 1;
        for (uint32_t rowLoopIdx = 0; rowLoopIdx < rowNum / TRANS_ALIGN; rowLoopIdx++) {
            for (uint32_t i = 0; i < TRANS_ALIGN; i++) {
                srcList[i] = static_cast<uint64_t>(
                    xLocal[rowLoopIdx * TRANS_ALIGN * colNum + i * colNum].GetPhyAddr());
            }
            for (uint32_t i = 0; i < TRANS_B32_LEN; i++) {
                dstList[i * 2] = static_cast<uint64_t>(
                    xLocalTrans[rowLoopIdx * TRANS_ALIGN + i * rowNum].GetPhyAddr());
                dstList[i * 2 + 1] = static_cast<uint64_t>(
                    xLocalTrans[rowLoopIdx * TRANS_ALIGN + i * rowNum + transPoseAlign].GetPhyAddr());
            }
            TransDataTo5HD<U>(dstList, srcList, transDataParams);
        }
    }
}

} // namespace AdaptivePool3d
#endif // ADAPTIVE_AVG_POOL3D_SPLIT_W_REGBASE_H_
