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
 * \file adaptive_avg_pool3d_multi_w_regbase.h
 * \brief Regbase implementation of adaptive_avg_pool3d multi_w template using MicroAPI.
 *        Data format: NCDHW with transpose to NDHWC for computation.
 *        Data flow: NCDHW -> CopyIn -> Transpose(NDHWC) -> Compute -> Transpose(NCDHW) -> CopyOut
 */

#ifndef ADAPTIVE_AVG_POOL3D_MULTI_W_REGBASE_H_
#define ADAPTIVE_AVG_POOL3D_MULTI_W_REGBASE_H_

#include "adaptive_avg_pool3d_parall_pool.h"

namespace AdaptivePool3d {

template <typename T, typename ID_T>
class AdaptiveAvgPool3dMultiWRegbase {
public:
    __aicore__ inline AdaptiveAvgPool3dMultiWRegbase(
        const AdaptivePool3DTiling::AdaptivePool3dParaKernelTilingData& tilingData, TPipe& pipe)
        : tilingData_(tilingData), pipe_(pipe){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y);
    __aicore__ inline void CalInputBlockPara(int64_t curBlockIdx, BlockSplitParam& blockPara);
    __aicore__ inline void CopyInput(
        uint32_t ncNum, uint32_t diDataLen, uint32_t hiDataLen, uint32_t wiDataLen, int64_t xOffset);
    __aicore__ inline void TransposeB16(
        LocalTensor<T> xLocalTrans, LocalTensor<T> xLocal, uint32_t rowNum, uint32_t colNum);
    template <typename U>
    __aicore__ inline void TransposeB32(
        LocalTensor<U> xLocalTrans, LocalTensor<U> xLocal, uint32_t rowNum, uint32_t colNum);
    __aicore__ inline void TransInput(uint32_t diDataLen, uint32_t hiDataLen, uint32_t wiDataLen);
    __aicore__ inline void CalKernelSize(
        int64_t kernelIdx, int32_t kernelNum, int64_t dimIn, int64_t dimOut, LocalTensor<int32_t> startIdxLocal,
        LocalTensor<int32_t> kernelSizeLocal);
    __aicore__ inline void ReduceMeanMultiWindow(
        uint32_t diDataLen, uint32_t hiDataLen, uint32_t wiDataLen,
        int64_t kerDStartIdx, int64_t kerHStartIdx,
        int64_t doIdx, uint32_t doNum, int64_t hoIdx, uint32_t hoNum,
        int64_t woIdx, uint32_t woNum);
    __aicore__ inline void CalAvg(int64_t doNum, int64_t hoNum, int64_t woNum);
    __aicore__ inline void TransOut(int64_t doNum, int64_t hoNum, int64_t woNum);
    __aicore__ inline void CopyOut(int64_t ncNum, int64_t doNum, int64_t hoNum, int64_t woNum, int64_t yGmOffset);
    __aicore__ inline void Process();

protected:
    TPipe pipe_;
    TQue<QuePosition::VECIN, 1> inputQue;
    TQue<QuePosition::VECOUT, 1> avgQue;
    TQue<QuePosition::VECOUT, 1> avgTransQue;
    TBuf<TPosition::VECCALC> startIdxBuf;
    TBuf<TPosition::VECCALC> dKerSizeBuf;
    TBuf<TPosition::VECCALC> hKerSizeBuf;
    TBuf<TPosition::VECCALC> wKerSizeBuf;
    GlobalTensor<T> xGm, yGm;

    int64_t inDHW_ = 1;
    int64_t inHW_ = 1;
    int64_t outDHW_ = 1;
    int64_t outHW_ = 1;
    int64_t startBlockIdx_ = 0;
    int64_t endBlockIdx_ = 0;

    uint32_t vlNum_;
    uint32_t ubBlockSize_;
    uint32_t ubAlignNum_;
    BlockSplitParam blockPara_;
    const AdaptivePool3DTiling::AdaptivePool3dParaKernelTilingData tilingData_;
    using IndexRegType = typename std::conditional<
        IsSameType<ID_T, int64_t>::value,
        typename AscendC::MicroAPI::RegTensor<int64_t, AscendC::MicroAPI::RegTraitNumTwo>,
        typename AscendC::MicroAPI::RegTensor<int32_t>>::type;
};

template <typename T, typename ID_T>
__aicore__ inline void AdaptiveAvgPool3dMultiWRegbase<T, ID_T>::Init(GM_ADDR x, GM_ADDR y)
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

    int64_t curHandleBlockNum = tilingData_.blockFactor;
    if (GetBlockIdx() == tilingData_.useCoreNum - 1) {
        curHandleBlockNum = tilingData_.blockTail;
    }
    startBlockIdx_ = GetBlockIdx() * tilingData_.blockFactor;
    endBlockIdx_ = startBlockIdx_ + curHandleBlockNum;

    xGm.SetGlobalBuffer((__gm__ T*)x);
    yGm.SetGlobalBuffer((__gm__ T*)y);

    auto startBufSize = ops::CeilAlign(tilingData_.maxDimOut * sizeof(int32_t), static_cast<uint64_t>(ubBlockSize_));
    auto dBufSize = ops::CeilAlign(tilingData_.doFactor * sizeof(int32_t), static_cast<uint64_t>(ubBlockSize_));
    auto hBufSize = ops::CeilAlign(tilingData_.hoFactor * sizeof(int32_t), static_cast<uint64_t>(ubBlockSize_));
    auto wBufSize = ops::CeilAlign(tilingData_.woFactor * sizeof(int32_t), static_cast<uint64_t>(ubBlockSize_));

    pipe_.InitBuffer(startIdxBuf, startBufSize);
    pipe_.InitBuffer(dKerSizeBuf, dBufSize);
    pipe_.InitBuffer(hKerSizeBuf, hBufSize);
    pipe_.InitBuffer(wKerSizeBuf, wBufSize);

    pipe_.InitBuffer(inputQue, 1, tilingData_.maxInputSize * sizeof(T));
    pipe_.InitBuffer(avgQue, 1, tilingData_.maxInputSize * sizeof(float));
    pipe_.InitBuffer(avgTransQue, 1, tilingData_.maxInputSize * sizeof(float));
}

template <typename T, typename ID_T>
__aicore__ inline void AdaptiveAvgPool3dMultiWRegbase<T, ID_T>::CalInputBlockPara(
    int64_t curBlockIdx, BlockSplitParam& blockPara)
{
    int64_t dhwOuter = tilingData_.doOuter * tilingData_.hoOuter * tilingData_.woOuter;
    int64_t hwOuter = tilingData_.hoOuter * tilingData_.woOuter;

    blockPara.ncIdx = curBlockIdx / dhwOuter;
    blockPara.ncNum = (blockPara.ncIdx == (tilingData_.ncOuter - 1)) ? tilingData_.ncTail : tilingData_.ncFactor;
    int64_t blockIdxOnNc = curBlockIdx % dhwOuter;
    blockPara.doIdx = blockIdxOnNc / hwOuter;
    blockPara.doNum = (blockPara.doIdx == (tilingData_.doOuter - 1)) ? tilingData_.doTail : tilingData_.doFactor;

    int64_t blockIdxOnD = blockIdxOnNc % hwOuter;
    blockPara.hoIdx = blockIdxOnD / tilingData_.woOuter;
    blockPara.hoNum = (blockPara.hoIdx == (tilingData_.hoOuter - 1)) ? tilingData_.hoTail : tilingData_.hoFactor;

    int64_t blockIdxOnDH = blockIdxOnD % tilingData_.woOuter;
    blockPara.woIdx = blockIdxOnDH % tilingData_.woOuter;
    blockPara.woNum = (blockPara.woIdx == (tilingData_.woOuter - 1)) ? tilingData_.woTail : tilingData_.woFactor;

    blockPara.kerDStartIdx = ((blockPara.doIdx * tilingData_.doFactor) * tilingData_.dIn) / tilingData_.dOut;
    blockPara.kerHStartIdx = ((blockPara.hoIdx * tilingData_.hoFactor) * tilingData_.hIn) / tilingData_.hOut;
    blockPara.kerWStartIdx = ((blockPara.woIdx * tilingData_.woFactor) * tilingData_.wIn) / tilingData_.wOut;
    int32_t kerDEndIdx =
        Ceil((blockPara.doIdx * tilingData_.doFactor + blockPara.doNum) * tilingData_.dIn, tilingData_.dOut);
    int32_t kerHEndIdx =
        Ceil((blockPara.hoIdx * tilingData_.hoFactor + blockPara.hoNum) * tilingData_.hIn, tilingData_.hOut);
    int32_t kerWEndIdx =
        Ceil((blockPara.woIdx * tilingData_.woFactor + blockPara.woNum) * tilingData_.wIn, tilingData_.wOut);

    blockPara.diDataLen = kerDEndIdx - blockPara.kerDStartIdx;
    blockPara.hiDataLen = kerHEndIdx - blockPara.kerHStartIdx;
    blockPara.wiDataLen = kerWEndIdx - blockPara.kerWStartIdx;
    blockPara.xOffset = blockPara.ncIdx * tilingData_.ncFactor * inDHW_ + blockPara.kerDStartIdx * inHW_ +
                        blockPara.kerHStartIdx * tilingData_.wIn + blockPara.kerWStartIdx;
}

template <typename T, typename ID_T>
__aicore__ inline void AdaptiveAvgPool3dMultiWRegbase<T, ID_T>::CopyInput(
    uint32_t ncNum, uint32_t diDataLen, uint32_t hiDataLen, uint32_t wiDataLen, int64_t xOffset)
{
    LocalTensor<T> xLocal = inputQue.AllocTensor<T>();

    uint32_t wiDataAlign = ops::CeilAlign(wiDataLen, ubAlignNum_);
    DataCopyExtParams paramsIn = {
        static_cast<uint16_t>(hiDataLen), static_cast<uint32_t>(wiDataLen * sizeof(T)),
        static_cast<uint32_t>((tilingData_.wIn - wiDataLen) * sizeof(T)), static_cast<uint32_t>(0),
        static_cast<uint32_t>(0)};
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};

    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = diDataLen;
    loopModeParams.loop2Size = ncNum;
    loopModeParams.loop1SrcStride = inHW_ * sizeof(T);
    loopModeParams.loop2SrcStride = inDHW_ * sizeof(T);
    loopModeParams.loop1DstStride = hiDataLen * wiDataAlign * sizeof(T);
    loopModeParams.loop2DstStride = diDataLen * hiDataLen * wiDataAlign * sizeof(T);

    SetLoopModePara(loopModeParams, DataCopyMVType::OUT_TO_UB);
    DataCopyPad(xLocal, xGm[xOffset], paramsIn, padParams);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    inputQue.EnQue(xLocal);
}

template <typename T, typename ID_T>
__aicore__ inline void AdaptiveAvgPool3dMultiWRegbase<T, ID_T>::TransposeB16(
    LocalTensor<T> xLocalTrans, LocalTensor<T> xLocal, uint32_t rowNum, uint32_t colNum)
{
    uint64_t dstList[TRANS_ADDR_LEN];
    uint64_t srcList[TRANS_ADDR_LEN];

    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;

    uint64_t transPoseAlign = ubAlignNum_;
    if (colNum == transPoseAlign) {
        transDataParams.repeatTimes = rowNum / TRANS_ADDR_LEN;
        transDataParams.dstRepStride = TRANS_ADDR_LEN * sizeof(T) / ubBlockSize_;
        transDataParams.srcRepStride = TRANS_ADDR_LEN;
        for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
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
        for (int32_t rowLoopIdx = 0; rowLoopIdx < rowNum / TRANS_ADDR_LEN; rowLoopIdx++) {
            for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
                srcList[i] =
                    static_cast<uint64_t>(xLocal[rowLoopIdx * TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
                dstList[i] = static_cast<uint64_t>(xLocalTrans[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
            }
            TransDataTo5HD<T>(dstList, srcList, transDataParams);
        }
    }
}

template <typename T, typename ID_T>
template <typename U>
__aicore__ inline void AdaptiveAvgPool3dMultiWRegbase<T, ID_T>::TransposeB32(
    LocalTensor<U> xLocalTrans, LocalTensor<U> xLocal, uint32_t rowNum, uint32_t colNum)
{
    uint64_t dstList[TRANS_ADDR_LEN];
    uint64_t srcList[TRANS_ADDR_LEN];

    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;
    uint64_t transPoseAlign = ubBlockSize_ / sizeof(U);
    if (colNum == transPoseAlign) {
        transDataParams.repeatTimes = rowNum / TRANS_ADDR_LEN;
        transDataParams.dstRepStride = TRANS_ADDR_LEN * sizeof(int32_t) / ubBlockSize_;
        transDataParams.srcRepStride = TRANS_ADDR_LEN;

        for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
            srcList[i] = static_cast<uint64_t>(xLocal[i * transPoseAlign].GetPhyAddr());
        }
        for (int32_t i = 0; i < TRANS_LEN_B32; i++) {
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
        for (int32_t rowLoopIdx = 0; rowLoopIdx < rowNum / TRANS_ADDR_LEN; rowLoopIdx++) {
            for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
                srcList[i] =
                    static_cast<uint64_t>(xLocal[rowLoopIdx * TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
            }
            for (int32_t i = 0; i < TRANS_LEN_B32; i++) {
                dstList[i * 2] =
                    static_cast<uint64_t>(xLocalTrans[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
                dstList[i * 2 + 1] = static_cast<uint64_t>(
                    xLocalTrans[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum + transPoseAlign].GetPhyAddr());
            }
            TransDataTo5HD<U>(dstList, srcList, transDataParams);
        }
    }
}

template <typename T, typename ID_T>
__aicore__ inline void AdaptiveAvgPool3dMultiWRegbase<T, ID_T>::TransInput(
    uint32_t diDataLen, uint32_t hiDataLen, uint32_t wiDataLen)
{
    uint32_t wiDataAlign = ops::CeilAlign(wiDataLen, ubAlignNum_);
    LocalTensor<T> xLocal = inputQue.DeQue<T>();
    LocalTensor<T> xLocalTransVL = avgQue.AllocTensor<T>();
    if constexpr (IsSameType<T, float>::value) {
        TransposeB32<T>(xLocalTransVL, xLocal, vlNum_, diDataLen * hiDataLen * wiDataAlign);
    } else {
        TransposeB16(xLocalTransVL, xLocal, vlNum_, diDataLen * hiDataLen * wiDataAlign);
    }
    inputQue.FreeTensor(xLocal);
    avgQue.EnQue(xLocalTransVL);
}

template <typename T, typename ID_T>
__aicore__ inline void AdaptiveAvgPool3dMultiWRegbase<T, ID_T>::CalKernelSize(
    int64_t kernelIdx, int32_t kernelNum, int64_t dimIn, int64_t dimOut, LocalTensor<int32_t> startIdxLocal,
    LocalTensor<int32_t> kernelSizeLocal)
{
    __ubuf__ int32_t* startIdxAddr = (__ubuf__ int32_t*)startIdxLocal.GetPhyAddr();
    __ubuf__ int32_t* kernelSizeAddr = (__ubuf__ int32_t*)kernelSizeLocal.GetPhyAddr();

    uint32_t dataLen = kernelNum;
    uint16_t vfLen = platform::GetVRegSize() / sizeof(int32_t);
    uint16_t loopSize = ops::CeilDiv(static_cast<uint16_t>(kernelNum), vfLen);
    __VEC_SCOPE__
    {
        IndexRegType startIdxReg;
        IndexRegType endIdxReg;
        IndexRegType kerSizeReg;
        IndexRegType dupReg;
        IndexRegType gblStIdxReg;
        MicroAPI::RegTensor<int32_t> startDstReg;
        MicroAPI::RegTensor<int32_t> kSizeDstReg;
        MicroAPI::MaskReg calMask;

        ID_T globalStartIdx = kernelIdx * dimIn / dimOut;
        MicroAPI::Duplicate(dupReg, static_cast<ID_T>(dimOut));
        MicroAPI::Duplicate(gblStIdxReg, globalStartIdx);
        for (uint16_t i = 0; i < loopSize; i++) {
            if constexpr (IsSameType<ID_T, int64_t>::value) {
                calMask = MicroAPI::UpdateMask<ID_T, MicroAPI::RegTraitNumTwo>(dataLen);
            } else {
                calMask = MicroAPI::UpdateMask<ID_T>(dataLen);
            }
            auto startIdx = kernelIdx + i * vfLen;
            MicroAPI::Arange(startIdxReg, startIdx);
            MicroAPI::Adds(endIdxReg, startIdxReg, static_cast<ID_T>(1), calMask);
            MicroAPI::Muls(startIdxReg, startIdxReg, static_cast<ID_T>(dimIn), calMask);
            MicroAPI::Muls(endIdxReg, endIdxReg, static_cast<ID_T>(dimIn), calMask);
            MicroAPI::Adds(endIdxReg, endIdxReg, static_cast<ID_T>(dimOut - 1), calMask);

            MicroAPI::Div(startIdxReg, startIdxReg, dupReg, calMask);
            MicroAPI::Div(endIdxReg, endIdxReg, dupReg, calMask);
            MicroAPI::Sub(kerSizeReg, endIdxReg, startIdxReg, calMask);
            MicroAPI::Sub(startIdxReg, startIdxReg, gblStIdxReg, calMask);

            if constexpr (IsSameType<ID_T, int64_t>::value) {
                startDstReg = (AscendC::MicroAPI::RegTensor<int32_t>&)startIdxReg.reg[0];
                kSizeDstReg = (AscendC::MicroAPI::RegTensor<int32_t>&)kerSizeReg.reg[0];
                MicroAPI::DataCopy(startIdxAddr + i * vfLen, startDstReg, calMask);
                MicroAPI::DataCopy(kernelSizeAddr + i * vfLen, kSizeDstReg, calMask);
            } else {
                MicroAPI::DataCopy(startIdxAddr + i * vfLen, startIdxReg, calMask);
                MicroAPI::DataCopy(kernelSizeAddr + i * vfLen, kerSizeReg, calMask);
            }
        }
    }
}

template <typename T, typename ID_T>
__aicore__ inline void AdaptiveAvgPool3dMultiWRegbase<T, ID_T>::ReduceMeanMultiWindow(
    uint32_t diDataLen, uint32_t hiDataLen, uint32_t wiDataLen,
    int64_t kerDStartIdx, int64_t kerHStartIdx,
    int64_t doIdx, uint32_t doNum, int64_t hoIdx, uint32_t hoNum,
    int64_t woIdx, uint32_t woNum)
{
    LocalTensor<T> xTransLocal = avgQue.DeQue<T>();
    LocalTensor<float> sumLocal = avgTransQue.AllocTensor<float>();

    uint32_t wiDataAlign = ops::CeilAlign(wiDataLen, ubAlignNum_);
    uint32_t woNumAlign = ops::CeilAlign(woNum, static_cast<uint32_t>(ubAlignNum_));
    int64_t vfLenFp32 = platform::GetVRegSize() / sizeof(float);

    // Compute kernel sizes for all three dimensions
    LocalTensor<int32_t> wStartIdxLocal = startIdxBuf.Get<int32_t>();
    LocalTensor<int32_t> dKerSizeLocal = dKerSizeBuf.Get<int32_t>();
    LocalTensor<int32_t> hKerSizeLocal = hKerSizeBuf.Get<int32_t>();
    LocalTensor<int32_t> wKerSizeLocal = wKerSizeBuf.Get<int32_t>();

    // Compute D kernel sizes (startIdx written to wStartIdxLocal temporarily, overwritten later)
    int64_t kerDStartIdxGlobal = doIdx * tilingData_.doFactor;
    CalKernelSize(kerDStartIdxGlobal, doNum, tilingData_.dIn, tilingData_.dOut, wStartIdxLocal, dKerSizeLocal);

    // Compute H kernel sizes
    int64_t kerHStartIdxGlobal = hoIdx * tilingData_.hoFactor;
    CalKernelSize(kerHStartIdxGlobal, hoNum, tilingData_.hIn, tilingData_.hOut, wStartIdxLocal, hKerSizeLocal);

    // Compute W kernel start indices and sizes
    int64_t kerWStartIdxGlobal = woIdx * tilingData_.woFactor;
    CalKernelSize(kerWStartIdxGlobal, woNum, tilingData_.wIn, tilingData_.wOut, wStartIdxLocal, wKerSizeLocal);

    // V->S sync to read kernel data as scalars
    event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIdVToS);
    WaitFlag<HardEvent::V_S>(eventIdVToS);

    __ubuf__ T* inputAddr = (__ubuf__ T*)xTransLocal.GetPhyAddr();
    __ubuf__ float* sumAddr = (__ubuf__ float*)sumLocal.GetPhyAddr();
    __ubuf__ int32_t* wStartIdxAddr = (__ubuf__ int32_t*)wStartIdxLocal.GetPhyAddr();
    __ubuf__ int32_t* wKerSizeAddr = (__ubuf__ int32_t*)wKerSizeLocal.GetPhyAddr();

    uint32_t totalSumElements = doNum * hoNum * woNumAlign;
    int64_t dIn = tilingData_.dIn;
    int64_t dOut = tilingData_.dOut;
    int64_t hIn = tilingData_.hIn;
    int64_t hOut = tilingData_.hOut;

    // Zero sum buffer
    {
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<float> zeroReg;
            MicroAPI::MaskReg calMask = MicroAPI::CreateMask<int32_t>();
            MicroAPI::Duplicate(zeroReg, 0.0f);
            for (uint16_t i = 0; i < static_cast<uint16_t>(totalSumElements); i++) {
                MicroAPI::DataCopy(sumAddr + i * vlNum_, zeroReg, calMask);
                if constexpr (!IsSameType<T, float>::value) {
                    MicroAPI::DataCopy(sumAddr + i * vlNum_ + vfLenFp32, zeroReg, calMask);
                }
            }
        }
    }

    // ReduceSum: multi-window accumulation following multi_w pattern
    for (int32_t doOut = 0; doOut < static_cast<int32_t>(doNum); doOut++) {
        int64_t doGlobal = kerDStartIdxGlobal + doOut;
        int64_t dstart = (doGlobal * dIn) / dOut - kerDStartIdx;
        int64_t dend = ((doGlobal + 1) * dIn + dOut - 1) / dOut - kerDStartIdx;

        for (int32_t hoOut = 0; hoOut < static_cast<int32_t>(hoNum); hoOut++) {
            int64_t hoGlobal = kerHStartIdxGlobal + hoOut;
            int64_t hstart = (hoGlobal * hIn) / hOut - kerHStartIdx;
            int64_t hend = ((hoGlobal + 1) * hIn + hOut - 1) / hOut - kerHStartIdx;

            __VEC_SCOPE__
            {
                MicroAPI::RegTensor<float> inputReg;
                MicroAPI::RegTensor<float> sumReg;
                MicroAPI::MaskReg calMask = MicroAPI::CreateMask<int32_t>();

                for (uint16_t d = static_cast<uint16_t>(dstart); d < static_cast<uint16_t>(dend); d++) {
                    for (uint16_t h = static_cast<uint16_t>(hstart); h < static_cast<uint16_t>(hend); h++) {
                        auto inputRowAddr = inputAddr +
                            (static_cast<int64_t>(d) * static_cast<int64_t>(hiDataLen) * wiDataAlign +
                             static_cast<int64_t>(h) * static_cast<int64_t>(wiDataAlign)) * vlNum_;

                        for (uint16_t woOut = 0; woOut < static_cast<uint16_t>(woNum); woOut++) {
                            int32_t wstart = wStartIdxAddr[woOut];
                            int32_t wsize = wKerSizeAddr[woOut];
                            auto sumOff = (static_cast<int64_t>(doOut) * hoNum * woNumAlign +
                                           static_cast<int64_t>(hoOut) * woNumAlign + woOut) * vlNum_;

                            MicroAPI::DataCopy(sumReg, sumAddr + sumOff);
                            for (uint16_t w = static_cast<uint16_t>(wstart); w < static_cast<uint16_t>(wstart + wsize); w++) {
                                ops::LoadOneTensorForDtypeT<T>(inputRowAddr, inputReg, calMask,
                                    static_cast<uint32_t>(w * vlNum_));
                                MicroAPI::Add(sumReg, sumReg, inputReg, calMask);
                            }
                            MicroAPI::DataCopy(sumAddr + sumOff, sumReg, calMask);

                            if constexpr (!IsSameType<T, float>::value) {
                                MicroAPI::DataCopy(sumReg, sumAddr + sumOff + vfLenFp32);
                                for (uint16_t w = static_cast<uint16_t>(wstart); w < static_cast<uint16_t>(wstart + wsize); w++) {
                                    ops::LoadOneTensorForDtypeT<T>(inputRowAddr, inputReg, calMask,
                                        static_cast<uint32_t>(w * vlNum_ + vfLenFp32));
                                    MicroAPI::Add(sumReg, sumReg, inputReg, calMask);
                                }
                                MicroAPI::DataCopy(sumAddr + sumOff + vfLenFp32, sumReg, calMask);
                            }
                        }
                    }
                }
            }
        }
    }

    avgQue.EnQue(xTransLocal);
    avgTransQue.EnQue(sumLocal);
}

template <typename T, typename ID_T>
__aicore__ inline void AdaptiveAvgPool3dMultiWRegbase<T, ID_T>::CalAvg(int64_t doNum, int64_t hoNum, int64_t woNum)
{
    LocalTensor<float> sumLocal = avgTransQue.DeQue<float>();
    LocalTensor<int32_t> dKerSizeLocal = dKerSizeBuf.Get<int32_t>();
    LocalTensor<int32_t> hKerSizeLocal = hKerSizeBuf.Get<int32_t>();
    LocalTensor<int32_t> wKerSizeLocal = wKerSizeBuf.Get<int32_t>();

    __ubuf__ float* sumAddr = (__ubuf__ float*)sumLocal.GetPhyAddr();
    __ubuf__ int32_t* dKerSizeAddr = (__ubuf__ int32_t*)dKerSizeLocal.GetPhyAddr();
    __ubuf__ int32_t* hKerSizeAddr = (__ubuf__ int32_t*)hKerSizeLocal.GetPhyAddr();
    __ubuf__ int32_t* wKerSizeAddr = (__ubuf__ int32_t*)wKerSizeLocal.GetPhyAddr();

    uint32_t woNumAlign = ops::CeilAlign(woNum, static_cast<int64_t>(ubAlignNum_));
    uint16_t vfLenFp32 = platform::GetVRegSize() / sizeof(float);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::RegTensor<float> avgReg;
        MicroAPI::RegTensor<float> cntReg;
        MicroAPI::RegTensor<int32_t> cntRegInt;
        MicroAPI::MaskReg calMask = MicroAPI::CreateMask<int32_t>();

        for (uint16_t dIdx = 0; dIdx < static_cast<uint16_t>(doNum); dIdx++) {
            int32_t dSize = dKerSizeAddr[dIdx];
            auto dOfset = dIdx * hoNum * woNumAlign;
            for (uint16_t hIdx = 0; hIdx < static_cast<uint16_t>(hoNum); hIdx++) {
                int32_t hSize = hKerSizeAddr[hIdx];
                auto hOfset = hIdx * woNumAlign;
                for (uint16_t wIdx = 0; wIdx < static_cast<uint16_t>(woNum); wIdx++) {
                    int32_t wSize = wKerSizeAddr[wIdx];
                    auto srcOfset = sumAddr + (dOfset + hOfset + wIdx) * vlNum_;
                    int32_t kerSize = dSize * hSize * wSize;
                    MicroAPI::Duplicate(cntRegInt, kerSize);
                    MicroAPI::Cast<float, int32_t, castTraitI32Fp32>(cntReg, cntRegInt, calMask);
                    MicroAPI::DataCopy(sumReg, srcOfset);
                    MicroAPI::Div(avgReg, sumReg, cntReg, calMask);
                    MicroAPI::DataCopy(srcOfset, avgReg, calMask);
                    if constexpr (!IsSameType<T, float>::value) {
                        srcOfset += vfLenFp32;
                        MicroAPI::DataCopy(sumReg, srcOfset);
                        MicroAPI::Div(avgReg, sumReg, cntReg, calMask);
                        MicroAPI::DataCopy(srcOfset, avgReg, calMask);
                    }
                }
            }
        }
    }
    avgTransQue.EnQue(sumLocal);
}

template <typename T, typename ID_T>
__aicore__ inline void AdaptiveAvgPool3dMultiWRegbase<T, ID_T>::TransOut(int64_t doNum, int64_t hoNum, int64_t woNum)
{
    int64_t woNumAlign = ops::CeilAlign(woNum, static_cast<int64_t>(ubAlignNum_));
    int64_t rowNum = doNum * hoNum * woNumAlign;

    LocalTensor<float> dTransLocal = avgTransQue.DeQue<float>();
    LocalTensor<float> avgOutLocal = avgQue.DeQue<float>();

    auto rowNumAlign = ops::CeilAlign(static_cast<uint64_t>(rowNum), TRANS_ADDR_LEN);
    TransposeB32<float>(avgOutLocal, dTransLocal, rowNumAlign, vlNum_);
    avgTransQue.FreeTensor(dTransLocal);
    avgQue.EnQue(avgOutLocal);
}

template <typename T, typename ID_T>
__aicore__ inline void AdaptiveAvgPool3dMultiWRegbase<T, ID_T>::CopyOut(
    int64_t ncNum, int64_t doNum, int64_t hoNum, int64_t woNum, int64_t yGmOffset)
{
    uint32_t woNumAlign = ops::CeilAlign(woNum, static_cast<int64_t>(ubAlignNum_));
    LocalTensor<float> avgOutLocal = avgQue.DeQue<float>();

    DataCopyExtParams valueParams;
    valueParams.blockCount = hoNum;
    valueParams.blockLen = woNum * sizeof(T);
    valueParams.srcStride = 0;
    valueParams.dstStride = (tilingData_.wOut - woNum) * sizeof(T);

    auto dhwInStride = ops::CeilAlign(static_cast<uint64_t>(doNum * hoNum * woNumAlign), TRANS_ADDR_LEN);
    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = doNum;
    loopModeParams.loop2Size = ncNum;
    loopModeParams.loop1SrcStride = hoNum * woNumAlign * sizeof(T);
    loopModeParams.loop2SrcStride = dhwInStride * sizeof(T);
    loopModeParams.loop1DstStride = outHW_ * sizeof(T);
    loopModeParams.loop2DstStride = outDHW_ * sizeof(T);
    SetLoopModePara(loopModeParams, DataCopyMVType::UB_TO_OUT);

    if constexpr (IsSameType<T, float>::value) {
        DataCopyPad(yGm[yGmOffset], avgOutLocal, valueParams);
    } else {
        LocalTensor<T> castOutLocal = avgTransQue.AllocTensor<T>();
        if constexpr (IsSameType<T, half>::value) {
            Cast(castOutLocal, avgOutLocal, RoundMode::CAST_NONE, ncNum * dhwInStride);
        } else {
            Cast(castOutLocal, avgOutLocal, RoundMode::CAST_RINT, ncNum * dhwInStride);
        }
        avgTransQue.EnQue(castOutLocal);
        castOutLocal = avgTransQue.DeQue<T>();
        DataCopyPad(yGm[yGmOffset], castOutLocal, valueParams);
        avgTransQue.FreeTensor(castOutLocal);
    }
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);

    avgQue.FreeTensor(avgOutLocal);
}

template <typename T, typename ID_T>
__aicore__ inline void AdaptiveAvgPool3dMultiWRegbase<T, ID_T>::Process()
{
    if (GetBlockIdx() >= tilingData_.useCoreNum) {
        return;
    }
    if (startBlockIdx_ >= endBlockIdx_) {
        return;
    }
    CalInputBlockPara(startBlockIdx_, blockPara_);
    CopyInput(blockPara_.ncNum, blockPara_.diDataLen, blockPara_.hiDataLen,
              blockPara_.wiDataLen, blockPara_.xOffset);
    for (auto curIdx = startBlockIdx_; curIdx < endBlockIdx_ - 1; curIdx++) {
        auto ncIdx = blockPara_.ncIdx;
        auto doIdx = blockPara_.doIdx;
        auto hoIdx = blockPara_.hoIdx;
        auto woIdx = blockPara_.woIdx;
        auto ncNum = blockPara_.ncNum;
        auto doNum = blockPara_.doNum;
        auto hoNum = blockPara_.hoNum;
        auto woNum = blockPara_.woNum;

        auto kerDStartIdx = blockPara_.kerDStartIdx;
        auto kerHStartIdx = blockPara_.kerHStartIdx;

        auto diDataLen = blockPara_.diDataLen;
        auto hiDataLen = blockPara_.hiDataLen;
        auto wiDataLen = blockPara_.wiDataLen;

        TransInput(diDataLen, hiDataLen, wiDataLen);

        CalInputBlockPara(curIdx + 1, blockPara_);
        CopyInput(blockPara_.ncNum, blockPara_.diDataLen, blockPara_.hiDataLen,
                  blockPara_.wiDataLen, blockPara_.xOffset);

        ReduceMeanMultiWindow(diDataLen, hiDataLen, wiDataLen,
                              kerDStartIdx, kerHStartIdx,
                              doIdx, doNum, hoIdx, hoNum, woIdx, woNum);

        int64_t yOffset = ncIdx * tilingData_.ncFactor * outDHW_ + doIdx * tilingData_.doFactor * outHW_ +
                          hoIdx * tilingData_.hoFactor * tilingData_.wOut + woIdx * tilingData_.woFactor;

        CalAvg(doNum, hoNum, woNum);
        TransOut(doNum, hoNum, woNum);
        CopyOut(ncNum, doNum, hoNum, woNum, yOffset);
    }
    TransInput(blockPara_.diDataLen, blockPara_.hiDataLen, blockPara_.wiDataLen);
    ReduceMeanMultiWindow(blockPara_.diDataLen, blockPara_.hiDataLen, blockPara_.wiDataLen,
                          blockPara_.kerDStartIdx, blockPara_.kerHStartIdx,
                          blockPara_.doIdx, blockPara_.doNum, blockPara_.hoIdx, blockPara_.hoNum,
                          blockPara_.woIdx, blockPara_.woNum);
    int64_t yOffset = blockPara_.ncIdx * tilingData_.ncFactor * outDHW_ +
                      blockPara_.doIdx * tilingData_.doFactor * outHW_ +
                      blockPara_.hoIdx * tilingData_.hoFactor * tilingData_.wOut +
                      blockPara_.woIdx * tilingData_.woFactor;
    CalAvg(blockPara_.doNum, blockPara_.hoNum, blockPara_.woNum);
    TransOut(blockPara_.doNum, blockPara_.hoNum, blockPara_.woNum);
    CopyOut(blockPara_.ncNum, blockPara_.doNum, blockPara_.hoNum, blockPara_.woNum, yOffset);
}
} // namespace AdaptivePool3d
#endif // ADAPTIVE_AVG_POOL3D_MULTI_W_REGBASE_H_
