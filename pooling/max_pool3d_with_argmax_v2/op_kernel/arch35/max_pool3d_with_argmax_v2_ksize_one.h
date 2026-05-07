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
 * \file max_pool3d_with_argmax_v2_ksize_one.h
 * \brief
 */
#ifndef MAX_POOL3D_WITH_ARGMAX_V2_KSIZE_ONE_H_
#define MAX_POOL3D_WITH_ARGMAX_V2_KSIZE_ONE_H_

#include "max_pool3d_with_argmax_v2_base.h"
#include "max_pool3d_with_argmax_v2_tiling_struct.h"

namespace MaxPool3DWithArgmaxV2KsizeOneNameSpace {
using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;

template <typename T1, typename T2, const uint32_t IS_PAD = 0>
class MaxPool3DWithArgmaxV2KsizeOneKernel {
public:
    __aicore__ inline MaxPool3DWithArgmaxV2KsizeOneKernel(
        TPipe& pipeIn, const MaxPool3DWithArgmaxV2Tiling::MaxPool3DWithArgmaxV2KsizeOneTilingData& tilingData)
        : pipe_(pipeIn), tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR argmax);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t srcOffset, int64_t dataLen);
    __aicore__ inline void CopyOut(int64_t dstOffset, int64_t dataLen);
    __aicore__ inline void ComputeArgmax(int64_t dstOffset, int64_t dataLen, int64_t dIdx, int64_t hIdx, int64_t wIdx);
    __aicore__ inline void FillNegInf(int64_t dstOffset, int64_t dataLen);
    __aicore__ inline void FillZeroArgmax(int64_t dstOffset, int64_t dataLen);
    __aicore__ inline void ProcessPadRow(
        int64_t outOffset, int64_t wActual, int64_t dGlobal, int64_t hGlobal, int64_t wStart, int64_t ncGlobal);

    TPipe& pipe_;
    const MaxPool3DWithArgmaxV2Tiling::MaxPool3DWithArgmaxV2KsizeOneTilingData& tilingData_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> argmaxQue_;

    GlobalTensor<T1> xGm_;
    GlobalTensor<T1> yGm_;
    GlobalTensor<T2> argmaxGm_;

    uint32_t blockIdx_ = 0;
    constexpr static int32_t blockSize_ = platform::GetUbBlockSize();
    constexpr static uint16_t vlT2_ = platform::GetVRegSize() / sizeof(T2);
};

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void MaxPool3DWithArgmaxV2KsizeOneKernel<T1, T2, IS_PAD>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR argmax)
{
    blockIdx_ = GetBlockIdx();
    if (blockIdx_ >= tilingData_.usedCoreNum) {
        return;
    }
    xGm_.SetGlobalBuffer((__gm__ T1*)x);
    yGm_.SetGlobalBuffer((__gm__ T1*)y);
    argmaxGm_.SetGlobalBuffer((__gm__ T2*)argmax);

    pipe_.InitBuffer(inputQue_, BUFFER_NUM, tilingData_.inputBufferSize);
    pipe_.InitBuffer(outputQue_, BUFFER_NUM, tilingData_.inputBufferSize);
    pipe_.InitBuffer(argmaxQue_, BUFFER_NUM, tilingData_.argmaxBufferSize);
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void MaxPool3DWithArgmaxV2KsizeOneKernel<T1, T2, IS_PAD>::Process()
{
    if (blockIdx_ >= tilingData_.usedCoreNum) {
        return;
    }

    int64_t startIdx = 0;
    int64_t endIdx = 0;
    if (blockIdx_ < tilingData_.blockTail) {
        startIdx = blockIdx_ * (tilingData_.blockFactor + 1);
        endIdx = startIdx + tilingData_.blockFactor + 1;
    } else {
        startIdx = blockIdx_ * tilingData_.blockFactor + tilingData_.blockTail;
        endIdx = startIdx + tilingData_.blockFactor;
    }

    int64_t totalDHW = tilingData_.dOutput * tilingData_.hOutput * tilingData_.wOutput;
    int64_t totalHW = tilingData_.hOutput * tilingData_.wOutput;
    int64_t inputHW = tilingData_.hInput * tilingData_.wInput;
    int64_t inputDHW = tilingData_.dInput * inputHW;

    for (int64_t idx = startIdx; idx < endIdx; idx++) {
        // Decompose flat index into (nc, d, h, w) loop indices
        int64_t ncIdx = idx / (tilingData_.dOuter * tilingData_.hOuter * tilingData_.wOuter);
        int64_t tmpIdx = idx - ncIdx * tilingData_.dOuter * tilingData_.hOuter * tilingData_.wOuter;
        int64_t dIdx = tmpIdx / (tilingData_.hOuter * tilingData_.wOuter);
        int64_t hIdx = (tmpIdx - dIdx * tilingData_.hOuter * tilingData_.wOuter) / tilingData_.wOuter;
        int64_t wIdx = tmpIdx % tilingData_.wOuter;

        int64_t ncActual = (ncIdx == tilingData_.ncOuter - 1) ? tilingData_.ncTail : tilingData_.ncInner;
        int64_t dActual = (dIdx == tilingData_.dOuter - 1) ? tilingData_.dTail : tilingData_.dInner;
        int64_t hActual = (hIdx == tilingData_.hOuter - 1) ? tilingData_.hTail : tilingData_.hInner;
        int64_t wActual = (wIdx == tilingData_.wOuter - 1) ? tilingData_.wTail : tilingData_.wInner;

        int64_t dStart = dIdx * tilingData_.dInner;
        int64_t hStart = hIdx * tilingData_.hInner;
        int64_t wStart = wIdx * tilingData_.wInner;

        // Process each NC slice
        for (int64_t nc = 0; nc < ncActual; nc++) {
            int64_t ncGlobal = ncIdx * tilingData_.ncInner + nc;
            int64_t outNcPlaneOffset = ncGlobal * totalDHW;

            // Process each D slice
            for (int64_t d = 0; d < dActual; d++) {
                int64_t dGlobal = dStart + d;

                // Process each H slice
                for (int64_t h = 0; h < hActual; h++) {
                    int64_t hGlobal = hStart + h;

                    // Output offset in the output tensor
                    int64_t outOffset = outNcPlaneOffset + dGlobal * totalHW + hGlobal * tilingData_.wOutput + wStart;

                    if constexpr (IS_PAD == 0) {
                        // No padding: y = x, argmax = d*H*W + h*W + w
                        CopyIn(outOffset, wActual);
                        CopyOut(outOffset, wActual);
                        ComputeArgmax(outOffset, wActual, dGlobal, hGlobal, wStart);
                    } else {
                        // With padding: check if current D,H position is in valid input range
                        ProcessPadRow(outOffset, wActual, dGlobal, hGlobal, wStart, ncGlobal);
                    }
                }
            }
        }
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void MaxPool3DWithArgmaxV2KsizeOneKernel<T1, T2, IS_PAD>::ProcessPadRow(
    int64_t outOffset, int64_t wActual, int64_t dGlobal, int64_t hGlobal, int64_t wStart, int64_t ncGlobal)
{
    int64_t inputD = dGlobal - tilingData_.padD;
    int64_t inputH = hGlobal - tilingData_.padH;

    // Check if D and H are in the valid input range
    bool dValid = (inputD >= 0 && inputD < tilingData_.dInput);
    bool hValid = (inputH >= 0 && inputH < tilingData_.hInput);

    if (!dValid || !hValid) {
        // Entire row is in padding zone: fill with -inf and argmax=0
        FillNegInf(outOffset, wActual);
        FillZeroArgmax(outOffset, wActual);
        return;
    }

    // D and H are valid, check W dimension for partial padding
    int64_t wEnd = wStart + wActual;
    int64_t validWStart = tilingData_.padW;                    // first valid output W
    int64_t validWEnd = tilingData_.padW + tilingData_.wInput; // last valid output W (exclusive)

    // Clip to current tile range
    int64_t effectiveValidStart = (validWStart > wStart) ? validWStart : wStart;
    int64_t effectiveValidEnd = (validWEnd < wEnd) ? validWEnd : wEnd;
    int64_t validLen = effectiveValidEnd - effectiveValidStart;

    if (validLen <= 0) {
        // Entire W tile is in padding zone
        FillNegInf(outOffset, wActual);
        FillZeroArgmax(outOffset, wActual);
        return;
    }

    int64_t inputHW = tilingData_.hInput * tilingData_.wInput;
    int64_t inputDHW = tilingData_.dInput * inputHW;

    if (validLen == wActual) {
        // Entire tile is valid - fast path same as no-pad
        int64_t inputW = wStart - tilingData_.padW;
        int64_t srcOffset = ncGlobal * inputDHW + inputD * inputHW + inputH * tilingData_.wInput + inputW;
        CopyIn(srcOffset, wActual);
        CopyOut(outOffset, wActual);
        // For argmax in input coordinate space: inputD * hInput * wInput + inputH * wInput + inputW + i
        ComputeArgmax(outOffset, wActual, inputD, inputH, inputW);
        return;
    }

    // Partial padding: need to handle left-pad / valid / right-pad segments
    // Step 1: Fill entire output row with -inf
    FillNegInf(outOffset, wActual);

    // Step 2: Copy valid portion from input to the correct position in output
    int64_t inputW = effectiveValidStart - tilingData_.padW;
    int64_t srcOffset = ncGlobal * inputDHW + inputD * inputHW + inputH * tilingData_.wInput + inputW;
    int64_t validDstGmOffset = outOffset + (effectiveValidStart - wStart);

    {
        LocalTensor<T1> xLocal = inputQue_.AllocTensor<T1>();
        DataCopyExtParams extParams;
        extParams.blockCount = 1;
        extParams.blockLen = validLen * sizeof(T1);
        extParams.srcStride = 0;
        extParams.dstStride = 0;
        DataCopyPadExtParams<T1> padExtParams = {false, 0, 0, 0};
        DataCopyPad(xLocal, xGm_[srcOffset], extParams, padExtParams);
        inputQue_.EnQue(xLocal);

        LocalTensor<T1> xIn = inputQue_.DeQue<T1>();
        LocalTensor<T1> yLocal = outputQue_.AllocTensor<T1>();
        AscendC::Copy(yLocal, xIn, validLen);
        inputQue_.FreeTensor(xIn);
        outputQue_.EnQue(yLocal);

        LocalTensor<T1> yOut = outputQue_.DeQue<T1>();
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = validLen * sizeof(T1);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(yGm_[validDstGmOffset], yOut, copyParams);
        outputQue_.FreeTensor(yOut);
    }

    // Step 3: Fill entire argmax row with 0
    FillZeroArgmax(outOffset, wActual);

    // Step 4: Write valid argmax portion
    {
        LocalTensor<T2> argmaxLocal = argmaxQue_.AllocTensor<T2>();
        __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();

        T2 baseIndex = static_cast<T2>(inputD * inputHW + inputH * tilingData_.wInput + inputW);
        uint32_t repeatElm = platform::GetVRegSize() / sizeof(T2);
        uint16_t loopNum = static_cast<uint16_t>((validLen + repeatElm - 1) / repeatElm);
        uint32_t sreg = static_cast<uint32_t>(validLen);

        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<T2> indexReg;
            MicroAPI::RegTensor<T2> baseReg;
            MicroAPI::Duplicate(baseReg, baseIndex);

            for (uint16_t i = 0; i < loopNum; i++) {
                MicroAPI::AddrReg dstAddrOffset = MicroAPI::CreateAddrReg<T2>(i, repeatElm);
                MicroAPI::MaskReg pMask = MicroAPI::UpdateMask<T2>(sreg);
                MicroAPI::Arange(indexReg, static_cast<T2>(i * repeatElm));
                MicroAPI::Add(indexReg, indexReg, baseReg, pMask);
                MicroAPI::DataCopy(argmaxAddr, indexReg, dstAddrOffset, pMask);
                sreg = (sreg > repeatElm) ? (sreg - repeatElm) : sreg;
            }
        }

        argmaxQue_.EnQue(argmaxLocal);
        LocalTensor<T2> argmaxOut = argmaxQue_.DeQue<T2>();
        DataCopyExtParams extParams;
        extParams.blockCount = 1;
        extParams.blockLen = validLen * sizeof(T2);
        extParams.srcStride = 0;
        extParams.dstStride = 0;
        DataCopyPad(argmaxGm_[validDstGmOffset], argmaxOut, extParams);
        argmaxQue_.FreeTensor(argmaxOut);
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void MaxPool3DWithArgmaxV2KsizeOneKernel<T1, T2, IS_PAD>::FillNegInf(
    int64_t dstOffset, int64_t dataLen)
{
    LocalTensor<T1> yLocal = outputQue_.AllocTensor<T1>();
    __local_mem__ T1* yAddr = (__local_mem__ T1*)yLocal.GetPhyAddr();

    uint32_t repeatElm = platform::GetVRegSize() / sizeof(T1);
    uint16_t loopNum = static_cast<uint16_t>(dataLen / repeatElm);
    uint32_t tail = static_cast<uint32_t>(dataLen - loopNum * repeatElm);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<T1> negInfReg;
        SetNegInfReg<T1>(negInfReg);
        MicroAPI::MaskReg preg = MicroAPI::CreateMask<T1, MicroAPI::MaskPattern::ALL>();

        for (uint16_t i = 0; i < loopNum; i++) {
            MicroAPI::DataCopy<T1, MicroAPI::PostLiteral::POST_MODE_UPDATE>(yAddr, negInfReg, repeatElm, preg);
        }
        if (tail > 0) {
            preg = MicroAPI::UpdateMask<T1>(tail);
            MicroAPI::DataCopy<T1, MicroAPI::PostLiteral::POST_MODE_UPDATE>(yAddr, negInfReg, repeatElm, preg);
        }
    }

    outputQue_.EnQue(yLocal);
    LocalTensor<T1> yOut = outputQue_.DeQue<T1>();
    DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = dataLen * sizeof(T1);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    DataCopyPad(yGm_[dstOffset], yOut, extParams);
    outputQue_.FreeTensor(yOut);
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void MaxPool3DWithArgmaxV2KsizeOneKernel<T1, T2, IS_PAD>::FillZeroArgmax(
    int64_t dstOffset, int64_t dataLen)
{
    LocalTensor<T2> argmaxLocal = argmaxQue_.AllocTensor<T2>();
    __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();

    uint32_t repeatElm = platform::GetVRegSize() / sizeof(T2);
    uint16_t loopNum = static_cast<uint16_t>(dataLen / repeatElm);
    uint32_t tail = static_cast<uint32_t>(dataLen - loopNum * repeatElm);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<T2> zeroReg;
        MicroAPI::Duplicate(zeroReg, static_cast<T2>(0));
        MicroAPI::MaskReg preg = MicroAPI::CreateMask<T2, MicroAPI::MaskPattern::ALL>();

        for (uint16_t i = 0; i < loopNum; i++) {
            MicroAPI::DataCopy<T2, MicroAPI::PostLiteral::POST_MODE_UPDATE>(argmaxAddr, zeroReg, repeatElm, preg);
        }
        if (tail > 0) {
            preg = MicroAPI::UpdateMask<T2>(tail);
            MicroAPI::DataCopy<T2, MicroAPI::PostLiteral::POST_MODE_UPDATE>(argmaxAddr, zeroReg, repeatElm, preg);
        }
    }

    argmaxQue_.EnQue(argmaxLocal);
    LocalTensor<T2> argmaxOut = argmaxQue_.DeQue<T2>();
    DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = dataLen * sizeof(T2);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    DataCopyPad(argmaxGm_[dstOffset], argmaxOut, extParams);
    argmaxQue_.FreeTensor(argmaxOut);
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void MaxPool3DWithArgmaxV2KsizeOneKernel<T1, T2, IS_PAD>::CopyIn(int64_t srcOffset, int64_t dataLen)
{
    LocalTensor<T1> xLocal = inputQue_.AllocTensor<T1>();
    DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = dataLen * sizeof(T1);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    DataCopyPadExtParams<T1> padExtParams = {false, 0, 0, 0};
    DataCopyPad(xLocal, xGm_[srcOffset], extParams, padExtParams);
    inputQue_.EnQue(xLocal);
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void MaxPool3DWithArgmaxV2KsizeOneKernel<T1, T2, IS_PAD>::CopyOut(int64_t dstOffset, int64_t dataLen)
{
    LocalTensor<T1> xLocal = inputQue_.DeQue<T1>();
    LocalTensor<T1> yLocal = outputQue_.AllocTensor<T1>();
    AscendC::Copy(yLocal, xLocal, dataLen);
    inputQue_.FreeTensor(xLocal);
    outputQue_.EnQue(yLocal);

    LocalTensor<T1> yOut = outputQue_.DeQue<T1>();
    DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = dataLen * sizeof(T1);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    DataCopyPad(yGm_[dstOffset], yOut, extParams);
    outputQue_.FreeTensor(yOut);
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void MaxPool3DWithArgmaxV2KsizeOneKernel<T1, T2, IS_PAD>::ComputeArgmax(
    int64_t dstOffset, int64_t dataLen, int64_t dIdx, int64_t hIdx, int64_t wIdx)
{
    LocalTensor<T2> argmaxLocal = argmaxQue_.AllocTensor<T2>();
    __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();

    int64_t totalHW = tilingData_.hInput * tilingData_.wInput;
    T2 baseIndex = static_cast<T2>(dIdx * totalHW + hIdx * tilingData_.wInput + wIdx);

    uint32_t repeatElm = platform::GetVRegSize() / sizeof(T2);
    uint16_t loopNum = static_cast<uint16_t>((dataLen + repeatElm - 1) / repeatElm);
    uint32_t sreg = static_cast<uint32_t>(dataLen);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<T2> indexReg;
        MicroAPI::RegTensor<T2> baseReg;
        MicroAPI::Duplicate(baseReg, baseIndex);

        for (uint16_t i = 0; i < loopNum; i++) {
            MicroAPI::AddrReg dstAddrOffset = MicroAPI::CreateAddrReg<T2>(i, repeatElm);
            MicroAPI::MaskReg pMask = MicroAPI::UpdateMask<T2>(sreg);

            // Generate sequential indices: base + 0, base + 1, base + 2, ...
            MicroAPI::Arange(indexReg, static_cast<T2>(i * repeatElm));
            MicroAPI::Add(indexReg, indexReg, baseReg, pMask);
            MicroAPI::DataCopy(argmaxAddr, indexReg, dstAddrOffset, pMask);
            sreg = (sreg > repeatElm) ? (sreg - repeatElm) : sreg;
        }
    }

    argmaxQue_.EnQue(argmaxLocal);
    LocalTensor<T2> argmaxOut = argmaxQue_.DeQue<T2>();
    DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = dataLen * sizeof(T2);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    DataCopyPad(argmaxGm_[dstOffset], argmaxOut, extParams);
    argmaxQue_.FreeTensor(argmaxOut);
}

} // namespace MaxPool3DWithArgmaxV2KsizeOneNameSpace
#endif // MAX_POOL3D_WITH_ARGMAX_V2_KSIZE_ONE_H_