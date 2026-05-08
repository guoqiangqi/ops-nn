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
    __aicore__ inline void ProcessNoPadTile(int64_t globalElemOffset, int64_t tileLen);
    __aicore__ inline void ProcessPadTile(int64_t globalElemOffset, int64_t tileLen);
    __aicore__ inline void DirectCopy(int64_t srcGmOffset, int64_t dstGmOffset, int64_t dataLen);
    __aicore__ inline void BatchArgmax(int64_t dstGmOffset, int64_t dataLen, int64_t baseIdx);
    __aicore__ inline void FillNegInf(int64_t dstGmOffset, int64_t dataLen);
    __aicore__ inline void FillZeroArgmax(int64_t dstGmOffset, int64_t dataLen);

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

    // Determine tile range for this core
    int64_t startTile = 0;
    int64_t endTile = 0;
    if (blockIdx_ < tilingData_.blockTail) {
        startTile = blockIdx_ * (tilingData_.blockFactor + 1);
        endTile = startTile + tilingData_.blockFactor + 1;
    } else {
        startTile = blockIdx_ * tilingData_.blockFactor + tilingData_.blockTail;
        endTile = startTile + tilingData_.blockFactor;
    }

    int64_t outDHW = tilingData_.dOutput * tilingData_.hOutput * tilingData_.wOutput;
    int64_t totalElems = tilingData_.ncTotal * outDHW;

    for (int64_t tile = startTile; tile < endTile; tile++) {
        int64_t globalElemOffset = tile * tilingData_.tileElems;
        int64_t tileLen = tilingData_.tileElems;
        // Handle last tile
        if (globalElemOffset + tileLen > totalElems) {
            tileLen = totalElems - globalElemOffset;
        }
        if (tileLen <= 0) {
            break;
        }

        if constexpr (IS_PAD == 0) {
            ProcessNoPadTile(globalElemOffset, tileLen);
        } else {
            ProcessPadTile(globalElemOffset, tileLen);
        }
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void MaxPool3DWithArgmaxV2KsizeOneKernel<T1, T2, IS_PAD>::ProcessNoPadTile(
    int64_t globalElemOffset, int64_t tileLen)
{
    // For no-pad: input and output have same shape, same offset
    // y[offset] = x[offset], argmax[offset] = offset_within_nc_plane
    DirectCopy(globalElemOffset, globalElemOffset, tileLen);

    // Argmax: for each element at global position, argmax = position within its NC plane
    // globalElemOffset = nc * outDHW + localPos => argmax = localPos
    int64_t outDHW = tilingData_.dOutput * tilingData_.hOutput * tilingData_.wOutput;
    int64_t ncStart = globalElemOffset / outDHW;
    int64_t localStart = globalElemOffset - ncStart * outDHW;

    // Process argmax in sub-tiles if tile spans multiple NC planes
    int64_t remaining = tileLen;
    int64_t dstOffset = globalElemOffset;
    int64_t curLocal = localStart;

    while (remaining > 0) {
        int64_t elemsInThisNc = outDHW - curLocal;
        int64_t chunk = (remaining < elemsInThisNc) ? remaining : elemsInThisNc;
        BatchArgmax(dstOffset, chunk, curLocal);
        dstOffset += chunk;
        remaining -= chunk;
        curLocal = 0;
    }
}

// Pad path: need to check each output element whether it maps to valid input
template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void MaxPool3DWithArgmaxV2KsizeOneKernel<T1, T2, IS_PAD>::ProcessPadTile(
    int64_t globalElemOffset, int64_t tileLen)
{
    int64_t outDHW = tilingData_.dOutput * tilingData_.hOutput * tilingData_.wOutput;
    int64_t outHW = tilingData_.hOutput * tilingData_.wOutput;
    int64_t inputHW = tilingData_.hInput * tilingData_.wInput;
    int64_t inputDHW = tilingData_.dInput * inputHW;

    // Process element by element in contiguous runs of valid/invalid
    int64_t processed = 0;
    while (processed < tileLen) {
        int64_t curGlobal = globalElemOffset + processed;
        int64_t nc = curGlobal / outDHW;
        int64_t localPos = curGlobal - nc * outDHW;
        int64_t dOut = localPos / outHW;
        int64_t rem = localPos - dOut * outHW;
        int64_t hOut = rem / tilingData_.wOutput;
        int64_t wOut = rem - hOut * tilingData_.wOutput;

        // Map output coords to input coords
        int64_t inputD = dOut - tilingData_.padD;
        int64_t inputH = hOut - tilingData_.padH;
        int64_t inputW = wOut - tilingData_.padW;

        bool dValid = (inputD >= 0 && inputD < tilingData_.dInput);
        bool hValid = (inputH >= 0 && inputH < tilingData_.hInput);
        bool wValid = (inputW >= 0 && inputW < tilingData_.wInput);

        if (dValid && hValid && wValid) {
            // Find contiguous run of valid elements along W within same row
            int64_t validWEnd = tilingData_.padW + tilingData_.wInput; // exclusive valid W bound
            int64_t runLen = validWEnd - wOut;
            // Clip to remaining tile and remaining row
            int64_t remainInRow = tilingData_.wOutput - wOut;
            if (runLen > remainInRow) {
                runLen = remainInRow;
            }
            if (runLen > tileLen - processed) {
                runLen = tileLen - processed;
            }
            if (runLen <= 0) {
                runLen = 1;
            }

            // Copy valid data from input
            int64_t srcGmOffset = nc * inputDHW + inputD * inputHW + inputH * tilingData_.wInput + inputW;
            int64_t dstGmOffset = curGlobal;
            DirectCopy(srcGmOffset, dstGmOffset, runLen);

            // Argmax = position in input NC plane
            int64_t baseArgmax = inputD * inputHW + inputH * tilingData_.wInput + inputW;
            BatchArgmax(dstGmOffset, runLen, baseArgmax);
            processed += runLen;
        } else {
            // Find contiguous run of invalid (padding) elements
            // At minimum, the rest of this W row is invalid if H or D is invalid
            int64_t runLen = 1;
            if (!dValid || !hValid) {
                // Entire row is padding
                runLen = tilingData_.wOutput - wOut;
            } else {
                // W is in padding zone: left pad or right pad
                if (inputW < 0) {
                    runLen = -inputW; // left pad remaining
                } else {
                    runLen = tilingData_.wOutput - wOut; // right pad to end of row
                }
            }
            if (runLen > tileLen - processed) {
                runLen = tileLen - processed;
            }
            if (runLen <= 0) {
                runLen = 1;
            }

            FillNegInf(curGlobal, runLen);
            FillZeroArgmax(curGlobal, runLen);
            processed += runLen;
        }
    }
}

// Direct copy: GM(src) -> UB(inputQue) -> GM(dst), no intermediate Vec copy
template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void MaxPool3DWithArgmaxV2KsizeOneKernel<T1, T2, IS_PAD>::DirectCopy(
    int64_t srcGmOffset, int64_t dstGmOffset, int64_t dataLen)
{
    LocalTensor<T1> xLocal = inputQue_.AllocTensor<T1>();
    DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = dataLen * sizeof(T1);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    DataCopyPadExtParams<T1> padExtParams = {false, 0, 0, 0};
    DataCopyPad(xLocal, xGm_[srcGmOffset], extParams, padExtParams);
    inputQue_.EnQue(xLocal);

    LocalTensor<T1> xOut = inputQue_.DeQue<T1>();
    DataCopyExtParams outParams;
    outParams.blockCount = 1;
    outParams.blockLen = dataLen * sizeof(T1);
    outParams.srcStride = 0;
    outParams.dstStride = 0;
    DataCopyPad(yGm_[dstGmOffset], xOut, outParams);
    inputQue_.FreeTensor(xOut);
}

// Batch argmax: generate sequential indices [baseIdx, baseIdx+1, ..., baseIdx+dataLen-1]
template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void MaxPool3DWithArgmaxV2KsizeOneKernel<T1, T2, IS_PAD>::BatchArgmax(
    int64_t dstGmOffset, int64_t dataLen, int64_t baseIdx)
{
    LocalTensor<T2> argmaxLocal = argmaxQue_.AllocTensor<T2>();

    AscendC::Arange(argmaxLocal, static_cast<T2>(baseIdx), static_cast<T2>(1), static_cast<int32_t>(dataLen));

    argmaxQue_.EnQue(argmaxLocal);
    LocalTensor<T2> argmaxOut = argmaxQue_.DeQue<T2>();
    DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = dataLen * sizeof(T2);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    DataCopyPad(argmaxGm_[dstGmOffset], argmaxOut, extParams);
    argmaxQue_.FreeTensor(argmaxOut);
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void MaxPool3DWithArgmaxV2KsizeOneKernel<T1, T2, IS_PAD>::FillNegInf(
    int64_t dstGmOffset, int64_t dataLen)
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
    DataCopyPad(yGm_[dstGmOffset], yOut, extParams);
    outputQue_.FreeTensor(yOut);
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void MaxPool3DWithArgmaxV2KsizeOneKernel<T1, T2, IS_PAD>::FillZeroArgmax(
    int64_t dstGmOffset, int64_t dataLen)
{
    LocalTensor<T2> argmaxLocal = argmaxQue_.AllocTensor<T2>();
    AscendC::Duplicate(argmaxLocal, static_cast<T2>(0), static_cast<int32_t>(dataLen));

    argmaxQue_.EnQue(argmaxLocal);
    LocalTensor<T2> argmaxOut = argmaxQue_.DeQue<T2>();
    DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = dataLen * sizeof(T2);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    DataCopyPad(argmaxGm_[dstGmOffset], argmaxOut, extParams);
    argmaxQue_.FreeTensor(argmaxOut);
}

} // namespace MaxPool3DWithArgmaxV2KsizeOneNameSpace
#endif // MAX_POOL3D_WITH_ARGMAX_V2_KSIZE_ONE_H_