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
 * \file adaptive_avg_pool3d_large_nc.h
 * \brief Specialized template for large-NC, small-window AdaptiveAvgPool3d.
 *        Supports vector mode (NC-batch vectorization with transpose) and
 *        scalar mode (per-NC UB-cached computation).
 */

#ifndef ADAPTIVE_AVG_POOL3D_LARGE_NC_H_
#define ADAPTIVE_AVG_POOL3D_LARGE_NC_H_

#include "kernel_operator.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "adaptive_pool3d_tiling_struct.h"

namespace AdaptivePool3d {
using namespace AscendC;

constexpr uint64_t LNC_TRANS_ADDR_LEN = 16;
constexpr uint64_t LNC_TRANS_LEN_B32 = 8;

template <typename T>
class AdaptiveAvgPool3dLargeNc {
public:
    __aicore__ inline AdaptiveAvgPool3dLargeNc(
        const AdaptivePool3DTiling::AdaptivePool3dLargeNcTilingData& tilingData, TPipe& pipe)
        : tilingData_(tilingData), pipe_(pipe) {};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y);
    __aicore__ inline void Process();

private:
    // Common helpers
    __aicore__ inline int64_t CalStartIdx(int64_t idx, int64_t inLen, int64_t outLen)
    {
        return idx * inLen / outLen;
    }
    __aicore__ inline int64_t CalEndIdx(int64_t idx, int64_t inLen, int64_t outLen)
    {
        return (idx + 1) * inLen / outLen + (((idx + 1) * inLen % outLen != 0) ? 1 : 0);
    }

    // Vector mode (batchNc >= 16, with Transpose)
    __aicore__ inline void ProcessVector();
    __aicore__ inline void VectorCopyIn(int64_t ncBase, int64_t curBatch);
    __aicore__ inline void VectorTransposeIn(int64_t curBatch);
    __aicore__ inline void VectorCompute(int64_t curBatch);
    __aicore__ inline void VectorTransposeOut(int64_t curBatch);
    __aicore__ inline void VectorCopyOut(int64_t ncBase, int64_t curBatch);

    // Scalar mode (batchNc < 16, per-NC processing without Transpose)
    __aicore__ inline void ProcessScalar();

    // D-blocked Vector mode (batchNc >= 16, per-dOut-slice with Transpose)
    __aicore__ inline void ProcessBlockedVector();

    // Transpose utilities (B32 = float/int32)
    __aicore__ inline void TransposeB32(
        LocalTensor<float> dst, LocalTensor<float> src, uint32_t rowNum, uint32_t colNum);
    __aicore__ inline void TransposeB16(
        LocalTensor<T> dst, LocalTensor<T> src, uint32_t rowNum, uint32_t colNum);

    TPipe pipe_;
    TQue<QuePosition::VECIN, 1> inputQue_;
    TQue<QuePosition::VECOUT, 1> transQue_;
    TQue<QuePosition::VECOUT, 1> outQue_;
    TBuf<QuePosition::VECCALC> castBuf_;

    GlobalTensor<T> xGm_, yGm_;
    const AdaptivePool3DTiling::AdaptivePool3dLargeNcTilingData tilingData_;

    int64_t inDHW_;
    int64_t outDHW_;
    int64_t ncStart_;
    int64_t ncEnd_;
    uint32_t ubBlockSize_;
    uint32_t ubAlignNum_;
    int64_t alignedInDHW_;
    int64_t alignedOutDHW_;
};

// ============================================================================
// Init
// ============================================================================
template <typename T>
__aicore__ inline void AdaptiveAvgPool3dLargeNc<T>::Init(GM_ADDR x, GM_ADDR y)
{
    inDHW_ = tilingData_.dIn * tilingData_.hIn * tilingData_.wIn;
    outDHW_ = tilingData_.dOut * tilingData_.hOut * tilingData_.wOut;

    ubBlockSize_ = platform::GetUbBlockSize();
    ubAlignNum_ = ubBlockSize_ / sizeof(T);
    alignedInDHW_ = tilingData_.alignedInDHW;

    // In D-blocked mode, buffers are sized for per-dOut-slice (hOut*wOut) instead of full outDHW
    bool blockedMode = (tilingData_.dSliceLen < tilingData_.dIn);
    if (blockedMode) {
        int64_t subOutDHW = tilingData_.hOut * tilingData_.wOut;
        alignedOutDHW_ = ops::CeilAlign(subOutDHW, static_cast<int64_t>(ubBlockSize_ / sizeof(float)));
    } else {
        alignedOutDHW_ = ops::CeilAlign(outDHW_, static_cast<int64_t>(ubBlockSize_ / sizeof(float)));
    }

    // Determine NC range for this core
    if (GetBlockIdx() < tilingData_.ncTailCores) {
        ncStart_ = GetBlockIdx() * (tilingData_.ncPerCore + 1);
        ncEnd_ = ncStart_ + tilingData_.ncPerCore + 1;
    } else {
        ncStart_ = GetBlockIdx() * tilingData_.ncPerCore + tilingData_.ncTailCores;
        ncEnd_ = ncStart_ + tilingData_.ncPerCore;
    }

    xGm_.SetGlobalBuffer((__gm__ T*)x);
    yGm_.SetGlobalBuffer((__gm__ T*)y);

    int64_t batchNc = tilingData_.batchNc;

    if (batchNc >= static_cast<int64_t>(LNC_TRANS_ADDR_LEN)) {
        // Vector mode buffers (original layout)
        int64_t inputBufSize = ops::CeilAlign(
            batchNc * alignedInDHW_ * static_cast<int64_t>(sizeof(T)),
            static_cast<int64_t>(ubBlockSize_));
        int64_t transBufSize = ops::CeilAlign(
            alignedInDHW_ * batchNc * static_cast<int64_t>(sizeof(T)),
            static_cast<int64_t>(ubBlockSize_));
        int64_t outBufSize = ops::CeilAlign(
            alignedOutDHW_ * batchNc * static_cast<int64_t>(sizeof(float)),
            static_cast<int64_t>(ubBlockSize_));

        pipe_.InitBuffer(inputQue_, 1, inputBufSize);
        pipe_.InitBuffer(transQue_, 1, transBufSize > outBufSize ? transBufSize : outBufSize);
        pipe_.InitBuffer(outQue_, 1, outBufSize);

        int64_t castBufSize = ops::CeilAlign(
            batchNc * static_cast<int64_t>(sizeof(float)),
            static_cast<int64_t>(ubBlockSize_));
        pipe_.InitBuffer(castBuf_, castBufSize);
    } else {
        // Scalar mode buffers (per-NC processing)
        // inputQue_: one NC's input data (T)
        int64_t inputBufSize = ops::CeilAlign(
            alignedInDHW_ * static_cast<int64_t>(sizeof(T)),
            static_cast<int64_t>(ubBlockSize_));
        pipe_.InitBuffer(inputQue_, 1, inputBufSize);

        // outQue_: one NC's output data (float)
        int64_t outBufSize = ops::CeilAlign(
            alignedOutDHW_ * static_cast<int64_t>(sizeof(float)),
            static_cast<int64_t>(ubBlockSize_));
        pipe_.InitBuffer(outQue_, 1, outBufSize);

        if constexpr (!IsSameType<T, float>::value) {
            // castBuf_: float copy of input for computation (alignedInDHW * float)
            int64_t castInSize = ops::CeilAlign(
                alignedInDHW_ * static_cast<int64_t>(sizeof(float)),
                static_cast<int64_t>(ubBlockSize_));
            pipe_.InitBuffer(castBuf_, castInSize);
            // transQue_: output cast T buffer (alignedOutDHW * T)
            int64_t transOutSize = ops::CeilAlign(
                alignedOutDHW_ * static_cast<int64_t>(sizeof(T)),
                static_cast<int64_t>(ubBlockSize_));
            pipe_.InitBuffer(transQue_, 1, transOutSize);
        } else {
            pipe_.InitBuffer(castBuf_, static_cast<int64_t>(ubBlockSize_));
            pipe_.InitBuffer(transQue_, 1, static_cast<int64_t>(ubBlockSize_));
        }
    }
}

// ============================================================================
// Process — dispatch to vector or scalar mode
// ============================================================================
template <typename T>
__aicore__ inline void AdaptiveAvgPool3dLargeNc<T>::Process()
{
    if (GetBlockIdx() >= tilingData_.useCoreNum) {
        return;
    }
    if (tilingData_.batchNc >= static_cast<int64_t>(LNC_TRANS_ADDR_LEN)) {
        if (tilingData_.dSliceLen < tilingData_.dIn) {
            ProcessBlockedVector();
        } else {
            ProcessVector();
        }
    } else {
        ProcessScalar();
    }
}

// ============================================================================
// Transpose B32 (float) — adapted from parall_pool
// ============================================================================
template <typename T>
__aicore__ inline void AdaptiveAvgPool3dLargeNc<T>::TransposeB32(
    LocalTensor<float> dst, LocalTensor<float> src, uint32_t rowNum, uint32_t colNum)
{
    uint64_t dstList[LNC_TRANS_ADDR_LEN];
    uint64_t srcList[LNC_TRANS_ADDR_LEN];

    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;
    uint64_t transPoseAlign = ubBlockSize_ / sizeof(float);

    if (colNum == transPoseAlign) {
        transDataParams.repeatTimes = rowNum / LNC_TRANS_ADDR_LEN;
        transDataParams.dstRepStride = LNC_TRANS_ADDR_LEN * sizeof(int32_t) / ubBlockSize_;
        transDataParams.srcRepStride = LNC_TRANS_ADDR_LEN;
        for (uint32_t i = 0; i < LNC_TRANS_ADDR_LEN; i++) {
            srcList[i] = static_cast<uint64_t>(src[i * transPoseAlign].GetPhyAddr());
        }
        for (uint32_t i = 0; i < LNC_TRANS_LEN_B32; i++) {
            dstList[i * 2] = static_cast<uint64_t>(dst[i * rowNum].GetPhyAddr());
            dstList[i * 2 + 1] = static_cast<uint64_t>(dst[i * rowNum + transPoseAlign].GetPhyAddr());
        }
        if (transDataParams.repeatTimes == 1) {
            transDataParams.srcRepStride = 0;
            transDataParams.dstRepStride = 0;
        }
        TransDataTo5HD<float>(dstList, srcList, transDataParams);
    } else {
        transDataParams.repeatTimes = colNum / transPoseAlign;
        transDataParams.dstRepStride = rowNum;
        transDataParams.srcRepStride = 1;
        for (uint32_t rowLoopIdx = 0; rowLoopIdx < rowNum / LNC_TRANS_ADDR_LEN; rowLoopIdx++) {
            for (uint32_t i = 0; i < LNC_TRANS_ADDR_LEN; i++) {
                srcList[i] = static_cast<uint64_t>(
                    src[rowLoopIdx * LNC_TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
            }
            for (uint32_t i = 0; i < LNC_TRANS_LEN_B32; i++) {
                dstList[i * 2] = static_cast<uint64_t>(
                    dst[rowLoopIdx * LNC_TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
                dstList[i * 2 + 1] = static_cast<uint64_t>(
                    dst[rowLoopIdx * LNC_TRANS_ADDR_LEN + i * rowNum + transPoseAlign].GetPhyAddr());
            }
            TransDataTo5HD<float>(dstList, srcList, transDataParams);
        }
    }
}

// ============================================================================
// Transpose B16 (half/bfloat16) — adapted from parall_pool
// ============================================================================
template <typename T>
__aicore__ inline void AdaptiveAvgPool3dLargeNc<T>::TransposeB16(
    LocalTensor<T> dst, LocalTensor<T> src, uint32_t rowNum, uint32_t colNum)
{
    uint64_t dstList[LNC_TRANS_ADDR_LEN];
    uint64_t srcList[LNC_TRANS_ADDR_LEN];

    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;
    uint64_t transPoseAlign = ubAlignNum_;

    if (colNum == transPoseAlign) {
        transDataParams.repeatTimes = rowNum / LNC_TRANS_ADDR_LEN;
        transDataParams.dstRepStride = LNC_TRANS_ADDR_LEN * sizeof(T) / ubBlockSize_;
        transDataParams.srcRepStride = LNC_TRANS_ADDR_LEN;
        for (uint32_t i = 0; i < LNC_TRANS_ADDR_LEN; i++) {
            srcList[i] = static_cast<uint64_t>(src[i * transPoseAlign].GetPhyAddr());
            dstList[i] = static_cast<uint64_t>(dst[i * rowNum].GetPhyAddr());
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
        for (uint32_t rowLoopIdx = 0; rowLoopIdx < rowNum / LNC_TRANS_ADDR_LEN; rowLoopIdx++) {
            for (uint32_t i = 0; i < LNC_TRANS_ADDR_LEN; i++) {
                srcList[i] = static_cast<uint64_t>(
                    src[rowLoopIdx * LNC_TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
                dstList[i] = static_cast<uint64_t>(
                    dst[rowLoopIdx * LNC_TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
            }
            TransDataTo5HD<T>(dstList, srcList, transDataParams);
        }
    }
}

// ============================================================================
// Vector mode implementation
// ============================================================================
template <typename T>
__aicore__ inline void AdaptiveAvgPool3dLargeNc<T>::VectorCopyIn(int64_t ncBase, int64_t curBatch)
{
    LocalTensor<T> inputLocal = inputQue_.AllocTensor<T>();
    int64_t gmOffset = ncBase * inDHW_;

    DataCopyExtParams params;
    params.blockCount = static_cast<uint16_t>(curBatch);
    params.blockLen = static_cast<uint32_t>(inDHW_ * sizeof(T));
    params.srcStride = 0;
    params.dstStride = static_cast<uint32_t>((alignedInDHW_ - inDHW_) * sizeof(T));
    DataCopyPadExtParams<T> padParams = {true, 0,
        static_cast<uint8_t>(alignedInDHW_ - inDHW_), static_cast<T>(0)};

    DataCopyPad(inputLocal, xGm_[gmOffset], params, padParams);
    inputQue_.EnQue(inputLocal);
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dLargeNc<T>::VectorTransposeIn(int64_t curBatch)
{
    LocalTensor<T> inputLocal = inputQue_.DeQue<T>();
    LocalTensor<T> transLocal = transQue_.AllocTensor<T>();

    uint32_t rowNum = static_cast<uint32_t>(curBatch);
    uint32_t colNum = static_cast<uint32_t>(alignedInDHW_);

    if constexpr (IsSameType<T, float>::value) {
        TransposeB32(transLocal.template ReinterpretCast<float>(),
                     inputLocal.template ReinterpretCast<float>(), rowNum, colNum);
    } else {
        TransposeB16(transLocal, inputLocal, rowNum, colNum);
    }

    inputQue_.FreeTensor(inputLocal);
    transQue_.EnQue(transLocal);
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dLargeNc<T>::VectorCompute(int64_t curBatch)
{
    LocalTensor<T> transLocal = transQue_.DeQue<T>();
    LocalTensor<float> outLocal = outQue_.AllocTensor<float>();
    LocalTensor<float> castLocal = castBuf_.Get<float>();

    int64_t dIn = tilingData_.dIn;
    int64_t hIn = tilingData_.hIn;
    int64_t wIn = tilingData_.wIn;
    int64_t dOut = tilingData_.dOut;
    int64_t hOut = tilingData_.hOut;
    int64_t wOut = tilingData_.wOut;

    int64_t outIdx = 0;
    for (int64_t odo = 0; odo < dOut; odo++) {
        int64_t dStart = CalStartIdx(odo, dIn, dOut);
        int64_t dEnd = CalEndIdx(odo, dIn, dOut);
        for (int64_t oho = 0; oho < hOut; oho++) {
            int64_t hStart = CalStartIdx(oho, hIn, hOut);
            int64_t hEnd = CalEndIdx(oho, hIn, hOut);
            for (int64_t owo = 0; owo < wOut; owo++) {
                int64_t wStart = CalStartIdx(owo, wIn, wOut);
                int64_t wEnd = CalEndIdx(owo, wIn, wOut);
                int64_t windowSize = (dEnd - dStart) * (hEnd - hStart) * (wEnd - wStart);

                // Zero-init sum for this output point
                Duplicate(outLocal[outIdx * curBatch], static_cast<float>(0), static_cast<uint32_t>(curBatch));

                // Sum over pool window
                for (int64_t d = dStart; d < dEnd; d++) {
                    for (int64_t h = hStart; h < hEnd; h++) {
                        for (int64_t w = wStart; w < wEnd; w++) {
                            int64_t inOffset = (d * hIn * wIn + h * wIn + w) * curBatch;
                            if constexpr (IsSameType<T, float>::value) {
                                Add(outLocal[outIdx * curBatch],
                                    outLocal[outIdx * curBatch],
                                    transLocal.template ReinterpretCast<float>()[inOffset],
                                    static_cast<uint32_t>(curBatch));
                            } else {
                                // Cast T → float, then add
                                Cast(castLocal, transLocal[inOffset],
                                     RoundMode::CAST_NONE, static_cast<uint32_t>(curBatch));
                                Add(outLocal[outIdx * curBatch],
                                    outLocal[outIdx * curBatch],
                                    castLocal,
                                    static_cast<uint32_t>(curBatch));
                            }
                        }
                    }
                }

                // Divide by window size
                float invWindowSize = 1.0f / static_cast<float>(windowSize);
                Muls(outLocal[outIdx * curBatch],
                     outLocal[outIdx * curBatch],
                     invWindowSize,
                     static_cast<uint32_t>(curBatch));

                outIdx++;
            }
        }
    }

    transQue_.FreeTensor(transLocal);
    outQue_.EnQue(outLocal);
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dLargeNc<T>::VectorTransposeOut(int64_t curBatch)
{
    LocalTensor<float> outLocal = outQue_.DeQue<float>();
    LocalTensor<T> transOutLocal = transQue_.AllocTensor<T>();

    // Transpose [outDHW, curBatch] → [curBatch, outDHW] in float
    uint32_t rowNum = static_cast<uint32_t>(alignedOutDHW_);
    uint32_t colNum = static_cast<uint32_t>(curBatch);

    // We need the output in [curBatch, alignedOutDHW] layout
    // outLocal is [outDHW, curBatch] = [alignedOutDHW, curBatch] (cols=curBatch, rows=alignedOutDHW)
    // Transpose: rows=alignedOutDHW, cols=curBatch → [curBatch, alignedOutDHW]
    LocalTensor<float> transOutFloat = transOutLocal.template ReinterpretCast<float>();
    TransposeB32(transOutFloat, outLocal, rowNum, colNum);

    // Cast float → T if needed
    if constexpr (!IsSameType<T, float>::value) {
        LocalTensor<T> inputLocal = inputQue_.AllocTensor<T>();
        uint32_t totalCount = static_cast<uint32_t>(curBatch * alignedOutDHW_);
        if constexpr (IsSameType<T, half>::value) {
            Cast(inputLocal, transOutFloat, RoundMode::CAST_NONE, totalCount);
        } else {
            Cast(inputLocal, transOutFloat, RoundMode::CAST_RINT, totalCount);
        }
        transQue_.FreeTensor(transOutLocal);
        outQue_.FreeTensor(outLocal);
        inputQue_.EnQue(inputLocal);
    } else {
        outQue_.FreeTensor(outLocal);
        // Reinterpret transOutLocal as the output for CopyOut
        transQue_.EnQue(transOutLocal);
    }
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dLargeNc<T>::VectorCopyOut(int64_t ncBase, int64_t curBatch)
{
    int64_t gmOffset = ncBase * outDHW_;

    if constexpr (!IsSameType<T, float>::value) {
        LocalTensor<T> outputLocal = inputQue_.DeQue<T>();

        DataCopyExtParams params;
        params.blockCount = static_cast<uint16_t>(curBatch);
        params.blockLen = static_cast<uint32_t>(outDHW_ * sizeof(T));
        params.srcStride = static_cast<uint32_t>((alignedOutDHW_ - outDHW_) * sizeof(T));
        params.dstStride = 0;

        DataCopyPad(yGm_[gmOffset], outputLocal, params);
        inputQue_.FreeTensor(outputLocal);
    } else {
        LocalTensor<T> transOutLocal = transQue_.DeQue<T>();

        DataCopyExtParams params;
        params.blockCount = static_cast<uint16_t>(curBatch);
        params.blockLen = static_cast<uint32_t>(outDHW_ * sizeof(T));
        params.srcStride = static_cast<uint32_t>((alignedOutDHW_ - outDHW_) * sizeof(T));
        params.dstStride = 0;

        DataCopyPad(yGm_[gmOffset], transOutLocal, params);
        transQue_.FreeTensor(transOutLocal);
    }
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dLargeNc<T>::ProcessVector()
{
    int64_t batchNc = tilingData_.batchNc;

    for (int64_t ncBase = ncStart_; ncBase < ncEnd_; ncBase += batchNc) {
        int64_t curBatch = (ncBase + batchNc <= ncEnd_) ? batchNc : (ncEnd_ - ncBase);

        // Pad to multiple of 16 for transpose (handle tail batch)
        int64_t curBatchAligned = ops::CeilAlign(curBatch, static_cast<int64_t>(LNC_TRANS_ADDR_LEN));
        if (curBatchAligned > batchNc) {
            curBatchAligned = batchNc;
        }

        VectorCopyIn(ncBase, curBatch);
        VectorTransposeIn(curBatchAligned);
        VectorCompute(curBatchAligned);
        VectorTransposeOut(curBatchAligned);
        VectorCopyOut(ncBase, curBatch);
    }
}

// ============================================================================
// D-blocked Vector mode: per-dOut-slice with Transpose vectorization
// Loads only maxDLen D-layers per iteration so batchNc >= 16 for Transpose.
// ============================================================================
template <typename T>
__aicore__ inline void AdaptiveAvgPool3dLargeNc<T>::ProcessBlockedVector()
{
    int64_t dIn = tilingData_.dIn;
    int64_t hIn = tilingData_.hIn;
    int64_t wIn = tilingData_.wIn;
    int64_t dOut = tilingData_.dOut;
    int64_t hOut = tilingData_.hOut;
    int64_t wOut = tilingData_.wOut;
    int64_t batchNc = tilingData_.batchNc;
    int64_t subOutDHW = hOut * wOut;

    for (int64_t ncBase = ncStart_; ncBase < ncEnd_; ncBase += batchNc) {
        int64_t curBatch = (ncBase + batchNc <= ncEnd_) ? batchNc : (ncEnd_ - ncBase);
        int64_t curBatchAligned = ops::CeilAlign(curBatch, static_cast<int64_t>(LNC_TRANS_ADDR_LEN));
        if (curBatchAligned > batchNc) {
            curBatchAligned = batchNc;
        }

        for (int64_t odo = 0; odo < dOut; odo++) {
            int64_t dStart = CalStartIdx(odo, dIn, dOut);
            int64_t dEnd = CalEndIdx(odo, dIn, dOut);
            int64_t dLen = dEnd - dStart;
            int64_t actualSubInDHW = dLen * hIn * wIn;

            // --- CopyIn: load D slice [dStart, dEnd) for curBatch NCs ---
            {
                LocalTensor<T> inputLocal = inputQue_.AllocTensor<T>();
                int64_t gmOffset = ncBase * inDHW_ + dStart * hIn * wIn;

                int64_t localAligned = ops::CeilAlign(actualSubInDHW, static_cast<int64_t>(ubAlignNum_));
                uint8_t rightPad = static_cast<uint8_t>(localAligned - actualSubInDHW);

                DataCopyExtParams copyInParams;
                copyInParams.blockCount = static_cast<uint16_t>(curBatch);
                copyInParams.blockLen = static_cast<uint32_t>(actualSubInDHW * sizeof(T));
                copyInParams.srcStride = static_cast<uint32_t>((inDHW_ - actualSubInDHW) * sizeof(T));
                copyInParams.dstStride = static_cast<uint32_t>(
                    (alignedInDHW_ - localAligned) * sizeof(T));
                DataCopyPadExtParams<T> padParams = {true, 0, rightPad, static_cast<T>(0)};

                DataCopyPad(inputLocal, xGm_[gmOffset], copyInParams, padParams);
                inputQue_.EnQue(inputLocal);
            }

            // --- TransposeIn: [curBatch, alignedInDHW_] → [alignedInDHW_, curBatch] ---
            VectorTransposeIn(curBatchAligned);

            // --- Compute: pool over (ho, wo) for this D slice ---
            {
                LocalTensor<T> transLocal = transQue_.DeQue<T>();
                LocalTensor<float> outLocal = outQue_.AllocTensor<float>();
                LocalTensor<float> castLocal = castBuf_.Get<float>();

                int64_t outIdx = 0;
                for (int64_t oho = 0; oho < hOut; oho++) {
                    int64_t hStart = CalStartIdx(oho, hIn, hOut);
                    int64_t hEnd = CalEndIdx(oho, hIn, hOut);
                    for (int64_t owo = 0; owo < wOut; owo++) {
                        int64_t wStart = CalStartIdx(owo, wIn, wOut);
                        int64_t wEnd = CalEndIdx(owo, wIn, wOut);
                        int64_t windowSize = dLen * (hEnd - hStart) * (wEnd - wStart);

                        Duplicate(outLocal[outIdx * curBatchAligned], static_cast<float>(0),
                                  static_cast<uint32_t>(curBatchAligned));

                        for (int64_t d = 0; d < dLen; d++) {
                            for (int64_t h = hStart; h < hEnd; h++) {
                                for (int64_t w = wStart; w < wEnd; w++) {
                                    int64_t inOffset =
                                        (d * hIn * wIn + h * wIn + w) * curBatchAligned;
                                    if constexpr (IsSameType<T, float>::value) {
                                        Add(outLocal[outIdx * curBatchAligned],
                                            outLocal[outIdx * curBatchAligned],
                                            transLocal.template ReinterpretCast<float>()[inOffset],
                                            static_cast<uint32_t>(curBatchAligned));
                                    } else {
                                        Cast(castLocal, transLocal[inOffset],
                                             RoundMode::CAST_NONE,
                                             static_cast<uint32_t>(curBatchAligned));
                                        Add(outLocal[outIdx * curBatchAligned],
                                            outLocal[outIdx * curBatchAligned],
                                            castLocal,
                                            static_cast<uint32_t>(curBatchAligned));
                                    }
                                }
                            }
                        }

                        float invWindowSize = 1.0f / static_cast<float>(windowSize);
                        Muls(outLocal[outIdx * curBatchAligned],
                             outLocal[outIdx * curBatchAligned],
                             invWindowSize,
                             static_cast<uint32_t>(curBatchAligned));

                        outIdx++;
                    }
                }

                transQue_.FreeTensor(transLocal);
                outQue_.EnQue(outLocal);
            }

            // --- TransposeOut ---
            VectorTransposeOut(curBatchAligned);

            // --- CopyOut: write D slice output for curBatch NCs ---
            {
                int64_t gmOffset = ncBase * outDHW_ + odo * subOutDHW;

                if constexpr (!IsSameType<T, float>::value) {
                    LocalTensor<T> outputLocal = inputQue_.DeQue<T>();

                    DataCopyExtParams copyOutParams;
                    copyOutParams.blockCount = static_cast<uint16_t>(curBatch);
                    copyOutParams.blockLen = static_cast<uint32_t>(subOutDHW * sizeof(T));
                    copyOutParams.srcStride = static_cast<uint32_t>(
                        (alignedOutDHW_ - subOutDHW) * sizeof(T));
                    copyOutParams.dstStride = static_cast<uint32_t>(
                        (outDHW_ - subOutDHW) * sizeof(T));

                    DataCopyPad(yGm_[gmOffset], outputLocal, copyOutParams);
                    inputQue_.FreeTensor(outputLocal);
                } else {
                    LocalTensor<T> transOutLocal = transQue_.DeQue<T>();

                    DataCopyExtParams copyOutParams;
                    copyOutParams.blockCount = static_cast<uint16_t>(curBatch);
                    copyOutParams.blockLen = static_cast<uint32_t>(subOutDHW * sizeof(T));
                    copyOutParams.srcStride = static_cast<uint32_t>(
                        (alignedOutDHW_ - subOutDHW) * sizeof(T));
                    copyOutParams.dstStride = static_cast<uint32_t>(
                        (outDHW_ - subOutDHW) * sizeof(T));

                    DataCopyPad(yGm_[gmOffset], transOutLocal, copyOutParams);
                    transQue_.FreeTensor(transOutLocal);
                }
            }
        }
    }
}

// ============================================================================
// Used when inDHW is too large to batch 16+ NCs in UB
// ============================================================================
template <typename T>
__aicore__ inline void AdaptiveAvgPool3dLargeNc<T>::ProcessScalar()
{
    int64_t dIn = tilingData_.dIn;
    int64_t hIn = tilingData_.hIn;
    int64_t wIn = tilingData_.wIn;
    int64_t dOut = tilingData_.dOut;
    int64_t hOut = tilingData_.hOut;
    int64_t wOut = tilingData_.wOut;

    for (int64_t nc = ncStart_; nc < ncEnd_; nc++) {
        // === CopyIn: load one NC's inDHW data ===
        LocalTensor<T> inputLocal = inputQue_.AllocTensor<T>();
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = static_cast<uint32_t>(inDHW_ * sizeof(T));
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPadExtParams<T> padParams = {true, 0,
            static_cast<uint8_t>(alignedInDHW_ - inDHW_), static_cast<T>(0)};
        DataCopyPad(inputLocal, xGm_[nc * inDHW_], copyInParams, padParams);
        inputQue_.EnQue(inputLocal);
        inputLocal = inputQue_.DeQue<T>();

        // === Cast T → float if needed, then compute ===
        LocalTensor<float> floatInput;
        if constexpr (!IsSameType<T, float>::value) {
            floatInput = castBuf_.Get<float>();
            Cast(floatInput, inputLocal, RoundMode::CAST_NONE,
                 static_cast<uint32_t>(alignedInDHW_));
            PipeBarrier<PIPE_V>();
        } else {
            floatInput = inputLocal.template ReinterpretCast<float>();
        }

        // === Compute: scalar loop over output points ===
        LocalTensor<float> outLocal = outQue_.AllocTensor<float>();
        int64_t outIdx = 0;
        for (int64_t odo = 0; odo < dOut; odo++) {
            int64_t dStart = CalStartIdx(odo, dIn, dOut);
            int64_t dEnd = CalEndIdx(odo, dIn, dOut);
            for (int64_t oho = 0; oho < hOut; oho++) {
                int64_t hStart = CalStartIdx(oho, hIn, hOut);
                int64_t hEnd = CalEndIdx(oho, hIn, hOut);
                for (int64_t owo = 0; owo < wOut; owo++) {
                    int64_t wStart = CalStartIdx(owo, wIn, wOut);
                    int64_t wEnd = CalEndIdx(owo, wIn, wOut);
                    int64_t windowSize = (dEnd - dStart) * (hEnd - hStart) * (wEnd - wStart);

                    float sum = 0.0f;
                    for (int64_t d = dStart; d < dEnd; d++) {
                        for (int64_t h = hStart; h < hEnd; h++) {
                            for (int64_t w = wStart; w < wEnd; w++) {
                                sum += floatInput.GetValue(
                                    static_cast<int32_t>(d * hIn * wIn + h * wIn + w));
                            }
                        }
                    }

                    outLocal.SetValue(static_cast<int32_t>(outIdx),
                                     sum / static_cast<float>(windowSize));
                    outIdx++;
                }
            }
        }
        outQue_.EnQue(outLocal);
        outLocal = outQue_.DeQue<float>();

        // === CopyOut: cast float → T if needed, then write to GM ===
        if constexpr (!IsSameType<T, float>::value) {
            LocalTensor<T> outputT = transQue_.AllocTensor<T>();
            if constexpr (IsSameType<T, half>::value) {
                Cast(outputT, outLocal, RoundMode::CAST_NONE,
                     static_cast<uint32_t>(alignedOutDHW_));
            } else {
                Cast(outputT, outLocal, RoundMode::CAST_RINT,
                     static_cast<uint32_t>(alignedOutDHW_));
            }
            transQue_.EnQue(outputT);
            outputT = transQue_.DeQue<T>();

            DataCopyExtParams copyOutParams;
            copyOutParams.blockCount = 1;
            copyOutParams.blockLen = static_cast<uint32_t>(outDHW_ * sizeof(T));
            copyOutParams.srcStride = 0;
            copyOutParams.dstStride = 0;
            DataCopyPad(yGm_[nc * outDHW_], outputT, copyOutParams);
            transQue_.FreeTensor(outputT);
        } else {
            DataCopyExtParams copyOutParams;
            copyOutParams.blockCount = 1;
            copyOutParams.blockLen = static_cast<uint32_t>(outDHW_ * sizeof(float));
            copyOutParams.srcStride = 0;
            copyOutParams.dstStride = 0;
            DataCopyPad(yGm_[nc * outDHW_], outLocal, copyOutParams);
        }

        inputQue_.FreeTensor(inputLocal);
        outQue_.FreeTensor(outLocal);
    }
}

} // namespace AdaptivePool3d
#endif // ADAPTIVE_AVG_POOL3D_LARGE_NC_H_
