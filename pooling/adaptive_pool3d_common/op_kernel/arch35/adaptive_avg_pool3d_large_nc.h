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
constexpr int32_t LNC_ALIGN_BYTES = 32;

constexpr MicroAPI::CastTrait LNC_CASTB4TOB2 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
                                                  MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr MicroAPI::CastTrait LNC_CASTB2TOB4 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
                                                  MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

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

    // Vector mode
    __aicore__ inline void ProcessVector();
    __aicore__ inline void VectorCopyIn(int64_t ncBase, int64_t curBatch);
    __aicore__ inline void VectorTransposeIn(int64_t curBatch);
    __aicore__ inline void VectorCompute(int64_t curBatch);
    __aicore__ inline void VectorTransposeOut(int64_t curBatch);
    __aicore__ inline void VectorCopyOut(int64_t ncBase, int64_t curBatch);

    // Scalar mode
    __aicore__ inline void ProcessScalar();
    __aicore__ inline void ScalarCopyIn(int64_t ncIdx);
    __aicore__ inline void ScalarCompute();
    __aicore__ inline void ScalarCopyOut(int64_t ncIdx);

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
    TBuf<QuePosition::VECCALC> scalarOutBuf_;

    GlobalTensor<T> xGm_, yGm_;
    const AdaptivePool3DTiling::AdaptivePool3dLargeNcTilingData tilingData_;

    int64_t inDHW_;
    int64_t outDHW_;
    int64_t outHW_;
    int64_t inHW_;
    int64_t ncStart_;
    int64_t ncEnd_;
    uint32_t ubBlockSize_;
    uint32_t ubAlignNum_;
    int64_t vfLenFp32_;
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
    outHW_ = tilingData_.hOut * tilingData_.wOut;
    inHW_ = tilingData_.hIn * tilingData_.wIn;

    ubBlockSize_ = platform::GetUbBlockSize();
    ubAlignNum_ = ubBlockSize_ / sizeof(T);
    vfLenFp32_ = platform::GetVRegSize() / sizeof(float);
    alignedInDHW_ = tilingData_.alignedInDHW;
    alignedOutDHW_ = ops::CeilAlign(outDHW_, static_cast<int64_t>(ubBlockSize_ / sizeof(float)));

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

    if (batchNc >= vfLenFp32_) {
        // Vector mode buffers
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
        // Scalar mode buffers
        int64_t inputBufSize = ops::CeilAlign(
            alignedInDHW_ * static_cast<int64_t>(sizeof(T)),
            static_cast<int64_t>(ubBlockSize_));
        int64_t outBufSize = ops::CeilAlign(
            outDHW_ * static_cast<int64_t>(sizeof(T)),
            static_cast<int64_t>(ubBlockSize_));
        int64_t computeBufSize = ops::CeilAlign(
            static_cast<int64_t>(sizeof(float)) * 8,
            static_cast<int64_t>(ubBlockSize_));

        pipe_.InitBuffer(inputQue_, 1, inputBufSize);
        pipe_.InitBuffer(scalarOutBuf_, outBufSize);
        pipe_.InitBuffer(castBuf_, computeBufSize);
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
    if (tilingData_.batchNc >= vfLenFp32_) {
        ProcessVector();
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
    int64_t totalElements = curBatch * alignedInDHW_;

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
// Scalar mode implementation
// ============================================================================
template <typename T>
__aicore__ inline void AdaptiveAvgPool3dLargeNc<T>::ScalarCopyIn(int64_t ncIdx)
{
    LocalTensor<T> inputLocal = inputQue_.AllocTensor<T>();
    int64_t gmOffset = ncIdx * inDHW_;

    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = static_cast<uint32_t>(inDHW_ * sizeof(T));
    params.srcStride = 0;
    params.dstStride = 0;
    DataCopyPadExtParams<T> padParams = {true, 0,
        static_cast<uint8_t>(alignedInDHW_ - inDHW_), static_cast<T>(0)};

    DataCopyPad(inputLocal, xGm_[gmOffset], params, padParams);
    inputQue_.EnQue(inputLocal);
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dLargeNc<T>::ScalarCompute()
{
    LocalTensor<T> inputLocal = inputQue_.DeQue<T>();
    LocalTensor<T> outputLocal = scalarOutBuf_.Get<T>();

    __local_mem__ T* xAddr = (__local_mem__ T*)inputLocal.GetPhyAddr();
    __local_mem__ T* outAddr = (__local_mem__ T*)outputLocal.GetPhyAddr();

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
                float invWinSize = 1.0f / static_cast<float>(windowSize);

                // Pre-compute all offsets for this window
                uint16_t dS = static_cast<uint16_t>(dStart);
                uint16_t dE = static_cast<uint16_t>(dEnd);
                uint16_t hS = static_cast<uint16_t>(hStart);
                uint16_t hE = static_cast<uint16_t>(hEnd);
                uint16_t wS = static_cast<uint16_t>(wStart);
                uint16_t wE = static_cast<uint16_t>(wEnd);
                uint32_t hInU = static_cast<uint32_t>(hIn);
                uint32_t wInU = static_cast<uint32_t>(wIn);
                int64_t curOutIdx = outIdx;

                __VEC_SCOPE__
                {
                    MicroAPI::MaskReg pregOne = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
                    MicroAPI::RegTensor<float> sumReg;
                    MicroAPI::Duplicate(sumReg, 0.0f);

                    for (uint16_t d = dS; d < dE; d++) {
                        for (uint16_t h = hS; h < hE; h++) {
                            for (uint16_t w = wS; w < wE; w++) {
                                uint32_t offset = d * hInU * wInU + h * wInU + w;
                                MicroAPI::RegTensor<float> valReg;

                                if constexpr (IsSameType<T, float>::value) {
                                    auto addr = (__local_mem__ float*)xAddr + offset;
                                    MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(
                                        valReg, addr);
                                } else if constexpr (IsSameType<T, half>::value) {
                                    auto addr = (__local_mem__ half*)xAddr + offset;
                                    MicroAPI::RegTensor<half> regT;
                                    MicroAPI::UnalignReg ureg;
                                    MicroAPI::DataCopyUnAlignPre(ureg, addr);
                                    MicroAPI::DataCopyUnAlign(regT, ureg, addr, 1);
                                    MicroAPI::Cast<float, half, LNC_CASTB2TOB4>(valReg, regT, pregOne);
                                } else {
                                    auto addr = (__local_mem__ bfloat16_t*)xAddr + offset;
                                    MicroAPI::RegTensor<bfloat16_t> regT;
                                    MicroAPI::UnalignReg ureg;
                                    MicroAPI::DataCopyUnAlignPre(ureg, addr);
                                    MicroAPI::DataCopyUnAlign(regT, ureg, addr, 1);
                                    MicroAPI::Cast<float, bfloat16_t, LNC_CASTB2TOB4>(valReg, regT, pregOne);
                                }
                                MicroAPI::Add(sumReg, sumReg, valReg, pregOne);
                            }
                        }
                    }

                    // Multiply by 1/windowSize
                    MicroAPI::RegTensor<float> invReg;
                    MicroAPI::Duplicate(invReg, invWinSize);
                    MicroAPI::Mul(sumReg, sumReg, invReg, pregOne);

                    // Store result
                    if constexpr (IsSameType<T, float>::value) {
                        auto dstAddr = (__local_mem__ float*)outAddr + curOutIdx;
                        MicroAPI::DataCopy<float, MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B32>(
                            dstAddr, sumReg, pregOne);
                    } else if constexpr (IsSameType<T, half>::value) {
                        MicroAPI::RegTensor<half> regOut;
                        MicroAPI::Cast<half, float, LNC_CASTB4TOB2>(regOut, sumReg, pregOne);
                        auto dstAddr = (__local_mem__ half*)outAddr + curOutIdx;
                        MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B16>(
                            dstAddr, regOut, pregOne);
                    } else {
                        MicroAPI::RegTensor<bfloat16_t> regOut;
                        MicroAPI::Cast<bfloat16_t, float, LNC_CASTB4TOB2>(regOut, sumReg, pregOne);
                        auto dstAddr = (__local_mem__ bfloat16_t*)outAddr + curOutIdx;
                        MicroAPI::DataCopy<bfloat16_t, MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B16>(
                            dstAddr, regOut, pregOne);
                    }
                }
                outIdx++;
            }
        }
    }
    inputQue_.FreeTensor(inputLocal);
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dLargeNc<T>::ScalarCopyOut(int64_t ncIdx)
{
    event_t eventIdVtoMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventIdVtoMTE3);
    WaitFlag<HardEvent::V_MTE3>(eventIdVtoMTE3);

    LocalTensor<T> outputLocal = scalarOutBuf_.Get<T>();
    int64_t gmOffset = ncIdx * outDHW_;

    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = static_cast<uint32_t>(outDHW_ * sizeof(T));
    params.srcStride = 0;
    params.dstStride = 0;

    DataCopyPad(yGm_[gmOffset], outputLocal, params);
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dLargeNc<T>::ProcessScalar()
{
    for (int64_t nc = ncStart_; nc < ncEnd_; nc++) {
        ScalarCopyIn(nc);
        ScalarCompute();
        ScalarCopyOut(nc);
    }
}

} // namespace AdaptivePool3d
#endif // ADAPTIVE_AVG_POOL3D_LARGE_NC_H_
