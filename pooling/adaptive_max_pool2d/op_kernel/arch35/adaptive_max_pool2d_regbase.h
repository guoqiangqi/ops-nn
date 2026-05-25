/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ADAPTIVE_MAX_POOL2D_H
#define ADAPTIVE_MAX_POOL2D_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adaptive_max_pool2d_tiling_data_regbase.h"
#include "adaptive_max_pool2d_tiling_key.h"
#include <type_traits>

namespace NsAdaptiveMaxPool2d {

using namespace AscendC;

constexpr uint32_t ALIGN_BYTES = 32;
constexpr uint32_t ALIGN_ELEMS_FP32 = ALIGN_BYTES / sizeof(float);   // 8
constexpr uint32_t ALIGN_ELEMS_FP16 = ALIGN_BYTES / sizeof(half);    // 16
constexpr uint32_t OUT_BATCH_SIZE = 1024;
constexpr uint32_t DOUBLE_BUFFER = 2;

// Helper: round up to alignment granularity based on element size
template <typename T>
__aicore__ inline uint32_t AlignUpElemsT(uint32_t n)
{
    constexpr uint32_t alignElems = ALIGN_BYTES / sizeof(T);
    return ((n + alignElems - 1) / alignElems) * alignElems;
}

// Legacy non-template version (assumes fp32)
__aicore__ inline uint32_t AlignUpElems(uint32_t n)
{
    return ((n + ALIGN_ELEMS_FP32 - 1) / ALIGN_ELEMS_FP32) * ALIGN_ELEMS_FP32;
}

// ============================================================================
// Base class: framework (Init, CopyIn, CopyOut, coordinate decode)
// ============================================================================
template <typename T_X, typename T_IDX>
class AdaptiveMaxPool2dBase {
public:
    __aicore__ inline AdaptiveMaxPool2dBase() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR indices,
                                 GM_ADDR workspace,
                                 const AdaptiveMaxPool2dTilingDataRegBase* tilingData);

    // CopyIn a 2D window region from GM to UB using NdDma
__aicore__ inline void CopyInWindow(uint64_t ncIdx, uint64_t hStart,
                                     uint64_t wStart, uint32_t curKH, uint32_t curKW);

    __aicore__ inline void CopyOut();

    // Decode globalIdx -> (nc, oh, ow)
    __aicore__ inline void DecodeOutputIdx(uint64_t globalIdx,
                                            uint64_t& nc, uint64_t& oh, uint64_t& ow);

    // Calculate window bounds for output position (oh, ow)
    __aicore__ inline void CalcWindowBounds(uint64_t oh, uint64_t ow,
                                             uint64_t& hStart, uint64_t& hEnd,
                                             uint64_t& wStart, uint64_t& wEnd);

    // Scalar: flat UB index -> real input HxW index
    // ubRowStride is the UB row stride in elements (= AlignUpElems(curKW))
    __aicore__ inline int32_t FlatToRealIndex(
        int32_t flatIdx, uint32_t ubRowStride, uint32_t curKW,
        uint32_t hBase, uint32_t wStart);

    TPipe pipe_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> inputQue_;
    TQue<QuePosition::VECOUT, 1> outputValQue_;
    TQue<QuePosition::VECOUT, 1> outputIdxQue_;

    LocalTensor<T_X> outputValLocal_;
    LocalTensor<T_IDX> outputIdxLocal_;

    GlobalTensor<T_X> xGm_;
    GlobalTensor<T_X> yGm_;
    GlobalTensor<T_IDX> idxGm_;

    const AdaptiveMaxPool2dTilingDataRegBase* tilingData_ = nullptr;

    uint64_t beginIdx_ = 0;
    uint64_t endIdx_ = 0;
    uint64_t outCount_ = 0;
    uint64_t gmOutOffset_ = 0;
};

// ============================================================================
// Init
// ============================================================================
template <typename T_X, typename T_IDX>
__aicore__ inline void AdaptiveMaxPool2dBase<T_X, T_IDX>::Init(
    GM_ADDR x, GM_ADDR y, GM_ADDR indices,
    GM_ADDR workspace,
    const AdaptiveMaxPool2dTilingDataRegBase* tilingData)
{
    tilingData_ = tilingData;

    // Multi-core split: compute beginIdx_ and endIdx_
    uint32_t blockIdx = AscendC::GetBlockIdx();
    if (blockIdx < tilingData_->blockTail) {
        beginIdx_ = blockIdx * (tilingData_->blockFactor + 1);
        endIdx_ = beginIdx_ + tilingData_->blockFactor + 1;
    } else {
        beginIdx_ = blockIdx * tilingData_->blockFactor + tilingData_->blockTail;
        endIdx_ = beginIdx_ + tilingData_->blockFactor;
    }
    if (endIdx_ > tilingData_->totalOutputIdx) {
        endIdx_ = tilingData_->totalOutputIdx;
    }

    // Setup GM tensors
    xGm_.SetGlobalBuffer((__gm__ T_X*)x);
    yGm_.SetGlobalBuffer((__gm__ T_X*)y);
    idxGm_.SetGlobalBuffer((__gm__ T_IDX*)indices);

    // Initialize UB buffers
    pipe_.InitBuffer(inputQue_, DOUBLE_BUFFER, tilingData_->maxCount * sizeof(T_X));
    pipe_.InitBuffer(outputValQue_, 1, tilingData_->outBatchSize * sizeof(T_X));
    pipe_.InitBuffer(outputIdxQue_, 1, tilingData_->outBatchSize * sizeof(T_IDX));

    outputValLocal_ = outputValQue_.template AllocTensor<T_X>();
    outputIdxLocal_ = outputIdxQue_.template AllocTensor<T_IDX>();

    outCount_ = 0;
    gmOutOffset_ = beginIdx_;
}

// ============================================================================
// DecodeOutputIdx
// ============================================================================
template <typename T_X, typename T_IDX>
__aicore__ inline void AdaptiveMaxPool2dBase<T_X, T_IDX>::DecodeOutputIdx(
    uint64_t globalIdx, uint64_t& nc, uint64_t& oh, uint64_t& ow)
{
    uint32_t hwOut = tilingData_->hOutDim * tilingData_->wOutDim;
    nc = globalIdx / hwOut;
    uint32_t rem = globalIdx % hwOut;
    oh = rem / tilingData_->wOutDim;
    ow = rem % tilingData_->wOutDim;
}

// ============================================================================
// CalcWindowBounds
// ============================================================================
template <typename T_X, typename T_IDX>
__aicore__ inline void AdaptiveMaxPool2dBase<T_X, T_IDX>::CalcWindowBounds(
    uint64_t oh, uint64_t ow,
    uint64_t& hStart, uint64_t& hEnd,
    uint64_t& wStart, uint64_t& wEnd)
{
    uint64_t H = tilingData_->hInDim;
    uint64_t W = tilingData_->wInDim;
    uint64_t outH = tilingData_->hOutDim;
    uint64_t outW = tilingData_->wOutDim;

    hStart = (oh * H) / outH;
    hEnd = ((oh + 1) * H + outH - 1) / outH;
    wStart = (ow * W) / outW;
    wEnd = ((ow + 1) * W + outW - 1) / outW;
}

// ============================================================================
// FlatToRealIndex -- scalar coordinate conversion in __aicore__ context
// ubRowStride = AlignUpElems(curKW), i.e. padded row width in UB
// curKW = actual (unpadded) window width
// ============================================================================
template <typename T_X, typename T_IDX>
__aicore__ inline int32_t AdaptiveMaxPool2dBase<T_X, T_IDX>::FlatToRealIndex(
    int32_t flatIdx, uint32_t ubRowStride, uint32_t curKW,
    uint32_t hBase, uint32_t wStart)
{
    if (flatIdx < 0) return 0;
    uint32_t uf = (uint32_t)flatIdx;
    uint32_t localH = uf / ubRowStride;
    uint32_t localW = uf % ubRowStride;
    // Clamp localW to actual window width (padding lanes should not win,
    // but defensive clamping just in case)
    if (localW >= curKW) localW = curKW - 1;
    uint32_t realH = hBase + localH;
    uint32_t realW = wStart + localW;
    return (int32_t)(realH * tilingData_->wInDim + realW);
}

// ============================================================================
// CopyInWindow -- Copy 2D window from GM to UB using DataCopyPad
//
// On arch35, DataCopyPad pads each UB destination row to 32B alignment.
// We use rightPadding filled with -inf so padded lanes never win the max
// reduction.  The caller must use ubRowElems = AlignUpElems(curKW)
// as the row stride when interpreting the UB layout.
// ============================================================================
template <typename T_X, typename T_IDX>
__aicore__ inline void AdaptiveMaxPool2dBase<T_X, T_IDX>::CopyInWindow(
    uint64_t ncIdx, uint64_t hStart, uint64_t wStart,
    uint32_t curKH, uint32_t curKW)
{
    LocalTensor<T_X> xLocal = inputQue_.template AllocTensor<T_X>();

    uint64_t planeOffset = ncIdx * tilingData_->hInDim * tilingData_->wInDim;
    uint32_t typeSize = static_cast<uint32_t>(sizeof(T_X));
    uint32_t rowBytes = curKW * typeSize;
    uint32_t wInDim = tilingData_->wInDim;

    // Compute rightPadding: pad each row to 32B-aligned element count
    uint32_t ubRowElems = AlignUpElemsT<T_X>(curKW);
    uint8_t rPad = static_cast<uint8_t>(ubRowElems - curKW);

    // Use DataCopyPad with blockCount=curKH for 2D strided copy
    DataCopyExtParams copyParams;
    copyParams.blockCount = static_cast<uint16_t>(curKH);
    copyParams.blockLen = rowBytes;
    // srcStride: gap between consecutive source rows in bytes (GM stride - row width)
    copyParams.srcStride = (int64_t)((wInDim - curKW) * typeSize);
    // dstStride: 0 means DMA uses AlignUp(burstLength + padLength, 32) as UB row stride
    copyParams.dstStride = 0;

    // Pad params: rightPadding filled with -inf so padding never wins max
    T_X negInfVal;
    if constexpr (std::is_same<T_X, half>::value) {
        uint16_t bits = 0xFC00u;
        negInfVal = *reinterpret_cast<half*>(&bits);
    } else if constexpr (std::is_same<T_X, bfloat16_t>::value) {
        uint16_t bits = 0xFF80u;
        negInfVal = *reinterpret_cast<bfloat16_t*>(&bits);
    } else {
        uint32_t bits = 0xFF800000u;
        negInfVal = *reinterpret_cast<T_X*>(&bits);
    }

    DataCopyPadExtParams<T_X> padParams;
    padParams.isPad = (rPad > 0);
    padParams.leftPadding = 0;
    padParams.rightPadding = rPad;
    padParams.paddingValue = negInfVal;

    uint64_t gmOffset = planeOffset + hStart * wInDim + wStart;
    DataCopyPad(xLocal, xGm_[gmOffset], copyParams, padParams);

    inputQue_.EnQue(xLocal);
}

// ============================================================================
// CopyOut -- flush output buffer to GM using DataCopyPad for alignment safety
// For int64 indices: indices are stored as int32 in the output buffer during
// compute (for cross-chunk merge), and widened to int64 during CopyOut.
// ============================================================================
template <typename T_X, typename T_IDX>
__aicore__ inline void AdaptiveMaxPool2dBase<T_X, T_IDX>::CopyOut()
{
    if (outCount_ == 0) return;

    // Ensure Vector writes to output buffers are complete before MTE3 reads
    event_t eventIDVToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventIDVToMTE3);
    WaitFlag<HardEvent::V_MTE3>(eventIDVToMTE3);

    // Use DataCopyPad to handle non-32B-aligned GM offsets safely
    DataCopyExtParams copyParamsVal;
    copyParamsVal.blockCount = 1;
    copyParamsVal.blockLen = outCount_ * static_cast<uint32_t>(sizeof(T_X));
    copyParamsVal.srcStride = 0;
    copyParamsVal.dstStride = 0;
    DataCopyPad(yGm_[gmOutOffset_], outputValLocal_, copyParamsVal);

    if constexpr (std::is_same<T_IDX, int64_t>::value) {
        // For int64 indices: widen int32 -> int64 before writing to GM.
        // int32 values are stored at ReinterpretCast<int32_t> positions [0..outCount_-1].
        // Must widen from back to front to avoid overwriting unread int32 values,
        // since each int64 slot (8 bytes) covers two int32 slots (4 bytes each).
        for (int32_t i = static_cast<int32_t>(outCount_) - 1; i >= 0; --i) {
            int32_t idx32 = outputIdxLocal_.template ReinterpretCast<int32_t>().GetValue(
                static_cast<uint32_t>(i));
            outputIdxLocal_.SetValue(static_cast<uint32_t>(i), static_cast<int64_t>(idx32));
        }
        event_t eventIDSToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
        SetFlag<HardEvent::S_MTE3>(eventIDSToMTE3);
        WaitFlag<HardEvent::S_MTE3>(eventIDSToMTE3);

        DataCopyExtParams copyParamsIdx;
        copyParamsIdx.blockCount = 1;
        copyParamsIdx.blockLen = outCount_ * static_cast<uint32_t>(sizeof(int64_t));
        copyParamsIdx.srcStride = 0;
        copyParamsIdx.dstStride = 0;
        DataCopyPad(idxGm_[gmOutOffset_], outputIdxLocal_, copyParamsIdx);
    } else {
        DataCopyExtParams copyParamsIdx;
        copyParamsIdx.blockCount = 1;
        copyParamsIdx.blockLen = outCount_ * static_cast<uint32_t>(sizeof(T_IDX));
        copyParamsIdx.srcStride = 0;
        copyParamsIdx.dstStride = 0;
        DataCopyPad(idxGm_[gmOutOffset_], outputIdxLocal_, copyParamsIdx);
    }

    gmOutOffset_ += outCount_;
    outCount_ = 0;
}

} // namespace NsAdaptiveMaxPool2d

#endif // ADAPTIVE_MAX_POOL2D_H
