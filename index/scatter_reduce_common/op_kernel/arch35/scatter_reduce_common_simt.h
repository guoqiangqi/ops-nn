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
 * \file scatter_reduce_common_simt.h
 * \brief SIMT atomic scatter-reduce kernel for the non-nd ScatterMax/Min ops. Independent of scatter_add.
 *        For each index entry m: var[indices[m]] (slice of sliceSize elems) = reduce(var[...], updates[m]).
 */
#ifndef SCATTER_REDUCE_COMMON_SIMT_H
#define SCATTER_REDUCE_COMMON_SIMT_H

#include "scatter_reduce_common_struct.h"
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

namespace ScatterReduceCommon {
using namespace AscendC;

constexpr uint32_t THREAD_NUM = 1024;
constexpr uint32_t THREAD_NUM_LAUNCH_BOUND = 1024;
constexpr int64_t DOUBLE_BUFFER = 2;

__aicore__ inline uint32_t RoundUp32(uint32_t x)
{
    return (x + 31U) / 32U * 32U;
}

// CAS-based atomic multiply/divide (no native asc_atomic_mul/div). Supported for float/int32
// (asc_atomic_cas has __gm__ float*/int32_t* overloads). The retry loop converges regardless of
// the initial read freshness, and mul/div over a row are order-independent so the result is
// deterministic up to fp rounding.
template <typename T>
__simt_callee__ inline void AtomicMulCas(__gm__ T* addr, T val)
{
    T cur = *addr;
    T prev;
    do {
        prev = cur;
        cur = asc_atomic_cas(addr, prev, static_cast<T>(prev * val));
    } while (cur != prev);
}

template <typename T>
__simt_callee__ inline void AtomicDivCas(__gm__ T* addr, T val)
{
    T cur = *addr;
    T prev;
    do {
        prev = cur;
        cur = asc_atomic_cas(addr, prev, static_cast<T>(prev / val));
    } while (cur != prev);
}

template <typename T>
__simt_callee__ inline void AtomicMaxCas(__gm__ T* addr, T val)
{
    T cur = *addr;
    T prev;
    do {
        prev = cur;
        cur = asc_atomic_cas(addr, prev, prev > val ? prev : val);
    } while (cur != prev);
}

template <typename T>
__simt_callee__ inline void AtomicMinCas(__gm__ T* addr, T val)
{
    T cur = *addr;
    T prev;
    do {
        prev = cur;
        cur = asc_atomic_cas(addr, prev, prev < val ? prev : val);
    } while (cur != prev);
}

// SIMT VF: each thread reduces update elements of the current UB tile into var atomically.
// idxLocalAddr holds the index entries covering this tile (starting at indiceOffSet).
template <typename INDICES_T, typename PARAMS_T, typename ADDR_T, uint8_t Mode>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM_LAUNCH_BOUND) inline void SimtComputeReduce(
    __local_mem__ INDICES_T* idxLocalAddr, __local_mem__ PARAMS_T* xLocalAddr, __gm__ PARAMS_T* outputGmAddr,
    const uint32_t currUbTilingSize, const ADDR_T xOffSet, const ADDR_T sliceSize, const ADDR_T indiceOffSet,
    const ADDR_T varFirstDim)
{
    for (uint32_t index = threadIdx.x; index < currUbTilingSize; index += blockDim.x) {
        ADDR_T globalIdx = xOffSet + index;            // global update-element position
        ADDR_T m = globalIdx / sliceSize;              // which index entry
        ADDR_T sliceOff = globalIdx - m * sliceSize;   // offset within the slice
        INDICES_T idxVal = idxLocalAddr[m - indiceOffSet];
        if (idxVal < 0 || static_cast<ADDR_T>(idxVal) >= varFirstDim) {
            continue;                                  // out-of-bound index: skip
        }
        ADDR_T dstIndex = static_cast<ADDR_T>(idxVal) * sliceSize + sliceOff;
        if constexpr (Mode == MODE_MAX) {
            AtomicMaxCas(outputGmAddr + dstIndex, xLocalAddr[index]);
        } else if constexpr (Mode == MODE_MIN) {
            AtomicMinCas(outputGmAddr + dstIndex, xLocalAddr[index]);
        } else if constexpr (Mode == MODE_MUL) {
            AtomicMulCas(outputGmAddr + dstIndex, xLocalAddr[index]);
        } else if constexpr (Mode == MODE_DIV) {
            AtomicDivCas(outputGmAddr + dstIndex, xLocalAddr[index]);
        }
    }
}

template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
class ScatterReduceSimt {
public:
    __aicore__ inline ScatterReduceSimt(const ScatterReduceSimtTilingData& tilingData, TPipe& pipe)
        : pipe_(pipe), tiling_(tilingData) {}
    __aicore__ inline void Init(GM_ADDR var, GM_ADDR indices, GM_ADDR updates);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ComputeData();
    __aicore__ inline void CopyIn(LocalTensor<INDICES_T>& idxLocal, LocalTensor<PARAMS_T>& xLocal);

    TPipe& pipe_;
    const ScatterReduceSimtTilingData& tiling_;
    GlobalTensor<INDICES_T> idxGm_;
    GlobalTensor<PARAMS_T> xGm_;       // updates
    GlobalTensor<PARAMS_T> outputGm_;  // var (in-place reduce target)
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueIdx_, inQueX_;
    uint32_t blockIdx_{0};
    ADDR_T xBlockOffSet_{0};
    ADDR_T currBlockTilingSize_{0};
    uint32_t ubTilingSize_{0};
    uint32_t currUbTilingSize_{0};
    ADDR_T xOffSet_{0};
    ADDR_T indiceOffSet_{0};
    uint32_t currIdxTilingSize_{0};
};

template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::Init(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates)
{
    if (tiling_.sliceSize == 0) {
        return;
    }
    blockIdx_ = GetBlockIdx();
    xBlockOffSet_ = static_cast<ADDR_T>(tiling_.blockTilingSize) * blockIdx_;
    if (blockIdx_ == tiling_.blockNum - 1) {
        currBlockTilingSize_ = tiling_.tailBlockTilingSize;
    } else {
        currBlockTilingSize_ = tiling_.blockTilingSize;
    }
    ubTilingSize_ = static_cast<uint32_t>(tiling_.ubTilingSize);
    if (currBlockTilingSize_ <= tiling_.ubTilingSize) {
        ubTilingSize_ = static_cast<uint32_t>(currBlockTilingSize_);
    }
    idxGm_.SetGlobalBuffer((__gm__ INDICES_T*)indices);
    xGm_.SetGlobalBuffer((__gm__ PARAMS_T*)updates);
    outputGm_.SetGlobalBuffer((__gm__ PARAMS_T*)var);
    // indices covering one UB tile: at most ubTilingSize/sliceSize + 2 rows (straddling rows)
    uint32_t idxUb = static_cast<uint32_t>(ubTilingSize_ / tiling_.sliceSize + 2);
    pipe_.InitBuffer(inQueX_, DOUBLE_BUFFER, RoundUp32(ubTilingSize_ * sizeof(PARAMS_T)));
    pipe_.InitBuffer(inQueIdx_, DOUBLE_BUFFER, RoundUp32(idxUb * sizeof(INDICES_T)));
}

template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::Process()
{
    if (tiling_.sliceSize == 0 || blockIdx_ >= tiling_.blockNum) {
        return;
    }
    ADDR_T ubLoopCnt = (currBlockTilingSize_ + ubTilingSize_ - 1) / ubTilingSize_;
    for (ADDR_T i = 0; i < ubLoopCnt; i++) {
        currUbTilingSize_ = (i == ubLoopCnt - 1) ?
            static_cast<uint32_t>(currBlockTilingSize_ - i * ubTilingSize_) : ubTilingSize_;
        xOffSet_ = xBlockOffSet_ + i * ubTilingSize_;
        ComputeData();
    }
}

template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::ComputeData()
{
    indiceOffSet_ = xOffSet_ / tiling_.sliceSize;
    ADDR_T lastRow = (xOffSet_ + currUbTilingSize_ - 1) / tiling_.sliceSize;
    currIdxTilingSize_ = static_cast<uint32_t>(lastRow - indiceOffSet_ + 1);
    LocalTensor<INDICES_T> idxLocal = inQueIdx_.AllocTensor<INDICES_T>();
    LocalTensor<PARAMS_T> xLocal = inQueX_.AllocTensor<PARAMS_T>();
    CopyIn(idxLocal, xLocal);
    asc_vf_call<SimtComputeReduce<INDICES_T, PARAMS_T, ADDR_T, Mode>>(
        dim3(THREAD_NUM), (__local_mem__ INDICES_T*)idxLocal.GetPhyAddr(),
        (__local_mem__ PARAMS_T*)xLocal.GetPhyAddr(), (__gm__ PARAMS_T*)outputGm_.GetPhyAddr(),
        currUbTilingSize_, xOffSet_, static_cast<ADDR_T>(tiling_.sliceSize), indiceOffSet_,
        static_cast<ADDR_T>(tiling_.varFirstDim));
    inQueIdx_.FreeTensor(idxLocal);
    inQueX_.FreeTensor(xLocal);
}

template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::CopyIn(
    LocalTensor<INDICES_T>& idxLocal, LocalTensor<PARAMS_T>& xLocal)
{
    DataCopyExtParams idxCopyParams{1, static_cast<uint32_t>(currIdxTilingSize_ * sizeof(INDICES_T)), 0, 0, 0};
    DataCopyPadExtParams<INDICES_T> idxPadParams{false, 0, 0, 0};
    DataCopyPad(idxLocal, idxGm_[indiceOffSet_], idxCopyParams, idxPadParams);
    DataCopyExtParams xCopyParams{1, static_cast<uint32_t>(currUbTilingSize_ * sizeof(PARAMS_T)), 0, 0, 0};
    DataCopyPadExtParams<PARAMS_T> xPadParams{false, 0, 0, 0};
    DataCopyPad(xLocal, xGm_[xOffSet_], xCopyParams, xPadParams);
    inQueIdx_.EnQue(idxLocal);
    inQueX_.EnQue(xLocal);
    inQueIdx_.DeQue<INDICES_T>();
    inQueX_.DeQue<PARAMS_T>();
}
}  // namespace ScatterReduceCommon

#endif  // SCATTER_REDUCE_COMMON_SIMT_H
