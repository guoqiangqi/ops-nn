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
 * \file general_cumsum_simt.h
 * \brief SIMT kernel for general_cumsum (warp-shuffle + UB cross-warp scan)
 */
#ifndef GENERAL_CUMSUM_SIMT_H
#define GENERAL_CUMSUM_SIMT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "simt_api/asc_simt.h"
#include "simt_api/common_functions.h"
#include "simt_api/device_warp_functions.h"
#include "general_cumsum_tiling_data.h"
#include "general_cumsum_tiling_key.h"

namespace NsGeneralCumsum {
using namespace AscendC;

static constexpr uint32_t WARP_SZ = 32;

template <typename IDX_T>
static constexpr uint32_t THREADS_INNERMOST = (sizeof(IDX_T) == 4) ? 1024 : 512;

template <typename IDX_T>
static constexpr uint32_t THREADS_OUTER = (sizeof(IDX_T) == 4) ? 1024 : 512;

static constexpr uint32_t UB_OFF_SHAPE  = 0;
static constexpr uint32_t UB_OFF_STRIDE = MAX_NDIM;
static constexpr uint32_t UB_OFF_MAGIC  = MAX_NDIM * 2;
static constexpr uint32_t UB_OFF_SHIFT  = MAX_NDIM * 3;
static constexpr uint32_t UB_TOTAL      = MAX_NDIM * 4;

__aicore__ inline int64_t AlignAllocN(int64_t n, int64_t elemSize)
{
    int64_t totalBytes = n * elemSize;
    return ((totalBytes + 31) / 32) * 32 / elemSize;
}

template <typename T> struct CumsumAccumulator { using type = T; };
template <> struct CumsumAccumulator<half> { using type = float; };
template <> struct CumsumAccumulator<bfloat16_t> { using type = float; };
template <> struct CumsumAccumulator<int8_t> { using type = int64_t; };
template <> struct CumsumAccumulator<int16_t> { using type = int64_t; };
template <> struct CumsumAccumulator<int32_t> { using type = int64_t; };
template <> struct CumsumAccumulator<uint8_t> { using type = int64_t; };

// Warp shuffle with boundary mask: asc_shfl_up returns current thread's own var
// when LaneId < delta (out-of-range source), which corrupts Kogge-Stone prefix sum.
// ShflUpMask masks the result to 0 for invalid source lanes, matching the CUDA
// official inclusive scan pattern (shfl_up unconditionally + conditional assignment).
template <typename T>
__simt_callee__ inline T ShflUpMask(T var, uint32_t delta, uint32_t laneId, int32_t width = WARP_SZ)
{
    T result = asc_shfl_up(var, delta, width);
    if (laneId < delta) result = static_cast<T>(0);
    return result;
}

// ====================== VF Kernel A: Innermost with warp-shuffle two-level scan ======================
template <typename InT, typename OutT, typename IDX_T>
__simt_vf__ __aicore__ __launch_bounds__(THREADS_INNERMOST<IDX_T>)
inline void OpCumsumInnermost(
    IDX_T totalElements, __gm__ InT* x, __gm__ OutT* y,
    IDX_T scanDimSize, IDX_T perCoreScanLines,
    int32_t needCoreNum, IDX_T lastCoreScanLines,
    __ubuf__ typename CumsumAccumulator<InT>::type* ubWarpBuf)
{
    using AccT = typename CumsumAccumulator<InT>::type;
    uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    constexpr uint32_t TIDX = static_cast<uint32_t>(THREADS_INNERMOST<IDX_T>);
    constexpr uint32_t NUM_WARPS = TIDX / WARP_SZ;
    uint32_t warpId = tid / WARP_SZ;
    uint32_t laneId = tid % WARP_SZ;

    IDX_T startScanLine = static_cast<IDX_T>(blockIdx.x) * perCoreScanLines;
    IDX_T numScanLines = (blockIdx.x == needCoreNum - 1)
                         ? lastCoreScanLines : perCoreScanLines;
    IDX_T perThreadElems = (scanDimSize + static_cast<IDX_T>(TIDX) - 1) / static_cast<IDX_T>(TIDX);

    for (IDX_T li = 0; li < numScanLines; li++) {
        IDX_T baseOffset = (startScanLine + li) * scanDimSize;
        IDX_T myS = baseOffset + static_cast<IDX_T>(tid) * perThreadElems;
        IDX_T myE = baseOffset + (static_cast<IDX_T>(tid) + 1) * perThreadElems;
        if (myE > baseOffset + scanDimSize) myE = baseOffset + scanDimSize;
        if (myS >= myE) myS = myE;

        AccT localSum = static_cast<AccT>(0);
        for (IDX_T pos = myS; pos < myE; pos++) {
            localSum += static_cast<AccT>(x[pos]);
            y[pos] = static_cast<OutT>(localSum);
        }

        AccT warpPrefix = localSum;
        warpPrefix += ShflUpMask(warpPrefix, 1,  laneId);
        warpPrefix += ShflUpMask(warpPrefix, 2,  laneId);
        warpPrefix += ShflUpMask(warpPrefix, 4,  laneId);
        warpPrefix += ShflUpMask(warpPrefix, 8,  laneId);
        warpPrefix += ShflUpMask(warpPrefix, 16, laneId);

        if (laneId == WARP_SZ - 1) {
            ubWarpBuf[warpId] = warpPrefix;
        }
        __syncthreads();

        for (uint32_t offset = 1; offset < NUM_WARPS; offset <<= 1) {
            if (warpId >= offset) {
                ubWarpBuf[warpId] += ubWarpBuf[warpId - offset];
            }
            __syncthreads();
        }

        AccT interWarpCarry = (warpId > 0) ? ubWarpBuf[warpId - 1] : static_cast<AccT>(0);
        AccT intraWarpCarry = warpPrefix - localSum;
        AccT carry = interWarpCarry + intraWarpCarry;

        if (carry != static_cast<AccT>(0) && myS < myE) {
            for (IDX_T pos = myS; pos < myE; pos++) {
                y[pos] = static_cast<OutT>(static_cast<AccT>(y[pos]) + carry);
            }
        }
        __syncthreads();
    }
}

// ====================== VF Kernel B: Outer Dim Scan (all arrays in UB) ======================
template <typename InT, typename OutT, typename IDX_T>
__simt_vf__ __aicore__ __launch_bounds__(THREADS_OUTER<IDX_T>)
inline void OpCumsumOuter(
    __gm__ InT* x, __gm__ OutT* y,
    IDX_T scanDimSize, IDX_T perCoreScanLines,
    int32_t needCoreNum, IDX_T lastCoreScanLines,
    IDX_T scanStride, int32_t dim, int32_t ndim,
    __ubuf__ int64_t* ub)
{
    using AccT = typename CumsumAccumulator<InT>::type;
    uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    constexpr IDX_T TIDX = static_cast<IDX_T>(THREADS_OUTER<IDX_T>);

    IDX_T startScanLine = static_cast<IDX_T>(blockIdx.x) * perCoreScanLines;
    IDX_T numScanLines = (blockIdx.x == needCoreNum - 1)
                         ? lastCoreScanLines : perCoreScanLines;

    for (IDX_T k = 0; ; k++) {
        IDX_T scanLineIdx = static_cast<IDX_T>(tid) + k * TIDX;
        if (scanLineIdx >= numScanLines) break;
        IDX_T globalIdx = startScanLine + scanLineIdx;

        // R002: UintDiv fast coordinate decoding — all array data in UB
        IDX_T baseOffset = 0;
        uint64_t idx = static_cast<uint64_t>(globalIdx);
        for (int32_t d = ndim - 1; d >= 0; d--) {
            if (d == dim) continue;
            IDX_T dimSize  = static_cast<IDX_T>(ub[UB_OFF_SHAPE + d]);
            uint64_t magic = static_cast<uint64_t>(ub[UB_OFF_MAGIC + d]);
            uint64_t shift = static_cast<uint64_t>(ub[UB_OFF_SHIFT + d]);
            uint64_t quotient = Simt::UintDiv(idx, magic, shift);
            uint64_t coord    = idx - quotient * static_cast<uint64_t>(dimSize);
            baseOffset += static_cast<IDX_T>(coord) * static_cast<IDX_T>(ub[UB_OFF_STRIDE + d]);
            idx = quotient;
        }

        AccT acc = static_cast<AccT>(0);
        for (IDX_T j = 0; j < scanDimSize; j++) {
            IDX_T pos = baseOffset + j * scanStride;
            acc += static_cast<AccT>(x[pos]);
            y[pos] = static_cast<OutT>(acc);
        }
    }
}

// ====================== Process Dispatch ======================
template <typename InT, typename OutT, typename IDX_T>
__aicore__ inline void ProcessInnermostIdx(GM_ADDR x, GM_ADDR y, GM_ADDR tiling,
                                            const GeneralCumsumTilingData* tilingData,
                                            LocalMemAllocator<Hardware::UB>& ubAlloc)
{
    int64_t n = tilingData->totalElements;
    if (n <= 0) return;

    __gm__ InT* xGm = reinterpret_cast<__gm__ InT*>(x);
    __gm__ OutT* yGm = reinterpret_cast<__gm__ OutT*>(y);

    using AccT = typename CumsumAccumulator<InT>::type;
    constexpr uint32_t NUM_WARPS = THREADS_INNERMOST<IDX_T> / WARP_SZ;
    LocalTensor<AccT> warpBufTensor = ubAlloc.Alloc<AccT>(AlignAllocN(NUM_WARPS, sizeof(AccT)));
    __ubuf__ AccT* ubWarpBuf = (__ubuf__ AccT*)warpBufTensor.GetPhyAddr();

    constexpr uint32_t TIDX = THREADS_INNERMOST<IDX_T>;
    asc_vf_call<OpCumsumInnermost<InT, OutT, IDX_T>>(
        dim3(TIDX), static_cast<IDX_T>(n), xGm, yGm,
        static_cast<IDX_T>(tilingData->scanDimSize),
        static_cast<IDX_T>(tilingData->perCoreScanLines),
        tilingData->needCoreNum,
        static_cast<IDX_T>(tilingData->lastCoreScanLines),
        ubWarpBuf);
}

template <typename InT, typename OutT>
__aicore__ inline void ProcessInnermost(GM_ADDR x, GM_ADDR y, GM_ADDR tiling,
                                         const GeneralCumsumTilingData* tilingData,
                                         LocalMemAllocator<Hardware::UB>& ubAlloc)
{
    int64_t n = tilingData->totalElements;
    if (n <= 0) return;

    if (n <= static_cast<int64_t>(INT32_MAX)) {
        ProcessInnermostIdx<InT, OutT, int32_t>(x, y, tiling, tilingData, ubAlloc);
    } else {
        ProcessInnermostIdx<InT, OutT, int64_t>(x, y, tiling, tilingData, ubAlloc);
    }
}

template <typename InT, typename OutT>
__aicore__ inline void ProcessOuter(GM_ADDR x, GM_ADDR y, GM_ADDR tiling,
                                     const GeneralCumsumTilingData* tilingData,
                                     LocalMemAllocator<Hardware::UB>& ubAlloc)
{
    int64_t n = tilingData->totalElements;
    if (n <= 0) return;

    __gm__ InT* xGm = reinterpret_cast<__gm__ InT*>(x);
    __gm__ OutT* yGm = reinterpret_cast<__gm__ OutT*>(y);

    LocalTensor<int64_t> ubBufTensor = ubAlloc.Alloc<int64_t>(AlignAllocN(UB_TOTAL, sizeof(int64_t)));
    __ubuf__ int64_t* ubBuf = (__ubuf__ int64_t*)ubBufTensor.GetPhyAddr();

    uint64_t magic, shift;
    for (int32_t i = 0; i < tilingData->ndim; i++) {
        ubBuf[UB_OFF_SHAPE + i]  = tilingData->shape[i];
        ubBuf[UB_OFF_STRIDE + i] = tilingData->stride[i];
        GetUintDivMagicAndShift(magic, shift, static_cast<uint64_t>(tilingData->shape[i]));
        ubBuf[UB_OFF_MAGIC + i] = static_cast<int64_t>(magic);
        ubBuf[UB_OFF_SHIFT + i] = static_cast<int64_t>(shift);
    }

    DataSyncBarrier<MemDsbT::UB>();

    if (n <= static_cast<int64_t>(INT32_MAX)) {
        constexpr uint32_t TIDX = THREADS_OUTER<int32_t>;
        asc_vf_call<OpCumsumOuter<InT, OutT, int32_t>>(
            dim3(TIDX), xGm, yGm,
            static_cast<int32_t>(tilingData->scanDimSize),
            static_cast<int32_t>(tilingData->perCoreScanLines),
            tilingData->needCoreNum,
            static_cast<int32_t>(tilingData->lastCoreScanLines),
            static_cast<int32_t>(tilingData->scanStride),
            tilingData->dim, tilingData->ndim,
            ubBuf);
    } else {
        constexpr uint32_t TIDX = THREADS_OUTER<int64_t>;
        asc_vf_call<OpCumsumOuter<InT, OutT, int64_t>>(
            dim3(TIDX), xGm, yGm,
            tilingData->scanDimSize,
            tilingData->perCoreScanLines,
            tilingData->needCoreNum,
            tilingData->lastCoreScanLines,
            tilingData->scanStride,
            tilingData->dim, tilingData->ndim,
            ubBuf);
    }
}

} // namespace NsGeneralCumsum
#endif
