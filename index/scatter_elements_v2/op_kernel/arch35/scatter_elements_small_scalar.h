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
 * \file scatter_elements_small_scalar.h
 * \brief CB12: small-M non-SIMT path (DataCopyPad staging + scalar UB read + DCache-bypass store).
 *
 * Design reference: docs/DESIGN.md 6.6.  Only reduction=none / deterministic=0 / rank<=4 /
 * allAxis<=8192 / dim!=rank-1 inputs are routed here by the arch35 tiling (TilingKey 41xxxxx).
 * The kernel deliberately has no SIMT VF, no SyncAll and no tiling UB staging: one AIV scalar
 * stream per core, a single coalesced DMA of idx/updates into UB, then one scalar store per
 * element that bypasses DCache (`asc_store_dev`) so multi-core writes cannot overwrite each
 * other at cache line granularity.
 *
 * Two offset paths:
 *   lin  - indices only span the last axis (all leading extents are 1); off = v*dimStride + i
 *          (i is the last-axis coordinate; dim==rank-1 contributes 0).  Staged values are
 *          written by a SIMT VF with `asc_stcg` (L2-only store): per-core scalar store issue
 *          was the residual bottleneck (probe combo-CB13: 2.9->1.8us on case4, 3.4->1.8us
 *          on case8).
 *   gen  - generic rank<=4 odometer (no per-element div/mod), used by the boundary cases.
 * `dim == rank-1` is excluded by tiling: every store then lands in one contiguous hot row and the
 * scalar stream serialises on that row's cache lines (measured 2x slower than the SIMT path).
 */

#ifndef ASCENDC_SCATTER_ELEMENTS_V2_SMALL_SCALAR_H_
#define ASCENDC_SCATTER_ELEMENTS_V2_SMALL_SCALAR_H_

#include <type_traits>

#include "kernel_operator.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "c_api/scalar_compute/scalar_store.h"
#include "c_api/scalar_compute/scalar_load.h"
#include "simt_api/asc_simt.h"

namespace ScatterElements {
using namespace AscendC;

constexpr int64_t SMALL_SCALAR_MAX_RANK = 4;
constexpr int64_t SMALL_SCALAR_UB_ALIGN = 32;

__aicore__ inline int64_t SmallScalarAlign32(int64_t value)
{
    return (value + SMALL_SCALAR_UB_ALIGN - 1) / SMALL_SCALAR_UB_ALIGN * SMALL_SCALAR_UB_ALIGN;
}

/**
 * @brief Bit-width view of a data element.  The scalar path only copies bits (reduction=none),
 *        so bf16/fp16/fp32 can all use their unsigned integer view without any conversion.
 */
template <uint32_t BYTES>
struct SmallScalarValType;
template <>
struct SmallScalarValType<1> {
    using type = uint8_t;
};
template <>
struct SmallScalarValType<2> {
    using type = uint16_t;
};
template <>
struct SmallScalarValType<4> {
    using type = uint32_t;
};
template <>
struct SmallScalarValType<8> {
    using type = uint64_t;
};

constexpr uint32_t SMALL_SCALAR_THREADS = 512;

/**
 * @brief Linear-offset scatter for one core's staged chunk.  `asc_stcg` bypasses DCache so two
 *        cores writing the same cache line cannot lose each other's update (CB12 §4 note 2).
 */
template <typename VAL_T, typename IDX_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(SMALL_SCALAR_THREADS) inline void SmallScalarLinVf(
    __ubuf__ IDX_T* idxUb, __ubuf__ VAL_T* updUb, __gm__ VAL_T* y, int64_t count, int64_t begin, int64_t dimStride,
    bool dimIsLast)
{
    for (int64_t j = threadIdx.x; j < count; j += blockDim.x) {
        const int64_t v = static_cast<int64_t>(idxUb[j]);
        const int64_t off = v * dimStride + (dimIsLast ? 0 : (begin + j));
        asc_stcg(y + off, updUb[j]);
    }
}

template <typename VAL_T, typename IDX_T>
class KernelScatterElementsSmallScalar {
public:
    __aicore__ inline KernelScatterElementsSmallScalar(const ScatterElementsV2AscTilingData* tilingData, TPipe* pipe)
        : tilingData_(tilingData), pipe_(pipe)
    {}

    __aicore__ inline void Init(GM_ADDR indices, GM_ADDR updates, GM_ADDR y)
    {
        indices_ = indices;
        updates_ = updates;
        y_ = y;
    }

    __aicore__ inline void Process()
    {
        const int64_t allAxis = tilingData_->allAxis;
        if (allAxis <= 0) {
            return;
        }
        const int64_t usedCores = tilingData_->indicesUsedCoreNum;
        const int64_t chunk = tilingData_->indicesNormBlockData;
        const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
        if (blockIdx >= usedCores) {
            return;
        }
        const int64_t begin = blockIdx * chunk;
        const int64_t end = (begin + chunk < allAxis) ? (begin + chunk) : allAxis;
        const int64_t count = end - begin;
        if (count <= 0) {
            return;
        }

        const int64_t idxBytes = SmallScalarAlign32(count * static_cast<int64_t>(sizeof(IDX_T)));
        const int64_t updBytes = SmallScalarAlign32(count * static_cast<int64_t>(sizeof(VAL_T)));
        pipe_->InitBuffer(idxBuf_, static_cast<uint32_t>(idxBytes));
        pipe_->InitBuffer(updBuf_, static_cast<uint32_t>(updBytes));
        LocalTensor<IDX_T> idxLocal = idxBuf_.Get<IDX_T>();
        LocalTensor<VAL_T> updLocal = updBuf_.Get<VAL_T>();

        GlobalTensor<IDX_T> idxGm;
        GlobalTensor<VAL_T> updGm;
        idxGm.SetGlobalBuffer(reinterpret_cast<__gm__ IDX_T*>(indices_));
        updGm.SetGlobalBuffer(reinterpret_cast<__gm__ VAL_T*>(updates_));
        DataCopyExtParams idxParams = {1, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(IDX_T))), 0, 0, 0};
        DataCopyExtParams updParams = {1, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(VAL_T))), 0, 0, 0};
        DataCopyPadExtParams<IDX_T> idxPad = {false, 0, 0, 0};
        DataCopyPadExtParams<VAL_T> updPad = {false, 0, 0, 0};
        DataCopyPad(idxLocal, idxGm[begin], idxParams, idxPad);
        DataCopyPad(updLocal, updGm[begin], updParams, updPad);

        const int64_t rank = tilingData_->rank;
        const int64_t dim = tilingData_->dim;
        // "lin" is valid when every leading extent of indices is 1: then the flattened index i
        // equals the last-axis coordinate and updatesOffset == i.
        const bool linMode = (rank == 1) || (allAxis == static_cast<int64_t>(tilingData_->indicesStride[0]));
        if (linMode) {
            // The staged values are consumed by a SIMT VF (UB pointers): order against MTE2
            // through the vector pipe (MTE2_V) and flush the UB view.
            event_t mte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
            SetFlag<HardEvent::MTE2_V>(mte2ToV);
            WaitFlag<HardEvent::MTE2_V>(mte2ToV);
            DataSyncBarrier<MemDsbT::UB>();
            ProcessLinear(idxLocal, updLocal, begin, count, dim, rank);
        } else {
            // A scalar consumer of DMA'd UB data must order against MTE2 via MTE2_S.
            event_t mte2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
            SetFlag<HardEvent::MTE2_S>(mte2ToS);
            WaitFlag<HardEvent::MTE2_S>(mte2ToS);
            ProcessGeneric(idxLocal, updLocal, begin, count, dim, rank);
        }
    }

private:
    __aicore__ inline void ProcessLinear(LocalTensor<IDX_T> idxLocal, LocalTensor<VAL_T> updLocal, int64_t begin,
                                         int64_t count, int64_t dim, int64_t rank)
    {
        const int64_t dimStride = (dim == rank - 1) ? 1 : static_cast<int64_t>(tilingData_->dataStride[dim]);
        const bool dimIsLast = (dim == rank - 1);
        asc_vf_call<SmallScalarLinVf<VAL_T, IDX_T>>(
            dim3(SMALL_SCALAR_THREADS), reinterpret_cast<__ubuf__ IDX_T*>(idxLocal.GetPhyAddr()),
            reinterpret_cast<__ubuf__ VAL_T*>(updLocal.GetPhyAddr()), reinterpret_cast<__gm__ VAL_T*>(y_), count,
            begin, dimStride, dimIsLast);
    }

    __aicore__ inline void ProcessGeneric(LocalTensor<IDX_T> idxLocal, LocalTensor<VAL_T> updLocal, int64_t begin,
                                          int64_t count, int64_t dim, int64_t rank)
    {
        int64_t strideIdx[SMALL_SCALAR_MAX_RANK];
        int64_t strideData[SMALL_SCALAR_MAX_RANK];
        int64_t strideUpd[SMALL_SCALAR_MAX_RANK];
        int64_t extent[SMALL_SCALAR_MAX_RANK];
        int64_t coord[SMALL_SCALAR_MAX_RANK];
        for (int64_t d = 0; d < rank; ++d) {
            strideIdx[d] = static_cast<int64_t>(tilingData_->indicesStride[d]);
            strideData[d] = static_cast<int64_t>(tilingData_->dataStride[d]);
            strideUpd[d] = static_cast<int64_t>(tilingData_->updatesStride[d]);
        }
        // The folded arrays freeze [rank-1] at 1 (host only writes [0, rank-2]).
        strideIdx[rank - 1] = 1;
        strideData[rank - 1] = 1;
        strideUpd[rank - 1] = 1;
        for (int64_t d = 0; d < rank; ++d) {
            if (d == 0) {
                extent[d] = (strideIdx[0] > 0) ? (tilingData_->allAxis / strideIdx[0]) : 1;
            } else {
                extent[d] = (strideIdx[d] > 0) ? (strideIdx[d - 1] / strideIdx[d]) : 1;
            }
        }

        int64_t dataOff = 0;
        int64_t updOff = 0;
        for (int64_t d = 0; d < rank; ++d) {
            const int64_t s = (strideIdx[d] > 0) ? strideIdx[d] : 1;
            coord[d] = (begin / s) % ((extent[d] > 0) ? extent[d] : 1);
            dataOff += coord[d] * strideData[d];
            updOff += coord[d] * strideUpd[d];
        }

        const bool stageUpd = (tilingData_->indicesUpdatesSameShape != 0);
        __gm__ VAL_T* y = (__gm__ VAL_T*)(y_);
        __gm__ VAL_T* upd = (__gm__ VAL_T*)(updates_);
        for (int64_t j = 0; j < count; ++j) {
            const int64_t v = static_cast<int64_t>(idxLocal.GetValue(j));
            const int64_t yOff = dataOff - coord[dim] * strideData[dim] + v * strideData[dim];
            VAL_T value;
            if (stageUpd) {
                value = updLocal.GetValue(j);
            } else {
                value = asc_load_dev(upd + updOff);
            }
            asc_store_dev(y + yOff, value);

            for (int64_t d = rank - 1; d >= 0; --d) {
                coord[d] += 1;
                dataOff += strideData[d];
                updOff += strideUpd[d];
                if (coord[d] < extent[d]) {
                    break;
                }
                coord[d] = 0;
                dataOff -= extent[d] * strideData[d];
                updOff -= extent[d] * strideUpd[d];
            }
        }
    }

    const ScatterElementsV2AscTilingData* tilingData_;
    TPipe* pipe_;
    GM_ADDR indices_{nullptr};
    GM_ADDR updates_{nullptr};
    GM_ADDR y_{nullptr};
    TBuf<TPosition::VECCALC> idxBuf_;
    TBuf<TPosition::VECCALC> updBuf_;
};

} // namespace ScatterElements

#endif // ASCENDC_SCATTER_ELEMENTS_V2_SMALL_SCALAR_H_
