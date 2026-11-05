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
 * \file scatter_elements_hot_row.h
 * \brief CB13: hot last-axis row (reduction=none / dim==rank-1 / indices leading extents all 1).
 *
 * Every update lands in output row 0 (index i == last-axis coordinate).  The old paths issue M
 * random 4-byte GM stores against a 4-76 KB row; 56 cores then fight over the same cache lines
 * (case1/3/13/14: 5.4-8.9us, probe combos CB7/CB12).  This path gives each <=32KB slab of the row
 * to exactly one core:
 *
 *     DataCopyPad  y[slab] -> UB         (coalesced)
 *     SIMT VF      updates in this slab -> UB slab (random UB writes, no GM contention)
 *     DataCopyPad  UB -> y[slab]         (coalesced)
 *
 * Rows larger than 32KB use 8KB slabs so a 75.7KB row (case14) is split over 10 cores; smaller
 * rows stay a single slab (probe combo-CB13: 1.85-2.37us vs 6.9-8.9us SIMT baseline).
 *
 * Cross-core rules:
 *   - slabs are disjoint -> no cross-core write to the same output line, no SyncAll;
 *   - SIMT UB writes -> MTE3 read of the same UB needs PipeBarrier<PIPE_ALL> (CB5 §2);
 *   - duplicate indices inside one slab are any-winner (reduction=none contract).
 *
 * Only arch35 tiling (TilingKey 43xxxxx) routes here; 350/arch22 keep the old implementation.
 */

#ifndef ASCENDC_SCATTER_ELEMENTS_HOT_ROW_H_
#define ASCENDC_SCATTER_ELEMENTS_HOT_ROW_H_

#include "kernel_operator.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "simt_api/asc_simt.h"

namespace ScatterElements {
using namespace AscendC;

constexpr int64_t HOT_ROW_SLAB_BYTES = 32736;       // 32KB - 32B: one DataCopyPad descriptor
constexpr int64_t HOT_ROW_SMALL_SLAB_BYTES = 8160;  // used when the row itself is > 32KB
constexpr int64_t HOT_ROW_UB_ALIGN = 32;
constexpr uint32_t HOT_ROW_THREADS = 512;

__aicore__ inline int64_t HotRowAlign32(int64_t value)
{
    return (value + HOT_ROW_UB_ALIGN - 1) / HOT_ROW_UB_ALIGN * HOT_ROW_UB_ALIGN;
}

template <typename VAL_T, typename IDX_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(HOT_ROW_THREADS) inline void HotRowScatterVf(
    __ubuf__ VAL_T* yUb, __ubuf__ IDX_T* idxUb, __ubuf__ VAL_T* updUb, int64_t allAxis, int64_t slabBase,
    int64_t slabEnd)
{
    for (int64_t j = threadIdx.x; j < allAxis; j += blockDim.x) {
        const int64_t v = static_cast<int64_t>(idxUb[j]);
        if (v >= slabBase && v < slabEnd) {
            yUb[v - slabBase] = updUb[j];
        }
    }
}

template <typename VAL_T, typename IDX_T>
class KernelScatterElementsHotRow {
public:
    __aicore__ inline KernelScatterElementsHotRow(const ScatterElementsV2AscTilingData* tilingData, TPipe* pipe)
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
        const int64_t block = static_cast<int64_t>(GetBlockIdx());
        if (block >= usedCores) {
            return;
        }
        const int64_t rank = tilingData_->rank;
        const int64_t dataAxis = tilingData_->dataAxis;
        // Host strides freeze the last axis at 1, so the last extent is stride[rank-2]
        // (the whole tensor for rank 1).
        const int64_t rowLen =
            (rank <= 1) ? dataAxis : static_cast<int64_t>(tilingData_->dataStride[rank - 2]);
        // Slab size is decided on the host (same value used for the block count), so the
        // kernel never re-derives it.  0 (legacy tiling) falls back to the shipped rule.
        int64_t slabBytes = static_cast<int64_t>(tilingData_->hotSlabBytes);
        if (slabBytes <= 0) {
            const int64_t rowBytes = rowLen * static_cast<int64_t>(sizeof(VAL_T));
            slabBytes = (rowBytes > HOT_ROW_SLAB_BYTES) ? HOT_ROW_SMALL_SLAB_BYTES : HOT_ROW_SLAB_BYTES;
        }
        const int64_t elemsPerSlab = slabBytes / static_cast<int64_t>(sizeof(VAL_T));
        const int64_t slabBase = block * elemsPerSlab;
        const int64_t slabValid = (slabBase + elemsPerSlab < rowLen) ? elemsPerSlab : (rowLen - slabBase);
        if (slabValid <= 0) {
            return;
        }

        pipe_->InitBuffer(yBuf_, static_cast<uint32_t>(HOT_ROW_SLAB_BYTES));
        pipe_->InitBuffer(idxBuf_, static_cast<uint32_t>(HotRowAlign32(allAxis * static_cast<int64_t>(sizeof(IDX_T)))));
        pipe_->InitBuffer(updBuf_, static_cast<uint32_t>(HotRowAlign32(allAxis * static_cast<int64_t>(sizeof(VAL_T)))));
        LocalTensor<VAL_T> yLocal = yBuf_.Get<VAL_T>();
        LocalTensor<IDX_T> idxLocal = idxBuf_.Get<IDX_T>();
        LocalTensor<VAL_T> updLocal = updBuf_.Get<VAL_T>();

        GlobalTensor<VAL_T> yGlobal;
        GlobalTensor<IDX_T> idxGlobal;
        GlobalTensor<VAL_T> updGlobal;
        yGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ VAL_T*>(y_), dataAxis);
        idxGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ IDX_T*>(indices_), allAxis);
        updGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ VAL_T*>(updates_), allAxis);

        DataCopyExtParams yLoad = {1, static_cast<uint32_t>(slabValid * static_cast<int64_t>(sizeof(VAL_T))), 0, 0, 0};
        DataCopyExtParams idxLoad = {1, static_cast<uint32_t>(allAxis * static_cast<int64_t>(sizeof(IDX_T))), 0, 0, 0};
        DataCopyExtParams updLoad = {1, static_cast<uint32_t>(allAxis * static_cast<int64_t>(sizeof(VAL_T))), 0, 0, 0};
        DataCopyPadExtParams<VAL_T> yPad = {false, 0, 0, 0};
        DataCopyPadExtParams<IDX_T> idxPad = {false, 0, 0, 0};
        DataCopyPadExtParams<VAL_T> updPad = {false, 0, 0, 0};
        DataCopyPad(yLocal, yGlobal[slabBase], yLoad, yPad);
        DataCopyPad(idxLocal, idxGlobal[0], idxLoad, idxPad);
        DataCopyPad(updLocal, updGlobal[0], updLoad, updPad);

        event_t mte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(mte2ToV);
        WaitFlag<HardEvent::MTE2_V>(mte2ToV);
        DataSyncBarrier<MemDsbT::UB>();

        asc_vf_call<HotRowScatterVf<VAL_T, IDX_T>>(dim3(HOT_ROW_THREADS),
                                                   reinterpret_cast<__ubuf__ VAL_T*>(yLocal.GetPhyAddr()),
                                                   reinterpret_cast<__ubuf__ IDX_T*>(idxLocal.GetPhyAddr()),
                                                   reinterpret_cast<__ubuf__ VAL_T*>(updLocal.GetPhyAddr()), allAxis,
                                                   slabBase, slabBase + slabValid);
        // SIMT UB writes -> MTE3 read of the same UB: flush the vector pipe.
        PipeBarrier<PIPE_ALL>();

        DataCopyExtParams yStore = {1, static_cast<uint32_t>(slabValid * static_cast<int64_t>(sizeof(VAL_T))), 0, 0, 0};
        DataCopyPad(yGlobal[slabBase], yLocal, yStore);
    }

private:
    const ScatterElementsV2AscTilingData* tilingData_;
    TPipe* pipe_;
    GM_ADDR indices_{nullptr};
    GM_ADDR updates_{nullptr};
    GM_ADDR y_{nullptr};
    TBuf<TPosition::VECCALC> yBuf_;
    TBuf<TPosition::VECCALC> idxBuf_;
    TBuf<TPosition::VECCALC> updBuf_;
};

} // namespace ScatterElements

#endif // ASCENDC_SCATTER_ELEMENTS_HOT_ROW_H_
