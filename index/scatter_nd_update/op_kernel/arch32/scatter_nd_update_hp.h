/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file scatter_nd_update_hp.h
 * \brief HighPerformance Kernel: split by indices, no SyncAll, non-deterministic on duplicate indices
 */

#ifndef SCATTER_ND_UPDATE_HP_H
#define SCATTER_ND_UPDATE_HP_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "scatter_nd_update_common.h"

namespace ScatterNdUpdate {

template<typename T, typename IndicesT = int, bool isViewStride0 = false>
class ScatterNdUpdateHpKernel {
public:
    __aicore__ inline ScatterNdUpdateHpKernel() = delete;
    __aicore__ inline ScatterNdUpdateHpKernel(
        GM_ADDR indices, GM_ADDR updates, GM_ADDR output,
        const ScatterNdUpdateArch32TilingData& tiling, TPipe& pipe)
    {
        InitParams(tiling);
        InitBuffers(pipe);
        SetGmAddr(indices, updates, output);
    }

    __aicore__ inline void InitParams(const ScatterNdUpdateArch32TilingData& tiling)
    {
        blockIdx_ = GetBlockIdx();
        indexDim_           = tiling.linearIndexTiling.indexDim;
        indicesMask_        = tiling.linearIndexTiling.indicesMask;
        scatterLength_      = tiling.scatterTiling.scatterLength;
        varStride0Elements_ = tiling.linearIndexTiling.varStride0Elements;
        firstDimStrideRows_ = tiling.linearIndexTiling.firstDimStrideRows;

        hpParams_.frontIndexNum    = tiling.hpTiling.hpFrontIndexNum;
        hpParams_.tailIndexNum     = tiling.hpTiling.hpTailIndexNum;
        hpParams_.frontCoreNum     = tiling.hpTiling.hpFrontCoreNum;
        hpParams_.tailCoreNum      = tiling.hpTiling.hpTailCoreNum;
        hpParams_.indexTileLength  = tiling.hpTiling.hpIndexTileLength;
        hpParams_.scatterTileLength = tiling.hpTiling.hpScatterTileLength;
        hpParams_.scatterTileNum   = tiling.hpTiling.hpScatterTileNum;
        hpParams_.scatterTileTail  = tiling.hpTiling.hpScatterTileTail;
        hpParams_.rowBytesAligned  = tiling.hpTiling.hpRowBytesAligned;
        hpParams_.rowsPerBatch     = tiling.hpTiling.hpRowsPerBatch;
        slotElements_              = hpParams_.rowBytesAligned / sizeof(T);
        rowBytes_                  = static_cast<uint32_t>(scatterLength_ * sizeof(T));
        isRowAligned_              = (hpParams_.rowBytesAligned == rowBytes_);

        if (blockIdx_ < hpParams_.frontCoreNum) {
            ownRows_  = hpParams_.frontIndexNum;
            ownStart_ = blockIdx_ * hpParams_.frontIndexNum;
        } else if (blockIdx_ < hpParams_.frontCoreNum + hpParams_.tailCoreNum) {
            ownRows_  = hpParams_.tailIndexNum;
            ownStart_ = hpParams_.frontCoreNum * hpParams_.frontIndexNum +
                        (blockIdx_ - hpParams_.frontCoreNum) * hpParams_.tailIndexNum;
        } else {
            ownRows_  = 0;
            ownStart_ = 0;
        }

        if (hpParams_.indexTileLength == 0 || ownRows_ == 0) {
            tileNum_  = 0;
            tileTail_ = 0;
        } else {
            tileNum_  = (ownRows_ + hpParams_.indexTileLength - 1) / hpParams_.indexTileLength;
            tileTail_ = ownRows_ - (tileNum_ - 1) * hpParams_.indexTileLength;
        }
    }

    __aicore__ inline void InitBuffers(TPipe& pipe)
    {
        uint64_t coeff = std::is_same_v<IndicesT, int64_t> ? (2 * indexDim_ + 3) : (indexDim_ + 3);
        uint64_t slotBytes = hpParams_.rowsPerBatch * hpParams_.rowBytesAligned;
        pipe.InitBuffer(allUbBuf_, coeff * hpParams_.indexTileLength * sizeof(int));
        // Two explicit slots for ping-pong MTE2/MTE3, managed via EVENT_ID0/EVENT_ID1.
        // Tiling already budgeted 2 slots' worth of UB (HP_DOUBLE_BUFFER * slotBytes).
        pipe.InitBuffer(slotBufA_, slotBytes);
        pipe.InitBuffer(slotBufB_, slotBytes);

        allUbLocal_ = allUbBuf_.Get<int>();
        uint64_t off = 0;
        indicesLocal_ = allUbLocal_[off];
        off += hpParams_.indexTileLength;
        if constexpr (std::is_same_v<IndicesT, int64_t>) {
            indicesInt64Local_  = allUbLocal_[off].ReinterpretCast<int64_t>();
            indicesOriginLocal_ = allUbLocal_[off];
            off += hpParams_.indexTileLength * indexDim_ * 2;
        } else {
            indicesOriginLocal_ = allUbLocal_[off];
            off += hpParams_.indexTileLength * indexDim_;
        }
        addTmpLocal_ = allUbLocal_[off];
        off += hpParams_.indexTileLength;
        rangeLocal_  = allUbLocal_[off];
    }

    __aicore__ inline void SetGmAddr(GM_ADDR indices, GM_ADDR updates, GM_ADDR output)
    {
        if constexpr (std::is_same_v<IndicesT, int64_t>) {
            indicesGmInt64_.SetGlobalBuffer((__gm__ int64_t*)indices + ownStart_ * indexDim_);
        } else {
            indicesGm_.SetGlobalBuffer((__gm__ int*)indices + ownStart_ * indexDim_);
        }
        updatesGm_.SetGlobalBuffer((__gm__ T*)updates + ownStart_ * scatterLength_);
        outputGm_.SetGlobalBuffer((__gm__ T*)output);
    }

    __aicore__ inline void Process()
    {
        // Pre-seed MTE3_MTE2 on both slots so the first MTE2 on each slot can pass
        // its WaitFlag<MTE3_MTE2> guard. Buffer reuse from the 2nd iteration onward
        // will be gated by the SetFlag at end of the previous batch on the same slot.
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        pingPongFlag_ = 0;

        for (uint64_t t = 0; t < tileNum_; ++t) {
            bool isTail = (t == tileNum_ - 1);
            uint64_t rows = isTail ? tileTail_ : hpParams_.indexTileLength;
            CopyIndicesIn(t, rows);
            if constexpr (std::is_same_v<IndicesT, int64_t>) {
                CastToInt32(rows);
            }
            Compute4LinearIndex(rows);
            PipeVToS();
            ScatterTile(t, rows);
        }

        // Drain remaining MTE3_MTE2 events seeded by the last batch on each slot.
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    }

    __aicore__ inline void CopyIndicesIn(uint64_t process, uint64_t rows)
    {
        uint64_t gmOffset = process * hpParams_.indexTileLength * indexDim_;
        if constexpr (std::is_same_v<IndicesT, int64_t>) {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(rows * indexDim_ * sizeof(int64_t)), 0, 0, 0};
            DataCopyPadExtParams<int64_t> padParams{true, 0, 0, 0};
            DataCopyPad(indicesInt64Local_, indicesGmInt64_[gmOffset], copyParams, padParams);
        } else {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(rows * indexDim_ * sizeof(int)), 0, 0, 0};
            DataCopyPadExtParams<int> padParams{true, 0, 0, 0};
            DataCopyPad(indicesOriginLocal_, indicesGm_[gmOffset], copyParams, padParams);
        }
        PipeMte2ToS();
    }

    __aicore__ inline void CastToInt32(uint64_t rows)
    {
        Cast(indicesOriginLocal_, indicesInt64Local_, RoundMode::CAST_NONE, rows * indexDim_);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Compute4LinearIndex(uint64_t rows)
    {
        int32_t mulValue = indexDim_ * sizeof(int);
        Duplicate<int>(indicesLocal_, 0, rows);
        CreateVecIndex(rangeLocal_, (int)0, rows);
        PipeBarrier<PIPE_V>();
        Muls(rangeLocal_, rangeLocal_, mulValue, rows);
        PipeBarrier<PIPE_V>();
        for (uint64_t i = 0; i < indexDim_; ++i) {
            if (i != 0) {
                Adds(rangeLocal_, rangeLocal_, (int)(sizeof(int)), rows);
                PipeBarrier<PIPE_V>();
            }
            LocalTensor<uint32_t> rangeCasted = rangeLocal_.ReinterpretCast<uint32_t>();
            Gather(addTmpLocal_, indicesOriginLocal_, rangeCasted, (uint32_t)0, (uint32_t)rows);
            PipeBarrier<PIPE_V>();
            Muls(addTmpLocal_, addTmpLocal_, (int)indicesMask_[i], rows);
            PipeBarrier<PIPE_V>();
            Add(indicesLocal_, indicesLocal_, addTmpLocal_, rows);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void ScatterTile(uint64_t process, uint64_t rows)
    {
        if (hpParams_.scatterTileNum > 1) {
            ScatterTileSlice(process, rows);
        } else if (isRowAligned_) {
            ScatterTileBatchImpl<true>(process, rows);
        } else {
            ScatterTileBatchImpl<false>(process, rows);
        }
    }

    // Batch mode. Phase A issues a single MTE2 (nBurst=batchRows for non-aligned,
    // nBurst=1 + merged blockLen for aligned). Phase B issues batchRows MTE3 calls
    // back-to-back to scattered GM offsets — output positions differ per row so MTE3
    // cannot fuse. DOUBLE_BUFFER on updateQue_ overlaps batch i+1's MTE2 with batch i's MTE3.
    // Layout: full batches peeled from tail to keep the hot loop free of (b == last) check;
    // batchBegin and gmIn carried as running counters to avoid per-batch multiplies.
    template <bool IsAligned>
    __aicore__ inline void ScatterTileBatchImpl(uint64_t process, uint64_t rows)
    {
        if (rows == 0) {
            return;
        }
        const uint64_t srcBase  = process * hpParams_.indexTileLength;
        const uint64_t batchNum = (rows + hpParams_.rowsPerBatch - 1) / hpParams_.rowsPerBatch;
        const uint64_t gmInStep = hpParams_.rowsPerBatch * scatterLength_;
        const DataCopyPadExtParams<T> pad{true, 0, 0, 0};
        const DataCopyExtParams       pout{1, rowBytes_, 0, 0, 0};

        uint64_t batchBegin = 0;
        uint64_t gmIn       = srcBase * scatterLength_;
        for (uint64_t b = 0; b + 1 < batchNum; ++b) {
            DoBatch<IsAligned>(batchBegin, hpParams_.rowsPerBatch, gmIn, pad, pout);
            batchBegin += hpParams_.rowsPerBatch;
            gmIn       += gmInStep;
        }
        DoBatch<IsAligned>(batchBegin, rows - batchBegin, gmIn, pad, pout);
    }

    template <bool IsAligned>
    __aicore__ inline void DoBatch(uint64_t batchBegin, uint64_t batchRows, uint64_t gmIn,
                                   const DataCopyPadExtParams<T>& pad,
                                   const DataCopyExtParams& pout)
    {
        // Ping-pong: alternate slot A / slot B; each carries its own MTE3_MTE2 event
        // so batch i+1's MTE2 on slot B can run in parallel with batch i's MTE3 on slot A.
        event_t evt = pingPongFlag_ ? EVENT_ID1 : EVENT_ID0;
        LocalTensor<T> buf = pingPongFlag_ ? slotBufB_.template Get<T>() : slotBufA_.template Get<T>();
        pingPongFlag_ = 1 - pingPongFlag_;

        // Gate on previous MTE3 on this slot (or the pre-seed from Process()).
        WaitFlag<HardEvent::MTE3_MTE2>(evt);

        if constexpr (IsAligned) {
            // Row bytes are 32B-aligned: pack rows back-to-back in UB with one big burst.
            DataCopyExtParams pin{1, static_cast<uint32_t>(batchRows * rowBytes_), 0, 0, 0};
            DataCopyPad(buf, updatesGm_[gmIn], pin, pad);
        } else {
            // Non-aligned rowBytes: nBurst=B + blockLen=rowBytes + dstStride=0 makes
            // DataCopyPad route each burst to its own 32B-aligned UB slot
            // (asc_copy_gm2ub_align dst_gap semantics). Safe now because the slot is
            // reserved exclusively by the MTE3_MTE2 ping-pong gate above.
            DataCopyExtParams pin{static_cast<uint16_t>(batchRows), rowBytes_, 0, 0, 0};
            DataCopyPad(buf, updatesGm_[gmIn], pin, pad);
        }

        // MTE2 → MTE3 on the same slot.
        SetFlag<HardEvent::MTE2_MTE3>(evt);
        WaitFlag<HardEvent::MTE2_MTE3>(evt);

        uint64_t ubOffset = 0;
        uint64_t idx      = batchBegin;
        for (uint64_t k = 0; k < batchRows; ++k) {
            uint64_t linearIndex = static_cast<uint64_t>(indicesLocal_.GetValue(idx));
            uint64_t gmOut;
            if constexpr (isViewStride0) {
                gmOut = ComputeViewedRowOffset(linearIndex, firstDimStrideRows_,
                                               varStride0Elements_, scatterLength_);
            } else {
                gmOut = linearIndex * scatterLength_;
            }
            DataCopyPad(outputGm_[gmOut], buf[ubOffset], pout);
            ubOffset += slotElements_;
            ++idx;
        }

        // Mark "MTE3 on this slot done" so the next batch on the same slot can MTE2.
        // Drained at end of Process().
        SetFlag<HardEvent::MTE3_MTE2>(evt);
    }

    // Slice mode: one row exceeds half UB → split each row into scatter tiles, no batching.
    __aicore__ inline void ScatterTileSlice(uint64_t process, uint64_t rows)
    {
        uint64_t srcBase = process * hpParams_.indexTileLength;
        for (uint64_t i = 0; i < rows; ++i) {
            int64_t linearIndex = static_cast<int64_t>(indicesLocal_.GetValue(i));
            uint64_t srcRow = srcBase + i;
            uint64_t outRowOffset;
            if constexpr (isViewStride0) {
                outRowOffset = ComputeViewedRowOffset(static_cast<uint64_t>(linearIndex),
                                                     firstDimStrideRows_, varStride0Elements_, scatterLength_);
            } else {
                outRowOffset = static_cast<uint64_t>(linearIndex) * scatterLength_;
            }
            DataCopyPadExtParams<T> pad{true, 0, 0, 0};
            for (uint64_t s = 0; s < hpParams_.scatterTileNum; ++s) {
                uint64_t len = (s == hpParams_.scatterTileNum - 1) ? hpParams_.scatterTileTail : hpParams_.scatterTileLength;
                uint64_t gmIn  = srcRow * scatterLength_ + s * hpParams_.scatterTileLength;
                uint64_t gmOut = outRowOffset + s * hpParams_.scatterTileLength;

                // Ping-pong same as DoBatch so tile s+1's MTE2 overlaps tile s's MTE3.
                event_t evt = pingPongFlag_ ? EVENT_ID1 : EVENT_ID0;
                LocalTensor<T> buf = pingPongFlag_ ? slotBufB_.template Get<T>() : slotBufA_.template Get<T>();
                pingPongFlag_ = 1 - pingPongFlag_;

                WaitFlag<HardEvent::MTE3_MTE2>(evt);
                DataCopyExtParams pin{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
                DataCopyPad(buf, updatesGm_[gmIn], pin, pad);
                SetFlag<HardEvent::MTE2_MTE3>(evt);
                WaitFlag<HardEvent::MTE2_MTE3>(evt);

                DataCopyExtParams pout{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
                DataCopyPad(outputGm_[gmOut], buf, pout);
                SetFlag<HardEvent::MTE3_MTE2>(evt);
            }
        }
    }

private:
    GlobalTensor<int> indicesGm_;
    GlobalTensor<int64_t> indicesGmInt64_;
    GlobalTensor<T> updatesGm_;
    GlobalTensor<T> outputGm_;
    TBuf<TPosition::VECCALC> allUbBuf_;
    // Two explicit slots for MTE2/MTE3 ping-pong (replaces TQue<VECIN, DOUBLE_BUFFER>).
    // Sync is via SetFlag/WaitFlag<HardEvent::MTE3_MTE2> + <MTE2_MTE3> on EVENT_ID0/1
    // — TQue doesn't insert MTE2→MTE3 nor MTE3→MTE2 events for the MTE2-producer /
    // MTE3-consumer flow, so explicit events are required for correct buffer reuse.
    TBuf<TPosition::VECCALC> slotBufA_;
    TBuf<TPosition::VECCALC> slotBufB_;

    LocalTensor<int> allUbLocal_;
    LocalTensor<int> indicesLocal_;
    LocalTensor<int> indicesOriginLocal_;
    LocalTensor<int64_t> indicesInt64Local_;
    LocalTensor<int> addTmpLocal_;
    LocalTensor<int> rangeLocal_;

    uint64_t blockIdx_ = 0;
    uint64_t indexDim_ = 0;
    const uint64_t* indicesMask_ = nullptr;
    uint64_t scatterLength_ = 0;
    uint64_t varStride0Elements_ = 0;
    uint64_t firstDimStrideRows_ = 0;

    HpKernelParams hpParams_;
    uint64_t slotElements_ = 0;
    uint32_t rowBytes_ = 0;
    bool isRowAligned_ = false;
    uint32_t pingPongFlag_ = 0;

    uint64_t ownStart_ = 0;
    uint64_t ownRows_ = 0;
    uint64_t tileNum_ = 0;
    uint64_t tileTail_ = 0;
};

} // namespace ScatterNdUpdate

#endif // SCATTER_ND_UPDATE_HP_H
