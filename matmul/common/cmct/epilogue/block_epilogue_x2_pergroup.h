/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file block_epilogue_x2_pergroup.h
 * \brief Direct-UB group consumption, FP32 reduction and FP16 bias/output for X2 per-group.
 */
#pragma once

#include "../utils/qbmm_x2_pergroup_utils.h"

namespace Cmct {
namespace Gemm {
namespace Block {

class BlockEpilogueX2PerGroup {
public:
    using TilingData = QbmmX2PerGroupTiling;

    __aicore__ inline void Init(const QbmmX2PerGroupArguments& args, const TilingData* tilingData,
                                AscendC::TPipe* pipe)
    {
        tilingData_ = tilingData;
        pipe_ = pipe;
#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE
        for (uint8_t slot = 0; slot < QBMM_X2_PERGROUP_RING_DEPTH; ++slot) {
            // The ready/read-done phases may overlap between the two ring
            // slots, so each slot must own its binary hard-event IDs.
            inputReadyEvent_[slot] = pipe->AllocEventID<AscendC::HardEvent::MTE2_V>();
            slotReadDoneEvent_[slot] = pipe->AllocEventID<AscendC::HardEvent::V_MTE2>();
        }
#else
        inputReadyEvent_[0] = pipe->FetchEventID<AscendC::HardEvent::MTE2_V>();
        inputReadyEvent_[1] = inputReadyEvent_[0];
        inputReleasedEvent_ = pipe->FetchEventID<AscendC::HardEvent::V_MTE2>();
#endif
        outputReadyEvent_ = pipe->FetchEventID<AscendC::HardEvent::V_MTE3>();
        outputReleasedEvent_ = pipe->FetchEventID<AscendC::HardEvent::MTE3_V>();
#if !QBMM_X2_PERGROUP_ASYNC_STORE
        outputToInputEvent_ = pipe->FetchEventID<AscendC::HardEvent::MTE3_MTE2>();
#endif

        const auto& mm = tilingData_->matmulTiling;
        ringSlotElements_ = static_cast<uint64_t>(mm.baseM) * mm.baseN;

        yGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(args.y));
        hasBias_ = args.bias != nullptr;
        if (hasBias_) {
            biasGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(args.bias));
        }

        const uint64_t halfBytes = ringSlotElements_ * sizeof(half);
        const uint64_t floatBytes = ringSlotElements_ * sizeof(float);
        const uint64_t groupBytes = halfBytes * QBMM_X2_PERGROUP_RING_DEPTH;
        for (uint8_t slot = 0; slot < QBMM_X2_PERGROUP_RING_DEPTH; ++slot) {
            groupResult_[slot] = AscendC::LocalTensor<half>(
                AscendC::TPosition::VECCALC, slot * halfBytes, ringSlotElements_);
        }
        // T = baseM * baseN. Two FP16 input slots (4*T), one FP32
        // accumulator (4*T), one FP32 cast temporary (4*T), optionally one
        // independent FP16 async-output tile (2*T), and optional bias (4*N).
        accumulation_ =
            AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, groupBytes, ringSlotElements_);
        castTmp_ = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC,
                                               groupBytes + floatBytes, ringSlotElements_);
#if QBMM_X2_PERGROUP_ASYNC_STORE
        output_ = AscendC::LocalTensor<half>(AscendC::TPosition::VECCALC,
                                             groupBytes + floatBytes * 2UL, ringSlotElements_);
        const uint64_t biasOffset = groupBytes + floatBytes * 2UL + halfBytes;
#else
        const uint64_t biasOffset = groupBytes + floatBytes * 2UL;
#endif
        if (hasBias_) {
            biasU_ = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, biasOffset, mm.baseN);
        }
        outputInFlight_ = false;
#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE && QBMM_X2_PERGROUP_DEFER_AIV_ADD_WAIT
        accumulationPending_ = false;
#endif
    }

    __aicore__ inline void BeginProcess()
    {
        // Both slots start owned by Cube. Every consumed message returns one
        // credit; the coupled scheduler drains both final credits on exit.
        for (uint8_t slot = 0; slot < QBMM_X2_PERGROUP_RING_DEPTH; ++slot) {
            NotifyRingCredit(slot);
        }
    }

    __aicore__ inline QbmmX2PerGroupOutputTensor GetGroupOutput(uint8_t slot)
    {
        return groupResult_[slot];
    }

    __aicore__ inline void BeginConsumeGroup(uint64_t group, uint8_t slot, uint32_t actualM,
                                             uint32_t actualN)
    {
#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE
        BeginConsumeGroupCast(group, slot, actualM, actualN);
        FinishConsumeGroupCast(group, slot, actualM, actualN);
#else
        WaitRingReady(slot);
        // No group DMA: FIX has already written groupResult_[slot]. Relay
        // readiness from FIX -> MTE2 (above) -> V using supported event types.
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_[slot]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_[slot]);
        AccumulateGroup(accumulation_, groupResult_[slot], actualM, actualN, group == 0UL);
        // Publish Vector completion here. EndConsumeGroup delays the matching
        // wait/credit relay until after the next group has been produced.
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(inputReleasedEvent_);
#endif
    }

#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE
    __aicore__ inline void BeginConsumeGroupCast(uint64_t group, uint8_t slot,
                                                 uint32_t actualM, uint32_t actualN)
    {
        WaitRingReady(slot);
#if QBMM_X2_PERGROUP_DEFER_AIV_ADD_WAIT
        // castTmp_/accumulation_ are shared by all groups. Drain the previous
        // Add before issuing the next Cast, but do not wait for this Cast yet.
        WaitPendingAccumulation();
#endif
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_[slot]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_[slot]);
        BeginAccumulateGroupCast(groupResult_[slot], slot, actualM, actualN,
                                 group == 0UL);
    }

    __aicore__ inline void FinishConsumeGroupCast(uint64_t group, uint8_t slot,
                                                  uint32_t actualM, uint32_t actualN)
    {
        FinishAccumulateGroupCast(slot, actualM, actualN, group == 0UL);
    }
#endif

    __aicore__ inline void EndConsumeGroup(uint8_t slot)
    {
#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE
        // Cast has already returned the slot credit. Add only touches the
        // FP32 accumulation/castTmp buffers, so no ring ownership remains.
        (void)slot;
#else
        // There is one V_MTE2 event id, hence Begin/End remain one-to-one.
        // Return the UB credit only after Vector has finished reading the slot.
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(inputReleasedEvent_);
        NotifyRingCredit(slot);
#endif
    }

    __aicore__ inline void StoreTile(const QbmmX2PerGroupTile& tile)
    {
#if QBMM_X2_PERGROUP_ASYNC_STORE
        // Delay the previous tile's MTE3 wait until the current tile has
        // completed Cube/Fix/Vector accumulation. Its independent FP16
        // output buffer makes that overlap safe.
        WaitPreviousStore();
#endif
#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE && QBMM_X2_PERGROUP_DEFER_AIV_ADD_WAIT
        // The final group has no following BeginConsumeGroup to drain Add.
        WaitPendingAccumulation();
#endif
        if (hasBias_) {
            CopyBiasToUb(tile);
        }
        CopyOut(tile);
    }

    __aicore__ inline void EndProcess()
    {
#if QBMM_X2_PERGROUP_ASYNC_STORE
        WaitPreviousStore();
#endif
#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE
        for (uint8_t slot = 0; slot < QBMM_X2_PERGROUP_RING_DEPTH; ++slot) {
            pipe_->ReleaseEventID<AscendC::HardEvent::MTE2_V>(inputReadyEvent_[slot]);
            pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE2>(slotReadDoneEvent_[slot]);
        }
#endif
    }

private:
    __aicore__ inline static uint32_t GetUbRowStride(uint32_t actualN)
    {
        constexpr uint32_t halfPerBlock = 32U / sizeof(half);
        return (actualN + halfPerBlock - 1U) / halfPerBlock * halfPerBlock;
    }

    __aicore__ inline void CopyBiasToUb(const QbmmX2PerGroupTile& tile)
    {
#if QBMM_X2_PERGROUP_PROFILE_AIV_BIAS
        const uint64_t batch = tilingData_->params.biasThreeDim == 0U ? 0UL : tile.batchC;
        const uint64_t gmOffset = batch * tilingData_->matmulTiling.n + tile.nOffset;
        // All groups have been consumed. Reuse FP16 input slot 0 for one
        // FP16 bias row; keep its FP32 conversion separate from the output slot.
        AscendC::DataCopyExtParams params{1, static_cast<uint32_t>(tile.actualN * sizeof(half)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<half> padParams;
        AscendC::DataCopyPad(groupResult_[0], biasGlobal_[gmOffset], params, padParams);
#endif
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_[0]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_[0]);
#if QBMM_X2_PERGROUP_PROFILE_AIV_BIAS
        // FP16 -> FP32 is exact. Bias is in the output domain, with no group scale.
        AscendC::Cast(biasU_, groupResult_[0], AscendC::RoundMode::CAST_NONE, tile.actualN);
        AscendC::PipeBarrier<PIPE_V>();
#endif
    }

    __aicore__ inline void AccumulateGroup(const AscendC::LocalTensor<float>& accumulation,
                                            const AscendC::LocalTensor<half>& groupResult, uint32_t actualM,
                                            uint32_t actualN, bool firstGroup)
    {
        const uint32_t count = actualM * GetUbRowStride(actualN);
        if (firstGroup) {
#if QBMM_X2_PERGROUP_PROFILE_AIV_CAST
            AscendC::Cast(accumulation, groupResult, AscendC::RoundMode::CAST_NONE, count);
#endif
        } else {
#if QBMM_X2_PERGROUP_PROFILE_AIV_CAST
            AscendC::Cast(castTmp_, groupResult, AscendC::RoundMode::CAST_NONE, count);
            AscendC::PipeBarrier<PIPE_V>();
#endif
#if QBMM_X2_PERGROUP_PROFILE_AIV_ADD
            AscendC::Add(accumulation, accumulation, castTmp_, count);
#endif
        }
#if QBMM_X2_PERGROUP_PROFILE_AIV_CAST || QBMM_X2_PERGROUP_PROFILE_AIV_ADD
        AscendC::PipeBarrier<PIPE_V>();
#endif
    }

#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE
    __aicore__ inline void BeginAccumulateGroupCast(
        const AscendC::LocalTensor<half>& groupResult, uint8_t slot,
        uint32_t actualM, uint32_t actualN, bool firstGroup)
    {
        const uint32_t count = actualM * GetUbRowStride(actualN);
        if (firstGroup) {
#if QBMM_X2_PERGROUP_PROFILE_AIV_CAST
            AscendC::Cast(accumulation_, groupResult, AscendC::RoundMode::CAST_NONE, count);
#endif
        } else {
#if QBMM_X2_PERGROUP_PROFILE_AIV_CAST
            AscendC::Cast(castTmp_, groupResult, AscendC::RoundMode::CAST_NONE, count);
#endif
        }
        // This event is ordered after Cast on PIPE_V. The scalar may now issue
        // the next same-slot MMAD on PIPE_M before waiting for Cast completion.
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(slotReadDoneEvent_[slot]);
    }

    __aicore__ inline void FinishAccumulateGroupCast(uint8_t slot,
                                                      uint32_t actualM,
                                                      uint32_t actualN,
                                                      bool firstGroup)
    {
        const uint32_t count = actualM * GetUbRowStride(actualN);
        // MMAD for the next same-slot group has already been issued by the
        // caller. Wait only when FixPipe is about to need this UB slot.
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(slotReadDoneEvent_[slot]);
        NotifyRingCredit(slot);
        if (!firstGroup) {
#if QBMM_X2_PERGROUP_PROFILE_AIV_CAST
            AscendC::PipeBarrier<PIPE_V>();
#endif
#if QBMM_X2_PERGROUP_PROFILE_AIV_ADD
            AscendC::Add(accumulation_, accumulation_, castTmp_, count);
#if QBMM_X2_PERGROUP_DEFER_AIV_ADD_WAIT
            accumulationPending_ = true;
#endif
#endif
        }
#if !QBMM_X2_PERGROUP_DEFER_AIV_ADD_WAIT && \
    (QBMM_X2_PERGROUP_PROFILE_AIV_CAST || QBMM_X2_PERGROUP_PROFILE_AIV_ADD)
        AscendC::PipeBarrier<PIPE_V>();
#endif
    }

#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE && QBMM_X2_PERGROUP_DEFER_AIV_ADD_WAIT
    __aicore__ inline void WaitPendingAccumulation()
    {
        if (accumulationPending_) {
            AscendC::PipeBarrier<PIPE_V>();
            accumulationPending_ = false;
        }
    }
#endif

#endif

    __aicore__ inline void AddBiasBlock(const AscendC::LocalTensor<float>& accumulation,
                                        uint32_t actualM, uint32_t actualN)
    {
        constexpr uint32_t elemsPerRepeat = 256U / sizeof(float);
        const uint8_t rowStride = static_cast<uint8_t>(GetUbRowStride(actualN) * sizeof(float) / 32U);
        // Full tiles can contain 256 rows, but the repeat field is uint8.
        // Chunk Vector repeats without splitting the Cube/MTE2/FixPipe tile.
        constexpr uint32_t maxRepeat = 255U;
        const uint32_t ubRowStride = GetUbRowStride(actualN);
        for (uint32_t row = 0; row < actualM; row += maxRepeat) {
            const uint8_t repeats = static_cast<uint8_t>(QbmmX2PerGroupMin(actualM - row, maxRepeat));
            const uint64_t rowOffset = static_cast<uint64_t>(row) * ubRowStride;
            for (uint32_t col = 0; col < actualN; col += elemsPerRepeat) {
                const uint32_t width = static_cast<uint32_t>(QbmmX2PerGroupMin(actualN - col, elemsPerRepeat));
                AscendC::Add<float>(accumulation[rowOffset + col], accumulation[rowOffset + col], biasU_[col],
                                  static_cast<uint64_t>(width), repeats,
                                  AscendC::BinaryRepeatParams(1, 1, 1, rowStride, rowStride, 0));
            }
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CopyOut(const QbmmX2PerGroupTile& tile)
    {
        const auto& mm = tilingData_->matmulTiling;
        const uint64_t yBase = tile.batchC * static_cast<uint64_t>(mm.m) * mm.n +
                               tile.mOffset * mm.n + tile.nOffset;

        if (hasBias_) {
#if QBMM_X2_PERGROUP_PROFILE_AIV_BIAS
            AddBiasBlock(accumulation_, tile.actualM, tile.actualN);
#endif
        }
#if QBMM_X2_PERGROUP_ASYNC_STORE
        // Keep MTE3 on an independent FP16 tile so the next tile may reuse
        // both group slots and run AIC/AIV while this store is in flight.
        AscendC::LocalTensor<half> output = output_;
#else
        // Legacy path reuses FP16 input slot 0 and must synchronously wait
        // before the following tile can overwrite it.
        AscendC::LocalTensor<half> output = groupResult_[0];
#endif
        const uint32_t count = tile.actualM * GetUbRowStride(tile.actualN);
#if QBMM_X2_PERGROUP_PROFILE_AIV_OUTPUT_CAST
        AscendC::Cast(output, accumulation_, AscendC::RoundMode::CAST_RINT, count);
#endif
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outputReadyEvent_);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outputReadyEvent_);
#if QBMM_X2_PERGROUP_PROFILE_AIV_MTE3
        AscendC::DataCopyExtParams params{static_cast<uint16_t>(tile.actualM),
            static_cast<uint32_t>(tile.actualN * sizeof(half)), 0,
            static_cast<uint32_t>((mm.n - tile.actualN) * sizeof(half)), 0};
        AscendC::DataCopyPad(yGlobal_[yBase], output, params);
#endif
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(outputReleasedEvent_);
#if QBMM_X2_PERGROUP_ASYNC_STORE
        outputInFlight_ = true;
#else
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(outputReleasedEvent_);

        // CopyScale relays this store-completion fence through MTE2_FIX
        // before the next tile's FIX can overwrite the reused UB slots.
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(outputToInputEvent_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(outputToInputEvent_);
#endif
    }

#if QBMM_X2_PERGROUP_ASYNC_STORE
    __aicore__ inline void WaitPreviousStore()
    {
        if (outputInFlight_) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(outputReleasedEvent_);
            outputInFlight_ = false;
        }
    }
#endif

    __aicore__ inline void WaitRingReady(uint8_t slot)
    {
        QbmmX2PerGroupWaitCvFlag<PIPE_FIX, PIPE_MTE2>(
            QBMM_X2_PERGROUP_CUBE2VEC_FLAG + slot);
    }

    __aicore__ inline void NotifyRingCredit(uint8_t slot)
    {
        QbmmX2PerGroupSetCvFlag<PIPE_MTE2, PIPE_FIX>(
            QBMM_X2_PERGROUP_VEC2CUBE_FLAG + slot);
    }

private:
    const TilingData* tilingData_{nullptr};
    AscendC::TPipe* pipe_{nullptr};
    AscendC::GlobalTensor<half> yGlobal_;
    AscendC::GlobalTensor<half> biasGlobal_;
    AscendC::LocalTensor<half> groupResult_[QBMM_X2_PERGROUP_RING_DEPTH];
#if QBMM_X2_PERGROUP_ASYNC_STORE
    AscendC::LocalTensor<half> output_;
#endif
    AscendC::LocalTensor<float> accumulation_;
    AscendC::LocalTensor<float> castTmp_;
    AscendC::LocalTensor<float> biasU_;
    bool hasBias_{false};
    bool outputInFlight_{false};
#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE && QBMM_X2_PERGROUP_DEFER_AIV_ADD_WAIT
    bool accumulationPending_{false};
#endif
    uint64_t ringSlotElements_{0};
    AscendC::TEventID inputReadyEvent_[QBMM_X2_PERGROUP_RING_DEPTH]{};
#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE
    AscendC::TEventID slotReadDoneEvent_[QBMM_X2_PERGROUP_RING_DEPTH]{};
#else
    AscendC::TEventID inputReleasedEvent_{};
#endif
    AscendC::TEventID outputReadyEvent_{};
    AscendC::TEventID outputReleasedEvent_{};
#if !QBMM_X2_PERGROUP_ASYNC_STORE
    AscendC::TEventID outputToInputEvent_{};
#endif
};

} // namespace Block
} // namespace Gemm
} // namespace Cmct

