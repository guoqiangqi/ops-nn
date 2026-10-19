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

// Profiling-only switch. When enabled, AIV arithmetic and data movement are
// bypassed while all AIC/AIV and local pipeline handshakes are preserved.
// The output tensor is intentionally not written in this mode.
#ifndef QBMM_X2_PERGROUP_CUBE_ONLY_PROFILE
#define QBMM_X2_PERGROUP_CUBE_ONLY_PROFILE 1
#endif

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
        inputReadyEvent_ = pipe->FetchEventID<AscendC::HardEvent::MTE2_V>();
        inputReleasedEvent_ = pipe->FetchEventID<AscendC::HardEvent::V_MTE2>();
        outputReadyEvent_ = pipe->FetchEventID<AscendC::HardEvent::V_MTE3>();
        outputReleasedEvent_ = pipe->FetchEventID<AscendC::HardEvent::MTE3_V>();
        outputToInputEvent_ = pipe->FetchEventID<AscendC::HardEvent::MTE3_MTE2>();

        const auto& mm = tilingData_->matmulTiling;
        m0_ = mm.baseM / QBMM_X2_PERGROUP_M_SPLIT;
        ringSlotElements_ = m0_ * mm.baseN;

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
        // Two FP16 input slots (4*T), two FP32 accumulators (8*T), one FP32
        // cast temporary (4*T), plus optional FP32 bias (4*N): 16*T + 4*N.
        accumulation0_ =
            AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, groupBytes, ringSlotElements_);
        accumulation1_ = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC,
                                                      groupBytes + floatBytes, ringSlotElements_);
        castTmp_ = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC,
                                               groupBytes + floatBytes * 2UL, ringSlotElements_);
        if (hasBias_) {
            biasU_ = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC,
                                                 groupBytes + floatBytes * 3UL, mm.baseN);
        }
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

    __aicore__ inline void BeginConsumeGroup(uint64_t m0Index, uint64_t group, uint8_t slot, uint32_t actualM,
                                             uint32_t actualN)
    {
        WaitRingReady(slot);
        // No group DMA: FIX has already written groupResult_[slot]. Relay
        // readiness from FIX -> MTE2 (above) -> V using supported event types.
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_);
#if QBMM_X2_PERGROUP_CUBE_ONLY_PROFILE
        // Keep the original FIX -> MTE2 -> V and V -> MTE2 event chain, but
        // deliberately omit Cast/Add so profiling measures the AIC/FixPipe
        // producer with only the mandatory consumer-side synchronization.
        (void)m0Index;
        (void)group;
        (void)actualM;
        (void)actualN;
#else
        AscendC::LocalTensor<float> accumulation = m0Index == 0UL ? accumulation0_ : accumulation1_;
        AccumulateGroup(accumulation, groupResult_[slot], actualM, actualN, group == 0UL);
#endif
        // Only publish Vector completion here. The kernel delays the matching
        // wait/credit relay until after the next group has been produced, so
        // that group's Cube/FixPipe can overlap this Vector accumulation.
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(inputReleasedEvent_);
    }

    __aicore__ inline void EndConsumeGroup(uint8_t slot)
    {
        // There is one V_MTE2 event id, hence Begin/End remain one-to-one.
        // Return the UB credit only after Vector has finished reading the slot.
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(inputReleasedEvent_);
        NotifyRingCredit(slot);
    }

    __aicore__ inline void StoreTile(const QbmmX2PerGroupTile& tile)
    {
#if QBMM_X2_PERGROUP_CUBE_ONLY_PROFILE
        SignalOnlyStoreTile(tile);
#else
        if (hasBias_) {
            CopyBiasToUb(tile);
        }
        CopyOut(tile);
#endif
    }

private:
    __aicore__ inline void SignalOnlyStoreTile(const QbmmX2PerGroupTile& tile)
    {
        // Preserve the bias-copy MTE2 -> V event pair even though neither the
        // bias DMA nor its Cast is issued in cube-only profiling mode.
        if (hasBias_) {
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_);
        }

        // Replay the output-side event sequence once for every valid M half.
        // Vector Cast and MTE3 DataCopy are intentionally absent.
        for (uint64_t m0Index = 0; m0Index < QBMM_X2_PERGROUP_M_SPLIT; ++m0Index) {
            const uint64_t m0Offset = m0Index * m0_;
            if (m0Offset >= tile.actualM) {
                continue;
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outputReadyEvent_);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outputReadyEvent_);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(outputReleasedEvent_);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(outputReleasedEvent_);
        }

        // Keep the final slot-reuse fence so the next tile observes exactly
        // the same synchronization boundary as the normal epilogue.
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(outputToInputEvent_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(outputToInputEvent_);
    }

    __aicore__ inline static uint32_t GetUbRowStride(uint32_t actualN)
    {
        constexpr uint32_t halfPerBlock = 32U / sizeof(half);
        return (actualN + halfPerBlock - 1U) / halfPerBlock * halfPerBlock;
    }

    __aicore__ inline void CopyBiasToUb(const QbmmX2PerGroupTile& tile)
    {
        const uint64_t batch = tilingData_->params.biasThreeDim == 0U ? 0UL : tile.batchC;
        const uint64_t gmOffset = batch * tilingData_->matmulTiling.n + tile.nOffset;
        // All groups have been consumed. Reuse FP16 input slot 0 for one
        // FP16 bias row; the FP32 bias row must survive both half-tile outputs.
        AscendC::DataCopyExtParams params{1, static_cast<uint32_t>(tile.actualN * sizeof(half)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<half> padParams;
        AscendC::DataCopyPad(groupResult_[0], biasGlobal_[gmOffset], params, padParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_);
        // FP16 -> FP32 is exact. Bias is in the output domain, with no group scale.
        AscendC::Cast(biasU_, groupResult_[0], AscendC::RoundMode::CAST_NONE, tile.actualN);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void AccumulateGroup(const AscendC::LocalTensor<float>& accumulation,
                                            const AscendC::LocalTensor<half>& groupResult, uint32_t actualM,
                                            uint32_t actualN, bool firstGroup)
    {
        const uint32_t count = actualM * GetUbRowStride(actualN);
        if (firstGroup) {
            AscendC::Cast(accumulation, groupResult, AscendC::RoundMode::CAST_NONE, count);
        } else {
            AscendC::Cast(castTmp_, groupResult, AscendC::RoundMode::CAST_NONE, count);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(accumulation, accumulation, castTmp_, count);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void AddBiasBlock(const AscendC::LocalTensor<float>& accumulation,
                                        uint32_t actualM, uint32_t actualN)
    {
        constexpr uint32_t elemsPerRepeat = 256U / sizeof(float);
        const uint8_t rowStride = static_cast<uint8_t>(GetUbRowStride(actualN) * sizeof(float) / 32U);
        // Broadcast one bias row across all rows; at most four column chunks
        // for baseN<=256. The repeat count covers the M dimension.
        for (uint32_t col = 0; col < actualN; col += elemsPerRepeat) {
            const uint32_t width = static_cast<uint32_t>(QbmmX2PerGroupMin(actualN - col, elemsPerRepeat));
            AscendC::Add<float>(accumulation[col], accumulation[col], biasU_[col],
                              static_cast<uint64_t>(width), static_cast<uint8_t>(actualM),
                              AscendC::BinaryRepeatParams(1, 1, 1, rowStride, rowStride, 0));
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CopyOut(const QbmmX2PerGroupTile& tile)
    {
        const auto& mm = tilingData_->matmulTiling;
        const uint64_t yBase = tile.batchC * static_cast<uint64_t>(mm.m) * mm.n +
                               tile.mOffset * mm.n + tile.nOffset;

        for (uint64_t m0Index = 0; m0Index < QBMM_X2_PERGROUP_M_SPLIT; ++m0Index) {
            const uint64_t m0Offset = m0Index * m0_;
            if (m0Offset >= tile.actualM) {
                continue;
            }
            const uint32_t m0Actual = static_cast<uint32_t>(QbmmX2PerGroupMin(
                m0_, static_cast<uint64_t>(tile.actualM) - m0Offset));
            AscendC::LocalTensor<float> accumulation = m0Index == 0UL ? accumulation0_ : accumulation1_;
            if (hasBias_) {
                AddBiasBlock(accumulation, m0Actual, tile.actualN);
            }
            // Reuse input slot 0/1 for the corresponding half-tile output.
            // Both slots are dead after group reduction; bias has its own row.
            AscendC::LocalTensor<half> output = groupResult_[m0Index];
            const uint32_t count = m0Actual * GetUbRowStride(tile.actualN);
            AscendC::Cast(output, accumulation, AscendC::RoundMode::CAST_RINT, count);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outputReadyEvent_);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outputReadyEvent_);
            AscendC::DataCopyExtParams params{static_cast<uint16_t>(m0Actual),
                static_cast<uint32_t>(tile.actualN * sizeof(half)), 0,
                static_cast<uint32_t>((mm.n - tile.actualN) * sizeof(half)), 0};
            AscendC::DataCopyPad(yGlobal_[yBase + m0Offset * mm.n], output, params);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(outputReleasedEvent_);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(outputReleasedEvent_);
        }
        // The next tile reuses these slots through FIX.
        // CopyScale's MTE2_FIX wait also makes
        // FIX wait for this MTE3_MTE2 fence before writing either output slot.
        // One fence after both half-tile stores protects both reused UB slots.
        // This dependency is required even when diagnostic printing is disabled.
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(outputToInputEvent_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(outputToInputEvent_);
    }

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
    AscendC::LocalTensor<float> accumulation0_;
    AscendC::LocalTensor<float> accumulation1_;
    AscendC::LocalTensor<float> castTmp_;
    AscendC::LocalTensor<float> biasU_;
    bool hasBias_{false};
    uint64_t m0_{0};
    uint64_t ringSlotElements_{0};
    AscendC::TEventID inputReadyEvent_{};
    AscendC::TEventID inputReleasedEvent_{};
    AscendC::TEventID outputReadyEvent_{};
    AscendC::TEventID outputReleasedEvent_{};
    AscendC::TEventID outputToInputEvent_{};
};

} // namespace Block
} // namespace Gemm
} // namespace Cmct

