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
        for (uint8_t slot = 1; slot < QBMM_X2_PERGROUP_RING_DEPTH; ++slot) {
            inputReadyEvent_[slot] = inputReadyEvent_[0];
        }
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
        // T = baseM * baseN. Fused triple-slot mode uses 6*T input + 4*T
        // accumulator + optional 2*T output + optional 4*N bias. No castTmp.
        // Non-fused double-slot mode retains its original 14*T async budget.
        accumulation_ =
            AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, groupBytes, ringSlotElements_);
        uint64_t outputOffset = groupBytes + floatBytes;
#if !QBMM_X2_PERGROUP_FUSED_CAST_ADD
        castTmp_ = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC,
                                               groupBytes + floatBytes, ringSlotElements_);
        outputOffset += floatBytes;
#endif
#if QBMM_X2_PERGROUP_ASYNC_STORE
        output_ = AscendC::LocalTensor<half>(AscendC::TPosition::VECCALC,
                                             outputOffset, ringSlotElements_);
        const uint64_t biasOffset = outputOffset + halfBytes;
#else
        const uint64_t biasOffset = outputOffset;
#endif
        if (hasBias_) {
            biasU_ = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, biasOffset, mm.baseN);
        }
        outputInFlight_ = false;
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

    __aicore__ inline void RecycleSlot(uint8_t slot)
    {
#if QBMM_X2_PERGROUP_DEFER_UB_RECYCLE
        if (recyclePending_[slot]) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(slotReadDoneEvent_[slot]);
            NotifyRingCredit(slot);
            recyclePending_[slot] = false;
        }
#else
        (void)slot;
#endif
    }

    __aicore__ inline void BeginConsumeGroup(uint64_t group, uint8_t slot, uint32_t actualM,
                                             uint32_t actualN)
    {
        WaitRingReady(slot);
        // No group DMA: FIX has already written groupResult_[slot]. Relay
        // readiness from FIX -> MTE2 (above) -> V using supported event types.
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_[slot]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_[slot]);
#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE
        AccumulateGroupAndRelease(groupResult_[slot], slot, actualM, actualN, group == 0UL);
#else
        AccumulateGroup(accumulation_, groupResult_[slot], actualM, actualN, group == 0UL);
        // Publish Vector completion here. EndConsumeGroup delays the matching
        // wait/credit relay until after the next group has been produced.
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(inputReleasedEvent_);
#endif
    }

    __aicore__ inline void EndConsumeGroup(uint8_t slot)
    {
#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE
        // AccumulateGroupAndRelease has already returned the slot credit.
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
        // Drain before bias reuses slot zero, output and the next tile.
        for (uint8_t slot = 0; slot < QBMM_X2_PERGROUP_RING_DEPTH; ++slot) {
            RecycleSlot(slot);
        }
#if QBMM_X2_PERGROUP_ASYNC_STORE
        // Delay the previous tile's MTE3 wait until the current tile has
        // completed Cube/Fix/Vector accumulation. Its independent FP16
        // output buffer makes that overlap safe.
        WaitPreviousStore();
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
#if QBMM_X2_PERGROUP_FUSED_CAST_ADD
    // Cast's trait template argument must have static storage duration on
    // this SDK; a function-local automatic constexpr is not accepted.
    static constexpr AscendC::Reg::CastTrait halfToFloat = {
        AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
        AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

    static __simd_vf__ inline void CastAddVf(__ubuf__ float* dst, __ubuf__ half* src,
                                            uint32_t count, uint16_t repeats, uint32_t lanes)
    {
        AscendC::Reg::RegTensor<half> input;
        AscendC::Reg::RegTensor<float> converted;
        AscendC::Reg::RegTensor<float> acc;
        for (uint16_t i = 0; i < repeats; ++i) {
            auto mask = AscendC::Reg::UpdateMask<float>(count);
            const uint32_t offset = static_cast<uint32_t>(i) * lanes;
            AscendC::Reg::LoadAlign<half, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(input, src + offset);
            AscendC::Reg::Cast<float, half, halfToFloat>(converted, input, mask);
            AscendC::Reg::LoadAlign(acc, dst + offset);
            AscendC::Reg::Add(acc, acc, converted, mask);
            AscendC::Reg::StoreAlign(dst + offset, acc, mask);
        }
    }

    __aicore__ inline void FusedCastAdd(const AscendC::LocalTensor<float>& accumulation,
                                       const AscendC::LocalTensor<half>& groupResult, uint32_t count)
    {
        const uint32_t lanes = AscendC::GetVecLen() / sizeof(float);
        const uint16_t repeats = static_cast<uint16_t>((count + lanes - 1U) / lanes);
        // Whole-register reads stay within the allocated baseM*baseN slots;
        // the final mask restricts writes to actualM*aligned(actualN).
        auto dst = reinterpret_cast<__ubuf__ float*>(accumulation.GetPhyAddr());
        auto src = reinterpret_cast<__ubuf__ half*>(groupResult.GetPhyAddr());
        AscendC::VF_CALL<CastAddVf>(dst, src, count, repeats, lanes);
    }
#endif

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
        // FP16 bias row; keep its FP32 conversion separate from the output slot.
        AscendC::DataCopyExtParams params{1, static_cast<uint32_t>(tile.actualN * sizeof(half)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<half> padParams;
        AscendC::DataCopyPad(groupResult_[0], biasGlobal_[gmOffset], params, padParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_[0]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_[0]);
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
#if QBMM_X2_PERGROUP_FUSED_CAST_ADD
            FusedCastAdd(accumulation, groupResult, count);
#else
            AscendC::Cast(castTmp_, groupResult, AscendC::RoundMode::CAST_NONE, count);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(accumulation, accumulation, castTmp_, count);
#endif
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE
    __aicore__ inline void AccumulateGroupAndRelease(const AscendC::LocalTensor<half>& groupResult,
                                                      uint8_t slot, uint32_t actualM,
                                                      uint32_t actualN, bool firstGroup)
    {
        const uint32_t count = actualM * GetUbRowStride(actualN);
        if (firstGroup) {
            AscendC::Cast(accumulation_, groupResult, AscendC::RoundMode::CAST_NONE, count);
            // The FP16 slot is dead immediately after Cast. Returning it here
            // lets the next FIX write overlap the remainder of Vector work.
            ReleaseRingAfterRead(slot);
        } else {
#if QBMM_X2_PERGROUP_FUSED_CAST_ADD
            FusedCastAdd(accumulation_, groupResult, count);
            // The fused VF reads input throughout its execution. Return the
            // credit only after V completion; never reuse Cast-only timing.
            ReleaseRingAfterRead(slot);
#else
            AscendC::Cast(castTmp_, groupResult, AscendC::RoundMode::CAST_NONE, count);
            ReleaseRingAfterRead(slot);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(accumulation_, accumulation_, castTmp_, count);
#endif
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ReleaseRingAfterRead(uint8_t slot)
    {
        // Order credit after the last FP16 read: Cast in the baseline or
        // the entire VF in fused mode. MTE2 relays it to FIX.
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(slotReadDoneEvent_[slot]);
#if QBMM_X2_PERGROUP_DEFER_UB_RECYCLE
        // Submission only. The scheduler can produce into the spare slot
        // before it waits for this slot's completion and returns its credit.
        recyclePending_[slot] = true;
#else
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(slotReadDoneEvent_[slot]);
        NotifyRingCredit(slot);
#endif
    }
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
            AddBiasBlock(accumulation_, tile.actualM, tile.actualN);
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
        AscendC::Cast(output, accumulation_, AscendC::RoundMode::CAST_RINT, count);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outputReadyEvent_);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outputReadyEvent_);
        AscendC::DataCopyExtParams params{static_cast<uint16_t>(tile.actualM),
            static_cast<uint32_t>(tile.actualN * sizeof(half)), 0,
            static_cast<uint32_t>((mm.n - tile.actualN) * sizeof(half)), 0};
        AscendC::DataCopyPad(yGlobal_[yBase], output, params);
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
#if !QBMM_X2_PERGROUP_FUSED_CAST_ADD
    AscendC::LocalTensor<float> castTmp_;
#endif
    AscendC::LocalTensor<float> biasU_;
    bool hasBias_{false};
    bool outputInFlight_{false};
#if QBMM_X2_PERGROUP_DEFER_UB_RECYCLE
    bool recyclePending_[QBMM_X2_PERGROUP_RING_DEPTH]{};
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

