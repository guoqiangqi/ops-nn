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

template <class YType_, class LayoutY_, class BiasType_>
class BlockEpilogueX2PerGroup {
public:
    using YType = YType_;
    using LayoutY = LayoutY_;
    using BiasType = BiasType_;
    using TilingData = QbmmX2PerGroupTiling;

    struct Params {
        GM_ADDR outGmAddr{nullptr};
        GM_ADDR biasGmAddr{nullptr};
    };

    __aicore__ inline void Init(const Params& params, const TilingData* tilingData,
                                AscendC::TPipe* pipe)
    {
        tilingData_ = tilingData;
        pipe_ = pipe;
#if !QBMM_X2_PERGROUP_PROFILE_VECTOR_ONLY
        InitEvents();
#endif
#if QBMM_X2_PERGROUP_L0_M128
        const uint64_t vectorM = QbmmX2PerGroupMin(
            static_cast<uint64_t>(tilingData_->matmulTiling.baseM), MAX_VECTOR_M);
#else
        const uint64_t vectorM = tilingData_->matmulTiling.baseM;
#endif
        ringSlotElements_ = vectorM * tilingData_->matmulTiling.baseN;
        accumulationElements_ = static_cast<uint64_t>(tilingData_->matmulTiling.baseM) *
                                tilingData_->matmulTiling.baseN;
        InitGlobalTensor(params);
        InitUbBuffer();
        outputInFlight_ = false;
#if QBMM_X2_PERGROUP_PROFILE_VECTOR_ONLY
        profileInputsReady_ = false;
#endif
    }

    __aicore__ inline void BeginProcess()
    {
#if !QBMM_X2_PERGROUP_PROFILE_VECTOR_ONLY
#if QBMM_X2_PERGROUP_GM_RING
        if (QbmmX2PerGroupUseGmRing(tilingData_->matmulTiling.m)) {
            for (uint8_t slot = 0; slot < QBMM_X2_PERGROUP_RING_DEPTH; ++slot) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(gmUbFreeEvent_[slot]);
            }
            return;
        }
#endif
        // Both slots start owned by Cube. Every consumed message returns one
        // credit; the coupled scheduler drains both final credits on exit.
        for (uint8_t slot = 0; slot < QBMM_X2_PERGROUP_RING_DEPTH; ++slot) {
            NotifyRingCredit(slot);
        }
#endif
    }

#if QBMM_X2_PERGROUP_PROFILE_VECTOR_ONLY
    __aicore__ inline void ProcessVectorOnlyTile(const QbmmX2PerGroupTile& tile, uint64_t groupCount)
    {
        if (!profileInputsReady_) {
            // Initialize once on cores with work. Zero stays finite even when
            // ASYNC_STORE=0 reuses input slot 0 for the final output Cast.
            for (uint8_t slot = 0; slot < QBMM_X2_PERGROUP_RING_DEPTH; ++slot) {
                AscendC::Duplicate(groupResult_[slot], static_cast<half>(0),
                                   static_cast<uint32_t>(ringSlotElements_));
            }
            if (hasBias_) {
                AscendC::Duplicate(biasInput_, static_cast<half>(0), tilingData_->matmulTiling.baseN);
            }
            AscendC::PipeBarrier<PIPE_V>();
            profileInputsReady_ = true;
        }
        for (uint64_t group = 0; group < groupCount; ++group) {
#if QBMM_X2_PERGROUP_L0_M128
            if (tile.actualM > MAX_VECTOR_M) {
                // Match the complete-M Cube path's balanced two-slice layout.
                const uint32_t firstM = (tile.actualM + 1U) >> 1U;
                for (uint8_t slot = 0; slot < QBMM_X2_PERGROUP_RING_DEPTH; ++slot) {
                    const uint32_t mOffset = slot == 0U ? 0U : firstM;
                    const uint32_t actualM = slot == 0U ? firstM : tile.actualM - firstM;
                    auto accumulation = accumulation_[static_cast<uint64_t>(mOffset) *
                                                      GetUbRowStride(tile.actualN)];
                    AccumulateGroup(accumulation, groupResult_[slot], actualM, tile.actualN,
                                    group == 0UL, true);
                }
            } else
#endif
            {
                const uint8_t slot = static_cast<uint8_t>(group & 1UL);
                bool forceFused = false;
#if QBMM_X2_PERGROUP_L0_M128
                // An M128 allocation has no castTmp, including its <=64-row
                // tail tiles when the legacy FUSED_CAST_ADD switch is off.
                forceFused = tilingData_->matmulTiling.baseM > MAX_VECTOR_M;
#endif
                AccumulateGroup(accumulation_, groupResult_[slot], tile.actualM, tile.actualN,
                                group == 0UL, forceFused);
            }
        }
        if (groupCount != 0UL) {
            StoreTile(tile);
        }
    }
#endif

    __aicore__ inline QbmmX2PerGroupOutputTensor GetGroupOutput(uint8_t slot)
    {
        return groupResult_[slot];
    }

#if QBMM_X2_PERGROUP_GM_RING && !QBMM_X2_PERGROUP_PROFILE_VECTOR_ONLY
    __aicore__ inline void CopyGmGroupSlice(const AscendC::GlobalTensor<half>& groupInput,
                                            uint8_t gmSlot, uint8_t ubSlot, uint32_t mOffset,
                                            uint32_t actualM, uint32_t actualN,
                                            bool firstSlice, bool lastSlice)
    {
        if (firstSlice) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(QBMM_X2_PERGROUP_GM_FLAG + gmSlot);
        }
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(gmUbFreeEvent_[ubSlot]);
        AscendC::DataCopyExtParams params{static_cast<uint16_t>(actualM),
            static_cast<uint32_t>(actualN * sizeof(half)),
            static_cast<uint32_t>((X2PG_GM_SLOT_N - actualN) * sizeof(half)), 0, 0};
        AscendC::DataCopyPadExtParams<half> padding{
            true, 0, static_cast<uint8_t>(GetUbRowStride(actualN) - actualN), static_cast<half>(0)};
        AscendC::DataCopyPad(groupResult_[ubSlot],
                            groupInput[static_cast<uint64_t>(mOffset) * X2PG_GM_SLOT_N], params, padding);
        if (lastSlice) {
            // Ordered after both DMA reads, not after Vector. The GM slot may
            // now be overwritten while the last slice is still being reduced.
            AscendC::SetFlag<AscendC::HardEvent::MTE2_FIX>(QBMM_X2_PERGROUP_GM_FLAG + gmSlot);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(gmUbReadyEvent_[ubSlot]);
    }

    __aicore__ inline void ConsumeGmGroupSlice(uint64_t group, uint8_t ubSlot,
                                               uint32_t mOffset, uint32_t actualM, uint32_t actualN)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(gmUbReadyEvent_[ubSlot]);
        auto accumulation = accumulation_[static_cast<uint64_t>(mOffset) * GetUbRowStride(actualN)];
        bool forceFused = false;
#if QBMM_X2_PERGROUP_L0_M128
        forceFused = tilingData_->matmulTiling.baseM > MAX_VECTOR_M;
#endif
        // Keep the same first-group Cast and ordered FP32 group accumulation.
        // VF reads its input throughout execution, so UB is released after V.
        AccumulateGroup(accumulation, groupResult_[ubSlot], actualM, actualN, group == 0UL, forceFused);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(gmUbFreeEvent_[ubSlot]);
    }
#endif

    __aicore__ inline void BeginConsumeGroup(uint64_t group, uint8_t slot, uint32_t actualM,
                                             uint32_t actualN)
    {
#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE && !QBMM_X2_PERGROUP_FUSED_CAST_ADD
        BeginConsumeGroupCast(group, slot, 0U, actualM, actualN);
        FinishConsumeGroupCast(group, slot, 0U, actualM, actualN);
#else
        WaitRingReady(slot);
#if !QBMM_X2_PERGROUP_USE_DIRECT_FIX_V
        // No group DMA: FIX has already written groupResult_[slot]. Relay
        // readiness from FIX -> MTE2 (above) -> V using supported event types.
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_[slot]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_[slot]);
#endif
#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE
        AccumulateGroupAndRelease(accumulation_, groupResult_[slot], slot,
                                  actualM, actualN, group == 0UL);
#else
        AccumulateGroup(accumulation_, groupResult_[slot], actualM, actualN, group == 0UL);
#if QBMM_X2_PERGROUP_USE_DIRECT_FIX_V
        NotifyRingCredit(slot);
#else
        // Publish Vector completion here. EndConsumeGroup delays the matching
        // wait/credit relay until after the next group has been produced.
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(inputReleasedEvent_);
#endif
#endif
#endif
    }

#if QBMM_X2_PERGROUP_L0_M128
    __aicore__ inline void BeginConsumeGroupSlice(uint64_t group, uint8_t slot,
                                                  uint32_t mOffset, uint32_t actualM,
                                                  uint32_t actualN)
    {
        WaitRingReady(slot);
#if !QBMM_X2_PERGROUP_USE_DIRECT_FIX_V
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_[slot]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_[slot]);
#endif
        AscendC::LocalTensor<float> accumulation =
            accumulation_[static_cast<uint64_t>(mOffset) * GetUbRowStride(actualN)];
#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE
        AccumulateGroupAndRelease(accumulation, groupResult_[slot], slot,
                                  actualM, actualN, group == 0UL, true);
#else
        AccumulateGroup(accumulation, groupResult_[slot], actualM, actualN,
                        group == 0UL, true);
#if QBMM_X2_PERGROUP_USE_DIRECT_FIX_V
        NotifyRingCredit(slot);
#else
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(inputReleasedEvent_);
#endif
#endif
    }
#endif

#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE && !QBMM_X2_PERGROUP_FUSED_CAST_ADD
    __aicore__ inline void BeginConsumeGroupCast(uint64_t group, uint8_t slot,
                                                 uint32_t mOffset, uint32_t actualM,
                                                 uint32_t actualN)
    {
        WaitRingReady(slot);
#if !QBMM_X2_PERGROUP_USE_DIRECT_FIX_V
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_[slot]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_[slot]);
#endif
        // The previous Add still reads castTmp and writes accumulation.
        // Drain before either buffer is reused, not at the end of that Add.
        WaitPendingAccumulation();
#if QBMM_X2_PERGROUP_PROFILE_VECTOR_COMPUTE
        const uint32_t count = actualM * GetUbRowStride(actualN);
        AscendC::LocalTensor<float> accumulation =
            accumulation_[static_cast<uint64_t>(mOffset) * GetUbRowStride(actualN)];
        if (group == 0UL) {
            AscendC::Cast(accumulation, groupResult_[slot], AscendC::RoundMode::CAST_NONE, count);
        } else {
            AscendC::Cast(castTmp_, groupResult_[slot], AscendC::RoundMode::CAST_NONE, count);
        }
#endif
        ReleaseRingAfterRead(slot);
    }

    __aicore__ inline void FinishConsumeGroupCast(uint64_t group, uint8_t slot,
                                                  uint32_t mOffset, uint32_t actualM,
                                                  uint32_t actualN)
    {
        (void)slot;
        if (group != 0UL) {
            AscendC::PipeBarrier<PIPE_V>();
#if QBMM_X2_PERGROUP_PROFILE_VECTOR_COMPUTE
            AscendC::LocalTensor<float> accumulation =
                accumulation_[static_cast<uint64_t>(mOffset) * GetUbRowStride(actualN)];
            AscendC::Add(accumulation, accumulation, castTmp_, actualM * GetUbRowStride(actualN));
#endif
        }
#if QBMM_X2_PERGROUP_DEFER_AIV_ADD_WAIT
        // Also track first-group initialization, so a one-group tile is
        // ordered before output or bias touches the accumulation buffers.
        accumulationPending_ = true;
#else
        AscendC::PipeBarrier<PIPE_V>();
#endif
    }
#endif

    __aicore__ inline void EndConsumeGroup(uint8_t slot)
    {
#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE || QBMM_X2_PERGROUP_USE_DIRECT_FIX_V
        // Completion/credit publication was already submitted on the V pipe.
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
        WaitPendingAccumulation();
        if (hasBias_) {
#if QBMM_X2_PERGROUP_PROFILE_VECTOR_ONLY
            AscendC::Cast(biasU_, biasInput_, AscendC::RoundMode::CAST_NONE, tile.actualN);
            AscendC::PipeBarrier<PIPE_V>();
#else
            CopyBiasToUb(tile);
#endif
        }
        for (uint32_t mOffset = 0U; mOffset < tile.actualM; mOffset += MAX_VECTOR_M) {
#if QBMM_X2_PERGROUP_ASYNC_STORE && !QBMM_X2_PERGROUP_PROFILE_VECTOR_ONLY
            // The single FP16 output slice may be reused only after the
            // preceding MTE3 transfer has completed.
            WaitPreviousStore();
#endif
            const uint32_t actualM = static_cast<uint32_t>(QbmmX2PerGroupMin(
                MAX_VECTOR_M, static_cast<uint64_t>(tile.actualM - mOffset)));
            CopyOutSlice(tile, mOffset, actualM);
        }
    }

    __aicore__ inline void EndProcess()
    {
#if QBMM_X2_PERGROUP_PROFILE_VECTOR_ONLY
        AscendC::PipeBarrier<PIPE_V>();
#else
        WaitPendingAccumulation();
#if QBMM_X2_PERGROUP_ASYNC_STORE
        WaitPreviousStore();
#endif
#if QBMM_X2_PERGROUP_GM_RING
        if (QbmmX2PerGroupUseGmRing(tilingData_->matmulTiling.m)) {
            for (uint8_t slot = 0; slot < QBMM_X2_PERGROUP_RING_DEPTH; ++slot) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(gmUbFreeEvent_[slot]);
                pipe_->ReleaseEventID<AscendC::HardEvent::MTE2_V>(gmUbReadyEvent_[slot]);
                pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE2>(gmUbFreeEvent_[slot]);
            }
        }
#endif
#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE
        for (uint8_t slot = 0; slot < QBMM_X2_PERGROUP_RING_DEPTH; ++slot) {
            pipe_->ReleaseEventID<AscendC::HardEvent::MTE2_V>(inputReadyEvent_[slot]);
            pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE2>(slotReadDoneEvent_[slot]);
        }
#endif
#endif
    }

private:
    __aicore__ inline void InitEvents()
    {
#if QBMM_X2_PERGROUP_GM_RING
        if (QbmmX2PerGroupUseGmRing(tilingData_->matmulTiling.m)) {
            for (uint8_t slot = 0; slot < QBMM_X2_PERGROUP_RING_DEPTH; ++slot) {
                gmUbReadyEvent_[slot] = pipe_->AllocEventID<AscendC::HardEvent::MTE2_V>();
                gmUbFreeEvent_[slot] = pipe_->AllocEventID<AscendC::HardEvent::V_MTE2>();
            }
        }
#endif
#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE
        for (uint8_t slot = 0; slot < QBMM_X2_PERGROUP_RING_DEPTH; ++slot) {
            // The ready/read-done phases may overlap between the two ring
            // slots, so each slot must own its binary hard-event IDs.
            inputReadyEvent_[slot] = pipe_->AllocEventID<AscendC::HardEvent::MTE2_V>();
            slotReadDoneEvent_[slot] = pipe_->AllocEventID<AscendC::HardEvent::V_MTE2>();
        }
#else
        inputReadyEvent_[0] = pipe_->FetchEventID<AscendC::HardEvent::MTE2_V>();
        inputReadyEvent_[1] = inputReadyEvent_[0];
        inputReleasedEvent_ = pipe_->FetchEventID<AscendC::HardEvent::V_MTE2>();
#endif
        outputReadyEvent_ = pipe_->FetchEventID<AscendC::HardEvent::V_MTE3>();
        outputReleasedEvent_ = pipe_->FetchEventID<AscendC::HardEvent::MTE3_V>();
#if !QBMM_X2_PERGROUP_ASYNC_STORE
        outputToInputEvent_ = pipe_->FetchEventID<AscendC::HardEvent::MTE3_MTE2>();
#endif
    }

    __aicore__ inline void InitGlobalTensor(const Params& params)
    {
        yGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ YType*>(params.outGmAddr));
        hasBias_ = params.biasGmAddr != nullptr;
        if (hasBias_) {
            biasGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ BiasType*>(params.biasGmAddr));
        }
    }

    __aicore__ inline void InitUbBuffer()
    {
        const auto& mm = tilingData_->matmulTiling;
        const uint64_t halfBytes = ringSlotElements_ * sizeof(half);
        const uint64_t accumulationBytes = accumulationElements_ * sizeof(float);
        const uint64_t groupBytes = halfBytes * QBMM_X2_PERGROUP_RING_DEPTH;
        for (uint8_t slot = 0; slot < QBMM_X2_PERGROUP_RING_DEPTH; ++slot) {
            groupResult_[slot] = AscendC::LocalTensor<half>(
                AscendC::TPosition::VECCALC, slot * halfBytes, ringSlotElements_);
        }
        // Vector consumes at most 64 M rows per message, while accumulation
        // spans the complete scheduled M tile (up to 128 rows). VF fusion
        // removes the full FP32 cast temporary from the M128 UB floor plan.
        accumulation_ =
            AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, groupBytes, accumulationElements_);
        uint64_t nextOffset = groupBytes + accumulationBytes;
#if !QBMM_X2_PERGROUP_FUSED_CAST_ADD
#if QBMM_X2_PERGROUP_L0_M128
        if (mm.baseM <= MAX_VECTOR_M) {
#endif
            castTmp_ = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC,
                                                   nextOffset, ringSlotElements_);
            nextOffset += ringSlotElements_ * sizeof(float);
#if QBMM_X2_PERGROUP_L0_M128
        }
#endif
#endif
#if QBMM_X2_PERGROUP_ASYNC_STORE
        output_ = AscendC::LocalTensor<half>(AscendC::TPosition::VECCALC,
                                             nextOffset, ringSlotElements_);
        nextOffset += halfBytes;
#endif
        const uint64_t biasOffset = nextOffset;
        if (hasBias_) {
            biasU_ = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, biasOffset, mm.baseN);
            biasInput_ = AscendC::LocalTensor<half>(AscendC::TPosition::VECCALC,
                                                    biasOffset + mm.baseN * sizeof(float), mm.baseN);
        }
    }

    __aicore__ inline void WaitPendingAccumulation()
    {
#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE && !QBMM_X2_PERGROUP_FUSED_CAST_ADD && \
    QBMM_X2_PERGROUP_DEFER_AIV_ADD_WAIT
        if (accumulationPending_) {
            AscendC::PipeBarrier<PIPE_V>();
            accumulationPending_ = false;
        }
#endif
    }

#if QBMM_X2_PERGROUP_PROFILE_VECTOR_COMPUTE && \
    (QBMM_X2_PERGROUP_FUSED_CAST_ADD || QBMM_X2_PERGROUP_L0_M128)
    // Cast's trait template argument must have static storage duration on
    // this SDK; a function-local automatic constexpr is not accepted.
    static constexpr AscendC::Reg::CastTrait halfToFloat = {
        AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
        AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_NONE};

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
        // The FP16 bias input has a dedicated UB region. Fence its reuse across
        // tiles so MTE2 cannot overwrite it while the previous Cast still reads it.
#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE
        const auto biasReadDone = slotReadDoneEvent_[0];
#else
        const auto biasReadDone = inputReleasedEvent_;
#endif
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(biasReadDone);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(biasReadDone);
        const uint64_t batch = tilingData_->params.biasThreeDim == 0U ? 0UL : tile.batchC;
        const uint64_t gmOffset = batch * tilingData_->matmulTiling.n + tile.nOffset;
        // Keep bias independent from the FIX->Vector result ring: the next tile
        // may already consume a returned ring credit on the Cube side.
        AscendC::DataCopyExtParams params{1, static_cast<uint32_t>(tile.actualN * sizeof(half)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<half> padParams;
        AscendC::DataCopyPad(biasInput_, biasGlobal_[gmOffset], params, padParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_[0]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_[0]);
        // FP16 -> FP32 is exact. Bias is in the output domain, with no group scale.
#if QBMM_X2_PERGROUP_PROFILE_VECTOR_COMPUTE
        AscendC::Cast(biasU_, biasInput_, AscendC::RoundMode::CAST_NONE, tile.actualN);
#endif
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void AccumulateGroup(const AscendC::LocalTensor<float>& accumulation,
                                            const AscendC::LocalTensor<half>& groupResult, uint32_t actualM,
                                            uint32_t actualN, bool firstGroup,
                                            bool forceFused = false)
    {
#if QBMM_X2_PERGROUP_PROFILE_VECTOR_COMPUTE
#if !QBMM_X2_PERGROUP_L0_M128
        (void)forceFused;
#endif
        const uint32_t count = actualM * GetUbRowStride(actualN);
        if (firstGroup) {
            AscendC::Cast(accumulation, groupResult, AscendC::RoundMode::CAST_NONE, count);
        } else {
#if QBMM_X2_PERGROUP_L0_M128
            if (forceFused) {
                FusedCastAdd(accumulation, groupResult, count);
            } else
#endif
            {
#if QBMM_X2_PERGROUP_FUSED_CAST_ADD
                FusedCastAdd(accumulation, groupResult, count);
#else
                AscendC::Cast(castTmp_, groupResult, AscendC::RoundMode::CAST_NONE, count);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(accumulation, accumulation, castTmp_, count);
#endif
            }
        }
#endif
        AscendC::PipeBarrier<PIPE_V>();
    }

#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE
    __aicore__ inline void AccumulateGroupAndRelease(const AscendC::LocalTensor<float>& accumulation,
                                                      const AscendC::LocalTensor<half>& groupResult,
                                                      uint8_t slot, uint32_t actualM,
                                                      uint32_t actualN, bool firstGroup,
                                                      bool forceFused = false)
    {
#if QBMM_X2_PERGROUP_PROFILE_VECTOR_COMPUTE
#if !QBMM_X2_PERGROUP_L0_M128
        (void)forceFused;
#endif
        const uint32_t count = actualM * GetUbRowStride(actualN);
        if (firstGroup) {
            AscendC::Cast(accumulation, groupResult, AscendC::RoundMode::CAST_NONE, count);
            // The FP16 slot is dead immediately after Cast. Returning it here
            // lets the next FIX write overlap the remainder of Vector work.
            ReleaseRingAfterRead(slot);
        } else {
#if QBMM_X2_PERGROUP_L0_M128
            if (forceFused) {
                FusedCastAdd(accumulation, groupResult, count);
                ReleaseRingAfterRead(slot);
            } else
#endif
            {
#if QBMM_X2_PERGROUP_FUSED_CAST_ADD
                FusedCastAdd(accumulation, groupResult, count);
                // The fused VF reads input throughout its execution. Return the
                // credit only after V completion; never reuse Cast-only timing.
                ReleaseRingAfterRead(slot);
#else
                AscendC::Cast(castTmp_, groupResult, AscendC::RoundMode::CAST_NONE, count);
                ReleaseRingAfterRead(slot);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(accumulation, accumulation, castTmp_, count);
#endif
            }
        }
#else
        // WaitRingReady has already ordered this consumer after FIX. No
        // Vector input read remains, but return exactly one credit per slot.
        ReleaseRingAfterRead(slot);
#endif
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ReleaseRingAfterRead(uint8_t slot)
    {
#if QBMM_X2_PERGROUP_USE_DIRECT_FIX_V
        // set_flag(V,FIX) is ordered after the last input read on V.
        // The producer waits on FIX before overwriting this UB slot.
        NotifyRingCredit(slot);
#else
        // V_MTE2 orders the credit after Cast has read this slot. The MTE2
        // side then forwards the credit to FIX; subsequent Add is independent.
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(slotReadDoneEvent_[slot]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(slotReadDoneEvent_[slot]);
        NotifyRingCredit(slot);
#endif
    }
#endif

    __aicore__ inline void AddBiasBlock(const AscendC::LocalTensor<float>& accumulation,
                                        uint32_t actualM, uint32_t actualN)
    {
#if QBMM_X2_PERGROUP_PROFILE_VECTOR_COMPUTE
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
#endif
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CopyOutSlice(const QbmmX2PerGroupTile& tile,
                                        uint32_t mOffset, uint32_t actualM)
    {
#if !QBMM_X2_PERGROUP_PROFILE_VECTOR_ONLY
        const auto& mm = tilingData_->matmulTiling;
        const uint64_t yBase = tile.batchC * static_cast<uint64_t>(mm.m) * mm.n +
                               (tile.mOffset + mOffset) * mm.n + tile.nOffset;
#endif
        const uint32_t rowStride = GetUbRowStride(tile.actualN);
        AscendC::LocalTensor<float> accumulation =
            accumulation_[static_cast<uint64_t>(mOffset) * rowStride];

        if (hasBias_) {
            AddBiasBlock(accumulation, actualM, tile.actualN);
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
#if QBMM_X2_PERGROUP_PROFILE_VECTOR_COMPUTE
        const uint32_t count = actualM * rowStride;
        AscendC::Cast(output, accumulation, AscendC::RoundMode::CAST_RINT, count);
#endif
#if QBMM_X2_PERGROUP_PROFILE_VECTOR_ONLY
        // No output DMA, but complete this slice before reusing its UB buffer.
        AscendC::PipeBarrier<PIPE_V>();
#else
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outputReadyEvent_);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outputReadyEvent_);
        AscendC::DataCopyExtParams params{static_cast<uint16_t>(actualM),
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
#if QBMM_X2_PERGROUP_GM_RING
        if (QbmmX2PerGroupUseGmRing(tilingData_->matmulTiling.m)) {
            // With shared output/input UB, acknowledge the MTE2 fence before
            // V starts another output slice and reuses the same binary flag.
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_[0]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_[0]);
        }
#endif
#endif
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
        QbmmX2PerGroupWaitCvFlag<PIPE_FIX, QBMM_X2_PERGROUP_RING_VECTOR_PIPE>(
            QBMM_X2_PERGROUP_CUBE2VEC_FLAG + slot);
    }

    __aicore__ inline void NotifyRingCredit(uint8_t slot)
    {
        QbmmX2PerGroupSetCvFlag<QBMM_X2_PERGROUP_RING_VECTOR_PIPE, PIPE_FIX>(
            QBMM_X2_PERGROUP_VEC2CUBE_FLAG + slot);
    }

private:
    const TilingData* tilingData_{nullptr};
    AscendC::TPipe* pipe_{nullptr};
    AscendC::GlobalTensor<YType> yGlobal_;
    AscendC::GlobalTensor<BiasType> biasGlobal_;
    AscendC::LocalTensor<half> groupResult_[QBMM_X2_PERGROUP_RING_DEPTH];
#if QBMM_X2_PERGROUP_ASYNC_STORE
    AscendC::LocalTensor<half> output_;
#endif
    AscendC::LocalTensor<float> accumulation_;
    AscendC::LocalTensor<float> castTmp_;
    AscendC::LocalTensor<float> biasU_;
    AscendC::LocalTensor<half> biasInput_;
    bool hasBias_{false};
    bool outputInFlight_{false};
#if QBMM_X2_PERGROUP_PROFILE_VECTOR_ONLY
    bool profileInputsReady_{false};
#endif
#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE && !QBMM_X2_PERGROUP_FUSED_CAST_ADD && \
    QBMM_X2_PERGROUP_DEFER_AIV_ADD_WAIT
    bool accumulationPending_{false};
#endif
    uint64_t ringSlotElements_{0};
    uint64_t accumulationElements_{0};
    static constexpr uint64_t MAX_VECTOR_M = 64UL;
    AscendC::TEventID inputReadyEvent_[QBMM_X2_PERGROUP_RING_DEPTH]{};
#if QBMM_X2_PERGROUP_GM_RING
    AscendC::TEventID gmUbReadyEvent_[QBMM_X2_PERGROUP_RING_DEPTH]{};
    AscendC::TEventID gmUbFreeEvent_[QBMM_X2_PERGROUP_RING_DEPTH]{};
#endif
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

