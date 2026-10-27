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
 * \file block_mmad_x2_pergroup.h
 * \brief Shared per-group Cube pipeline with INT8/INT4 weight policies.
 */
#pragma once

#include "../utils/qbmm_x2_pergroup_utils.h"
#include "../policy/dispatch_policy.h"
#include "x2_pergroup_weight_nz_copy.h"
#include "x2_pergroup_l1_layout.h"
#include "../utils/x2_pergroup_group_pipeline.h"
#include "../utils/quant_batch_matmul_constant.h"

namespace Cmct {
namespace Gemm {
namespace Block {

// The target 5102 SDK exposes this config and the LocalTensor + L1 scale
// overload through FixpipeParamsArch3510 (FixpipeParamsC310 derives from it).
constexpr AscendC::FixpipeConfig QBMM_X2_PERGROUP_ROW_MAJOR_UB = {
    AscendC::CO2Layout::ROW_MAJOR, true};

template <class WeightPolicy, bool TransB, X2PerGroupLoadMode LoadMode>
class BlockMmadX2PerGroup {
public:
    static constexpr X2PerGroupLoadMode LOAD_MODE = LoadMode;
    static constexpr uint64_t MTE2_BASEK_COUNT = 4UL;
    using AType = int8_t;
    using CType = int32_t;
    using DispatchPolicy = MatmulWithScale<>;
    using L1TileShape = AscendC::Shape<_0, _0, _0>;
    using L0TileShape = AscendC::Shape<_0, _0, _0>;
    static constexpr bool transA = false;
    static constexpr bool transB = TransB;
    using BType = typename WeightPolicy::BType;
    using WeightTraits = WeightPolicy;

    // Like BlockMmadMx, keep operand addresses and L1 controls component-owned.
    struct L1Params {
        uint32_t kAL1{0}, kBL1{0};
        uint64_t groupSizeK{0};
    };

    struct Params {
        GM_ADDR aGmAddr{nullptr};
        GM_ADDR bGmAddr{nullptr};
        GM_ADDR scaleGmAddr{nullptr};
        uint64_t m{0}, n{0}, k{0};
        uint32_t baseM{0}, baseN{0}, baseK{0};
        uint8_t dbL0C{1};
        L1Params l1Params;
        X2PerGroupL1Layout l1Layout{};
    };

    __aicore__ inline BlockMmadX2PerGroup() = default;
    __aicore__ inline ~BlockMmadX2PerGroup() = default;

    __aicore__ inline void Init(const Params& params, AscendC::TPipe* pipe,
                                X2PerGroupPipeline& pipeline)
    {
        params_ = &params;
        pipe_ = pipe;
        groupPipeline_ = &pipeline;
        l0PingPong_ = 0U;
        isAFullLoad_ = false;
        isBFullLoad_ = false;
        isFullKLoad_ = false;
        aFullLoaded_ = false;
        broadcastReuse_ = false;
        broadcastACached_ = false;
        broadcastBCached_ = false;
        broadcastACacheHit_ = false;
        broadcastBCacheHit_ = false;
        InitEvents();
        AscendC::SetMMLayoutTransform(true);
        InitGlobalTensor(params);
        InitParams();
        InitL1Buffer();
        InitSegmentEvents();
        l0cBufferCount_ = params_->dbL0C == QBMM_X2_PERGROUP_L0C_BUFFER_COUNT ?
                              QBMM_X2_PERGROUP_L0C_BUFFER_COUNT : 1U;
    }

    // MMAD-only entry. The kernel schedules FixGroupResult separately.
    // Init determines the storage layout; execution dispatch is centralized here.
    __aicore__ inline void operator()(const QbmmX2PerGroupTile& tile, uint64_t groupIndex, uint32_t groupK)
    {
        if (isAFullLoad_) {
            IterateFullKL1(tile, groupIndex, groupK);
        } else if (isBFullLoad_) {
            IterateBFullLoad(tile, groupIndex, groupK);
        } else if (isFullKLoad_) {
            IterateFullKL1(tile, groupIndex, groupK);
        } else {
            IterateGroupL1(tile, groupIndex, groupK);
        }
    }

    __aicore__ inline void FixGroupResult(const QbmmX2PerGroupTile& tile,
                                          uint64_t groupIndex,
                                          const QbmmX2PerGroupOutputTensor& groupOutput)
    {
        const uint8_t cBuffer = static_cast<uint8_t>(groupIndex % l0cBufferCount_);
        const bool residentScales = isFullKLoad_ || isBFullLoad_;
        const uint8_t scaleBuffer = isBFullLoad_ ? 0U :
            (isFullKLoad_ ? fullKBufferId_ : static_cast<uint8_t>(groupIndex & 1UL));
        CopyGroupResult(tile, groupIndex, scaleBuffer, cBuffer, groupOutput,
                        residentScales ? groupIndex : 0UL,
                        !residentScales || groupIndex + 1UL == groupCount_);
        if ((broadcastReuse_ || isBFullLoad_) && groupIndex + 1UL == groupCount_) {
            // Publish identity after the final FIX has consumed the resident
            // scales. The next batch still waits for the existing credits.
            broadcastACached_ = true;
            broadcastBCached_ = true;
            cachedBatchA_ = tile.batchA;
            cachedMOffset_ = tile.mOffset;
            cachedActualM_ = tile.actualM;
            cachedBatchB_ = tile.batchB;
            cachedNOffset_ = tile.nOffset;
            cachedActualN_ = tile.actualN;
        }
    }

    __aicore__ inline void End()
    {
        for (uint8_t i = 0; i < DOUBLE_BUFFER; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(inputEvent_[i]);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0Event_[i]);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0cEvent_[i]);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(scaleEvent_[i]);
            // Release only after consuming the final token. TPipe must not retain
            // ownership of these persistent IDs when it destroys its own events.
            pipe_->ReleaseEventID<AscendC::HardEvent::MTE1_MTE2>(inputEvent_[i]);
            pipe_->ReleaseEventID<AscendC::HardEvent::M_MTE1>(l0Event_[i]);
            pipe_->ReleaseEventID<AscendC::HardEvent::FIX_M>(l0cEvent_[i]);
            pipe_->ReleaseEventID<AscendC::HardEvent::FIX_MTE2>(scaleEvent_[i]);
        }
        if (isFullKLoad_) {
            for (uint8_t i = 0; i < DOUBLE_BUFFER; ++i) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(segmentEvent_[i]);
                pipe_->ReleaseEventID<AscendC::HardEvent::MTE1_MTE2>(segmentEvent_[i]);
            }
        }
        AscendC::SetMMLayoutTransform(false);
    }

private:
    __aicore__ inline void InitEvents()
    {
        for (uint8_t i = 0; i < DOUBLE_BUFFER; ++i) {
            // Each ping/pong slot owns its event for the whole kernel. FetchEventID
            // does not reserve IDs and would return the same ID for both slots.
            inputEvent_[i] = pipe_->AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
            l0Event_[i] = pipe_->AllocEventID<AscendC::HardEvent::M_MTE1>();
            l0cEvent_[i] = pipe_->AllocEventID<AscendC::HardEvent::FIX_M>();
            scaleEvent_[i] = pipe_->AllocEventID<AscendC::HardEvent::FIX_MTE2>();
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(inputEvent_[i]);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0Event_[i]);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0cEvent_[i]);
            AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(scaleEvent_[i]);
        }
    }

    __aicore__ inline void InitGlobalTensor(const Params& params)
    {
        x1_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(params.aGmAddr));
        scale_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(params.scaleGmAddr));
        // Match the per-channel default L2 policy without changing L1 lifetimes.
        weightCopy_.Init({params.bGmAddr, params.k, params.n});
    }

    __aicore__ inline void InitParams()
    {
        const auto& mm = *params_;
        // Retain the smaller synchronized K span while allocating each
        // operand's complete Host-sized window in the streaming L1 layout.
        kL1_ = QbmmX2PerGroupMax(static_cast<uint64_t>(mm.baseK),
                                 QbmmX2PerGroupMin(static_cast<uint64_t>(mm.l1Params.kAL1),
                                                  static_cast<uint64_t>(mm.l1Params.kBL1)));
        groupCount_ = CeilDiv(mm.k, params_->l1Params.groupSizeK);
        fullKSegmentK_ = static_cast<uint64_t>(mm.baseK) * MTE2_BASEK_COUNT;
    }

    __aicore__ inline void InitL1Buffer()
    {
        const auto& layout = params_->l1Layout;
        alignedL1M_ = layout.alignedM;
        alignedN_ = layout.alignedN;
        bL1ByteOffset_ = layout.bOffset;
        scaleL1ByteOffset_ = layout.scaleOffset;
        l1BufferBytes_ = layout.bufferStride;
        isFullKLoad_ = LoadMode != X2PerGroupLoadMode::STREAMING &&
            LoadMode != X2PerGroupLoadMode::B_FULL_LOAD;
        isAFullLoad_ = LoadMode == X2PerGroupLoadMode::A_FULL_LOAD;
        isBFullLoad_ = LoadMode == X2PerGroupLoadMode::B_FULL_LOAD;
        broadcastReuse_ = LoadMode == X2PerGroupLoadMode::BROADCAST_REUSE;
    }

    __aicore__ inline void InitSegmentEvents()
    {
        if (isFullKLoad_) {
            for (uint8_t i = 0; i < DOUBLE_BUFFER; ++i) {
                // These phases protect readiness-bit reuse, not L1 storage.
                // MTE1 must consume each phase before MTE2 sets it again.
                segmentEvent_[i] = pipe_->AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(segmentEvent_[i]);
            }
        }
    }


    __aicore__ inline void IterateBFullLoad(const QbmmX2PerGroupTile& tile,
                                           uint64_t groupIndex, uint32_t groupK)
    {
        if (groupIndex == 0UL) {
            const bool hit = broadcastBCached_ && cachedBatchB_ == tile.batchB &&
                cachedNOffset_ == tile.nOffset && cachedActualN_ == tile.actualN;
            if (hit) {
                AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(scaleEvent_[0]);
            } else {
                // Final FIX releases both scale storage and the resident B readers.
                CopyScales<true>(tile, 0UL, 0U);
                weightCopy_.Copy(GetB1(0U), tile, 0UL, params_->k, 0UL, params_->k);
            }
        }
        // The first A-ready marker also orders the full B transfer before MMAD.
        IterateGroupL1(tile, groupIndex, groupK);
    }

    __aicore__ inline void IterateGroupL1(const QbmmX2PerGroupTile& tile,
                                          uint64_t groupIndex, uint32_t groupK)
    {
        const uint64_t groupKOffset = groupIndex * params_->l1Params.groupSizeK;
        const uint8_t groupBufferId = static_cast<uint8_t>(groupIndex & 1UL);
        const uint8_t cBufferId = static_cast<uint8_t>(groupIndex % l0cBufferCount_);
        // A complete group that fits in one L1 span can use the same ping/pong
        // phase as its scale slot. Its first input span is prefetched by the
        // previous group, except for group zero of each full M tile.
        const bool enableCrossGroupPrefetch =
            static_cast<uint64_t>(params_->l1Params.groupSizeK) <= kL1_;
        if (!isBFullLoad_) {
            CopyScales<false>(tile, groupIndex, groupBufferId);
        }
        uint64_t l1KOffset = 0;
        uint32_t currentL1K =
            static_cast<uint32_t>(QbmmX2PerGroupMin(kL1_, static_cast<uint64_t>(groupK)));
        uint8_t l1BufferId = enableCrossGroupPrefetch ? groupBufferId : 0U;
        if (!enableCrossGroupPrefetch || groupIndex == 0UL) {
            BeginCopyInputs(tile, groupKOffset, currentL1K, l1BufferId);
        }

        // The GM->L1 transfer is independent of C1. Issue it before waiting
        // for the previous FixPipe that used the same L0C buffer, so MTE2 can
        // make progress while the M pipeline is waiting for its C1 credit.
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0cEvent_[cBufferId]);
        bool firstK = true;
        while (l1KOffset < groupK) {
            const uint64_t nextL1KOffset = l1KOffset + currentL1K;
            const uint8_t nextL1BufferId = static_cast<uint8_t>(l1BufferId ^ 1U);
            uint32_t nextL1K = 0;
            if (nextL1KOffset < groupK) {
                nextL1K = static_cast<uint32_t>(
                    QbmmX2PerGroupMin(kL1_, static_cast<uint64_t>(groupK) - nextL1KOffset));
                // Issue the next GM->L1 move before consuming the current span
                // so the two L1 buffers form an actual ping/pong pipeline.
                BeginCopyInputs(tile, groupKOffset + nextL1KOffset, nextL1K, nextL1BufferId);
            } else if (enableCrossGroupPrefetch) {
                // The current group has only one L1 span. Prefetch the next
                // group's A/B into the opposite slot before consuming this
                // span, overlapping its MTE2 transfer with current MMAD work.
                const uint64_t nextGroupKOffset = groupKOffset + params_->l1Params.groupSizeK;
                if (nextGroupKOffset < params_->k) {
                    const uint32_t nextGroupK = static_cast<uint32_t>(QbmmX2PerGroupMin(
                        static_cast<uint64_t>(params_->l1Params.groupSizeK),
                        static_cast<uint64_t>(params_->k) - nextGroupKOffset));
                    BeginCopyInputs(tile, nextGroupKOffset, nextGroupK, nextL1BufferId);
                }
            }

            WaitInputsReady(l1BufferId);
            uint64_t processedL1K = 0;
            while (processedL1K < currentL1K) {
                const uint32_t currentK = static_cast<uint32_t>(QbmmX2PerGroupMin(
                    static_cast<uint64_t>(params_->baseK),
                    static_cast<uint64_t>(currentL1K) - processedL1K));
                const bool lastK = l1KOffset + processedL1K + currentK == groupK;
                LoadL0AndMmad(tile, currentK, firstK, lastK, l1BufferId,
                              processedL1K, currentL1K, cBufferId,
                              groupKOffset + l1KOffset + processedL1K);
                firstK = false;
                processedL1K += currentK;
            }
            ReleaseInputs(l1BufferId);
            l1KOffset = nextL1KOffset;
            currentL1K = nextL1K;
            l1BufferId = nextL1BufferId;
        }
    }

    __aicore__ inline void IterateFullKL1(const QbmmX2PerGroupTile& tile,
                                         uint64_t groupIndex, uint32_t groupK)
    {
        const auto& mm = *params_;
        if (groupIndex == 0UL) {
            if (broadcastReuse_) {
                fullKBufferId_ = 0U;
                broadcastACacheHit_ = broadcastACached_ && cachedBatchA_ == tile.batchA &&
                    cachedMOffset_ == tile.mOffset && cachedActualM_ == tile.actualM;
                broadcastBCacheHit_ = broadcastBCached_ && cachedBatchB_ == tile.batchB &&
                    cachedNOffset_ == tile.nOffset && cachedActualN_ == tile.actualN;
            } else {
                fullKBufferId_ ^= 1U;
            }
            // The release credit protects the WHOLE resident window. Segment
            // readiness below is independent and alternates event phases 0/1.
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(inputEvent_[fullKBufferId_]);
            fullKReadyK_ = 0UL;
            fullKSegmentIndex_ = 0UL;
            const uint32_t firstK = static_cast<uint32_t>(QbmmX2PerGroupMin(
                fullKSegmentK_, static_cast<uint64_t>(mm.k)));
            // Publish the first A/B segment before issuing the batched scale
            // load. MTE1/Cube may consume this segment while MTE2 continues
            // with all scale rows and the following B segment.
            BeginCopyFullKSegment(tile, 0UL, firstK, 0U);
            if (broadcastBCacheHit_) {
                // Even without DMA, consume the FIX release credit exactly once.
                AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(scaleEvent_[fullKBufferId_]);
            } else {
                CopyScales<true>(tile, 0UL, fullKBufferId_);
            }
        }

        const uint8_t cBufferId = static_cast<uint8_t>(groupIndex % l0cBufferCount_);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0cEvent_[cBufferId]);
        const uint64_t groupKOffset = groupIndex * params_->l1Params.groupSizeK;
        uint64_t processedK = 0;
        while (processedK < groupK) {
            const uint32_t currentK = static_cast<uint32_t>(QbmmX2PerGroupMin(
                static_cast<uint64_t>(mm.baseK), static_cast<uint64_t>(groupK) - processedK));
            const bool lastK = processedK + currentK == groupK;
            WaitFullKInputsReady(tile, groupKOffset + processedK + currentK);
            // Both the K offset and the non-transposed B source stride refer
            // to the complete resident window, not the current quant group.
            LoadL0AndMmad(tile, currentK, processedK == 0UL, lastK, fullKBufferId_,
                          groupKOffset + processedK, mm.k, cBufferId);
            processedK += currentK;
        }
        const bool lastGroup = groupIndex + 1UL == groupCount_;
        if (lastGroup) {
            ReleaseInputs(fullKBufferId_);
        }
    }

    __aicore__ inline void BeginCopyFullKSegment(const QbmmX2PerGroupTile& tile, uint64_t kOffset,
                                                uint32_t currentK, uint8_t readyPhase)
    {
        // This credit only protects event-phase reuse. It is returned right
        // after MTE1 consumes the readiness bit; it does NOT release the L1
        // window, whose storage is protected separately by inputEvent_.
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(segmentEvent_[readyPhase]);
        if (!broadcastACacheHit_) {
            CopyInputsA(tile, kOffset, currentK, fullKBufferId_, kOffset);
        }
        if (!broadcastBCacheHit_) {
            weightCopy_.Copy(GetB1(fullKBufferId_), tile, kOffset, currentK,
                             kOffset, params_->k);
        }
        // Both operands precede this MTE2 marker. Phase 0/1 is independent
        // of the complete resident window's ping/pong buffer index.
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(segmentEvent_[readyPhase]);
    }

    __aicore__ inline void WaitFullKInputsReady(const QbmmX2PerGroupTile& tile, uint64_t requiredKEnd)
    {
        if (requiredKEnd <= fullKReadyK_) {
            return;
        }
        const uint64_t k = params_->k;
        const uint64_t currentEnd = QbmmX2PerGroupMin(fullKReadyK_ + fullKSegmentK_, k);
        const uint8_t phase = static_cast<uint8_t>(fullKSegmentIndex_ & 1UL);
        if (currentEnd < k) {
            const uint32_t nextK = static_cast<uint32_t>(QbmmX2PerGroupMin(fullKSegmentK_, k - currentEnd));
            // Issue the next DMA BEFORE waiting for the current segment, so
            // MTE2 may advance while MTE1/Cube consume the current one.
            BeginCopyFullKSegment(tile, currentEnd, nextK, static_cast<uint8_t>(phase ^ 1U));
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(segmentEvent_[phase]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(segmentEvent_[phase]);
        fullKReadyK_ = currentEnd;
        ++fullKSegmentIndex_;
        // G is a multiple of baseK; therefore one MMAD cannot straddle two
        // segments. A segment may span groups, and remains ready across them.
    }

    __aicore__ inline static uint64_t CeilDiv(uint64_t value, uint64_t divisor)
    {
        return (value + divisor - 1UL) / divisor;
    }

    __aicore__ inline static uint64_t Align(uint64_t value, uint64_t alignment)
    {
        return CeilDiv(value, alignment) * alignment;
    }

    __aicore__ inline AscendC::LocalTensor<int8_t> GetA1(uint8_t bufferId)
    {
        if (isAFullLoad_) {
            return l1_.template ReinterpretCast<int8_t>();
        }
        return l1_.template ReinterpretCast<int8_t>()[bufferId * l1BufferBytes_];
    }

    __aicore__ inline AscendC::LocalTensor<BType> GetB1(uint8_t bufferId)
    {
        bufferId = isBFullLoad_ ? 0U : bufferId;
        return l1_.template ReinterpretCast<BType>()[
            (bufferId * l1BufferBytes_ + bL1ByteOffset_) * WeightPolicy::ELEMENTS_PER_BYTE];
    }

    __aicore__ inline AscendC::LocalTensor<uint64_t> GetScaleL1(uint8_t bufferId)
    {
        bufferId = isBFullLoad_ ? 0U : bufferId;
        return l1_.template ReinterpretCast<uint64_t>()[(bufferId * l1BufferBytes_ + scaleL1ByteOffset_) /
                                                        sizeof(uint64_t)];
    }

    __aicore__ inline void BeginCopyInputs(const QbmmX2PerGroupTile& tile, uint64_t kOffset, uint32_t currentK,
                                           uint8_t bufferId)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(inputEvent_[bufferId]);
        if (!broadcastACacheHit_) {
            CopyInputsA(tile, kOffset, currentK, bufferId);
        }
        if (!isBFullLoad_ && !broadcastBCacheHit_) {
            weightCopy_.Copy(GetB1(bufferId), tile, kOffset, currentK);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(inputEvent_[bufferId]);
    }

    __aicore__ inline void WaitInputsReady(uint8_t bufferId)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(inputEvent_[bufferId]);
    }

    __aicore__ inline void ReleaseInputs(uint8_t bufferId)
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(inputEvent_[bufferId]);
    }

    __aicore__ inline void CopyInputsA(const QbmmX2PerGroupTile& tile, uint64_t kOffset, uint32_t currentK,
                                       uint8_t bufferId, uint64_t l1KOffset = 0UL)
    {
        if (isAFullLoad_) {
            if (!aFullLoaded_) {
                // First input-ready marker also covers this entire A copy.
                // Scheduler pins batchA/mOffset for this core, so A remains
                // read-only until End; no extra/reused event ID is needed.
                CopyX1NdToNz(tile, 0UL, params_->k, 0U);
                aFullLoaded_ = true;
            }
            return;
        }
        CopyX1NdToNz(tile, kOffset, currentK, bufferId, l1KOffset);
    }

    __aicore__ inline void CopyX1NdToNz(const QbmmX2PerGroupTile& tile, uint64_t kOffset, uint32_t currentK,
                                        uint8_t bufferId, uint64_t l1KOffset = 0UL)
    {
        const auto& mm = *params_;
        const uint64_t gmOffset = tile.batchA * static_cast<uint64_t>(mm.m) * mm.k + tile.mOffset * mm.k + kOffset;
        AscendC::Nd2NzParams params;
        params.ndNum = 1;
        params.nValue = tile.actualM;
        params.dValue = currentK;
        params.srcNdMatrixStride = 1;
        params.srcDValue = mm.k;
        params.dstNzC0Stride = alignedL1M_;
        params.dstNzNStride = 1;
        params.dstNzMatrixStride = 1;
        // K segment starts are baseK/32 aligned. ND2NZ stores each C0-wide
        // K fractal after alignedL1M_ rows, with a fixed full-window M pitch.
        AscendC::DataCopy(GetA1(bufferId)[l1KOffset * alignedL1M_], x1_[gmOffset], params);
    }

    template <bool AllGroups>
    __aicore__ inline void CopyScales(const QbmmX2PerGroupTile& tile, uint64_t groupIndex, uint8_t bufferId)
    {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(scaleEvent_[bufferId]);
        const auto& mm = *params_;
        const uint64_t gmOffset = (tile.batchB * groupCount_ + groupIndex) * mm.n + tile.nOffset;
        const uint64_t rowCount = AllGroups ? groupCount_ : 1UL;
        const uint64_t fixpipeN = Align(tile.actualN, BLOCK_CUBE);
        const uint64_t rowStride = AllGroups ? alignedN_ : fixpipeN;
        if (fixpipeN != tile.actualN) {
            // UB NZ2ND writes complete 16-half channel groups. Clear the
            // expanded channels in every copied row at the selected L1 pitch.
            auto scaleWords = GetScaleL1(bufferId).template ReinterpretCast<uint16_t>();
            AscendC::InitConstValueParams<uint16_t> init;
            init.repeatTimes = 1;
            init.blockNum = static_cast<uint16_t>(rowCount * rowStride * sizeof(uint64_t) / DATA_BLOCK_BYTES);
            init.dstGap = 0;
            init.initValue = 0;
            AscendC::InitConstValue(scaleWords, init);
            AscendC::PipeBarrier<PIPE_MTE2>();
        }
        // Limit DMA padding to one 32-byte block; the rest of fixpipeN was
        // cleared above. In particular, N=18 must not request 14*8 B padding.
        const uint64_t scalePerBlock = DATA_BLOCK_BYTES / sizeof(uint64_t);
        const uint64_t paddedN = Align(tile.actualN, scalePerBlock);
        AscendC::DataCopyExtParams params{};
        params.blockCount = static_cast<uint16_t>(rowCount);
        params.blockLen = static_cast<uint32_t>(tile.actualN * sizeof(uint64_t));
        if constexpr (AllGroups) {
            params.srcStride = static_cast<uint32_t>((mm.n - tile.actualN) * sizeof(uint64_t));
            params.dstStride = static_cast<uint32_t>((rowStride - paddedN) * sizeof(uint64_t) / DATA_BLOCK_BYTES);
        }
        AscendC::DataCopyPadExtParams<uint64_t> padParams{
            true, 0, static_cast<uint8_t>(paddedN - tile.actualN), 0UL};
        AscendC::DataCopyPad(GetScaleL1(bufferId), scale_[gmOffset], params, padParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_FIX>(scaleEvent_[bufferId]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_FIX>(scaleEvent_[bufferId]);
    }

    __aicore__ inline void LoadL0AndMmad(const QbmmX2PerGroupTile& tile, uint32_t currentK, bool firstK, bool lastK,
                                         uint8_t l1BufferId, uint64_t l1KOffset,
                                         uint32_t currentL1K, uint8_t cBufferId, uint64_t residentBKOffset = 0UL)
    {
        // Every issued MMAD alternates L0 slots continuously across groups.
        const uint8_t l0BufferId = l0PingPong_;
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0Event_[l0BufferId]);
        LoadA2(tile.actualM, currentK, l1BufferId, l0BufferId, l1KOffset);
        LoadB2(tile.actualN, currentK, l1BufferId, l0BufferId,
               isBFullLoad_ ? residentBKOffset : l1KOffset,
               isBFullLoad_ ? params_->k : currentL1K);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0Event_[l0BufferId]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0Event_[l0BufferId]);

        AscendC::MmadParams params;
        params.m = tile.actualM;
        params.n = tile.actualN;
        params.k = currentK;
        params.disableGemv = true;
        // Double-buffered L0C is protected by FIX_M/M_FIX events, not UnitFlag.
        // For a single buffer, ONLY the final MMAD of the entire group changes
        // its blocks to readable; an intermediate value of 2 leaves them writable.
        params.unitFlag = l0cBufferCount_ == DOUBLE_BUFFER ? 0U :
            (lastK ? Cmct::Gemm::QuantBatchMatmul::FINAL_ACCUMULATION :
                     Cmct::Gemm::QuantBatchMatmul::NON_FINAL_ACCUMULATION);
        params.cmatrixInitVal = firstK;
        params.cmatrixSource = false;
        AscendC::Mmad(GetC1(cBufferId), GetA2(l0BufferId), GetB2(l0BufferId), params);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0Event_[l0BufferId]);
        l0PingPong_ ^= 1U;
    }

    __aicore__ inline AscendC::LocalTensor<int8_t> GetA2(uint8_t bufferId)
    {
        return aL0_[bufferId * (AscendC::TOTAL_L0A_SIZE / DOUBLE_BUFFER)];
    }

    __aicore__ inline AscendC::LocalTensor<BType> GetB2(uint8_t bufferId)
    {
        // LocalTensor offsets count logical elements; each L0B slot occupies half the bytes.
        return bL0_[bufferId * (AscendC::TOTAL_L0B_SIZE / DOUBLE_BUFFER) * WeightPolicy::ELEMENTS_PER_BYTE];
    }

    __aicore__ inline AscendC::LocalTensor<int32_t> GetC1(uint8_t bufferId)
    {
        return cL0_[bufferId * (AscendC::TOTAL_L0C_SIZE / DOUBLE_BUFFER / sizeof(int32_t))];
    }

    __aicore__ inline void LoadA2(uint32_t actualM, uint32_t currentK, uint8_t l1BufferId,
                                  uint8_t l0BufferId, uint64_t l1KOffset)
    {
        constexpr uint64_t aC0 = static_cast<uint64_t>(AscendC::AuxGetC0Size<int8_t>());
        AscendC::LoadData2DParamsV2 params;
        params.mStartPosition = 0;
        params.kStartPosition = CeilDiv(l1KOffset, aC0);
        params.mStep = CeilDiv(actualM, BLOCK_CUBE);
        params.kStep = CeilDiv(currentK, aC0);
        params.srcStride = CeilDiv(alignedL1M_, BLOCK_CUBE);
        params.dstStride = params.mStep;
        params.ifTranspose = false;
        AscendC::LoadData(GetA2(l0BufferId), GetA1(l1BufferId), params);
    }

    __aicore__ inline void LoadB2(uint32_t actualN, uint32_t currentK, uint8_t l1BufferId,
                                  uint8_t l0BufferId, uint64_t l1KOffset, uint32_t currentL1K)
    {
        constexpr uint64_t bC0 = static_cast<uint64_t>(AscendC::AuxGetC0Size<BType>());
        const uint64_t n1 = CeilDiv(actualN, BLOCK_CUBE);
        AscendC::LoadData2DParamsV2 params;
        params.mStartPosition = 0;
        params.kStartPosition = 0;
        if constexpr (transB) {
            params.kStartPosition = CeilDiv(l1KOffset, bC0);
            params.mStep = n1;
            params.kStep = CeilDiv(currentK, bC0);
            params.srcStride = params.mStep;
            params.dstStride = params.mStep;
            params.ifTranspose = false;
        } else {
            const uint64_t kBlocks = CeilDiv(currentK, BLOCK_CUBE);
            const bool directLoad = n1 % WeightPolicy::TRANSPOSE_STEP == 0UL;
            const uint64_t l1MStart = CeilDiv(l1KOffset, BLOCK_CUBE);
            params.mStartPosition = l1MStart;
            // Transpose steps follow the weight C0, including K tails.
            params.mStep = directLoad ? Align(kBlocks, WeightPolicy::TRANSPOSE_STEP) :
                                        WeightPolicy::TRANSPOSE_STEP;
            params.kStep = CeilDiv(actualN, bC0);
            params.srcStride = CeilDiv(
                Align(currentL1K, WeightPolicy::TRANSPOSE_STEP * BLOCK_CUBE), BLOCK_CUBE);
            params.dstStride = n1;
            params.ifTranspose = true;
            AscendC::LoadData(GetB2(l0BufferId), GetB1(l1BufferId), params);
            if (!directLoad) {
                AscendC::PipeBarrier<PIPE_MTE1>();
                const uint64_t loadTimes = CeilDiv(kBlocks, WeightPolicy::TRANSPOSE_STEP);
                for (uint64_t i = 1; i < loadTimes; ++i) {
                    params.mStartPosition = l1MStart + WeightPolicy::TRANSPOSE_STEP * i;
                    const uint64_t l0Offset = i * n1 * BLOCK_CUBE * bC0;
                    AscendC::LoadData(GetB2(l0BufferId)[l0Offset], GetB1(l1BufferId), params);
                    AscendC::PipeBarrier<PIPE_MTE1>();
                }
            }
            return;
        }
        AscendC::LoadData(GetB2(l0BufferId), GetB1(l1BufferId), params);
    }

    __aicore__ inline void CopyGroupResult(const QbmmX2PerGroupTile& tile, uint64_t groupIndex,
                                           uint8_t groupBufferId, uint8_t cBufferId,
                                           const QbmmX2PerGroupOutputTensor& groupOutput,
                                           uint64_t scaleRow = 0UL, bool releaseScale = true)
    {
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(l0cEvent_[cBufferId]);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(l0cEvent_[cBufferId]);
        groupPipeline_->Acquire(groupIndex);
        AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> params;
        params.nSize = Align(tile.actualN, BLOCK_CUBE);
        params.dstStride = params.nSize;
        // MC62 is 1:1 coupled: the full M tile is written to one UB slot.
        params.dualDstCtl = 0;
        params.subBlockId = false;
        params.mSize = tile.actualM;
        params.srcStride = Align(tile.actualM, BLOCK_CUBE);
        params.quantPre = QuantMode_t::VDEQF16;
        params.unitFlag = l0cBufferCount_ == DOUBLE_BUFFER ? 0U :
            Cmct::Gemm::QuantBatchMatmul::FINAL_ACCUMULATION;
        params.params = {1, 1, 1};
        AscendC::Fixpipe<half, int32_t, QBMM_X2_PERGROUP_ROW_MAJOR_UB>(
            groupOutput, GetC1(cBufferId), GetScaleL1(groupBufferId)[scaleRow * alignedN_], params);
        groupPipeline_->Commit(groupIndex);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0cEvent_[cBufferId]);
        if (releaseScale) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(scaleEvent_[groupBufferId]);
        }
    }

private:
    static constexpr uint8_t DOUBLE_BUFFER = 2;
    static constexpr uint64_t BLOCK_CUBE = 16UL;
    static constexpr uint64_t DATA_BLOCK_BYTES = 32UL;

    const Params* params_{nullptr};
    AscendC::TPipe* pipe_{nullptr};
    X2PerGroupPipeline* groupPipeline_{nullptr};
    BlockX2PerGroupWeightNzCopy<WeightPolicy, transB> weightCopy_;
    AscendC::GlobalTensor<int8_t> x1_;
    AscendC::GlobalTensor<uint64_t> scale_;
    AscendC::LocalTensor<uint8_t> l1_{AscendC::TPosition::A1, 0, AscendC::TOTAL_L1_SIZE};
    AscendC::LocalTensor<int8_t> aL0_{AscendC::TPosition::A2, 0, AscendC::TOTAL_L0A_SIZE};
    // Tensor lengths count logical weights; the packing policy maps physical capacity.
    AscendC::LocalTensor<BType> bL0_{
        AscendC::TPosition::B2, 0, AscendC::TOTAL_L0B_SIZE * WeightPolicy::ELEMENTS_PER_BYTE};
    AscendC::LocalTensor<int32_t> cL0_{AscendC::TPosition::CO1, 0,
                                      AscendC::TOTAL_L0C_SIZE / sizeof(int32_t)};
    AscendC::TEventID inputEvent_[DOUBLE_BUFFER]{};
    AscendC::TEventID segmentEvent_[DOUBLE_BUFFER]{};
    AscendC::TEventID l0Event_[DOUBLE_BUFFER]{};
    AscendC::TEventID l0cEvent_[DOUBLE_BUFFER]{};
    AscendC::TEventID scaleEvent_[DOUBLE_BUFFER]{};
    uint64_t alignedL1M_{0};
    uint64_t alignedN_{0};
    uint64_t kL1_{0};
    uint64_t bL1ByteOffset_{0};
    uint64_t scaleL1ByteOffset_{0};
    uint64_t l1BufferBytes_{0};
    uint64_t groupCount_{0};
    uint64_t fullKSegmentK_{0};
    uint64_t fullKReadyK_{0};
    uint64_t fullKSegmentIndex_{0};
    bool isFullKLoad_{false};
    bool isAFullLoad_{false};
    bool isBFullLoad_{false};
    bool aFullLoaded_{false};
    bool broadcastReuse_{false};
    bool broadcastACached_{false}, broadcastBCached_{false};
    bool broadcastACacheHit_{false}, broadcastBCacheHit_{false};
    uint64_t cachedBatchA_{0}, cachedMOffset_{0};
    uint64_t cachedBatchB_{0}, cachedNOffset_{0};
    uint32_t cachedActualM_{0}, cachedActualN_{0};
    uint8_t fullKBufferId_{1};
    uint8_t l0PingPong_{0};
    uint8_t l0cBufferCount_{1};
};

} // namespace Block
} // namespace Gemm
} // namespace Cmct
