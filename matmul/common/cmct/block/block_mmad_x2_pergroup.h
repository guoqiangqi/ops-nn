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

namespace Cmct {
namespace Gemm {
namespace Block {

/**
 * FRACTAL_NZ reader parameterized by the weight packing policy.
 *
 * For GM-to-L1 DataCopyPad, DataCopyExtParams blockLen and srcStride use bytes,
 * while dstStride uses 32-byte data blocks, even after ReinterpretCast<uint8_t>.
 * Convert logical weight element counts to bytes first, then convert the L1 gap
 * to data blocks. Tensor offsets after ReinterpretCast<uint8_t> use bytes.
 */
template <class WeightPolicy, bool transB>
class BlockX2PerGroupWeightNzCopy {
public:
    using BType = typename WeightPolicy::BType;

    __aicore__ inline void Init(GM_ADDR x2, const QbmmX2PerGroupMatmulParams* mm)
    {
        mm_ = mm;
        x2_.SetGlobalBuffer(reinterpret_cast<__gm__ BType*>(x2));
        // Keep the default L2 policy so weights can be reused across M tiles.
    }

    __aicore__ inline void Copy(const AscendC::LocalTensor<BType>& dst, const QbmmX2PerGroupTile& tile,
                                uint64_t kOffset, uint32_t currentK, uint64_t l1KOffset = 0UL,
                                uint64_t l1K = 0UL) const
    {
        constexpr uint64_t c0 = WeightPolicy::C0;
        static_assert(c0 == AscendC::AuxGetC0Size<BType>(), "Weight policy must match SDK NZ C0");
        const uint64_t kAlign16 = Align(mm_->k, QBMM_BLOCK_CUBE);
        const uint64_t nAlign16 = Align(mm_->n, QBMM_BLOCK_CUBE);
        const uint64_t batchElements = transB ? Align(mm_->k, c0) * nAlign16 :
                                                  Align(mm_->n, c0) * kAlign16;
        const uint64_t batchBytes = WeightBytes(batchElements);
        uint64_t elementOffset = 0;
        uint64_t dstElementOffset = 0;
        AscendC::DataCopyExtParams params;
        AscendC::DataCopyPadExtParams<uint8_t> padParams;

        if constexpr (transB) {
            // Logical [N, K], physical NZ (k1, nAlign16, k0=c0).
            const uint64_t copyN = Align(tile.actualN, QBMM_BLOCK_CUBE);
            params.blockCount = static_cast<uint32_t>(CeilDiv(currentK, c0));
            params.blockLen = static_cast<uint32_t>(WeightBytes(copyN * c0));
            params.srcStride = static_cast<uint32_t>(WeightBytes((nAlign16 - copyN) * c0));
            params.dstStride = 0;
            elementOffset = (kOffset / c0) * nAlign16 * c0 + tile.nOffset * c0;
            dstElementOffset = (l1KOffset / c0) * copyN * c0;
        } else {
            // Logical [K, N], physical NZ (n1, kAlign16, n0=c0).
            const uint64_t copyK = Align(currentK, QBMM_BLOCK_CUBE);
            // A transposed load consumes C0/16 K fractals: 2 for INT8, 4 for INT4.
            const uint64_t l1KPad = Align(
                l1K == 0UL ? static_cast<uint64_t>(currentK) : l1K,
                WeightPolicy::TRANSPOSE_STEP * QBMM_BLOCK_CUBE);
            params.blockCount = static_cast<uint32_t>(Align(tile.actualN, c0) / c0);
            params.blockLen = static_cast<uint32_t>(WeightBytes(copyK * c0));
            params.srcStride = static_cast<uint32_t>(WeightBytes((kAlign16 - copyK) * c0));
            // L1 destination gaps are measured in 32-byte data blocks, not bytes.
            params.dstStride = static_cast<uint32_t>(WeightBytes((l1KPad - copyK) * c0) / QBMM_DATA_BLOCK);
            elementOffset = (tile.nOffset / c0) * kAlign16 * c0 + kOffset * c0;
            // A resident segment starts inside every full-K n1 slab. Do not
            // pack its slabs at currentK pitch, which would overwrite earlier K.
            dstElementOffset = l1KOffset * c0;
        }

        auto srcBytes = x2_.template ReinterpretCast<uint8_t>();
        auto dstBytes = dst.template ReinterpretCast<uint8_t>();
        AscendC::DataCopyPad(dstBytes[WeightBytes(dstElementOffset)],
                             srcBytes[tile.batchB * batchBytes + WeightBytes(elementOffset)], params,
                             padParams);
    }

private:
    __aicore__ inline static uint64_t CeilDiv(uint64_t value, uint64_t divisor)
    {
        return (value + divisor - 1UL) / divisor;
    }

    __aicore__ inline static uint64_t Align(uint64_t value, uint64_t alignment)
    {
        return CeilDiv(value, alignment) * alignment;
    }

    __aicore__ inline static uint64_t WeightBytes(uint64_t elementCount)
    {
        return CeilDiv(elementCount, WeightPolicy::ELEMENTS_PER_BYTE);
    }

private:
    static constexpr uint64_t QBMM_BLOCK_CUBE = 16UL;
    static constexpr uint64_t QBMM_DATA_BLOCK = 32UL;
    const QbmmX2PerGroupMatmulParams* mm_{nullptr};
    AscendC::GlobalTensor<BType> x2_;
};

template <class WeightPolicy, bool TransB>
class BlockMmadX2PerGroup {
public:
    static constexpr uint64_t MTE2_BASEK_COUNT = 4UL;
    // A-only streaming experiment: set to 1 for the original group-wise path.
    // B/scale transfers and per-group quantization do not use this window.
    static constexpr uint64_t A_WINDOW_MAX_GROUPS = 4UL;
    using AType = int8_t;
    using CType = int32_t;
    using DispatchPolicy = MatmulWithScale<>;
    using L1TileShape = AscendC::Shape<_0, _0, _0>;
    using L0TileShape = AscendC::Shape<_0, _0, _0>;
    static constexpr bool transA = false;
    static constexpr bool transB = TransB;
    using TilingData = QbmmX2PerGroupTiling;
    using BType = typename WeightPolicy::BType;

    __aicore__ inline BlockMmadX2PerGroup() = default;
    __aicore__ inline ~BlockMmadX2PerGroup() = default;

    __aicore__ inline void Init(const QbmmX2PerGroupArguments& args, const TilingData* tilingData,
                                AscendC::TPipe* pipe)
    {
        tilingData_ = tilingData;
        pipe_ = pipe;
        l0PingPong_ = 0U;
        isAFullLoad_ = false;
        isFullKLoad_ = false;
        aWindowGroupCount_ = 1UL;
        aWindowK_ = 0UL;
        aFullLoaded_ = false;
        broadcastReuse_ = false;
        broadcastACached_ = false;
        broadcastBCached_ = false;
        broadcastACacheHit_ = false;
        broadcastBCacheHit_ = false;
        InitEvents();
        AscendC::SetMMLayoutTransform(true);
        InitGlobalTensor(args);
        InitParams();
        pairReduction_ = QbmmX2PerGroupUsePairReduction(*tilingData_);
        InitL1Buffer();
        InitSegmentEvents();
        l0cBufferCount_ = tilingData_->matmulTiling.dbL0C == DOUBLE_BUFFER ? DOUBLE_BUFFER : 1U;
    }

    // Physical resident-panel bytes, including every scale row on the B side.
    __aicore__ inline uint64_t GetAPanelBytes() const { return aL1Elements_ * sizeof(int8_t); }
    __aicore__ inline uint64_t GetBPanelBytes() const
    {
        return CeilDiv(bL1Elements_, WeightPolicy::ELEMENTS_PER_BYTE) +
               groupCount_ * alignedN_ * sizeof(uint64_t);
    }

    __aicore__ inline bool IsBroadcastReuse() const
    {
        return broadcastReuse_;
    }

    __aicore__ inline bool IsAFullLoad() const
    {
        return isAFullLoad_;
    }

    __aicore__ inline bool IsFullKLoad() const
    {
        return isFullKLoad_;
    }

    // MMAD-only entry. The kernel schedules FixGroupResult separately.
    // Init determines the storage layout; execution dispatch is centralized here.
    __aicore__ inline void operator()(const QbmmX2PerGroupTile& tile, uint64_t groupIndex, uint32_t groupK)
    {
        if (isFullKLoad_) {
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
        const uint8_t scaleBuffer = isFullKLoad_ ? fullKBufferId_ : static_cast<uint8_t>(groupIndex & 1UL);
        CopyGroupResult(tile, groupIndex, scaleBuffer, cBuffer, groupOutput,
                        isFullKLoad_ ? groupIndex : 0UL,
                        !isFullKLoad_ || groupIndex + 1UL == groupCount_);
        if (broadcastReuse_ && groupIndex + 1UL == groupCount_) {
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
        if (isFullKLoad_ || aWindowGroupCount_ > 1UL) {
            for (uint8_t i = 0; i < DOUBLE_BUFFER; ++i) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(segmentEvent_[i]);
                pipe_->ReleaseEventID<AscendC::HardEvent::MTE1_MTE2>(segmentEvent_[i]);
            }
        }
        AscendC::SetMMLayoutTransform(false);
    }

private:
    struct FullKLayout {
        uint64_t aElements;
        uint64_t bElements;
        uint64_t bOffset;
        uint64_t scaleOffset;
        uint64_t slotBytes;
    };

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

    __aicore__ inline void InitGlobalTensor(const QbmmX2PerGroupArguments& args)
    {
        x1_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(args.x1));
        scale_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(args.scale));
        // Match the per-channel default L2 policy without changing L1 lifetimes.
        weightCopy_.Init(args.x2, &tilingData_->matmulTiling);
    }

    __aicore__ inline void InitParams()
    {
        const auto& mm = tilingData_->matmulTiling;
        alignedL1M_ = Align(mm.baseM, BLOCK_CUBE);
        alignedN_ = Align(mm.baseN, BLOCK_CUBE);
        // Retain the smaller synchronized K span while allocating each
        // operand's complete Host-sized window in InitNormal.
        kL1_ = QbmmX2PerGroupMax(static_cast<uint64_t>(mm.baseK),
                                 QbmmX2PerGroupMin(static_cast<uint64_t>(mm.kAL1),
                                                  static_cast<uint64_t>(mm.kBL1)));
        groupCount_ = CeilDiv(mm.k, tilingData_->params.groupSizeK);
        fullKSegmentK_ = static_cast<uint64_t>(mm.baseK) * MTE2_BASEK_COUNT;
    }

    __aicore__ inline FullKLayout CalcFullKLayout() const
    {
        const auto& mm = tilingData_->matmulTiling;
        constexpr uint64_t aC0 = static_cast<uint64_t>(AscendC::AuxGetC0Size<int8_t>());
        constexpr uint64_t bC0 = static_cast<uint64_t>(AscendC::AuxGetC0Size<BType>());
        FullKLayout layout;
        layout.aElements = alignedL1M_ * Align(mm.k, aC0);
        layout.bElements = Align(mm.baseN, transB ? BLOCK_CUBE : bC0) * Align(mm.k, bC0);
        layout.bOffset = Align(layout.aElements * sizeof(int8_t), DATA_BLOCK_BYTES);
        layout.scaleOffset = Align(
            layout.bOffset + CeilDiv(layout.bElements, WeightPolicy::ELEMENTS_PER_BYTE), DATA_BLOCK_BYTES);
        layout.slotBytes = Align(
            layout.scaleOffset + groupCount_ * alignedN_ * sizeof(uint64_t), DATA_BLOCK_BYTES);
        return layout;
    }

    __aicore__ inline bool CanAFullLoad(const FullKLayout& layout) const
    {
        const auto& mm = tilingData_->matmulTiling;
        const uint64_t mCount = CeilDiv(mm.m, mm.baseM);
        const uint64_t nCount = CeilDiv(mm.n, mm.baseN);
        const uint64_t coreCount = AscendC::GetBlockNum();
        const uint64_t aBytes = layout.bOffset;
        const uint64_t bsSlotBytes = layout.slotBytes - aBytes;
        // Keep identical to Host CanAFullLoad. This mode retains A across N
        // tiles and still requires two complete-K B/scale windows.
        // A core's M = (blockIdx + round * coreCount) % mCount stays fixed
        // for every positive divisor of coreCount, including mCount > 4.
        return tilingData_->params.batchC == 1UL &&
               mCount != 0UL &&
               coreCount >= mCount && coreCount % mCount == 0UL &&
               nCount > coreCount / mCount && aBytes <= 256UL * 1024UL &&
               aBytes <= AscendC::TOTAL_L1_SIZE / DOUBLE_BUFFER &&
               aBytes + bsSlotBytes * DOUBLE_BUFFER <= AscendC::TOTAL_L1_SIZE &&
               kL1_ >= mm.k && mm.n <= 0xFFFFFFFFUL / sizeof(uint64_t);
    }

    __aicore__ inline bool CanFullKLoad(const FullKLayout& layout) const
    {
        const auto& mm = tilingData_->matmulTiling;
        return kL1_ >= mm.k && layout.slotBytes * DOUBLE_BUFFER <= AscendC::TOTAL_L1_SIZE &&
               mm.n <= 0xFFFFFFFFUL / sizeof(uint64_t);
    }

    __aicore__ inline bool CanBroadcastReuse(const FullKLayout& layout) const
    {
        const auto& mm = tilingData_->matmulTiling;
        const auto& batch = tilingData_->params;
        const uint64_t batchA = batch.batchA1 * batch.batchA2 * batch.batchA3 * batch.batchA4;
        const uint64_t batchB = batch.batchB1 * batch.batchB2 * batch.batchB3 * batch.batchB4;
        const uint64_t spatialTiles = CeilDiv(mm.m, mm.baseM) * CeilDiv(mm.n, mm.baseN);
        const uint64_t groupsPerSpatial = QbmmX2PerGroupMin(batch.batchC,
            CeilDiv(static_cast<uint64_t>(AscendC::GetBlockNum()), spatialTiles));
        // Match Host: one resident full-K A/B/all-scale slot and at least
        // one work group containing more than one output batch.
        return batch.batchC > 1UL && (batchA < batch.batchC || batchB < batch.batchC) &&
               CeilDiv(batch.batchC, groupsPerSpatial) > 1UL &&
               layout.slotBytes <= AscendC::TOTAL_L1_SIZE && kL1_ >= mm.k &&
               mm.n <= 0xFFFFFFFFUL / sizeof(uint64_t);
    }

    __aicore__ inline void InitL1Buffer()
    {
        // Choose the layout before scheduler construction. No MMAD is submitted here.
        if constexpr (WeightPolicy::ELEMENTS_PER_BYTE == 1UL || WeightPolicy::ELEMENTS_PER_BYTE == 2UL) {
            const FullKLayout layout = CalcFullKLayout();
            if (CanAFullLoad(layout)) {
                InitAFullLoad(layout);
            } else if (CanBroadcastReuse(layout)) {
                InitFullKLoad(layout);
                broadcastReuse_ = true;
            } else if (CanFullKLoad(layout)) {
                InitFullKLoad(layout);
            } else {
                InitNormal();
            }
        } else {
            InitNormal();
        }
    }

    __aicore__ inline void InitAFullLoad(const FullKLayout& layout)
    {
        InitFullKLoad(layout);
        isAFullLoad_ = true;
        // A | B0,scales0 | B1,scales1. A is allocated once.
        l1BufferBytes_ = layout.slotBytes - layout.bOffset;
    }

    __aicore__ inline void InitFullKLoad(const FullKLayout& layout)
    {
        isFullKLoad_ = true;
        aL1Elements_ = layout.aElements;
        bL1Elements_ = layout.bElements;
        bL1ByteOffset_ = layout.bOffset;
        scaleL1ByteOffset_ = layout.scaleOffset;
        l1BufferBytes_ = layout.slotBytes;
    }

    __aicore__ inline void InitNormal()
    {
        if (TryInitAWindow()) {
            return;
        }
        const auto& mm = tilingData_->matmulTiling;
        constexpr uint64_t aC0 = static_cast<uint64_t>(AscendC::AuxGetC0Size<int8_t>());
        constexpr uint64_t bC0 = static_cast<uint64_t>(AscendC::AuxGetC0Size<BType>());
        aL1Elements_ = alignedL1M_ * Align(mm.kAL1, aC0);
        bL1Elements_ = Align(mm.baseN, transB ? BLOCK_CUBE : bC0) * Align(mm.kBL1, bC0);
        bL1ByteOffset_ = Align(aL1Elements_ * sizeof(int8_t), DATA_BLOCK_BYTES);
        scaleL1ByteOffset_ = Align(
            bL1ByteOffset_ + CeilDiv(bL1Elements_, WeightPolicy::ELEMENTS_PER_BYTE), DATA_BLOCK_BYTES);
        // Each L1 slot carries only the current group's scale row.
        // The Host K span is not a scale-buffer depth for this streaming path.
        l1BufferBytes_ = Align(scaleL1ByteOffset_ + alignedN_ * sizeof(uint64_t), DATA_BLOCK_BYTES);
    }

    __aicore__ inline bool TryInitAWindow()
    {
        const auto& mm = tilingData_->matmulTiling;
        const uint64_t groupK = tilingData_->params.groupSizeK;
        constexpr uint64_t aC0 = static_cast<uint64_t>(AscendC::AuxGetC0Size<int8_t>());
        constexpr uint64_t bC0 = static_cast<uint64_t>(AscendC::AuxGetC0Size<BType>());
        // Keep full-K/A-resident/broadcast priority in InitL1Buffer. Only
        // batch=1, double-L0C streaming with a complete group in B participates.
        if (A_WINDOW_MAX_GROUPS < 2UL || tilingData_->params.batchC != 1UL ||
            mm.dbL0C != DOUBLE_BUFFER || groupK == 0UL || groupK % 64UL != 0UL ||
            mm.baseK == 0U || groupK % mm.baseK != 0UL || groupCount_ < 2UL) {
            return false;
        }
        // This mode owns a separate L1 layout, so Host's streaming kAL1/kBL1
        // span is not its capacity limit. The explicit byte check below is.
        const uint64_t maxGroups = QbmmX2PerGroupMin(A_WINDOW_MAX_GROUPS, groupCount_);
        const uint64_t bElements = Align(mm.baseN, transB ? BLOCK_CUBE : bC0) * Align(groupK, bC0);
        const uint64_t bBytes = Align(CeilDiv(bElements, WeightPolicy::ELEMENTS_PER_BYTE), DATA_BLOCK_BYTES);
        const uint64_t bsSlotBytes = Align(bBytes + alignedN_ * sizeof(uint64_t), DATA_BLOCK_BYTES);
        for (uint64_t groups = maxGroups; groups > 1UL; --groups) {
            const uint64_t windowK = groups * groupK;
            // Nd2NzParams::dValue is a 16-bit field. Keep the full window,
            // including its final padded K fractal, inside the allocated slot.
            if (windowK > 0xFFFFUL) {
                continue;
            }
            const uint64_t aElements = alignedL1M_ * Align(windowK, aC0);
            const uint64_t aBytes = Align(aElements * sizeof(int8_t), DATA_BLOCK_BYTES);
            if (DOUBLE_BUFFER * (aBytes + bsSlotBytes) > AscendC::TOTAL_L1_SIZE) {
                continue;
            }
            // A0 | A1 | B0,scale0 | B1,scale1. A uses window parity;
            // B and scale retain group parity and independent release credits.
            aWindowGroupCount_ = groups;
            aWindowK_ = windowK;
            aL1Elements_ = aElements;
            bL1Elements_ = bElements;
            bL1ByteOffset_ = DOUBLE_BUFFER * aBytes;
            scaleL1ByteOffset_ = bL1ByteOffset_ + bBytes;
            l1BufferBytes_ = bsSlotBytes;
            return true;
        }
        return false;
    }

    __aicore__ inline void InitSegmentEvents()
    {
        if (isFullKLoad_ || aWindowGroupCount_ > 1UL) {
            for (uint8_t i = 0; i < DOUBLE_BUFFER; ++i) {
                // Mutually exclusive modes: full-K segment phases, or entire
                // A streaming windows whose final MTE1 read returns the credit.
                segmentEvent_[i] = pipe_->AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(segmentEvent_[i]);
            }
        }
    }


    __aicore__ inline void IterateGroupL1(const QbmmX2PerGroupTile& tile,
                                          uint64_t groupIndex, uint32_t groupK)
    {
        if (aWindowGroupCount_ > 1UL) {
            IterateAWindowGroup(tile, groupIndex, groupK);
            return;
        }
        const uint64_t groupKOffset = groupIndex * tilingData_->params.groupSizeK;
        const uint8_t groupBufferId = static_cast<uint8_t>(groupIndex & 1UL);
        const uint8_t cBufferId = static_cast<uint8_t>(groupIndex % l0cBufferCount_);
        // A complete group that fits in one L1 span can use the same ping/pong
        // phase as its scale slot. Its first input span is prefetched by the
        // previous group, except for group zero of each full M tile.
        const bool enableCrossGroupPrefetch =
            static_cast<uint64_t>(tilingData_->params.groupSizeK) <= kL1_;
        CopyScale(tile, groupIndex, groupBufferId);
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
                const uint64_t nextGroupKOffset = groupKOffset + tilingData_->params.groupSizeK;
                if (nextGroupKOffset < tilingData_->matmulTiling.k) {
                    const uint32_t nextGroupK = static_cast<uint32_t>(QbmmX2PerGroupMin(
                        static_cast<uint64_t>(tilingData_->params.groupSizeK),
                        static_cast<uint64_t>(tilingData_->matmulTiling.k) - nextGroupKOffset));
                    BeginCopyInputs(tile, nextGroupKOffset, nextGroupK, nextL1BufferId);
                }
            }

            WaitInputsReady(l1BufferId);
            uint64_t processedL1K = 0;
            while (processedL1K < currentL1K) {
                const uint32_t currentK = static_cast<uint32_t>(QbmmX2PerGroupMin(
                    static_cast<uint64_t>(tilingData_->matmulTiling.baseK),
                    static_cast<uint64_t>(currentL1K) - processedL1K));
                const bool lastK = l1KOffset + processedL1K + currentK == groupK;
                LoadL0AndMmad(tile, currentK, firstK, lastK, l1BufferId,
                              processedL1K, currentL1K, cBufferId, l1BufferId, processedL1K);
                firstK = false;
                processedL1K += currentK;
            }
            ReleaseInputs(l1BufferId);
            l1KOffset = nextL1KOffset;
            currentL1K = nextL1K;
            l1BufferId = nextL1BufferId;
        }
    }

    __aicore__ inline void BeginCopyAWindow(const QbmmX2PerGroupTile& tile, uint64_t firstGroup,
                                             uint8_t bufferId)
    {
        const uint64_t kOffset = firstGroup * tilingData_->params.groupSizeK;
        const uint32_t count = static_cast<uint32_t>(QbmmX2PerGroupMin(
            aWindowK_, static_cast<uint64_t>(tilingData_->matmulTiling.k) - kOffset));
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(segmentEvent_[bufferId]);
        CopyX1NdToNz(tile, kOffset, count, bufferId);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(segmentEvent_[bufferId]);
    }

    __aicore__ inline void BeginCopyWindowB(const QbmmX2PerGroupTile& tile, uint64_t groupIndex,
                                             uint32_t groupK, uint8_t bufferId)
    {
        // The original per-group B DMA and B-slot credit, without copying A.
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(inputEvent_[bufferId]);
        weightCopy_.Copy(GetB1(bufferId), tile,
                         groupIndex * tilingData_->params.groupSizeK, groupK);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(inputEvent_[bufferId]);
    }

    __aicore__ inline void IterateAWindowGroup(const QbmmX2PerGroupTile& tile,
                                                uint64_t groupIndex, uint32_t groupK)
    {
        const auto& mm = tilingData_->matmulTiling;
        const uint64_t groupSizeK = tilingData_->params.groupSizeK;
        const uint64_t localGroup = groupIndex % aWindowGroupCount_;
        const uint8_t aBufferId = static_cast<uint8_t>((groupIndex / aWindowGroupCount_) & 1UL);
        const uint8_t bBufferId = static_cast<uint8_t>(groupIndex & 1UL);
        const uint8_t cBufferId = static_cast<uint8_t>(groupIndex % l0cBufferCount_);
        const bool lastWindowGroup = localGroup + 1UL == aWindowGroupCount_;
        const bool lastGroup = groupIndex + 1UL == groupCount_;
        // Do not move scale submission/readiness or alter its FIX release.
        CopyScale(tile, groupIndex, bBufferId);
        if (groupIndex == 0UL) {
            BeginCopyAWindow(tile, 0UL, aBufferId);
            BeginCopyWindowB(tile, 0UL, groupK, bBufferId);
        }
        // Keep the existing one-group B lookahead. Prefetch the next A window
        // only at the current window's LAST group, after that B submission,
        // so startup does not queue two large A windows ahead of the first B.
        if (!lastGroup) {
            const uint64_t nextKOffset = (groupIndex + 1UL) * groupSizeK;
            const uint32_t nextK = static_cast<uint32_t>(QbmmX2PerGroupMin(
                groupSizeK, static_cast<uint64_t>(mm.k) - nextKOffset));
            BeginCopyWindowB(tile, groupIndex + 1UL, nextK, static_cast<uint8_t>(bBufferId ^ 1U));
            if (lastWindowGroup) {
                BeginCopyAWindow(tile, groupIndex + 1UL, static_cast<uint8_t>(aBufferId ^ 1U));
            }
        }
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0cEvent_[cBufferId]);
        if (localGroup == 0UL) {
            // Consume the A-ready marker once per WINDOW, not once per group.
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(segmentEvent_[aBufferId]);
        }
        WaitInputsReady(bBufferId);
        for (uint64_t processedK = 0UL; processedK < groupK;) {
            const uint32_t currentK = static_cast<uint32_t>(QbmmX2PerGroupMin(
                static_cast<uint64_t>(mm.baseK), static_cast<uint64_t>(groupK) - processedK));
            LoadL0AndMmad(tile, currentK, processedK == 0UL, processedK + currentK == groupK,
                          bBufferId, processedK, groupK, cBufferId,
                          aBufferId, localGroup * groupSizeK + processedK);
            processedK += currentK;
        }
        ReleaseInputs(bBufferId);
        if (lastWindowGroup || lastGroup) {
            // All groups in this A window have finished their MTE1 reads.
            // MMAD reads L0, so L1 A need not wait for Fixpipe or Vector.
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(segmentEvent_[aBufferId]);
        }
    }

    __aicore__ inline void IterateFullKL1(const QbmmX2PerGroupTile& tile,
                                         uint64_t groupIndex, uint32_t groupK)
    {
        const auto& mm = tilingData_->matmulTiling;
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
                CopyAllScales(tile, fullKBufferId_);
            }
        }

        const uint8_t cBufferId = static_cast<uint8_t>(groupIndex % l0cBufferCount_);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0cEvent_[cBufferId]);
        const uint64_t groupKOffset = groupIndex * tilingData_->params.groupSizeK;
        uint64_t processedK = 0;
        while (processedK < groupK) {
            const uint32_t currentK = static_cast<uint32_t>(QbmmX2PerGroupMin(
                static_cast<uint64_t>(mm.baseK), static_cast<uint64_t>(groupK) - processedK));
            const bool lastK = processedK + currentK == groupK;
            WaitFullKInputsReady(tile, groupKOffset + processedK + currentK);
            // Both the K offset and the non-transposed B source stride refer
            // to the complete resident window, not the current quant group.
            LoadL0AndMmad(tile, currentK, processedK == 0UL, lastK, fullKBufferId_,
                          groupKOffset + processedK, mm.k, cBufferId,
                          fullKBufferId_, groupKOffset + processedK);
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
                             kOffset, tilingData_->matmulTiling.k);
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
        const uint64_t k = tilingData_->matmulTiling.k;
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
        if (aWindowGroupCount_ > 1UL) {
            return l1_.template ReinterpretCast<int8_t>()[bufferId * aL1Elements_];
        }
        return l1_.template ReinterpretCast<int8_t>()[bufferId * l1BufferBytes_];
    }

    __aicore__ inline AscendC::LocalTensor<BType> GetB1(uint8_t bufferId)
    {
        return l1_.template ReinterpretCast<BType>()[
            (bufferId * l1BufferBytes_ + bL1ByteOffset_) * WeightPolicy::ELEMENTS_PER_BYTE];
    }

    __aicore__ inline AscendC::LocalTensor<uint64_t> GetScaleL1(uint8_t bufferId)
    {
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
        if (!broadcastBCacheHit_) {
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
                CopyX1NdToNz(tile, 0UL, tilingData_->matmulTiling.k, 0U);
                aFullLoaded_ = true;
            }
            return;
        }
        CopyX1NdToNz(tile, kOffset, currentK, bufferId, l1KOffset);
    }

    __aicore__ inline void CopyX1NdToNz(const QbmmX2PerGroupTile& tile, uint64_t kOffset, uint32_t currentK,
                                        uint8_t bufferId, uint64_t l1KOffset = 0UL)
    {
        const auto& mm = tilingData_->matmulTiling;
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

    __aicore__ inline void CopyScale(const QbmmX2PerGroupTile& tile, uint64_t groupIndex, uint8_t bufferId)
    {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(scaleEvent_[bufferId]);
        const auto& mm = tilingData_->matmulTiling;
        const uint64_t groupCount = CeilDiv(mm.k, tilingData_->params.groupSizeK);
        const uint64_t gmOffset = (tile.batchB * groupCount + groupIndex) * mm.n + tile.nOffset;
        const uint64_t fixpipeN = Align(tile.actualN, BLOCK_CUBE);
        if (fixpipeN != tile.actualN) {
            // UB NZ2ND writes complete 16-half channel groups. Initialize
            // the expanded scale row, then copy only valid GM channels.
            auto scaleWords = GetScaleL1(bufferId).template ReinterpretCast<uint16_t>();
            AscendC::InitConstValueParams<uint16_t> init;
            init.repeatTimes = 1;
            init.blockNum = static_cast<uint16_t>(fixpipeN * sizeof(uint64_t) / DATA_BLOCK_BYTES);
            init.dstGap = 0;
            init.initValue = 0;
            AscendC::InitConstValue(scaleWords, init);
            AscendC::PipeBarrier<PIPE_MTE2>();
        }
        AscendC::DataCopyExtParams params{1, static_cast<uint32_t>(tile.actualN * sizeof(uint64_t)), 0, 0, 0};
        // Limit DMA padding to one 32-byte block; the rest of fixpipeN was
        // cleared above. In particular, N=18 must not request 14*8 B padding.
        const uint64_t scalePerBlock = DATA_BLOCK_BYTES / sizeof(uint64_t);
        AscendC::DataCopyPadExtParams<uint64_t> padParams{
            true, 0, static_cast<uint8_t>(Align(tile.actualN, scalePerBlock) - tile.actualN), 0UL};
        AscendC::DataCopyPad(GetScaleL1(bufferId), scale_[gmOffset], params, padParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_FIX>(scaleEvent_[bufferId]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_FIX>(scaleEvent_[bufferId]);
    }

    __aicore__ inline void CopyAllScales(const QbmmX2PerGroupTile& tile, uint8_t bufferId)
    {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(scaleEvent_[bufferId]);
        const auto& mm = tilingData_->matmulTiling;
        const uint64_t gmOffset = tile.batchB * groupCount_ * mm.n + tile.nOffset;
        if (Align(tile.actualN, BLOCK_CUBE) != tile.actualN) {
            // Keep rows at a fixed alignedN_ pitch, including the N-tail tile.
            // Clear the expanded FixPipe channels in every row, not just row 0.
            auto scaleWords = GetScaleL1(bufferId).template ReinterpretCast<uint16_t>();
            AscendC::InitConstValueParams<uint16_t> init;
            init.repeatTimes = 1;
            init.blockNum = static_cast<uint16_t>(groupCount_ * alignedN_ * sizeof(uint64_t) / DATA_BLOCK_BYTES);
            init.dstGap = 0;
            init.initValue = 0;
            AscendC::InitConstValue(scaleWords, init);
            AscendC::PipeBarrier<PIPE_MTE2>();
        }
        const uint64_t scalePerBlock = DATA_BLOCK_BYTES / sizeof(uint64_t);
        const uint64_t paddedN = Align(tile.actualN, scalePerBlock);
        AscendC::DataCopyExtParams params;
        params.blockCount = static_cast<uint16_t>(groupCount_);
        params.blockLen = static_cast<uint32_t>(tile.actualN * sizeof(uint64_t));
        params.srcStride = static_cast<uint32_t>((mm.n - tile.actualN) * sizeof(uint64_t));
        params.dstStride = static_cast<uint32_t>((alignedN_ - paddedN) * sizeof(uint64_t) / DATA_BLOCK_BYTES);
        AscendC::DataCopyPadExtParams<uint64_t> padParams{
            true, 0, static_cast<uint8_t>(paddedN - tile.actualN), 0UL};
        AscendC::DataCopyPad(GetScaleL1(bufferId), scale_[gmOffset], params, padParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_FIX>(scaleEvent_[bufferId]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_FIX>(scaleEvent_[bufferId]);
    }

    __aicore__ inline void LoadL0AndMmad(const QbmmX2PerGroupTile& tile, uint32_t currentK, bool firstK, bool lastK,
                                         uint8_t l1BufferId, uint64_t l1KOffset,
                                         uint32_t currentL1K, uint8_t cBufferId,
                                         uint8_t aL1BufferId, uint64_t aL1KOffset)
    {
        // Every issued MMAD alternates L0 slots continuously across groups.
        const uint8_t l0BufferId = l0PingPong_;
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0Event_[l0BufferId]);
        LoadA2(tile.actualM, currentK, aL1BufferId, l0BufferId, aL1KOffset);
        LoadB2(tile.actualN, currentK, l1BufferId, l0BufferId, l1KOffset, currentL1K);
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
        const uint8_t slot = pairReduction_ ? QbmmX2PerGroupBatchSlot(groupIndex) :
            static_cast<uint8_t>(groupIndex & 1UL);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(l0cEvent_[cBufferId]);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(l0cEvent_[cBufferId]);
        // The credit protects the destination UB slot until its last user
        // has finished; the route matches the consumer's credit publication.
        // One credit owns BOTH FP16 results in a pair. Only its first FIX
        // acquires the batch; L0C/scale ownership remains group-granular.
        if (!pairReduction_ || groupIndex % QBMM_X2_PERGROUP_GROUPS_PER_BATCH == 0UL) {
            QbmmX2PerGroupWaitCvFlag<QBMM_X2_PERGROUP_RING_VECTOR_PIPE, PIPE_FIX>(
                QBMM_X2_PERGROUP_VEC2CUBE_FLAG + slot);
        }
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
        // Publish only after both FIX writes, or after the single odd tail.
        if (!pairReduction_ || (groupIndex + 1UL) % QBMM_X2_PERGROUP_GROUPS_PER_BATCH == 0UL ||
            groupIndex + 1UL == groupCount_) {
            QbmmX2PerGroupSetCvFlag<PIPE_FIX, QBMM_X2_PERGROUP_RING_VECTOR_PIPE>(
                QBMM_X2_PERGROUP_CUBE2VEC_FLAG + slot);
        }
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0cEvent_[cBufferId]);
        if (releaseScale) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(scaleEvent_[groupBufferId]);
        }
    }

private:
    static constexpr uint8_t DOUBLE_BUFFER = 2;
    static constexpr uint64_t BLOCK_CUBE = 16UL;
    static constexpr uint64_t DATA_BLOCK_BYTES = 32UL;

    const TilingData* tilingData_{nullptr};
    AscendC::TPipe* pipe_{nullptr};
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
    uint64_t aL1Elements_{0};
    uint64_t bL1Elements_{0};
    uint64_t bL1ByteOffset_{0};
    uint64_t scaleL1ByteOffset_{0};
    uint64_t l1BufferBytes_{0};
    uint64_t groupCount_{0};
    uint64_t aWindowGroupCount_{1};
    uint64_t aWindowK_{0};
    uint64_t fullKSegmentK_{0};
    uint64_t fullKReadyK_{0};
    uint64_t fullKSegmentIndex_{0};
    bool isFullKLoad_{false};
    bool pairReduction_{false};
    bool isAFullLoad_{false};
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

