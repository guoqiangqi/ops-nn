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
 * \file qbmm_x2_pergroup_aic.h
 * \brief AIC-side scheduling for the 1952 X2 per-group mixed kernel.
 */
#pragma once

#include "qbmm_x2_pergroup_a8w4.h"
#include "cmct/utils/quant_batch_matmul_constant.h"

namespace QuantBatchMatmulV3 {

struct QbmmX2PerGroupTile {
    uint64_t batchA;
    uint64_t batchB;
    uint64_t batchC;
    uint64_t mOffset;
    uint64_t nOffset;
    uint32_t actualM;
    uint32_t actualN;
};

/**
 * Packed INT4 FRACTAL_NZ reader used by the concrete group MMAD.
 *
 * For GM-to-L1 DataCopyPad, DataCopyExtParams blockLen and srcStride use bytes,
 * while dstStride uses 32-byte data blocks, even after ReinterpretCast<uint8_t>.
 * Convert logical INT4 element counts to bytes first, then convert the L1 gap
 * to data blocks. Tensor offsets after ReinterpretCast<uint8_t> use bytes.
 */
template <bool transB>
class QbmmX2PerGroupA8W4WeightNzCopy {
public:
    using BType = AscendC::int4b_t;

    __aicore__ inline void Init(GM_ADDR x2, const DequantBmm::BasicAPICubeTiling* mm)
    {
        mm_ = mm;
        x2_.SetGlobalBuffer(reinterpret_cast<__gm__ BType*>(x2));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
        x2_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
#endif
    }

    __aicore__ inline void Copy(const AscendC::LocalTensor<BType>& dst, const QbmmX2PerGroupTile& tile,
                                uint64_t kOffset, uint32_t currentK) const
    {
        constexpr uint64_t c0 = static_cast<uint64_t>(AscendC::AuxGetC0Size<BType>());
        const uint64_t kAlign16 = Align(mm_->k, QBMM_BLOCK_CUBE);
        const uint64_t nAlign16 = Align(mm_->n, QBMM_BLOCK_CUBE);
        const uint64_t batchElements = transB ? Align(mm_->k, c0) * nAlign16 :
                                                  Align(mm_->n, c0) * kAlign16;
        const uint64_t batchBytes = Int4Bytes(batchElements);
        uint64_t elementOffset = 0;
        AscendC::DataCopyExtParams params;
        AscendC::DataCopyPadExtParams<uint8_t> padParams;

        if constexpr (transB) {
            // Logical [N, K], physical NZ (k1, nAlign16, k0=c0).
            const uint64_t copyN = Align(tile.actualN, QBMM_BLOCK_CUBE);
            params.blockCount = static_cast<uint32_t>(CeilDiv(currentK, c0));
            params.blockLen = static_cast<uint32_t>(Int4Bytes(copyN * c0));
            params.srcStride = static_cast<uint32_t>(Int4Bytes((nAlign16 - copyN) * c0));
            params.dstStride = 0;
            elementOffset = (kOffset / c0) * nAlign16 * c0 + tile.nOffset * c0;
        } else {
            // Logical [K, N], physical NZ (n1, kAlign16, n0=c0).
            const uint64_t copyK = Align(currentK, QBMM_BLOCK_CUBE);
            // The non-direct S8S4 LoadData path consumes at least four
            // 16-element K fractals at once. Pad every B L1 row to that 64-K
            // minimum so a short final group never reads into the next row.
            const uint64_t l1KPad = Align(
                currentK, Cmct::Gemm::QuantBatchMatmul::B4_MIN_STEP * QBMM_BLOCK_CUBE);
            params.blockCount = static_cast<uint32_t>(Align(tile.actualN, c0) / c0);
            params.blockLen = static_cast<uint32_t>(Int4Bytes(copyK * c0));
            params.srcStride = static_cast<uint32_t>(Int4Bytes((kAlign16 - copyK) * c0));
            // L1 destination gaps are measured in 32-byte data blocks, not bytes.
            params.dstStride = static_cast<uint32_t>(Int4Bytes((l1KPad - copyK) * c0) / QBMM_DATA_BLOCK);
            elementOffset = (tile.nOffset / c0) * kAlign16 * c0 + kOffset * c0;
        }

        auto srcBytes = x2_.template ReinterpretCast<uint8_t>();
        auto dstBytes = dst.template ReinterpretCast<uint8_t>();
#if QBMM_X2PG_DEBUG
        if (AscendC::GetBlockIdx() == 0 && tile.batchC == 0UL &&
            tile.mOffset == 0UL && tile.nOffset == 0UL && currentK < QBMM_BLOCK_CUBE) {
            AscendC::PRINTF("[A8W4][B copy tail] kOffset=%u K=%u count=%u lenBytes=%u srcGapBytes=%u dstGapBlocks=%u\n",
                            static_cast<uint32_t>(kOffset), currentK,
                            static_cast<uint32_t>(params.blockCount), params.blockLen,
                            static_cast<uint32_t>(params.srcStride), static_cast<uint32_t>(params.dstStride));
        }
#endif
        AscendC::DataCopyPad(dstBytes, srcBytes[tile.batchB * batchBytes + Int4Bytes(elementOffset)], params,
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

    __aicore__ inline static uint64_t Int4Bytes(uint64_t elementCount)
    {
        return CeilDiv(elementCount, 2UL);
    }

private:
    static constexpr uint64_t QBMM_BLOCK_CUBE = 16UL;
    static constexpr uint64_t QBMM_DATA_BLOCK = 32UL;
    const DequantBmm::BasicAPICubeTiling* mm_{nullptr};
    AscendC::GlobalTensor<BType> x2_;
};

template <bool transB>
class QbmmX2PerGroupA8W4Mmad {
public:
    using TilingData = DequantBmm::QuantBatchMatmulV3BasicAPITilingData;
    using BType = AscendC::int4b_t;

    __aicore__ inline QbmmX2PerGroupA8W4Mmad() = default;
    __aicore__ inline ~QbmmX2PerGroupA8W4Mmad() = default;

    __aicore__ inline void Init(const QbmmX2PerGroupA8W4Args& args, const TilingData* tilingData,
                                AscendC::TPipe* pipe)
    {
        tilingData_ = tilingData;
        pipe_ = pipe;
        for (uint8_t i = 0; i < DOUBLE_BUFFER; ++i) {
            // Each ping/pong slot owns its event for the whole kernel. FetchEventID
            // does not reserve IDs and would return the same ID for both slots.
            inputEvent_[i] = pipe->AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
            l0Event_[i] = pipe->AllocEventID<AscendC::HardEvent::M_MTE1>();
            l0cEvent_[i] = pipe->AllocEventID<AscendC::HardEvent::FIX_M>();
            scaleEvent_[i] = pipe->AllocEventID<AscendC::HardEvent::FIX_MTE2>();
#if QBMM_X2PG_DEBUG
            if (AscendC::GetBlockIdx() == 0) {
                AscendC::PRINTF("[A8W4][events] slot=%u input=%d L0=%d L0C=%d scale=%d\n",
                                static_cast<uint32_t>(i), static_cast<int32_t>(inputEvent_[i]),
                                static_cast<int32_t>(l0Event_[i]), static_cast<int32_t>(l0cEvent_[i]),
                                static_cast<int32_t>(scaleEvent_[i]));
            }
#endif
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(inputEvent_[i]);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0Event_[i]);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0cEvent_[i]);
            AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(scaleEvent_[i]);
        }
        AscendC::SetMMLayoutTransform(true);
        x1_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(args.x1));
        scale_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(args.scale));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
        x1_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        scale_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
#endif
        if (tilingData_->matmulTiling.isBias != 0U) {
            bias_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(args.bias));
        }
        weightCopy_.Init(args.x2, &tilingData_->matmulTiling);

        const auto& mm = tilingData_->matmulTiling;
        constexpr uint64_t aC0 = static_cast<uint64_t>(AscendC::AuxGetC0Size<int8_t>());
        constexpr uint64_t bC0 = static_cast<uint64_t>(AscendC::AuxGetC0Size<BType>());
        alignedL1M_ = Align(mm.baseM, BLOCK_CUBE);
        alignedN_ = Align(mm.baseN, BLOCK_CUBE);
        // A and B may receive different stepK values from Host. A synchronized
        // MMAD span is bounded by the smaller value; each operand still owns
        // the complete Host-sized ping/pong allocation.
        kL1_ = QbmmX2PerGroupMax(static_cast<uint64_t>(mm.baseK),
                                 QbmmX2PerGroupMin(static_cast<uint64_t>(mm.kAL1),
                                                  static_cast<uint64_t>(mm.kBL1)));
        aL1Elements_ = alignedL1M_ * Align(mm.kAL1, aC0);
        bL1Elements_ = alignedN_ * Align(mm.kBL1, bC0);
        bL1ByteOffset_ = Align(aL1Elements_ * sizeof(int8_t), DATA_BLOCK_BYTES);
        scaleL1ByteOffset_ = Align(bL1ByteOffset_ + CeilDiv(bL1Elements_, 2UL), DATA_BLOCK_BYTES);
        // This ring slot only carries the scale row of the group currently being computed.
        // scaleKL1 describes how many groups the host's K span covers; it is not a per-slot buffer depth.
        biasL1ByteOffset_ = Align(scaleL1ByteOffset_ + alignedN_ * sizeof(uint64_t), DATA_BLOCK_BYTES);
        const uint64_t biasBytes = mm.isBias == 0U ? 0UL : alignedN_ * sizeof(int32_t);
        l1BufferBytes_ = Align(biasL1ByteOffset_ + biasBytes, DATA_BLOCK_BYTES);
        l0cBufferCount_ = mm.dbL0C == DOUBLE_BUFFER ? DOUBLE_BUFFER : 1U;
    }

    __aicore__ inline void ComputeGroup(const QbmmX2PerGroupTile& tile, uint64_t groupIndex, uint32_t groupK,
                                        const AscendC::GlobalTensor<half>& ringSlot)
    {
        const uint64_t groupKOffset = groupIndex * tilingData_->params.groupSizeK;
#if QBMM_X2PG_DEBUG
        debugGroup_ = AscendC::GetBlockIdx() == 0 && tile.batchC == 0UL &&
                      tile.mOffset == 0UL && tile.nOffset == 0UL && groupIndex < 3UL;
        debugGroupIndex_ = groupIndex;
        if (debugGroup_) {
            AscendC::PRINTF("[A8W4][group begin] g=%u baseK=%u kL1=%u dbL0C=%u\n",
                            static_cast<uint32_t>(groupIndex),
                            static_cast<uint32_t>(tilingData_->matmulTiling.baseK),
                            static_cast<uint32_t>(kL1_), static_cast<uint32_t>(l0cBufferCount_));
        }
#endif
        const bool useBias = tilingData_->matmulTiling.isBias != 0U && groupIndex == 0UL;
        const uint8_t groupBufferId = static_cast<uint8_t>(groupIndex & 1UL);
        const uint8_t cBufferId = static_cast<uint8_t>(groupIndex % l0cBufferCount_);
        CopyScale(tile, groupIndex, groupBufferId);
        DebugFence<AscendC::HardEvent::FIX_S>(1U);
        if (useBias) {
            CopyBias(tile, groupBufferId);
        }

        // L0C is retained across every baseK iteration in this group. Wait for
        // the previous group's FixPipe before the first write to the same C1.
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0cEvent_[cBufferId]);
        DebugFence<AscendC::HardEvent::M_S>(2U);
        uint64_t l1KOffset = 0;
        uint32_t currentL1K =
            static_cast<uint32_t>(QbmmX2PerGroupMin(kL1_, static_cast<uint64_t>(groupK)));
        uint8_t l1BufferId = 0;
        BeginCopyInputs(tile, groupKOffset, currentL1K, l1BufferId);
        bool firstK = true;
        uint64_t chunkIndex = 0;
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
            }

            WaitInputsReady(l1BufferId);
            DebugFence<AscendC::HardEvent::MTE1_M>(24U);
            uint64_t processedL1K = 0;
            while (processedL1K < currentL1K) {
                const uint32_t currentK = static_cast<uint32_t>(QbmmX2PerGroupMin(
                    static_cast<uint64_t>(tilingData_->matmulTiling.baseK),
                    static_cast<uint64_t>(currentL1K) - processedL1K));
                const uint8_t l0BufferId = static_cast<uint8_t>(chunkIndex & 1UL);
                const bool lastK = l1KOffset + processedL1K + currentK == groupK;
                LoadL0AndMmad(tile, currentK, firstK, lastK, useBias && firstK, l1BufferId, l0BufferId,
                              processedL1K, currentL1K, groupBufferId, cBufferId);
                firstK = false;
                processedL1K += currentK;
                ++chunkIndex;
            }
            ReleaseInputs(l1BufferId);
            l1KOffset = nextL1KOffset;
            currentL1K = nextL1K;
            l1BufferId = nextL1BufferId;
        }
        DebugFence<AscendC::HardEvent::M_S>(3U);
        CopyGroupToRing(tile, groupIndex, groupBufferId, cBufferId, ringSlot);
    }

    __aicore__ inline void End()
    {
        for (uint8_t i = 0; i < DOUBLE_BUFFER; ++i) {
#if QBMM_X2PG_DEBUG
            AscendC::PRINTF("[A8W4][end slot begin] block=%u slot=%u\n",
                            static_cast<uint32_t>(AscendC::GetBlockIdx()), static_cast<uint32_t>(i));
#endif
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(inputEvent_[i]);
            QbmmX2PerGroupDebugFinishFence<AscendC::HardEvent::MTE2_S>(pipe_, 51U, i);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0Event_[i]);
            QbmmX2PerGroupDebugFinishFence<AscendC::HardEvent::MTE1_M>(pipe_, 52U, i);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0cEvent_[i]);
            QbmmX2PerGroupDebugFinishFence<AscendC::HardEvent::M_S>(pipe_, 53U, i);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(scaleEvent_[i]);
            QbmmX2PerGroupDebugFinishFence<AscendC::HardEvent::MTE2_S>(pipe_, 54U, i);
            // Release only after consuming the final token. TPipe must not retain
            // ownership of these persistent IDs when it destroys its own events.
            pipe_->ReleaseEventID<AscendC::HardEvent::MTE1_MTE2>(inputEvent_[i]);
            pipe_->ReleaseEventID<AscendC::HardEvent::M_MTE1>(l0Event_[i]);
            pipe_->ReleaseEventID<AscendC::HardEvent::FIX_M>(l0cEvent_[i]);
            pipe_->ReleaseEventID<AscendC::HardEvent::FIX_MTE2>(scaleEvent_[i]);
#if QBMM_X2PG_DEBUG
            AscendC::PRINTF("[A8W4][end slot released] block=%u slot=%u\n",
                            static_cast<uint32_t>(AscendC::GetBlockIdx()), static_cast<uint32_t>(i));
#endif
        }
        AscendC::SetMMLayoutTransform(false);
        QbmmX2PerGroupDebugFinishFence<AscendC::HardEvent::FIX_S>(pipe_, 55U);
    }

private:
    // PRINTF alone only proves scalar submission. These bounded diagnostics
    // wait for the producing pipeline on the first three groups of tile 0.
    // stage: 1=scale-ready, 2=L0C-ready, 3=MMAD-complete, 4=Fixpipe-complete.
    // Input/L0 diagnostics: 21=L1 reusable, 22=A1 ready, 23=B1 ready,
    // 24=input-ready event consumed, 25=L0 reusable, 26=A2 ready,
    // 27=B2 ready, 28=bias BT ready (when used), 29=ready to submit MMAD.
    template <AscendC::HardEvent Event>
    __aicore__ inline void DebugFence(uint32_t stage)
    {
#if QBMM_X2PG_DEBUG
        if (debugGroup_) {
            AscendC::PRINTF("[A8W4][stage wait] g=%u stage=%u\n",
                            static_cast<uint32_t>(debugGroupIndex_), stage);
            const AscendC::TEventID eventId = pipe_->FetchEventID<Event>();
            AscendC::SetFlag<Event>(eventId);
            AscendC::WaitFlag<Event>(eventId);
            if constexpr (Event == AscendC::HardEvent::MTE1_M) {
                // This SDK has no direct MTE1-to-scalar event. First wait on
                // MTE1 in the M pipe, then relay that completion to scalar.
                const AscendC::TEventID scalarEventId = pipe_->FetchEventID<AscendC::HardEvent::M_S>();
                AscendC::SetFlag<AscendC::HardEvent::M_S>(scalarEventId);
                AscendC::WaitFlag<AscendC::HardEvent::M_S>(scalarEventId);
            }
            AscendC::PRINTF("[A8W4][stage done] g=%u stage=%u\n",
                            static_cast<uint32_t>(debugGroupIndex_), stage);
        }
#endif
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
        return l1_.template ReinterpretCast<int8_t>()[bufferId * l1BufferBytes_];
    }

    __aicore__ inline AscendC::LocalTensor<BType> GetB1(uint8_t bufferId)
    {
        return l1_.template ReinterpretCast<BType>()[(bufferId * l1BufferBytes_ + bL1ByteOffset_) * 2UL];
    }

    __aicore__ inline AscendC::LocalTensor<uint64_t> GetScaleL1(uint8_t bufferId)
    {
        return l1_.template ReinterpretCast<uint64_t>()[(bufferId * l1BufferBytes_ + scaleL1ByteOffset_) /
                                                        sizeof(uint64_t)];
    }

    __aicore__ inline AscendC::LocalTensor<int32_t> GetBiasL1(uint8_t bufferId)
    {
        return l1_.template ReinterpretCast<int32_t>()[(bufferId * l1BufferBytes_ + biasL1ByteOffset_) /
                                                       sizeof(int32_t)];
    }

    __aicore__ inline void BeginCopyInputs(const QbmmX2PerGroupTile& tile, uint64_t kOffset, uint32_t currentK,
                                           uint8_t bufferId)
    {
#if QBMM_X2PG_DEBUG
        if (debugGroup_) {
            AscendC::PRINTF("[A8W4][input begin] g=%u slot=%u kOffset=%u K=%u M=%u N=%u\n",
                            static_cast<uint32_t>(debugGroupIndex_), static_cast<uint32_t>(bufferId),
                            static_cast<uint32_t>(kOffset), currentK, tile.actualM, tile.actualN);
        }
#endif
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(inputEvent_[bufferId]);
        DebugFence<AscendC::HardEvent::MTE2_S>(21U);
        CopyX1NdToNz(tile, kOffset, currentK, bufferId);
        DebugFence<AscendC::HardEvent::MTE2_S>(22U);
        weightCopy_.Copy(GetB1(bufferId), tile, kOffset, currentK);
        DebugFence<AscendC::HardEvent::MTE2_S>(23U);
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

    __aicore__ inline void CopyX1NdToNz(const QbmmX2PerGroupTile& tile, uint64_t kOffset, uint32_t currentK,
                                        uint8_t bufferId)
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
        AscendC::DataCopy(GetA1(bufferId), x1_[gmOffset], params);
    }

    __aicore__ inline void CopyScale(const QbmmX2PerGroupTile& tile, uint64_t groupIndex, uint8_t bufferId)
    {
        const auto& mm = tilingData_->matmulTiling;
        const uint64_t groupCount = CeilDiv(mm.k, tilingData_->params.groupSizeK);
        const uint64_t gmOffset = (tile.batchB * groupCount + groupIndex) * mm.n + tile.nOffset;
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(scaleEvent_[bufferId]);
        AscendC::DataCopyPadParams padParams;
        AscendC::DataCopyParams params{1, static_cast<uint16_t>(tile.actualN * sizeof(uint64_t)), 0, 0};
        AscendC::DataCopyPad(GetScaleL1(bufferId), scale_[gmOffset], params, padParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_FIX>(scaleEvent_[bufferId]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_FIX>(scaleEvent_[bufferId]);
    }

    __aicore__ inline void CopyBias(const QbmmX2PerGroupTile& tile, uint8_t bufferId)
    {
        const auto& mm = tilingData_->matmulTiling;
        const uint64_t batch = tilingData_->params.biasThreeDim == 0U ? 0UL : tile.batchC;
        const uint64_t gmOffset = batch * mm.n + tile.nOffset;
        // Bias and A/B occupy disjoint regions in the same L1 slot. Reuse the
        // slot's MTE1<->MTE2 event pair so the AIC protocol stays at 8 local
        // events (four ping/pong pairs) instead of allocating a fifth pair.
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(inputEvent_[bufferId]);
        AscendC::DataCopyPadParams padParams;
        AscendC::DataCopyParams params{1, static_cast<uint16_t>(tile.actualN * sizeof(int32_t)), 0, 0};
        AscendC::DataCopyPad(GetBiasL1(bufferId), bias_[gmOffset], params, padParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(inputEvent_[bufferId]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(inputEvent_[bufferId]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(inputEvent_[bufferId]);
    }

    __aicore__ inline void LoadL0AndMmad(const QbmmX2PerGroupTile& tile, uint32_t currentK, bool firstK, bool lastK,
                                         bool useBias, uint8_t l1BufferId, uint8_t l0BufferId, uint64_t l1KOffset,
                                         uint32_t currentL1K, uint8_t groupBufferId, uint8_t cBufferId)
    {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0Event_[l0BufferId]);
        DebugFence<AscendC::HardEvent::MTE1_M>(25U);
        LoadA2(tile.actualM, currentK, l1BufferId, l0BufferId, l1KOffset);
        DebugFence<AscendC::HardEvent::MTE1_M>(26U);
        LoadB2(tile.actualN, currentK, l1BufferId, l0BufferId, l1KOffset, currentL1K);
        DebugFence<AscendC::HardEvent::MTE1_M>(27U);
        if (useBias) {
            LoadBiasBt(tile.actualN, groupBufferId);
            DebugFence<AscendC::HardEvent::MTE1_M>(28U);
        }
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
        params.cmatrixInitVal = firstK && !useBias;
        params.cmatrixSource = useBias;
        DebugFence<AscendC::HardEvent::M_S>(29U);
        if (useBias) {
            AscendC::Mmad(GetC1(cBufferId), GetA2(l0BufferId), GetB2(l0BufferId), biasBt_, params);
        } else {
            AscendC::Mmad(GetC1(cBufferId), GetA2(l0BufferId), GetB2(l0BufferId), params);
        }
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0Event_[l0BufferId]);
    }

    __aicore__ inline AscendC::LocalTensor<int8_t> GetA2(uint8_t bufferId)
    {
        return aL0_[bufferId * (AscendC::TOTAL_L0A_SIZE / DOUBLE_BUFFER)];
    }

    __aicore__ inline AscendC::LocalTensor<BType> GetB2(uint8_t bufferId)
    {
        // LocalTensor<int4b_t> offsets are logical INT4 elements: one byte contains two elements.
        return bL0_[bufferId * AscendC::TOTAL_L0B_SIZE];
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
            const bool directLoad = n1 % Cmct::Gemm::QuantBatchMatmul::B4_MIN_STEP == 0UL;
            const uint64_t l1MStart = CeilDiv(l1KOffset, BLOCK_CUBE);
            params.mStartPosition = l1MStart;
            // INT4 transpose loads require mStep to be a multiple of four, including K tails.
            params.mStep = directLoad ? Align(kBlocks, Cmct::Gemm::QuantBatchMatmul::B4_MIN_STEP) :
                                        Cmct::Gemm::QuantBatchMatmul::B4_MIN_STEP;
            params.kStep = CeilDiv(actualN, bC0);
            params.srcStride = CeilDiv(
                Align(currentL1K, Cmct::Gemm::QuantBatchMatmul::B4_MIN_STEP * BLOCK_CUBE), BLOCK_CUBE);
            params.dstStride = n1;
            params.ifTranspose = true;
            AscendC::LoadData(GetB2(l0BufferId), GetB1(l1BufferId), params);
            if (!directLoad) {
                AscendC::PipeBarrier<PIPE_MTE1>();
                const uint64_t loadTimes = CeilDiv(kBlocks, Cmct::Gemm::QuantBatchMatmul::B4_MIN_STEP);
                for (uint64_t i = 1; i < loadTimes; ++i) {
                    params.mStartPosition = l1MStart + Cmct::Gemm::QuantBatchMatmul::B4_MIN_STEP * i;
                    const uint64_t l0Offset = i * n1 * BLOCK_CUBE * bC0;
                    AscendC::LoadData(GetB2(l0BufferId)[l0Offset], GetB1(l1BufferId), params);
                    AscendC::PipeBarrier<PIPE_MTE1>();
                }
            }
            return;
        }
        AscendC::LoadData(GetB2(l0BufferId), GetB1(l1BufferId), params);
    }

    __aicore__ inline void LoadBiasBt(uint32_t actualN, uint8_t bufferId)
    {
        constexpr uint64_t biasC0 = static_cast<uint64_t>(AscendC::AuxGetC0Size<int32_t>());
        const uint64_t alignedBiasBlocks = Align(Align(actualN, BLOCK_CUBE) / biasC0, BLOCK_CUBE / biasC0);
        AscendC::DataCopyParams params{1, static_cast<uint16_t>(alignedBiasBlocks), 0, 0};
        AscendC::DataCopy(biasBt_, GetBiasL1(bufferId), params);
    }

    __aicore__ inline void CopyGroupToRing(const QbmmX2PerGroupTile& tile, uint64_t groupIndex,
                                           uint8_t groupBufferId, uint8_t cBufferId,
                                           const AscendC::GlobalTensor<half>& ringSlot)
    {
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(l0cEvent_[cBufferId]);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(l0cEvent_[cBufferId]);
        const uint8_t slot = static_cast<uint8_t>(groupIndex & 1UL);
        // Compute first, then wait for ownership immediately before FixPipe
        // touches the GM slot. This preserves Cube/Fix overlap with AIV.
        QbmmX2PerGroupWaitCvFlag<PIPE_MTE2, PIPE_FIX>(
            QBMM_X2_PERGROUP_VEC2CUBE_FLAG + slot);
        AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> params;
        params.nSize = tile.actualN;
        params.mSize = tile.actualM;
        params.dstStride = tilingData_->matmulTiling.baseN;
        params.srcStride = Align(tile.actualM, BLOCK_CUBE);
        params.quantPre = QuantMode_t::VDEQF16;
        params.unitFlag = l0cBufferCount_ == DOUBLE_BUFFER ? 0U :
            Cmct::Gemm::QuantBatchMatmul::FINAL_ACCUMULATION;
        params.params = {1, 1, 1};
        AscendC::Fixpipe(ringSlot, GetC1(cBufferId), GetScaleL1(groupBufferId), params);
        DebugFence<AscendC::HardEvent::FIX_S>(4U);
        QbmmX2PerGroupSetCvFlag<PIPE_FIX, PIPE_MTE2>(
            QBMM_X2_PERGROUP_CUBE2VEC_FLAG + slot);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0cEvent_[cBufferId]);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(scaleEvent_[groupBufferId]);
    }

private:
    static constexpr uint8_t DOUBLE_BUFFER = 2;
    static constexpr uint64_t BLOCK_CUBE = 16UL;
    static constexpr uint64_t DATA_BLOCK_BYTES = 32UL;

    const TilingData* tilingData_{nullptr};
    AscendC::TPipe* pipe_{nullptr};
#if QBMM_X2PG_DEBUG
    bool debugGroup_{false};
    uint64_t debugGroupIndex_{0};
#endif
    QbmmX2PerGroupA8W4WeightNzCopy<transB> weightCopy_;
    AscendC::GlobalTensor<int8_t> x1_;
    AscendC::GlobalTensor<uint64_t> scale_;
    AscendC::GlobalTensor<int32_t> bias_;
    AscendC::LocalTensor<uint8_t> l1_{AscendC::TPosition::A1, 0, AscendC::TOTAL_L1_SIZE};
    AscendC::LocalTensor<int8_t> aL0_{AscendC::TPosition::A2, 0, AscendC::TOTAL_L0A_SIZE};
    // int4b_t tensor lengths and offsets are logical INT4 elements. Allocate
    // two logical elements per physical byte so the two byte-sized L0B halves
    // selected by GetB2() cover the complete L0B address space.
    AscendC::LocalTensor<BType> bL0_{AscendC::TPosition::B2, 0, AscendC::TOTAL_L0B_SIZE * 2UL};
    AscendC::LocalTensor<int32_t> cL0_{AscendC::TPosition::CO1, 0,
                                      AscendC::TOTAL_L0C_SIZE / sizeof(int32_t)};
    AscendC::LocalTensor<int32_t> biasBt_{AscendC::TPosition::C2, 0,
                                         Cmct::Gemm::QuantBatchMatmul::BT_SIZE / sizeof(int32_t)};
    AscendC::TEventID inputEvent_[DOUBLE_BUFFER]{};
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
    uint64_t biasL1ByteOffset_{0};
    uint64_t l1BufferBytes_{0};
    uint8_t l0cBufferCount_{1};
};

/**
 * AIC driver. GroupMmad owns the dtype-specific data movement and cube code and
 * must provide:
 *
 *   Init(args, tilingData, pipe)
 *   ComputeGroup(tile, groupIndex, groupK, ringSlot)
 *   End()
 *
 * ComputeGroup must accumulate all baseK chunks of one group in INT32 L0C,
 * apply bias only for groupIndex == 0, and issue one UINT64-scale FixPipe into
 * the selected per-core GM ring slot.
 */
template <class GroupMmad>
class QbmmX2PerGroupAic {
public:
    using TilingData = DequantBmm::QuantBatchMatmulV3BasicAPITilingData;

    __aicore__ inline void Init(const QbmmX2PerGroupA8W4Args& args, const TilingData* tilingData,
                                AscendC::TPipe* pipe)
    {
        tilingData_ = tilingData;
        // A coupled MC62 block is one scalar task, not a separated AIV sub-block.
        pipe_ = pipe;
        blockIdx_ = AscendC::GetBlockIdx();
        blockNum_ = AscendC::GetBlockNum();
        const auto& mm = tilingData_->matmulTiling;
        tileM_ = mm.baseM;
        m0_ = mm.baseM / QBMM_X2_PERGROUP_M_SPLIT;
        mTileCount_ = CeilDiv(mm.m, tileM_);
        nTileCount_ = CeilDiv(mm.n, mm.baseN);
        groupCount_ = CeilDiv(mm.k, tilingData_->params.groupSizeK);
        ringSlotElements_ = m0_ * mm.baseN;
        ring_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(args.workspace) +
                              blockIdx_ * QBMM_X2_PERGROUP_RING_DEPTH * ringSlotElements_);
        groupMmad_.Init(args, tilingData, pipe);
    }

    template <class AivKernel>
    __aicore__ inline void Process(AivKernel& aiv)
    {
        // Idle cores also seed and drain both credits, without waiting for data.
        aiv.BeginProcess();
        const uint64_t tileCountPerBatch = mTileCount_ * nTileCount_;
        const uint64_t totalTileCount = tileCountPerBatch * tilingData_->params.batchC;
        const uint64_t groupSizeK = tilingData_->params.groupSizeK;
#if QBMM_X2PG_DEBUG
        AscendC::PRINTF("[A8W4][schedule] block=%u blocks=%u totalTiles=%lu idle=%u\n",
                        static_cast<uint32_t>(blockIdx_), static_cast<uint32_t>(blockNum_), totalTileCount,
                        static_cast<uint32_t>(blockIdx_ >= totalTileCount));
#endif
        for (uint64_t flatTile = blockIdx_; flatTile < totalTileCount; flatTile += blockNum_) {
            const uint64_t batchC = flatTile / tileCountPerBatch;
            const uint64_t tileInBatch = flatTile % tileCountPerBatch;
            const QbmmX2PerGroupTile tile =
                MakeTile(batchC, tileInBatch / nTileCount_, tileInBatch % nTileCount_);
            for (uint64_t m0Index = 0; m0Index < QBMM_X2_PERGROUP_M_SPLIT; ++m0Index) {
                const uint64_t m0Offset = m0Index * m0_;
                if (m0Offset >= tile.actualM) {
                    continue;
                }
                QbmmX2PerGroupTile halfTile = tile;
                halfTile.mOffset += m0Offset;
                halfTile.actualM = static_cast<uint32_t>(QbmmX2PerGroupMin(
                    m0_, static_cast<uint64_t>(tile.actualM) - m0Offset));
                for (uint64_t group = 0; group < groupCount_; ++group) {
                    const uint8_t slot = static_cast<uint8_t>(group & 1UL);
                    const uint64_t kOffset = group * groupSizeK;
                    const uint32_t groupK = static_cast<uint32_t>(
                        QbmmX2PerGroupMin(groupSizeK, static_cast<uint64_t>(tilingData_->matmulTiling.k) - kOffset));
                    groupMmad_.ComputeGroup(halfTile, group, groupK, ring_[slot * ringSlotElements_]);
                    aiv.ConsumeGroup(m0Index, group, halfTile.actualM, halfTile.actualN);
#if QBMM_X2PG_DEBUG
                    if (blockIdx_ == 0UL && flatTile == 0UL && m0Index == 0UL && group < 3UL) {
                        AscendC::PRINTF("[A8W4][MIX group] g=%u slot=%u K=%u M=%u N=%u\n",
                                        static_cast<uint32_t>(group), static_cast<uint32_t>(slot), groupK,
                                        halfTile.actualM, halfTile.actualN);
                    }
#endif
                }
            }
            aiv.StoreTile(tile);
        }
#if QBMM_X2PG_DEBUG
        AscendC::PRINTF("[A8W4][finish begin] block=%u\n", static_cast<uint32_t>(blockIdx_));
#endif
        // Confirm final GM output writes and Vector completion before draining.
        QbmmX2PerGroupDebugFinishFence<AscendC::HardEvent::MTE3_V>(pipe_, 40U);
        DrainRingCredits();
        groupMmad_.End();
#if QBMM_X2PG_DEBUG
        AscendC::PRINTF("[A8W4][MIX done] block=%u\n", static_cast<uint32_t>(blockIdx_));
#endif
    }

private:
    __aicore__ inline static uint64_t CeilDiv(uint64_t value, uint64_t divisor)
    {
        return (value + divisor - 1UL) / divisor;
    }

    __aicore__ inline uint64_t GetBroadcastBatchOffset(uint64_t batchC, bool isA) const
    {
        const auto& p = tilingData_->params;
        uint64_t c4 = batchC % p.batchC4;
        uint64_t remain = batchC / p.batchC4;
        uint64_t c3 = remain % p.batchC3;
        remain /= p.batchC3;
        uint64_t c2 = remain % p.batchC2;
        uint64_t c1 = remain / p.batchC2;

        uint64_t d1 = isA ? p.batchA1 : p.batchB1;
        uint64_t d2 = isA ? p.batchA2 : p.batchB2;
        uint64_t d3 = isA ? p.batchA3 : p.batchB3;
        uint64_t d4 = isA ? p.batchA4 : p.batchB4;
        c1 = d1 == 1UL ? 0UL : c1;
        c2 = d2 == 1UL ? 0UL : c2;
        c3 = d3 == 1UL ? 0UL : c3;
        c4 = d4 == 1UL ? 0UL : c4;
        return ((c1 * d2 + c2) * d3 + c3) * d4 + c4;
    }

    __aicore__ inline QbmmX2PerGroupTile MakeTile(uint64_t batchC, uint64_t mTile, uint64_t nTile) const
    {
        const auto& mm = tilingData_->matmulTiling;
        const uint64_t mOffset = mTile * tileM_;
        const uint64_t nOffset = nTile * mm.baseN;
        return {GetBroadcastBatchOffset(batchC, true), GetBroadcastBatchOffset(batchC, false), batchC, mOffset,
                nOffset, static_cast<uint32_t>(QbmmX2PerGroupMin(tileM_, static_cast<uint64_t>(mm.m) - mOffset)),
                static_cast<uint32_t>(QbmmX2PerGroupMin(static_cast<uint64_t>(mm.baseN), mm.n - nOffset))};
    }

    __aicore__ inline void WaitForRingCredit(uint8_t slot)
    {
        QbmmX2PerGroupWaitCvFlag<PIPE_MTE2, PIPE_FIX>(
            QBMM_X2_PERGROUP_VEC2CUBE_FLAG + slot);
    }

    __aicore__ inline void DrainRingCredits()
    {
        for (uint8_t slot = 0; slot < QBMM_X2_PERGROUP_RING_DEPTH; ++slot) {
#if QBMM_X2PG_DEBUG
            AscendC::PRINTF("[A8W4][credit drain begin] block=%u slot=%u\n",
                            static_cast<uint32_t>(blockIdx_), static_cast<uint32_t>(slot));
#endif
            WaitForRingCredit(slot);
            QbmmX2PerGroupDebugFinishFence<AscendC::HardEvent::FIX_S>(pipe_, 41U, slot);
        }
    }

private:
    const TilingData* tilingData_{nullptr};
    GroupMmad groupMmad_;
    AscendC::TPipe* pipe_{nullptr};
    AscendC::GlobalTensor<half> ring_;
    uint64_t blockIdx_{0};
    uint64_t blockNum_{0};
    uint64_t mTileCount_{0};
    uint64_t nTileCount_{0};
    uint64_t groupCount_{0};
    uint64_t tileM_{0};
    uint64_t m0_{0};
    uint64_t ringSlotElements_{0};
};

using QbmmX2PerGroupA8W4AicNoTrans = QbmmX2PerGroupAic<QbmmX2PerGroupA8W4Mmad<false>>;
using QbmmX2PerGroupA8W4AicTrans = QbmmX2PerGroupAic<QbmmX2PerGroupA8W4Mmad<true>>;

} // namespace QuantBatchMatmulV3
