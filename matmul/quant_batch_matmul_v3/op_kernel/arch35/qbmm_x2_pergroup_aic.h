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
 * \file qbmm_x2_pergroup_aic.h
 * \brief Cube side of MC62 X2 per-group. May be included independently.
 */
#pragma once

#include "qbmm_x2_pergroup_common.h"

namespace QuantBatchMatmulV3 {

template <typename AType, typename BType, typename AccType, typename ScaleType, typename GroupOutType,
          bool TPL_BTRANS>
class QbmmX2PergroupAic {
    // INT4 Tensor offsets count logical nibbles, while DMA and physical L1 offsets count bytes.
    static constexpr uint64_t B_PACK = AscendC::IsSameType<BType, AscendC::int4b_t>::value ? 2 : 1;
    static constexpr uint64_t B_C0 = X2PG_C0_BYTES * B_PACK;
    static constexpr uint64_t B_TRANS_STEP = B_C0 / X2PG_BLOCK_CUBE;
public:
    __aicore__ inline QbmmX2PergroupAic() {}

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale,
                                const DequantBmm::QuantBatchMatmulV3BasicAPITilingData* tilingData)
    {
        tilingData_ = tilingData;
        aGm_.SetGlobalBuffer((__gm__ AType*)x1);
        bGm_.SetGlobalBuffer((__gm__ BType*)x2);
        scaleGm_.SetGlobalBuffer((__gm__ ScaleType*)scale);
        const auto& tt = tilingData->matmulTiling;
        m_ = tt.m;
        n_ = tt.n;
        k_ = tt.k;
        baseM_ = tt.baseM;
        baseN_ = tt.baseN;
        baseK_ = tt.baseK;
        kAL1_ = tt.kAL1;
        groupSizeK_ = tilingData->params.groupSizeK;
        groupCount_ = DequantBmm::CeilDiv(k_, groupSizeK_);
        const auto& p = tilingData->params;
        const uint64_t aBatchCount = static_cast<uint64_t>(p.batchA1 > 0 ? p.batchA1 : 1) *
                                     (p.batchA2 > 0 ? p.batchA2 : 1) *
                                     (p.batchA3 > 0 ? p.batchA3 : 1) *
                                     (p.batchA4 > 0 ? p.batchA4 : 1);
        const uint64_t bBatchCount = static_cast<uint64_t>(p.batchB1 > 0 ? p.batchB1 : 1) *
                                     (p.batchB2 > 0 ? p.batchB2 : 1) *
                                     (p.batchB3 > 0 ? p.batchB3 : 1) *
                                     (p.batchB4 > 0 ? p.batchB4 : 1);
        reuseBroadcastA_ = aBatchCount < p.batchC;
        reuseBroadcastB_ = bBatchCount < p.batchC;
        // Keep all scale rows for a broadcast B/N tile in a separate, immutable L1 tail.
        // Each L1 half still owns its A/B tile and two legacy scale slots.  Cache only when
        // the entire table fits after the second half's live region.
        const uint64_t l1HalfBytes = TOTAL_L1_SIZE >> 1;
        const uint64_t l1TileBytes = baseM_ * kAL1_ + baseN_ * kAL1_ / B_PACK +
                                     X2PG_DEPTH * baseN_ * sizeof(ScaleType);
        const uint64_t scaleRowBytes = baseN_ * sizeof(ScaleType);
        cacheBroadcastScale_ = reuseBroadcastB_ && !reuseBroadcastA_ && groupCount_ > 1 && scaleRowBytes > 0 &&
                               l1TileBytes <= l1HalfBytes &&
                               groupCount_ <= (l1HalfBytes - l1TileBytes) / scaleRowBytes;
        if (cacheBroadcastScale_) {
            scaleCacheOff_ = (TOTAL_L1_SIZE - groupCount_ * scaleRowBytes) / sizeof(ScaleType);
        }
        scaleCacheValid_ = false;
        scaleSlotPending_[0] = false;
        scaleSlotPending_[1] = false;
        aCacheValid_[0] = false;
        aCacheValid_[1] = false;
        bCacheValid_[0] = false;
        bCacheValid_[1] = false;
        dbL0c_ = tt.dbL0C;
        m0Size_ = baseM_ / X2PG_L0_SPLIT;   // M0: MMAD row count of one half
        // Independent logical slot strides in elements; neither is a fixed half of physical L0.
        l0AHalfElems_ = m0Size_ * baseK_;
        l0BHalfElems_ = baseN_ * baseK_;
        // Slot 1 offset is used only when dbL0C == 2; slot 0 starts at the full L0C base.
        l0cHalfElems_ = TOTAL_L0C_SIZE / X2PG_DEPTH / sizeof(AccType);
        ringSlotHalfs_ = m0Size_ * baseN_;  // one ring slot (GroupOutType elements)
    }


private:
    // Flat batch decode: exact inverse of qbmm ComputeBmmOptiLoop's forward accumulation (dim1
    // outermost). Zero batch dims fold into 1 so batchC==1 (no-batch input, R4) still works.
    __aicore__ inline void DecodeBatch(uint32_t batchIdx, uint64_t& batchAOffset, uint64_t& batchBOffset) const
    {
        const auto& p = tilingData_->params;
        const uint32_t c1 = p.batchC1 > 0 ? p.batchC1 : 1;
        const uint32_t c2 = p.batchC2 > 0 ? p.batchC2 : 1;
        const uint32_t c3 = p.batchC3 > 0 ? p.batchC3 : 1;
        const uint32_t c4 = p.batchC4 > 0 ? p.batchC4 : 1;
        const uint32_t b4 = batchIdx % c4;
        uint32_t r = batchIdx / c4;
        const uint32_t b3 = r % c3;
        r /= c3;
        const uint32_t b2 = r % c2;
        const uint32_t b1 = r / c2;
        const uint32_t aDims[4] = {p.batchA1, p.batchA2, p.batchA3, p.batchA4};
        const uint32_t bDims[4] = {p.batchB1, p.batchB2, p.batchB3, p.batchB4};
        const uint32_t coords[4] = {b1, b2, b3, b4};
        batchAOffset = 0;
        batchBOffset = 0;
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t aDim = aDims[i] > 0 ? aDims[i] : 1;
            const uint32_t bDim = bDims[i] > 0 ? bDims[i] : 1;
            batchAOffset = batchAOffset * aDim + (aDim == 1 ? 0 : coords[i]);
            batchBOffset = batchBOffset * bDim + (bDim == 1 ? 0 : coords[i]);
        }
    }

    // A (ND, transA == false always): GM -> L1 NZ tile, cmct DataCopyA verbatim plus batch/m-window
    // offsets. dValue clips the K window; the NZ conversion never over-reads GM (P24).
    __aicore__ inline void CopyA1Tile(uint64_t batchAOffset, uint64_t mStart, uint32_t mTileActual,
                                      uint64_t kTileStart, uint32_t kTileLen, uint16_t l1Buf)
    {
        // ND2NZ pads each INT8 row to K32. For s8s4 the compute K is padded
        // to K64, so explicitly clear a possible additional K32 fractal in L1.
        // The cleared columns never read GM and multiply to zero even if B's NZ
        // padding (or its uncopied L1 destination gap) contains nonzero data.
        if constexpr (B_PACK == 2) {
            const uint64_t mAligned = DequantBmm::Align(mTileActual, X2PG_BLOCK_CUBE);
            const uint64_t ndKAligned = DequantBmm::Align(kTileLen, X2PG_C0_BYTES);
            const uint64_t computeKAligned = DequantBmm::Align(kTileLen, B_C0);
            if (computeKAligned > ndKAligned) {
                const uint64_t padOffset = L1TileAOff(l1Buf) + mAligned * ndKAligned;
                auto padTensor = aL1Local_[padOffset].template ReinterpretCast<uint16_t>();
                const uint64_t padBytes = mAligned * (computeKAligned - ndKAligned);
                AscendC::InitConstValue(padTensor,
                    AscendC::InitConstValueParams<uint16_t>{1,
                        static_cast<uint16_t>(padBytes / X2PG_C0_BYTES), 0, 0});
                PipeBarrier<PIPE_MTE2>();
            }
        }
        AscendC::Nd2NzParams nd2nzParams;
        nd2nzParams.ndNum = 1;
        nd2nzParams.nValue = mTileActual;
        nd2nzParams.dValue = kTileLen;
        nd2nzParams.srcNdMatrixStride = 1;
        nd2nzParams.srcDValue = k_;
        nd2nzParams.dstNzC0Stride = DequantBmm::Align(mTileActual, X2PG_BLOCK_CUBE);
        nd2nzParams.dstNzNStride = 1;
        nd2nzParams.dstNzMatrixStride = 1;
        // Offsets are AType elements: batch matrix + ND row + column within that row.
        const uint64_t gmOff = batchAOffset * m_ * k_ + mStart * k_ + kTileStart;
        AscendC::DataCopy(aL1Local_[L1TileAOff(l1Buf)], aGm_[gmOff], nd2nzParams);
    }

    // B already uses NZ in GM: copy strips without changing their ordering in L1.
    // DataCopyPad Ext uses byte lengths/source gaps and 32-byte destination gaps for GM -> L1.
    __aicore__ inline void CopyB1Tile(uint64_t batchBOffset, uint32_t nStart, uint32_t nTileActual,
                                      uint32_t kTileStart, uint32_t kTileLen, uint16_t l1Buf)
    {
        auto bGmU8 = bGm_.template ReinterpretCast<uint8_t>();
        auto bL1U8 = bL1Local_[L1TileBOff(l1Buf) * B_PACK].template ReinterpretCast<uint8_t>();
        AscendC::DataCopyExtParams dataCopyParams;
        AscendC::DataCopyPadExtParams<uint8_t> padParams;
        uint64_t gmOff = 0;
        if constexpr (TPL_BTRANS) {
            // B[N,K] NZ: one K strip is B_C0 logical values = 32 packed bytes per row.
            const uint64_t gmNAlign16 = DequantBmm::Align(n_, X2PG_BLOCK_CUBE);
            const uint64_t gmKAlign = DequantBmm::Align(k_, B_C0);
            const uint64_t tileNAlign16 = DequantBmm::Align(nTileActual, X2PG_BLOCK_CUBE);
            dataCopyParams.blockCount = DequantBmm::CeilDiv(kTileLen, B_C0);
            dataCopyParams.blockLen = tileNAlign16 * X2PG_C0_BYTES;
            dataCopyParams.srcStride = (gmNAlign16 - tileNAlign16) * X2PG_C0_BYTES;
            dataCopyParams.dstStride = 0;
            gmOff = batchBOffset * gmNAlign16 * gmKAlign / B_PACK +
                    (kTileStart / B_C0) * gmNAlign16 * X2PG_C0_BYTES + nStart * X2PG_C0_BYTES;
        } else {
            // B[K,N] NZ: copy complete N strips, including the padded half of an INT4 N32 tail.
            // baseN and nStart are B_C0 aligned; host budgets the complete final strip in L1/L0B.
            const uint64_t gmKAlign16 = DequantBmm::Align(k_, X2PG_BLOCK_CUBE);
            const uint64_t gmNAlign = DequantBmm::Align(n_, B_C0);
            const uint64_t tileKAlign16 = DequantBmm::Align(kTileLen, X2PG_BLOCK_CUBE);
            const uint64_t l1KAlign = DequantBmm::Align(kTileLen, B_C0);
            dataCopyParams.blockCount = DequantBmm::CeilDiv(nTileActual, B_C0);
            dataCopyParams.blockLen = tileKAlign16 * X2PG_C0_BYTES;
            dataCopyParams.srcStride = (gmKAlign16 - tileKAlign16) * X2PG_C0_BYTES;
            dataCopyParams.dstStride = l1KAlign - tileKAlign16; // units of 32 bytes
            gmOff = batchBOffset * gmKAlign16 * gmNAlign / B_PACK +
                    (nStart / B_C0) * gmKAlign16 * X2PG_C0_BYTES + kTileStart * X2PG_C0_BYTES;
        }
        // dstStride reserves gaps between strips; it does not zero-fill those gaps.
        AscendC::DataCopyPad(bL1U8, bGmU8[gmOff], dataCopyParams, padParams);
    }

    // Scale row of group g for the n-window lands in the L1 scale slot of the current L1 half
    // (uint64 row, 8 bytes per column, one row per group; the L1 tile carries both tiles' scale).
    // A FIX_MTE2 credit protects each scale slot from overwrite while Fixpipe reads it.
    // The broadcast cache occupies one shared L1 region, so a cache refill drains both credits.
    __aicore__ inline void WaitScaleSlot(uint32_t slot)
    {
        if (scaleSlotPending_[slot]) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(slot);
            scaleSlotPending_[slot] = false;
        }
    }

    // MTE2_FIX is the landing barrier before Fixpipe consumes the scale row.
    __aicore__ inline void CopyScale1L1(uint64_t batchBOffset, uint32_t nStart, uint32_t nActual, uint64_t g,
                                        uint16_t l1Buf, uint32_t slot)
    {
        WaitScaleSlot(slot);
        AscendC::DataCopyPadParams padParams;
        if (cacheBroadcastScale_) {
            if (!scaleCacheValid_ || scaleCacheBatch_ != batchBOffset || scaleCacheNStart_ != nStart ||
                scaleCacheNActual_ != nActual) {
                if (scaleCacheValid_) {
                    // The previous group may have used the other ring slot but the same cache table.
                    WaitScaleSlot(X2PG_SCALE_SLOT_0);
                    WaitScaleSlot(X2PG_SCALE_SLOT_1);
                }
                for (uint64_t group = 0; group < groupCount_; ++group) {
                    const uint64_t gmOff = batchBOffset * groupCount_ * n_ + group * n_ + nStart;
                    AscendC::DataCopyPad(scaleL1Local_[scaleCacheOff_ + group * baseN_], scaleGm_[gmOff],
                                         AscendC::DataCopyParams{1,
                                             static_cast<uint16_t>(nActual * sizeof(ScaleType)), 0, 0}, padParams);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_FIX>(slot);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_FIX>(slot);
                scaleCacheBatch_ = batchBOffset;
                scaleCacheNStart_ = nStart;
                scaleCacheNActual_ = nActual;
                scaleCacheValid_ = true;
            }
            return;
        }
        const uint64_t gmOff = batchBOffset * groupCount_ * n_ + g * n_ + nStart;
        // nActual is 32-mult, so nActual * sizeof(uint64_t) rows are 32B-aligned.
        AscendC::DataCopyPad(scaleL1Local_[L1ScaleOff(l1Buf, slot)], scaleGm_[gmOff],
                             AscendC::DataCopyParams{1, static_cast<uint16_t>(nActual * sizeof(uint64_t)), 0, 0},
                             padParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_FIX>(slot);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_FIX>(slot);
    }

    // Per-group compute: scale load, k-chunk MMADs with L0 double buffering, group-end C310 FixPipe
    // into the ring slot, cross-core handshake. N1: the group always re-initialises its L0C half
    // (cmatrixInitVal on chunk 0) -- integer partials of different scale groups never merge.
    __aicore__ inline void ProcessOneGroup(uint64_t batchBOffset, uint32_t nStart, uint32_t nTileActual,
                                           uint32_t mTileActual, uint32_t mActual, uint64_t kTileStart,
                                           uint32_t kTileLen, uint16_t l1Buf, uint64_t l1M0BlockOff, uint64_t g,
                                           uint32_t ringSlot, const AscendC::LocalTensor<GroupOutType>& groupSlots)
    {
        // This group's K span inside the tile (host invariant: non-empty for every g in range).
        const uint64_t kGroupStart = g * groupSizeK_;
        const uint64_t kSpanStart = kGroupStart > kTileStart ? kGroupStart : kTileStart;
        const uint64_t kSpanEnd = AscendC::Std::min(kTileStart + kTileLen,
                                                    AscendC::Std::min(kGroupStart + groupSizeK_, k_));
        const bool firstGroupSpan = (kSpanStart == kGroupStart);
        const bool finalGroupSpan = (kSpanEnd == AscendC::Std::min(kGroupStart + groupSizeK_, k_));
        const uint64_t kChunkLen = kSpanEnd - kSpanStart;
        const uint64_t chunkCnt = DequantBmm::CeilDiv(kChunkLen, baseK_);
        // dbL0C is a buffer count: alternate only for 2; a single buffer always uses L0C base.
        const uint64_t l0cSlot = (dbL0c_ == 2) ? (g & 1) : 0;

        if (finalGroupSpan) {
            CopyScale1L1(batchBOffset, nStart, nTileActual, g, l1Buf, ringSlot);
        }
        // The FIX_M event holds MMAD on this L0C slot until its previous Fixpipe completes.
        if (firstGroupSpan) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0cSlot);
        }
        for (uint64_t ci = 0; ci < chunkCnt; ++ci) {
            const uint64_t curKL0 = AscendC::Std::min(baseK_, kChunkLen - ci * baseK_);
            const uint64_t computeKL0 = DequantBmm::Align(curKL0, B_C0);
            const uint64_t chunkKOffInTile = (kSpanStart - kTileStart) + ci * baseK_;
            const uint16_t l0Half = ci & 1;
            const uint64_t l0AOff = l0Half * l0AHalfElems_;
            const uint64_t l0BOff = l0Half * l0BHalfElems_;
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(X2PG_L0_REUSE_EVENT_BASE + l0Half); // L0 half free for reload
            CopyInL0A(mActual, mTileActual, kTileLen, computeKL0, chunkKOffInTile, l1Buf, l1M0BlockOff, l0AOff);
            CopyInL0B(nTileActual, kTileLen, computeKL0, chunkKOffInTile, l1Buf, l0BOff);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0Half);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0Half);

            AscendC::MmadParams mmadParams;
            mmadParams.m = mActual; // raw actual (checker invariants M%16 / N%32 kill the tails)
            mmadParams.n = nTileActual;
            mmadParams.k = computeKL0;
            mmadParams.disableGemv = true;
            mmadParams.cmatrixSource = false; // 3-arg Mmad, no bias (F4: bias lives on the AIV)
            // Single-buffer UnitFlag retains the block until the final chunk hands it to Fixpipe.
            mmadParams.unitFlag = (dbL0c_ == 2) ? 0 : (finalGroupSpan && ci + 1 == chunkCnt ? FINAL_ACCUMULATION
                                                                        : NON_FINAL_ACCUMULATION);
            mmadParams.cmatrixInitVal = (firstGroupSpan && ci == 0); // per-GROUP init (N1), chunks accumulate within
            AscendC::Mmad(c1Local_[l0cSlot * l0cHalfElems_], aL0Local_[l0AOff], bL0Local_[l0BOff],
                         mmadParams);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(X2PG_L0_REUSE_EVENT_BASE + l0Half); // L0 half consumable again
        }

        // Retain the complete INT32 group in L0C until its final L1 window.
        if (!finalGroupSpan) {
            return;
        }
        // Group end: FixPipe the dequantized FP16 block into the ring slot (ringSlot == g & 1).
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(l0cSlot);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(l0cSlot); // all MMAD writes landed in L0C
        X2pgWaitCvFlag<PIPE_V, PIPE_FIX>(X2PG_VEC2CUBE_FLAG + ringSlot); // slot free (D7)
        AscendC::FixpipeParamsC310 intriParams;
        intriParams.nSize = nTileActual;
        intriParams.mSize = mActual;
        intriParams.dstStride = nTileActual; // row-major UB row stride, in half elements
        intriParams.dualDstCtl = 0; // vector dequantization forbids dual-destination split mode
        intriParams.subBlockId = false;
        intriParams.srcStride = DequantBmm::Align(mActual, X2PG_BLOCK_CUBE);
        intriParams.quantPre = QuantMode_t::VDEQF16; // L0C is int32, output dtype is half (cmct verbatim)
        intriParams.unitFlag = (dbL0c_ == 2) ? 0 : FINAL_ACCUMULATION; // release single-buffer UnitFlag
        intriParams.params = {1, 1, 1};
        AscendC::Fixpipe<GroupOutType, AccType, X2PG_FIX_TO_UB>(groupSlots[ringSlot * ringSlotHalfs_], c1Local_[l0cSlot * l0cHalfElems_],
                         scaleL1Local_[cacheBroadcastScale_ ? scaleCacheOff_ + g * baseN_ :
                                                            L1ScaleOff(l1Buf, ringSlot)], intriParams);
        const auto fixDone = GetTPipePtr()->FetchEventID<AscendC::HardEvent::FIX_S>();
        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(fixDone);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(fixDone);
        X2pgSetCvFlag<PIPE_FIX, PIPE_V>(X2PG_CUBE2VEC_FLAG + ringSlot);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0cSlot);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(ringSlot);
        scaleSlotPending_[ringSlot] = true;
    }

    // cmct CopyInL0A (non-transA branch) with the m0 half slice (m1-row start/width) and the chunk
    // K offset relative to the CURRENT L1 tile. All offsets in L1/L0 elements (int8: 1 B).
    __aicore__ inline void CopyInL0A(uint32_t mActual, uint32_t mTileActual, uint32_t kTileLen, uint64_t curKL0,
                                     uint64_t chunkKOffInTile, uint16_t l1Buf, uint64_t l1M0BlockOff,
                                     uint64_t l0Off)
    {
        AscendC::LoadData2DParamsV2 loadDataParams;
        const uint64_t mStep = DequantBmm::CeilDiv(mActual, X2PG_BLOCK_CUBE);
        loadDataParams.mStartPosition = l1M0BlockOff;
        loadDataParams.kStartPosition = chunkKOffInTile / X2PG_C0_BYTES; // exact: chunk offsets are 32-mult
        loadDataParams.mStep = mStep;
        loadDataParams.kStep = DequantBmm::CeilDiv(curKL0, X2PG_C0_BYTES);
        loadDataParams.srcStride = DequantBmm::CeilDiv(mTileActual, X2PG_BLOCK_CUBE); // full-M1 row stride
        loadDataParams.dstStride = mStep;
        loadDataParams.ifTranspose = false;
        AscendC::LoadData(aL0Local_[l0Off], aL1Local_[L1TileAOff(l1Buf)], loadDataParams);
    }

    // Copy B from its L1 NZ layout to L0B ZN. LoadData M/K fields describe the source axes,
    // not necessarily the logical matmul M/K axes. K chunk offsets are relative to this L1 tile.
    __aicore__ inline void CopyInL0B(uint32_t nActual, uint32_t kTileLen, uint64_t curKL0,
                                     uint64_t chunkKOffInTile, uint16_t l1Buf, uint64_t l0Off)
    {
        AscendC::LoadData2DParamsV2 p;
        const uint64_t nBlocks16 = DequantBmm::CeilDiv(nActual, X2PG_BLOCK_CUBE);
        const auto src = bL1Local_[L1TileBOff(l1Buf) * B_PACK];
        if constexpr (TPL_BTRANS) {
            p.mStartPosition = 0;
            p.kStartPosition = chunkKOffInTile / B_C0;
            p.mStep = nBlocks16;
            p.kStep = DequantBmm::CeilDiv(curKL0, B_C0);
            p.srcStride = nBlocks16;
            p.dstStride = nBlocks16;
            p.ifTranspose = false;
            AscendC::LoadData(bL0Local_[l0Off], src, p);
        } else {
            // s8 transposes two K16 fractals into K32; s4 transposes four into K64.
            p.mStartPosition = chunkKOffInTile / X2PG_BLOCK_CUBE;
            p.kStartPosition = 0;
            p.kStep = DequantBmm::CeilDiv(nActual, B_C0);
            p.srcStride = DequantBmm::Align(kTileLen, B_C0) / X2PG_BLOCK_CUBE;
            p.dstStride = nBlocks16;
            p.ifTranspose = true;
            if (nBlocks16 % B_TRANS_STEP == 0) {
                p.mStep = DequantBmm::Align(DequantBmm::CeilDiv(curKL0, X2PG_BLOCK_CUBE), B_TRANS_STEP);
                AscendC::LoadData(bL0Local_[l0Off], src, p);
            } else {
                // A partial final N strip writes padded columns beyond the live N blocks.
                // Advance one K_C0 group at a time so the next load overwrites that padding.
                // The final extra write stays inside the host-reserved full-N-strip B slot.
                p.mStep = B_TRANS_STEP;
                const uint64_t loadTimes = DequantBmm::CeilDiv(curKL0, B_C0);
                for (uint64_t i = 0; i < loadTimes; ++i) {
                    p.mStartPosition = chunkKOffInTile / X2PG_BLOCK_CUBE + B_TRANS_STEP * i;
                    AscendC::LoadData(bL0Local_[l0Off + i * nBlocks16 * X2PG_BLOCK_CUBE * B_C0], src, p);
                    if (i + 1 < loadTimes) {
                        PipeBarrier<PIPE_MTE1>(); // overlapping padding must retire before the next write
                    }
                }
            }
        }
    }

    // L1 half layout (byte offsets; the host budget guarantees A + B + 2 scale rows fit in L1/2):
    //   [A tile: baseM x kAL1][B tile: baseN x kAL1][scale slot0: baseN x 8][scale slot1: baseN x 8]
    __aicore__ inline uint64_t L1TileAOff(uint16_t l1Buf) const
    {
        return static_cast<uint64_t>(l1Buf) * (TOTAL_L1_SIZE >> 1);
    }
    __aicore__ inline uint64_t L1TileBOff(uint16_t l1Buf) const
    {
        return L1TileAOff(l1Buf) + baseM_ * kAL1_;
    }
    __aicore__ inline uint64_t L1ScaleOff(uint16_t l1Buf, uint32_t slot) const
    {
        // uint64-element offset; /8 is exact because kAL1 is 64-aligned.
        return (L1TileBOff(l1Buf) + baseN_ * kAL1_ / B_PACK) / sizeof(uint64_t) + static_cast<uint64_t>(slot) * baseN_;
    }

    const DequantBmm::QuantBatchMatmulV3BasicAPITilingData* tilingData_ = nullptr;
    AscendC::GlobalTensor<AType> aGm_;
    AscendC::GlobalTensor<BType> bGm_;
    AscendC::GlobalTensor<ScaleType> scaleGm_;
    uint64_t m_ = 0;
    uint64_t n_ = 0;
    uint64_t k_ = 0;
    uint64_t baseM_ = 0;
    uint64_t baseN_ = 0;
    uint64_t baseK_ = 0;
    uint64_t kAL1_ = 0;
    uint64_t groupSizeK_ = 0;
    uint64_t groupCount_ = 0;
    uint8_t dbL0c_ = 0;
    uint64_t m0Size_ = 0;
    uint64_t l0AHalfElems_ = 0; // A slot: m0Size_ * baseK_ elements, not physical L0A / 2.
    uint64_t l0BHalfElems_ = 0; // B slot: baseN_ * baseK_ elements, not physical L0B / 2.
    uint64_t l0cHalfElems_ = 0;
    uint64_t ringSlotHalfs_ = 0;
    bool reuseBroadcastA_ = false;
    bool aCacheValid_[2] = {false, false};
    uint64_t aCacheBatch_[2] = {0, 0};
    uint64_t aCacheMStart_[2] = {0, 0};
    uint64_t aCacheKStart_[2] = {0, 0};
    uint32_t aCacheMActual_[2] = {0, 0};
    uint32_t aCacheKLen_[2] = {0, 0};
    bool reuseBroadcastB_ = false;
    bool cacheBroadcastScale_ = false;
    bool scaleCacheValid_ = false;
    bool scaleSlotPending_[2] = {false, false};
    uint64_t scaleCacheOff_ = 0;
    uint64_t scaleCacheBatch_ = 0;
    uint32_t scaleCacheNStart_ = 0;
    uint32_t scaleCacheNActual_ = 0;
    bool bCacheValid_[2] = {false, false};
    uint64_t bCacheBatch_[2] = {0, 0};
    uint64_t bCacheNStart_[2] = {0, 0};
    uint64_t bCacheKStart_[2] = {0, 0};
    uint32_t bCacheNActual_[2] = {0, 0};
    uint32_t bCacheKLen_[2] = {0, 0};

    AscendC::LocalTensor<AType> aL0Local_{AscendC::TPosition::A2, 0, AscendC::TOTAL_L0A_SIZE};
    AscendC::LocalTensor<BType> bL0Local_{AscendC::TPosition::B2, 0, AscendC::TOTAL_L0B_SIZE * B_PACK};
    AscendC::LocalTensor<AccType> c1Local_{AscendC::TPosition::CO1, 0, TOTAL_L0C_SIZE / sizeof(AccType)};
    AscendC::LocalTensor<AType> aL1Local_{AscendC::TPosition::A1, 0, AscendC::TOTAL_L1_SIZE};
    AscendC::LocalTensor<BType> bL1Local_{AscendC::TPosition::A1, 0, AscendC::TOTAL_L1_SIZE * B_PACK};
    AscendC::LocalTensor<uint64_t> scaleL1Local_{AscendC::TPosition::A1, 0,
                                                 AscendC::TOTAL_L1_SIZE / sizeof(uint64_t)};
    // The controller owns traversal; Cube operations stay in this class.
    template <typename, typename, typename, typename, typename, typename, typename, bool>
    friend class QuantBatchMatmulV3X2PerGroup;

public:
    __aicore__ inline void BeginProcess()
    {
        // ---- prologue: the op instance runs exactly one Process, so the pre-sets that block-based
        // templates put in their constructor live here; every id is drained at the end ----
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(X2PG_L1_BUF_0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(X2PG_L1_BUF_1);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(X2PG_SCALE_SLOT_0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(X2PG_SCALE_SLOT_1);
        scaleSlotPending_[0] = true;
        scaleSlotPending_[1] = true;
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(X2PG_L0_REUSE_EVENT_BASE + X2PG_L0_HALF_0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(X2PG_L0_REUSE_EVENT_BASE + X2PG_L0_HALF_1);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(X2PG_L0C_HALF_0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(X2PG_L0C_HALF_1);
        AscendC::SetMMLayoutTransform(true); // column-first fixpipe_l0c2out (cmct verbatim)
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
        aGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        bGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        scaleGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
#endif
    }

    __aicore__ inline void LoadL1Tile(uint64_t batchAOffset, uint64_t batchBOffset,
                                      uint64_t mStart, uint32_t mTileActual, uint64_t nStart,
                                      uint32_t nTileActual, uint64_t kTileStart, uint32_t kTileLen,
                                      uint16_t l1Buf)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1Buf);
        // Mirror the high-level IterateBatch load/compute split: preserve a broadcast
        // operand in its own L1 region while the other operand changes across batches.
        // Compare the whole tile identity because each half can hold only one K strip.
        const bool aHit = reuseBroadcastA_ && aCacheValid_[l1Buf] &&
                          aCacheBatch_[l1Buf] == batchAOffset && aCacheMStart_[l1Buf] == mStart &&
                          aCacheMActual_[l1Buf] == mTileActual && aCacheKStart_[l1Buf] == kTileStart &&
                          aCacheKLen_[l1Buf] == kTileLen;
        if (!aHit) {
            CopyA1Tile(batchAOffset, mStart, mTileActual, kTileStart, kTileLen, l1Buf);
            aCacheValid_[l1Buf] = true;
            aCacheBatch_[l1Buf] = batchAOffset;
            aCacheMStart_[l1Buf] = mStart;
            aCacheMActual_[l1Buf] = mTileActual;
            aCacheKStart_[l1Buf] = kTileStart;
            aCacheKLen_[l1Buf] = kTileLen;
        }
        const bool bHit = reuseBroadcastB_ && bCacheValid_[l1Buf] &&
                          bCacheBatch_[l1Buf] == batchBOffset && bCacheNStart_[l1Buf] == nStart &&
                          bCacheNActual_[l1Buf] == nTileActual && bCacheKStart_[l1Buf] == kTileStart &&
                          bCacheKLen_[l1Buf] == kTileLen;
        if (!bHit) {
            CopyB1Tile(batchBOffset, nStart, nTileActual, kTileStart, kTileLen, l1Buf);
            bCacheValid_[l1Buf] = true;
            bCacheBatch_[l1Buf] = batchBOffset;
            bCacheNStart_[l1Buf] = nStart;
            bCacheNActual_[l1Buf] = nTileActual;
            bCacheKStart_[l1Buf] = kTileStart;
            bCacheKLen_[l1Buf] = kTileLen;
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1Buf);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1Buf);
    }

    __aicore__ inline void ReleaseL1Tile(uint16_t l1Buf)
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1Buf);
    }

    __aicore__ inline void EndProcess()
    {
        // ---- end drains: each prologue pre-set is closed exactly once (F27/S3) ----
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(X2PG_L1_BUF_0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(X2PG_L1_BUF_1);
        WaitScaleSlot(X2PG_SCALE_SLOT_0);
        WaitScaleSlot(X2PG_SCALE_SLOT_1);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(X2PG_L0_REUSE_EVENT_BASE + X2PG_L0_HALF_0);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(X2PG_L0_REUSE_EVENT_BASE + X2PG_L0_HALF_1);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(X2PG_L0C_HALF_0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(X2PG_L0C_HALF_1);
        X2pgWaitCvFlag<PIPE_V, PIPE_FIX>(X2PG_VEC2CUBE_FLAG);     // D7 step 3
        X2pgWaitCvFlag<PIPE_V, PIPE_FIX>(X2PG_VEC2CUBE_FLAG + 1); // D7 step 3
        AscendC::SetMMLayoutTransform(false);
    }

};

} // namespace QuantBatchMatmulV3
