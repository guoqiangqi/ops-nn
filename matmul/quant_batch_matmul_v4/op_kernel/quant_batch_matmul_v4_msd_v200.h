/**
 * Copyright (c) 2026-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * 310P (V200) variant of QuantBatchMatmulV4Msd.
 *
 * Replaces MatmulImpl + SetQuantVector + FixPipe + CrossCoreSetFlag<PIPE_FIX>
 * with low-level Mmad + VDEQ16 Enhanced DataCopy + intra-core SetFlag/WaitFlag,
 * per 310p-porting-skill guidance.
 */

/*!
 * \file quant_batch_matmul_v4_msd_v200.h
 * \brief
 */

#ifndef QUANT_BATCH_MATMUL_V4_MSD_V200_H
#define QUANT_BATCH_MATMUL_V4_MSD_V200_H

#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#include "quant_batch_matmul_v4_tiling_data.h"

/* QuantType and MsdPre are shared from the original header */
#include "quant_batch_matmul_v4_msd.h"

using namespace AscendC;

/* TEMPORARY diagnostic switch (remove after the precision-fix bring-up). */
#ifndef QBMM_V200_DBG2
#define QBMM_V200_DBG2 0
#endif

/* ── DataCopyPad replacements for 310P (DataCopyPad is banned on V200) ──
 * Per 310p-porting-skill api-replacement-table.md:
 *   - GM→UB: DataCopyPadCustom — aligned DataCopy, per-row copy for tails.
 *            UB tail bytes are stale; consumer must mask before use.
 *   - UB→GM: DataCopyCustom    — aligned DataCopy + needBack rollback.
 *   - GM→L1: direct DataCopy(DataCopyParams) — legal per data-copy.md
 *            Table 4 (GM→A1/B1 on 310P). Data is always 32B-aligned due
 *            to tiling constraints (K%256==0, curSingleM even for int4).
 */

__aicore__ inline constexpr bool IsDataCopyPadSupport()
{
#if defined(TARGET_HAS_DATACOPYPAD)
    return true;
#else
    return false;  // V200 (310P): DataCopyPad is banned
#endif
}

/* GM → UB: replaces DataCopyPad. Fallback: aligned copy with per-row
 * copy for non-aligned tails. UB tail bytes are stale and must be
 * masked by the consumer (Duplicate / SetVectorMask).
 * 310P: blockLen>8 bursts are truncated to 8 32B blocks (256B) — verified
 * on device (256-half copy became 128-half). Always emit blockCount=块数,
 * blockLen=1 (same as the verified-correct x1/x2 strided copies). */
template <typename T>
__aicore__ inline void DataCopyPadCustom(
    LocalTensor<T> dst, GlobalTensor<T> src,
    DataCopyExtParams params, DataCopyPadExtParams<T> padParams)
{
    if constexpr (IsDataCopyPadSupport()) {
        DataCopyPad(dst, src, params, padParams);
        return;
    }
    int64_t elem        = params.blockLen / sizeof(T);
    int64_t numPerBlock = 32 / sizeof(T);
    int64_t alignElem   = (elem + numPerBlock - 1) / numPerBlock * numPerBlock;

    if (alignElem == elem) {
        uint32_t totalBlocks = static_cast<uint32_t>(params.blockCount) *
                               static_cast<uint32_t>(alignElem / numPerBlock);
        DataCopyParams cp = {static_cast<uint16_t>(totalBlocks), 1, 0, 0};
        DataCopy(dst, src, cp);
    } else {
        DataCopyParams cp = {static_cast<uint16_t>(alignElem / numPerBlock),
            1, 0, 0};
        for (uint16_t i = 0; i < params.blockCount; ++i) {
            DataCopy(dst[i * alignElem], src[i * elem], cp);
        }
    }
}

/* UB → GM: replaces DataCopyPad. needBack rollback for non-aligned tail. */
template <typename T>
__aicore__ inline void DataCopyCustom(GlobalTensor<T> dst, LocalTensor<T> src,
                                      uint32_t calCount)
{
    constexpr uint32_t numPerBlock = 32U / sizeof(T);
    if (calCount % numPerBlock == 0) {
        /* Aligned: single burst. 310P: blockCount carries the block count,
         * blockLen=1 (32B per block) — blockLen>8 bursts silently truncated
         * to 8 blocks (observed: 256-half write became 128-half). This
         * mirrors the x1/x2 GM→L1 strided copies which use blockCount>1,
         * blockLen=1 and are verified correct. */
        DataCopyParams cp;
        cp.blockCount = static_cast<uint16_t>(calCount / numPerBlock);
        cp.blockLen = 1;
        DataCopy(dst, src, cp);
    } else {
        /* Non-aligned: copy aligned part, then rollback last block */
        uint32_t numAligned = calCount / numPerBlock * numPerBlock;
        if (calCount * sizeof(T) < 32U) {
            for (uint32_t i = 0; i < calCount; ++i) {
                dst.SetValue(i, src.GetValue(i));
            }
            return;
        }
        DataCopyParams cpAligned;
        cpAligned.blockCount = static_cast<uint16_t>(numAligned / numPerBlock);
        cpAligned.blockLen = 1;
        DataCopy(dst, src, cpAligned);
        event_t eventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
        SetFlag<HardEvent::MTE3_S>(eventID);
        WaitFlag<HardEvent::MTE3_S>(eventID);
        uint32_t rollbackEle    = calCount - numAligned;
        uint32_t rollbackDstIdx = numAligned - numPerBlock;
        uint32_t rollbackSrcIdx = rollbackDstIdx + rollbackEle;
        for (uint32_t i = 0; i < numPerBlock; ++i) {
            src.SetValue(rollbackDstIdx + i, src.GetValue(rollbackSrcIdx + i));
        }
        DataCopyParams cpRoll;
        cpRoll.blockCount = 1;
        cpRoll.blockLen = 1;
        DataCopy(dst[calCount - numPerBlock], src[rollbackDstIdx], cpRoll);
    }
}

/* ── scale encoder: FP32 → uint64 for VDEQ16 (no std::memcpy in kernel) ── */
static __aicore__ inline uint64_t EncodeVdeq16Scale(float scale)
{
    uint32_t bits = *reinterpret_cast<const uint32_t*>(&scale);
    return (0x00004000ULL << 32) | uint64_t(bits);
}

template <typename xType, typename wType, typename scaleType, typename yType,
          QuantType quantType, bool bTrans = false, bool weightNz = false>
class QuantBatchMatmulV4MsdV200
{
public:
    __aicore__ inline QuantBatchMatmulV4MsdV200(){};

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias,
                                GM_ADDR x1_scale, GM_ADDR x2_scale,
                                GM_ADDR y_scale, GM_ADDR x1_offset,
                                GM_ADDR x2_offset, GM_ADDR y_offset, GM_ADDR y,
                                GM_ADDR workspace,
                                const QuantBatchMatmulV4MsdTilingData *tilingData,
                                TPipe *tPipe);

    __aicore__ inline void Process();
    __aicore__ inline void InitUbBuffer();
    __aicore__ inline void MMCompute(uint32_t mIdx, uint32_t nIdx, uint64_t workSpaceOffset);
    __aicore__ inline void VectorCompute(uint32_t mIdx, uint32_t nIdx, uint64_t workSpaceOffset);
    __aicore__ inline void ComputeDequant(uint32_t mIdx, uint32_t curVecBaseM,
                                          uint32_t alignBaseN, uint32_t curVecBaseN,
                                          uint32_t offsetM);
    __aicore__ inline void DataCopyYOffset(uint32_t curBaseN, uint32_t alignBaseN, uint64_t yOffset);
    /* K_C symmetric-quant compensation (2026-08-29): the nibble split
     * lo=(x&0xF)-8 gives 16*hi+lo = x-8, so the cube side computes
     * (x@w - 8*sum_k w)*s2. The symmetric contract out = (x@w)*s2*s1
     * (310P A8W8 PpMatmul discipline) requires adding back
     * 8*colSum[n]*s2_trunc[n] after the merge, before the per-token scale.
     * ND-x2 path only (weightNz keeps the legacy external-yOffset contract).
     * Scalar implementation (functional first; vectorized tree-reduce
     * optimization is a follow-up). */
    __aicore__ inline void ComputeColSumCompNd(uint32_t curVecBaseN, uint32_t alignBaseN,
                                               uint64_t colBase);
    __aicore__ inline void DataCopyX1ScaleAndBrcb(uint32_t mIdx, uint32_t curVecBaseM,
                                                   uint32_t alignBaseN, uint32_t offsetM);
    /* K_C chunk-loop helper (2026-08-28 PpMatmul-style rework): issue the
     * GM->L1 DMA pair (x1 + x2) for chunk `dmaChunkIdx` into its rotating
     * L1 slot. Flag-free — the CALLER arms/waits the slot events around it
     * (prologue and prefetch call sites). */
    __aicore__ inline void IssueChunkDma(uint32_t dmaChunkIdx, uint32_t curK,
                                         uint64_t x1Offset, uint64_t x2Offset,
                                         uint32_t nIdx, uint32_t curSingleN,
                                         uint32_t curSingleM);

private:
    /* ── GM tensors ── */
    GlobalTensor<xType>     x1Global_;
    GlobalTensor<wType>     x2Global_;
    GlobalTensor<half>      mmOutGlobal_;
    GlobalTensor<float>     mmOutF32Global_;
    GlobalTensor<scaleType> x1ScaleGlobal_;
    GlobalTensor<uint64_t>  x2ScaleGlobal_;
    GlobalTensor<float>     yOffsetGlobal_;
    GlobalTensor<yType>     yGlobal_;
    /* K_C compensation views (2026-08-29): x2 as packed int32 words (8 int4
     * nibbles each, GM scalar int32 read is the verified-reliable primitive —
     * w4trans §8.3) and x2Scale as int32 (element 2n = low word of the u64
     * trans_quant_param encoding = the 19-bit-truncated fp32 bits VDEQ16
     * consumes). */
    GlobalTensor<int32_t>   x2I32Global_;
    GlobalTensor<int32_t>   x2ScaleI32Global_;

    /* ── UB queues ── */
    TQue<QuePosition::VECIN, 1>  vecInQueue_;
    TQue<QuePosition::VECOUT, 1> vecOutQueue_;
    TQue<QuePosition::VECIN, 1>  x1ScaleInQueue_;
    TQue<QuePosition::VECIN, 1>  yOffsetInQueue_;
    /* K_C symmetric compensation buffers (2026-08-29): comp [baseN] float
     * (the per-channel 8*colSum*s2_trunc vector feeding the ComputeDequant
     * Add) and colAcc [baseN] int32 (scalar colSum accumulator). */
    TBuf<TPosition::VECCALC>    compBuf_;
    TBuf<TPosition::VECCALC>    colAccBuf_;
    TBuf<TPosition::VECCALC>     tmpBuff_;

    /* ── L1 / L0A / L0B / L0C buffers ── */
    TBuf<TPosition::A1>  x1L1Buf_;
    TBuf<TPosition::B1>  x2L1Buf_;
    TBuf<TPosition::A2>  l0aBuf_;
    TBuf<TPosition::B2>  l0bBuf_;
    TBuf<TPosition::CO1> l0cBuf_;

    /* ── VDEQ16 scale buffer in UB (K_C: raw u64 scale row) ── */
    TBuf<TPosition::VECCALC> scaleU64Buf_;

    /* ── UB staging for GM→UB→L1 two-step x1 load ── */
    TBuf<TPosition::VECCALC> x1StagingBuf_;

    /* ── intermediate tensors ── */
    LocalTensor<float>    yOffsetInUb_;
    LocalTensor<float>    buffer1_;
    LocalTensor<float>    buffer2_;
    LocalTensor<float>    buffer3_;
    LocalTensor<float>    buffer4_;
    LocalTensor<uint8_t>  buffer5_;

    /* ── tiling / state ── */
    uint32_t nSize_, mSize_, kSize_, baseM_, baseN_;
    uint32_t subBlockIdx_, coreIdx_;
    uint32_t groupSize_, groupNum_;
    uint32_t kTileSize_;  // K dimension per Mmad: groupSize_ for K_G, tiling kTileSize for K_C
                          // (fallback min(kSize_,4064))
    uint32_t x1L1SlotBytes_ = 0;   // per-slot L1 bytes (K_C chunk-loop rotation, 2026-08-28)
    uint32_t x2L1SlotBytes_ = 0;
    uint32_t x2Fractals_ = 0;      // x2 L1->L0B LoadData repeatTimes (hoisted loop-invariant)
    uint32_t blockDimN_, blockDimM_;
    uint32_t cubeCount_ = 0, vecCount_ = 0;
    uint32_t workSpaceOffset_ = 0;
    TPipe *pipe_;
    const QuantBatchMatmulV4MsdTilingData *tilingData_;
    const TCubeTiling *matmulTiling_;

    static constexpr uint32_t HALF_ALIGN = 16;

    /* int8_t view of x1 (int4b_t packed) for DataCopy — avoids int4b_t
     * pointer arithmetic issues (sizeof(int4b_t)=1 but actual=0.5 byte). */
    GlobalTensor<int8_t> x1RawGlobal_;

    /* I4ZN workspace view (ND x2 converted in-kernel by W4TransPre).
     * weightNz=true keeps reading x2Global_ (host-arranged NZ layout). */
    GlobalTensor<int8_t> x2ZnGlobal_;

    /* Decoded fp32 per-group scale (trans_quant_param u64 -> fp32), staged in
     * workspace by QuantBatchMatmulV4ScaleDecodePre — K_G ONLY (the manual
     * fp32 dequant path). K_C applies the RAW u64 scale via VDEQ16
     * (x2ScaleGlobal_, A8W8 discipline). The u64 scale the op receives has
     * its mantissa truncated (0x4000<<32 | fp32&0xFFFFE000); the fp32 low
     * word is the (already truncated) scale — see the K_G Mmad dequant
     * comment for why the manual fp32 path exists. */
    GlobalTensor<float> x2ScaleF32Global_;

    /* K_G manual-dequant fp32 working buffers (carved from tmpBuff_; lifetime
     * confined to MMCompute — VectorCompute re-derives its own tmpBuff_ views
     * after MMCompute returns, same discipline as the old fp16 accs). */
    LocalTensor<float> deqValsF32_;
    LocalTensor<float> deqProdF32_;
    LocalTensor<float> deqAccF32A_;
    LocalTensor<float> deqAccF32B_;
    LocalTensor<float> deqScaleRowF32_;   /* 2 slots (prefetch overlap) */
};

/* ── K_G scale decoder pre-pass (310P ND): trans_quant_param u64 -> fp32 ──
 * Runs once per kernel (before the existing SyncAll), parallel by group row
 * across cores. The u64 scale = 0x4000<<32 | fp32_bits (verified offline);
 * the fp32 is the LITTLE-ENDIAN LOW word. Implemented with the int32 GM
 * scalar primitives verified on this device (w4trans §8.3: GM
 * GetValue<int32_t> is reliable; 64-bit GetValue is NOT used). Cost:
 * groupNum*N scalar ops total (<= ~30k for the ATK suite), one time.
 * K_G only — K_C applies the raw u64 scale via VDEQ16 (no decode). The
 * groupSize==0 guard is defensive only (K_C never invokes this class). */
class QuantBatchMatmulV4ScaleDecodePre
{
public:
    __aicore__ inline void Init(GM_ADDR x2Scale, GM_ADDR workspace, uint64_t wsOffsetBytes,
                                const QuantBatchMatmulV4MsdTilingData *tilingData)
    {
        /* int32 view of the u64 tensor: element 2i = low word (fp32 bits). */
        src_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(x2Scale));
        /* int32 view of the fp32 region: write the fp32 BIT PATTERN as int32.
         * PER-CORE PRIVATE region (writer == reader): the 310P cross-core MTE
         * visibility trap (archive §8.3 — a core's MTE2 read of another core's
         * workspace writes can observe stale bytes) made shared-region scale
         * rows read back as zeros on non-writer cores (device-verified
         * 2026-08-21: mIdx>=1 blocks' slots all-zero, y degraded to
         * yoff*perToken). Same discipline as the per-core zn copies.
         * groupSize==0 → 1 row: defensive only (K_C never runs this). */
        uint32_t scaleGroups = (tilingData->groupSize == 0) ?
            1U : (tilingData->kSize / tilingData->groupSize);
        uint64_t regionBytes = static_cast<uint64_t>(scaleGroups) *
                               tilingData->nSize * sizeof(float);
        dst_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(workspace) +
                             (wsOffsetBytes + static_cast<uint64_t>(GetBlockIdx()) * regionBytes) /
                                 sizeof(int32_t));
        groupNum_ = scaleGroups;
        nSize_ = tilingData->nSize;
        coreIdx_ = GetBlockIdx();
        coreNum_ = tilingData->coreNum;
    }

    __aicore__ inline void Process()
    {
        /* every core decodes ALL groups into its own region (writer=reader) */
        for (uint32_t g = 0; g < groupNum_; ++g) {
            uint64_t base = static_cast<uint64_t>(g) * nSize_;
            for (uint32_t n = 0; n < nSize_; ++n) {
                dst_.SetValue(base + n, src_.GetValue(2 * (base + n)));
            }
        }
    }

private:
    GlobalTensor<int32_t> src_;
    GlobalTensor<int32_t> dst_;
    uint32_t groupNum_ = 0;
    uint32_t nSize_ = 0;
    uint32_t coreIdx_ = 0;
    uint32_t coreNum_ = 0;
};

/* ════════════════════════════════════════════════════════════════
 *  Init
 * ════════════════════════════════════════════════════════════════ */
template <typename xType, typename wType, typename scaleType, typename yType,
          QuantType quantType, bool bTrans, bool weightNz>
__aicore__ inline void
QuantBatchMatmulV4MsdV200<xType, wType, scaleType, yType, quantType, bTrans, weightNz>::Init(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1_scale, GM_ADDR x2_scale,
    GM_ADDR y_scale, GM_ADDR x1_offset, GM_ADDR x2_offset, GM_ADDR y_offset,
    GM_ADDR y, GM_ADDR workspace,
    const QuantBatchMatmulV4MsdTilingData *tilingData, TPipe *tPipe)
{
    x1Global_.SetGlobalBuffer(reinterpret_cast<__gm__ xType *>(x1));
    x2Global_.SetGlobalBuffer(reinterpret_cast<__gm__ wType *>(x2));
    mmOutGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(workspace));
    mmOutF32Global_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(workspace));
    x1ScaleGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ scaleType *>(x1_scale));
    x2ScaleGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(x2_scale));
    yOffsetGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(y_offset));
    yGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ yType *>(y));
    x2I32Global_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(x2));
    x2ScaleI32Global_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(x2_scale));
    x1RawGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(x1));
    /* I4ZN region begins right after the mmOut slots (parallNum * coreNum *
     * baseM * baseN half). Per-core private copy: coreIdx * znBytes offset
     * (writer == reader, see W4TransPre). NOTE: matmulTiling_ is not
     * assigned yet here — use the local param. */
    uint64_t x2ZnOff = static_cast<uint64_t>(tilingData->parallNum) * tilingData->coreNum *
                        tilingData->matmulTiling.baseM * tilingData->matmulTiling.baseN *
                        sizeof(int16_t);
    uint64_t znBytes = static_cast<uint64_t>(tilingData->kSize) * tilingData->nSize / 2;
    x2ZnOff += static_cast<uint64_t>(GetBlockIdx()) * znBytes;
    x2ZnGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(workspace) + x2ZnOff);
    /* Decoded fp32 scale region (K_G only): after ALL per-core zn copies,
     * PER-CORE private (writer == reader — see ScaleDecodePre for the §8.3
     * rationale). Layout matches the tiling reservation (coreNum * groupNum
     * * N * 4). K_C does NOT consume this region (VDEQ16 reads the raw u64
     * scale via x2ScaleGlobal_) — the groupSize==0 guard below only keeps
     * the arithmetic defined for the K_C binding, which is never
     * dereferenced. */
    uint64_t scaleF32Base = static_cast<uint64_t>(tilingData->parallNum) * tilingData->coreNum *
                            tilingData->matmulTiling.baseM * tilingData->matmulTiling.baseN *
                            sizeof(int16_t) +
                            static_cast<uint64_t>(tilingData->coreNum) * znBytes;
    uint32_t scaleGroups = (tilingData->groupSize == 0) ?
        1U : (tilingData->kSize / tilingData->groupSize);
    uint64_t scaleRegion = static_cast<uint64_t>(scaleGroups) *
                           tilingData->nSize * sizeof(float);
    x2ScaleF32Global_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(workspace) +
                                      (scaleF32Base + static_cast<uint64_t>(GetBlockIdx()) * scaleRegion) /
                                          sizeof(float));
#if QBMM_V200_DBG2
    if (GetBlockIdx() == 2) {
        /* preprocessed x1 row-32 head (int32 view of the int8 buffer) —
         * nonzero expected after MsdPre; zero would mean the preprocessed
         * rows >= 2M(band0) were never written / clobbered. */
        GlobalTensor<int32_t> x1I32;
        x1I32.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(x1));
        PipeBarrier<PIPE_ALL>();
        int32_t w0 = x1I32.GetValue(0);
        int32_t w1024 = x1I32.GetValue(1024);     /* byte 4096 = row 32 head */
        int32_t w2048 = x1I32.GetValue(2048);     /* byte 8192 = row 64 head */
        AscendC::PRINTF("DBG2 c2 Init: x1w0=%d x1w1024=%d x1w2048=%d 2M=%u\n", w0, w1024, w2048, mSize_ * 2);
        PipeBarrier<PIPE_ALL>();
    }
#endif

    /* ── Debug: minimum verifiable scheme for K_G Mmad ──
     * ONLY on core 0 to avoid 8-core GM scalar-read contention.
     * Bounds-checked: print counts are min(requested, tensor_actual_size).
     * Uses tilingData-> directly (member vars not set yet at this point in Init).
     * x1: up to 2×groupSize (full group0), x2: up to 32×32 (reduced, avoid timeout).
     * K_G L1 print is removed — PipeBarrier<PIPE_ALL> inside K_G loop destroys
     * the flag-based pipeline, causing timeout. Verify DataCopy indirectly:
     * if GM input (printed here) is correct and L0C output is correct, L1 is correct. */
    // if (GetBlockIdx() == 0) {
    // printf("V200:blk=0 Init dump begin (min-verify scheme)\n");

    /* DumpTensor FIRST — before any GetValue+printf, to avoid ring buffer
     * corruption from 512 scalar GM reads trampling the dump metadata.
     * See bug-fix-techniques.md RULE 42 (GetValue perf) + RULE 24 (DumpTensor
     * preferred over printf+GetValue). */
    // DumpTensor(x1ScaleGlobal_, 3, 32);
    // DumpTensor(x2ScaleGlobal_, 4, 32);
    /* yOffset: use GetValue+printf instead of DumpTensor — DumpTensor's
     * dumpSize field (last field in DumpTensorTlvInfoHead struct) reads
     * garbage due to likely K_MAX_SHAPE_DIM mismatch between kernel and
     * host parser. GetValue reads the actual float values directly. */
    // {
    //     uint32_t yOffCnt = (32U < tilingData->nSize) ? 32U : tilingData->nSize;
    //     AscendC::PRINTF("V200:yOffset[0:%u] (float, GM):", yOffCnt);
    //     // for (uint32_t i = 0; i < yOffCnt; i++) {
    //     //     AscendC::PRINTF(" %f", static_cast<float>(yOffsetGlobal_.GetValue(i)));
    //     // }
    //     AscendC::PRINTF("\n");
    // }

    /* x1: [M*2, K] int4b_t (GM) after preprocessing.
     * Layout: high_0 at byte 0 (kSize_/2 bytes), low_0 at byte kSize_/2.
     * In int4b_t: high_0 at [0, K), low_0 at [K, 2K).
     * Print both int4b_t view (via x1Global_) and int8_t view (via x1RawGlobal_)
     * to verify sizeof(int4b_t) behavior and high/low nibble correctness. */
    // {
    //     uint32_t x1Cols = (256U < tilingData->groupSize) ? 256U : tilingData->groupSize;
    //     uint32_t ks = tilingData->kSize;
    //     uint32_t halfKs = ks / 2;  /* bytes per int4 row = kSize_ int4b_t */
    //     AscendC::PRINTF("V200:x1 after preprocess: [2, %u] int4b_t, kSize=%u\n", ks, ks);

    //     /* High nibble row 0: int4b_t [0, 256) = bytes [0, 128) */
    //     AscendC::PRINTF("V200:x1 high0 i4[0:128]:");
    //     for (uint32_t k = 0; k < 128; k++) {
    //         AscendC::PRINTF(" %d", static_cast<int>(x1Global_.GetValue(k)));
    //     }
    //     AscendC::PRINTF("\n");
    //     /* Same data as raw bytes (int8_t view): byte 0 contains i4[0] and i4[1] */
    //     AscendC::PRINTF("V200:x1 high0 i8[0:128]:");
    //     for (uint32_t k = 0; k < 128; k++) {
    //         AscendC::PRINTF(" %d", static_cast<int>(x1RawGlobal_.GetValue(k)));
    //     }
    //     AscendC::PRINTF("\n");

    //     /* Low nibble row 0: int4b_t [K, K+128) = bytes [kSize_/2, kSize_/2+8) */
    //     AscendC::PRINTF("V200:x1 low0 i4[0:128] (offset K=%u):", ks);
    //     for (uint32_t k = 0; k < 128; k++) {
    //         AscendC::PRINTF(" %d", static_cast<int>(x1Global_.GetValue(ks + k)));
    //     }
    //     AscendC::PRINTF("\n");
    //     /* Same data as raw bytes at byte kSize_/2 */
    //     AscendC::PRINTF("V200:x1 low0 i8[0:128] (byte %u):", halfKs);
    //     for (uint32_t k = 0; k < 128; k++) {
    //         AscendC::PRINTF(" %d", static_cast<int>(x1RawGlobal_.GetValue(halfKs + k)));
    //     }
    //     AscendC::PRINTF("\n");

    //     /* Full 256 values for high0 and low0 */
    //     AscendC::PRINTF("V200:x1 high0 i4[0:256]:");
    //     for (uint32_t k = 0; k < x1Cols; k++) {
    //         AscendC::PRINTF(" %d", static_cast<int>(x1Global_.GetValue(k)));
    //     }
    //     AscendC::PRINTF("\n");
    //     AscendC::PRINTF("V200:x1 low0 i4[0:256]:");
    //     for (uint32_t k = 0; k < x1Cols; k++) {
    //         AscendC::PRINTF(" %d", static_cast<int>(x1Global_.GetValue(ks + k)));
    //     }
    //     AscendC::PRINTF("\n");
    // }

    /* x2: [K, N] int4b_t (GM), printing group0 first cols [min(32,groupSize), min(32,N)]
     * NOTE: index assumes non-transposed [K,N] layout. For bTrans=true, x2 is [N,K]
     * and the correct index would be n*kSize+k. Adjust if debugging transposed mode. */
    // {
    //     uint32_t x2Rows = (32U < tilingData->groupSize) ? 32U : tilingData->groupSize;
    //     uint32_t x2Cols = (32U < tilingData->nSize) ? 32U : tilingData->nSize;
    //     uint32_t x2Stride = tilingData->nSize;
    //     PRINTF("V200:x2 shape: [%u, %u] int4b_t (GM), printing [%u, %u] group0 first cols\n",
    //            tilingData->kSize, tilingData->nSize, x2Rows, x2Cols);
    //     for (uint32_t k = 0; k < x2Rows; k++) {
    //         PRINTF("  k=%u:", k);
    //         for (uint32_t n = 0; n < x2Cols; n++) {
    //             PRINTF(" %d", static_cast<int>(x2Global_.GetValue(k * x2Stride + n)));
    //         }
    //         PRINTF("\n");
    //     }
    // }

    /* y is NOT dumped here — it's uninitialized at Init time (no computation yet). */
        // AscendC::PRINTF("V200:blk=0 Init dump end\n");
    // } /* end core 0 only */

    tilingData_   = tilingData;
    matmulTiling_ = &(tilingData->matmulTiling);
    baseM_        = matmulTiling_->baseM;
    baseN_        = matmulTiling_->baseN;
    nSize_       = tilingData_->nSize;
    kSize_       = tilingData_->kSize;
    mSize_       = tilingData_->mSize;

    if constexpr (quantType == QuantType::K_G) {
        groupSize_ = tilingData_->groupSize;
        groupNum_  = kSize_ / groupSize_;
        kTileSize_ = groupSize_;
    } else {
        // K_C: 310P Mmad K register is 12 bits (max 4064, 32-aligned).
        // Split K into chunks when kSize_ exceeds the hardware limit.
        // Chunk size comes from the tiling kTileSize field — L0B-budget-capped
        // (2*l0bSize/baseN), 64-aligned; 4064 is the Mmad K register limit as
        // the final clamp. Fallback fires only if tiling left the field empty
        // (310P K_C always fills it; A2/A3 never reach this file).
        kTileSize_ = tilingData_->kTileSize;
        if (kTileSize_ == 0 || kTileSize_ > kSize_) {
            kTileSize_ = (kSize_ > 4064) ? 4064 : kSize_;
        }
        /* Chunk-loop L1 slot geometry (2026-08-28 PpMatmul-style rework):
         * x1 slot = x1L1Size (fractal grid), x2 slot = baseN*kTile/2.
         * x2Fractals_ uses the max (full-chunk) extent — the tail chunk
         * loads a few stale L1 fractals into L0B, but Mmad's k param is
         * curK so columns >= curK are never multiplied (harmless; the
         * per-chunk x1 LoadData repeatTimes stays curK-derived). */
        uint32_t x1MFracInit = ops::CeilDiv(baseM_, 16U) * 16U;
        uint32_t x1KFracInit = ops::CeilDiv(kTileSize_ / INT4_SIZE, 32U);
        x1L1SlotBytes_ = (x1MFracInit / 16U) * x1KFracInit * 512U;
        x2L1SlotBytes_ = baseN_ * kTileSize_ / INT4_SIZE;
        x2Fractals_ = ops::CeilDiv(x2L1SlotBytes_, 512U);
    }
    subBlockIdx_ = GetSubBlockIdx();
    coreIdx_     = GetBlockIdx();
    pipe_        = tPipe;

    InitUbBuffer();
}

/* ════════════════════════════════════════════════════════════════
 *  InitUbBuffer
 * ════════════════════════════════════════════════════════════════ */
template <typename xType, typename wType, typename scaleType, typename yType,
          QuantType quantType, bool bTrans, bool weightNz>
__aicore__ inline void
QuantBatchMatmulV4MsdV200<xType, wType, scaleType, yType, quantType, bTrans, weightNz>::InitUbBuffer()
{
    /* K_G only — the asymmetric path stages yOffset rows through this queue.
     * K_C (symmetric) never loads an external yOffset; its ComputeDequant Add
     * source is the kernel-internal compensation vector in compBuf_ below. */
    if constexpr (quantType == QuantType::K_G) {
        pipe_->InitBuffer(yOffsetInQueue_,  1, baseN_ * sizeof(scaleType));
    }
    /* K_C symmetric-quant compensation buffers (2026-08-29). */
    if constexpr (quantType == QuantType::K_C) {
        pipe_->InitBuffer(compBuf_,   baseN_ * sizeof(float));
        pipe_->InitBuffer(colAccBuf_, baseN_ * sizeof(int32_t));
    }
    pipe_->InitBuffer(x1ScaleInQueue_,  1,
                      ops::CeilDiv(tilingData_->vBaseM * sizeof(scaleType), 32UL) * 32);
    pipe_->InitBuffer(vecInQueue_,  1, tilingData_->ubCalSize * 2 * sizeof(half));
    pipe_->InitBuffer(vecOutQueue_, 1, tilingData_->ubCalSize * sizeof(yType));
    pipe_->InitBuffer(tmpBuff_,     tilingData_->ubRestBytes);

    uint32_t ubCalSizeFloat = tilingData_->ubCalSize * sizeof(float);
    buffer1_ = tmpBuff_.GetWithOffset<float>(tilingData_->ubCalSize * 2, 0);
    buffer5_ = tmpBuff_.GetWithOffset<uint8_t>(2 * ubCalSizeFloat, 0);
    uint32_t off = ubCalSizeFloat * 2;
    buffer2_ = tmpBuff_.GetWithOffset<float>(tilingData_->ubCalSize, off);
    off += ubCalSizeFloat;
    buffer3_ = tmpBuff_.GetWithOffset<float>(tilingData_->ubCalSize, off);
    buffer4_ = tmpBuff_.GetWithOffset<float>(tilingData_->ubCalSize, 0);

    /* K_G/K_C manual-dequant fp32 working buffers (carved from tmpBuff_,
     * sized by baseM_*baseN_ — the max block extent). ubRestBytes (tiling)
     * covers the carve: 4*(baseM*baseN*4) + 2*(baseN*4) = 132KB at baseN=512.
     * K_G uses them per K-group (incl. the deqScaleRowF32_ slots); K_C uses
     * vals/prod/accA/accB per K-chunk (the scale row slot is unused there —
     * K_C's scale lives in scaleU64Buf_ below). Their lifetime ends inside
     * MMCompute; VectorCompute re-derives buffer1_..4_ afterwards
     * (established discipline — see the old fp16 acc comment). */
    if constexpr (quantType == QuantType::K_G || quantType == QuantType::K_C) {
        uint32_t blkElems = baseM_ * baseN_;
        uint32_t dOff = 0;
        deqValsF32_  = tmpBuff_.GetWithOffset<float>(blkElems, dOff);  dOff += blkElems * sizeof(float);
        deqProdF32_  = tmpBuff_.GetWithOffset<float>(blkElems, dOff);  dOff += blkElems * sizeof(float);
        deqAccF32A_  = tmpBuff_.GetWithOffset<float>(blkElems, dOff);  dOff += blkElems * sizeof(float);
        deqAccF32B_  = tmpBuff_.GetWithOffset<float>(blkElems, dOff);  dOff += blkElems * sizeof(float);
        deqScaleRowF32_ = tmpBuff_.GetWithOffset<float>(2 * baseN_, dOff);
    }

    /* VDEQ16 u64 scale buffer: K_C only — the per-channel path applies the
     * RAW trans_quant_param u64 scale via VDEQ16 (A8W8/PpMatmul discipline,
     * restored 2026-08-27). K_G keeps the manual fp32 dequant (its decoded
     * scale row lives in tmpBuff_ above). */
    if constexpr (quantType == QuantType::K_C) {
        pipe_->InitBuffer(scaleU64Buf_, baseN_ * sizeof(uint64_t));
    }

    /* L1 / L0A / L0B / L0C buffers — fractal-aligned sizes.
     * int4b_t fractal: 16M × 64K per 512B block (same bytes as int8_t 16M × 32K).
     * x1: ceil(baseM/16) M-fractals × ceil(kTileSize*0.5/32) K-fractals × 512B
     * x2: baseN * kTileSize / INT4_SIZE (already fractal-aligned for typical sizes)
     * K_G: 2-slot L1 staging so group g+1's GM->L1 MTE2 prefetch overlaps
     * group g's Mmad+VDEQ16 (L1 budget: 2*(x1L1+x2L1) <= 2*(2KB+64KB) << 1MB;
     * K_G groupSize is host-validated == 256, kTileSize_ == groupSize_).
     * K_C: same 2-slot L1 staging since the 2026-08-28 PpMatmul-style rework
     * (chunk c+1's GM->L1 DMA overlaps chunk c's Mmad+VDEQ16+Cast+Add).
     * L1 budget worst case (baseN=512, kTile=256): 2*(8KB + 64KB) = 144KB << 1MB.
     * L0A/L0B stay SINGLE-slot: L0B (64KB) fits exactly one max x2 chunk
     * (baseN=512 kTile=256 -> 64KB), no room for ping-pong — unlike PpMatmul
     * whose L0 2-slot uses 32KB slots, K_C has no intra-K sub-split (each
     * chunk is one Mmad), so the L1 prefetch overlap is where the win is. */
    constexpr uint32_t l1Slots = 2U;
    uint32_t x1MFrac = ops::CeilDiv(baseM_, 16U) * 16U;   // baseM向上取整到16的倍数
    uint32_t x1KFracInt8 = kTileSize_ / INT4_SIZE;
    uint32_t x1KFracCount = ops::CeilDiv(x1KFracInt8, 32U);  // K分形32字节，求个数
    uint32_t x1L1Size = (x1MFrac / 16U) * x1KFracCount * 512U;
    pipe_->InitBuffer(x1L1Buf_, l1Slots * x1L1Size);
    pipe_->InitBuffer(l0aBuf_, x1L1Size);
    uint32_t x2L1Size = baseN_ * kTileSize_ / INT4_SIZE;
    pipe_->InitBuffer(x2L1Buf_, l1Slots * x2L1Size);
    pipe_->InitBuffer(l0bBuf_, x2L1Size);
    pipe_->InitBuffer(l0cBuf_, baseM_ * baseN_ * sizeof(int32_t));  // L0c为什么不用向上取整
    // printf("x1L1Size = %d, x2L1Size = %d, l0cSIZE = %d\n", x1L1Size, x2L1Size, baseM_ * baseN_ * sizeof(int32_t));

    /* UB staging buffer for GM→UB→L1 two-step x1 load.
     * Size = flat data size = 16 * kTileBytesInt8 ≤ x1L1Size. */
    pipe_->InitBuffer(x1StagingBuf_, x1L1Size);
}

/* ════════════════════════════════════════════════════════════════
 *  Process
 * ════════════════════════════════════════════════════════════════ */
template <typename xType, typename wType, typename scaleType, typename yType,
          QuantType quantType, bool bTrans, bool weightNz>
__aicore__ inline void
QuantBatchMatmulV4MsdV200<xType, wType, scaleType, yType, quantType, bTrans, weightNz>::Process()
{
    // printf("V200:blk=%d Process enter coreNum=%u coreIdx=%u\n", GetBlockIdx(), tilingData_->coreNum, coreIdx_);
    if (coreIdx_ >= tilingData_->coreNum) { return; }

    blockDimN_ = ops::CeilDiv(nSize_, baseN_);
    blockDimM_ = ops::CeilDiv(mSize_ * 2, baseM_);
    uint32_t curCount  = blockDimN_ * blockDimM_;
    uint32_t curBlock  = coreIdx_;
    uint32_t mmBaseBlockOffset = baseN_ * baseM_;
    // printf("V200:blk=%d Process mSize=%u nSize=%u kSize=%u baseM=%u baseN=%u bdM=%u bdN=%u curCount=%u\n",
    //        GetBlockIdx(), mSize_, nSize_, kSize_, baseM_, baseN_, blockDimM_, blockDimN_, curCount);

    while (curBlock < curCount) {
        uint32_t mIdx = curBlock / blockDimN_;
        uint32_t nIdx = curBlock % blockDimN_;
        /* Per-block workspace slot, cycled mod parallNum like the V1 path
         * (msd.h). The mmOut region holds exactly parallNum*coreNum slots;
         * the raw (un-modded) cubeCount_*coreNum indexing overflowed into
         * the per-core zn staging region as soon as a core processed its
         * (parallNum+1)-th block — 2M>64 (blockDimM>4) on an 8-core part,
         * i.e. M>=33 at N aligned to the BASEN table — and the clobbered
         * zn made the kernel hang with aicore timeout (507014, ATK case 0:
         * M=211 K=512 N=1024). Shapes with <= parallNum blocks per core
         * (cubeCount_ < parallNum, e.g. every M<=32 shape) keep bit-identical
         * slot assignment; only the wrap case changes. */
        if (cubeCount_ >= tilingData_->parallNum) {
            /* Slot wrap: this block reuses the slot of block
             * (cubeCount_-parallNum). The previous VectorCompute's MTE2 reads
             * of that slot must retire before MMCompute's MTE3 mmOut write —
             * V1 solves this with CrossCoreWaitFlag(SYNC_AIV_TO_AIC) on the
             * AIC/AIV split arch; the 310P unified core drains all pipes. */
            PipeBarrier<PIPE_ALL>();
        }
        workSpaceOffset_ = mmBaseBlockOffset *
            (coreIdx_ + (cubeCount_ % tilingData_->parallNum) * tilingData_->coreNum);
        // if (cubeCount_ == 0) {
        //     printf("V200:blk=%d loop0 mIdx=%u nIdx=%u parallNum=%u\n",
        //         GetBlockIdx(), mIdx, nIdx, tilingData_->parallNum);
        // }

        MMCompute(mIdx, nIdx, workSpaceOffset_);
#ifdef QBMM_V200_DEBUG
        {
            AscendC::PRINTF("V200:MMCompute done core=%u mIdx=%u nIdx=%u\n", GetBlockIdx(), mIdx, nIdx);
        }
#endif
        /* MTE3→MTE2 sync: MMCompute writes mmOut to GM workspace via MTE3
         * (DataCopyCustom), then VectorCompute reads it via MTE2
         * (DataCopyPadCustom). Without this sync, MTE2 may read stale data
         * because FreeTensor only releases the UB slot — it does not wait
         * for the MTE3 store to complete. On 310P unified core, cube and
         * vector run sequentially but the DMA pipes are still asynchronous. */
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
#ifdef QBMM_V200_DEBUG
        if (GetBlockIdx() == 0) {
            AscendC::PRINTF("V200:MTE3_MTE2 done\n");
        }
#endif
        VectorCompute(mIdx, nIdx, workSpaceOffset_);
#ifdef QBMM_V200_DEBUG
        if (GetBlockIdx() == 0) {
            AscendC::PRINTF("V200:VectorCompute done\n");
        }
#endif
        /* Arm the NEXT block's MMCompute entry guards (K_G and K_C). The
         * entry waits above (WaitFlag<M_MTE1>/<V_M>(E0), fire at
         * cubeCount_>=1) have NO producer inside either MMCompute body —
         * both paths drain in-loop hazards with PIPE_ALL / set-then-wait
         * pairs only (the old K_C in-loop M_MTE1 self-arms were removed with
         * the L0C-accumulate path). Every tiling shape with curCount<=coreNum
         * gives each core at most one block (cc=0 skips the guards), which is
         * why only curCount>coreNum shapes (M>=33-class on 8-core 310P) hang:
         * the 2nd block's entry wait dead-locks on an un-armed flag (aicore
         * timeout 507014; probe evidence: core0 "enter block cb=8" then no
         * "mm done", m33n512.txt). Arming is CONDITIONAL on this core having
         * a next block so the final block leaves no armed flag at kernel exit
         * (G2, device-verified: flags left armed at exit poison the next
         * launch and hang it). Set-then-consume pairs balance per core:
         * arms = blocks-1 = waits. */
        if (curBlock + tilingData_->coreNum < curCount) {
            SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
            SetFlag<HardEvent::V_M>(EVENT_ID0);
        }

        curBlock  += tilingData_->coreNum;
    }
}

/* ════════════════════════════════════════════════════════════════
 *  IssueChunkDma — K_C chunk-loop GM→L1 DMA pair (x1 + x2), flag-free
 * ════════════════════════════════════════════════════════════════ */
template <typename xType, typename wType, typename scaleType, typename yType,
          QuantType quantType, bool bTrans, bool weightNz>
__aicore__ inline void
QuantBatchMatmulV4MsdV200<xType, wType, scaleType, yType, quantType, bTrans, weightNz>::IssueChunkDma(
    uint32_t dmaChunkIdx, uint32_t curK, uint64_t x1Offset, uint64_t x2Offset,
    uint32_t nIdx, uint32_t curSingleN, uint32_t curSingleM)
{
    uint32_t slot = dmaChunkIdx & 1U;
    uint32_t x1SlotOff = slot * x1L1SlotBytes_;
    uint32_t x2SlotOff = slot * x2L1SlotBytes_;
    uint64_t kChunkOff = static_cast<uint64_t>(dmaChunkIdx) * kTileSize_;

    /* x1: GM → L1(slot). int8_t view of the int4b_t preprocessed buffer
     * (geometry: per-K-column strided copy; K-column = 64 int4b_t = 32B;
     * srcStride = kSize_/64-1 in 32B units). Tail M-blocks use per-row
     * copies (blockCount in [3,15] loads wrong rows on 310P). */
    uint32_t kFracCount = ops::CeilDiv(curK / INT4_SIZE, 32U);
    uint16_t srcStride = static_cast<uint16_t>(kSize_ / INT4_SIZE / 32U - 1);
    uint64_t gmBaseByte = (x1Offset + kChunkOff) / INT4_SIZE;

    GlobalTensor<int8_t> x1GmInt8;
    x1GmInt8.SetGlobalBuffer(const_cast<__gm__ int8_t*>(
        reinterpret_cast<const __gm__ int8_t*>(x1Global_.GetPhyAddr())));
    LocalTensor<int8_t> x1L1Raw = x1L1Buf_.Get<int8_t>();
    if (curSingleM == baseM_) {
        for (uint32_t j = 0; j < kFracCount; j++) {
            DataCopy(x1L1Raw[x1SlotOff + j * baseM_ * 32U],
                     x1GmInt8[gmBaseByte + j * 32U],
                     DataCopyParams{static_cast<uint16_t>(curSingleM), 1, srcStride, 0});
        }
    } else {
        for (uint32_t j = 0; j < kFracCount; j++) {
            for (uint32_t r = 0; r < curSingleM; ++r) {
                DataCopy(x1L1Raw[x1SlotOff + j * baseM_ * 32U + r * 32U],
                         x1GmInt8[gmBaseByte + j * 32U +
                                  static_cast<uint64_t>(r) * (kSize_ / INT4_SIZE)],
                         DataCopyParams{1, 1, 0, 0});
            }
        }
    }

    /* x2: GM(I4ZN) → L1(slot). I4ZN = [KF][NG] 512B fractals; per-kf row,
     * ngCount*512B contiguous; blockLen=1 (310P blockLen>8 truncation),
     * blockCount = 32B-block count. */
    GlobalTensor<int8_t> x2GmInt8;
    if constexpr (weightNz) {
        x2GmInt8.SetGlobalBuffer(const_cast<__gm__ int8_t*>(
            reinterpret_cast<const __gm__ int8_t*>(x2Global_.GetPhyAddr())));
    } else {
        x2GmInt8.SetGlobalBuffer(const_cast<__gm__ int8_t*>(
            reinterpret_cast<const __gm__ int8_t*>(x2ZnGlobal_.GetPhyAddr())));
    }
    LocalTensor<int8_t> x2L1Raw = x2L1Buf_.Get<int8_t>();

    uint32_t totalNG = nSize_ / 16;
    uint32_t ngStart = nIdx * (baseN_ / 16);
    uint32_t ngCount = curSingleN / 16;
    uint32_t kfStart = static_cast<uint32_t>(kChunkOff / 64U);
    uint32_t kfCount = curK / 64;
    uint16_t blockCount = static_cast<uint16_t>(ngCount * 16);
    uint64_t wGmOffset = x2Offset + (kfStart * totalNG + ngStart) * 512;
    for (uint32_t kf = 0; kf < kfCount; kf++) {
        DataCopy(x2L1Raw[x2SlotOff + kf * ngCount * 16 * 32U],
                 x2GmInt8[wGmOffset + kf * totalNG * 512],
                 DataCopyParams{blockCount, 1, 0, 0});
    }
}

/* ════════════════════════════════════════════════════════════════
 *  MMCompute — raw Mmad + CO1 int32 drain + fp32 dequant (K_G/K_C)
 * ════════════════════════════════════════════════════════════════ */
template <typename xType, typename wType, typename scaleType, typename yType,
          QuantType quantType, bool bTrans, bool weightNz>
__aicore__ inline void
QuantBatchMatmulV4MsdV200<xType, wType, scaleType, yType, quantType, bTrans, weightNz>::MMCompute(
    uint32_t mIdx, uint32_t nIdx, uint64_t workSpaceOffset)
{
    /* Ensure previous block's last Mmad has finished reading L0A before this
     * block's LoadData writes it. cubeCount_==0 means first call (no prior Mmad).
     * Also covers cross-kernel-launch L0A residue (RULE 22: L0A not cleared). */
    if (cubeCount_ > 0) {
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        /* Wait for previous call's last L0C read (the final chunk/group's
         * int32 CO1->UB copy) to finish before this call's Mmad overwrites
         * it. dbL0C=1 (single buffer). Both K_G and K_C run the CO1-copy
         * pipeline; the producer is the Process-tail conditional arm. */
        WaitFlag<HardEvent::V_M>(EVENT_ID0);
    }

    uint32_t curSingleN = baseN_;
    if (nIdx == blockDimN_ - 1) { curSingleN = nSize_ - nIdx * baseN_; }
    uint32_t curSingleM = baseM_;
    if (mIdx == blockDimM_ - 1) { curSingleM = mSize_ * 2 - mIdx * baseM_; }

    uint64_t x1Offset = static_cast<uint64_t>(mIdx) * baseM_ * kSize_;
    /* I4ZN (int4b_t ZN fractal) x2 layout:
     * GM = [KF][NG] 512B fractals, KF=K/64, NG=N/16; fractal(kf,ng) at byte
     * (kf*NG+ng)*512; inner [16 N-row][32 k_byte] with K-adjacent nibble pairs
     * (lo=W[2k], hi=W[2k+1]). x2Offset is the fractal-major base byte offset
     * (0 for single batch); N-block (nIdx) and K-block (kChunkOff/kOff)
     * offsets are folded into ngStart/kfStart at each load site. */
    uint64_t x2Offset = 0;

    /* ── get L0A / L0B / L0C tensors from TBuf ── */
    LocalTensor<int4b_t> l0a = l0aBuf_.Get<int4b_t>();
    LocalTensor<int4b_t> l0b = l0bBuf_.Get<int4b_t>();
    LocalTensor<int32_t> l0c = l0cBuf_.Get<int32_t>();

    if constexpr (quantType == QuantType::K_C) {
        /* ═══ K_C: K-split loop — per-chunk Mmad + VDEQ16 + fp32 accumulate ═══
         * The x2scale application is VDEQ16 (restored 2026-08-27 to the A8W8
         * discipline): the RAW trans_quant_param u64 scale row is loaded into
         * UB and applied in the L0C→UB copy via DataCopyEnhanced{VDEQ16,
         * BLOCK_MODE_MATRIX} — one hardware step int32×u64→fp16, exactly the
         * 310P A8W8 path (quant_batch_matmul_v3/arch20/pp_matmul_kernel.h:
         * gm_to_ub raw u64 scale + l0c_to_ub<int32_t,half> specialization,
         * which is DataCopy+VDEQ16; for m=16 its nBurst=n/16/lenBurst=m/16
         * fractal-grid params equal this blockCount=n/16/blockLen=1 form).
         * A8W8 accumulates int32 in L0C across its whole K loop (mad_s8,
         * cmatrixInitVal=false) and applies ONE VDEQ16 at the end; K_C cannot
         * copy that structure — the mad_s4 L0C accumulate is device-broken
         * (corrupts the first ~8 columns of every baseN-block whenever an
         * accumulate runs with chunk k<1024; device-verified 2026-08-27:
         * M=1 K=1536 N=1024 chunks 1024+512 — 57 of the 64 expected
         * first-8-cols bad, cols 8+ exact; only k=1024@baseN=128 chunks ever
         * accumulated correctly, coincidentally) — so K_C runs Mmad(initC=
         * true) per chunk, applies VDEQ16 per chunk, and accumulates the fp16
         * chunk results in fp32 (exact adds; the per-chunk fp16 rounding is
         * VDEQ16's own output semantics, ~2^-11/chunk, absorbed by the 2^-8
         * compare threshold). After the loop the Round-7 fp32 hi*16+lo merge
         * + compact fp32 workspace write. Chunk sizes are kTileSize_
         * (L0B-budget-capped, from tiling) then the tail. */
        uint32_t accCount = baseM_ * curSingleN;
        uint32_t totalChunks = ops::CeilDiv(kSize_, kTileSize_);
        uint32_t nFracCnt = curSingleN / 16;

        /* prologue: per-channel u64 scale row → scaleU64Buf_ (RAW
         * trans_quant_param u64s — VDEQ16 consumes them directly, no fp32
         * decoding; the A8W8/PpMatmul discipline). Constant across chunks. */
        LocalTensor<uint64_t> scaleU64 = scaleU64Buf_.Get<uint64_t>();
        DataCopyExtParams scaleParams{1, static_cast<uint32_t>(curSingleN * sizeof(uint64_t)), 0, 0, 0};
        DataCopyPadCustom(scaleU64, x2ScaleGlobal_[static_cast<uint64_t>(nIdx) * baseN_],
                          scaleParams, DataCopyPadExtParams<uint64_t>{});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        PipeBarrier<PIPE_V>();

        /* ── PpMatmul-style event orchestration (2026-08-28 rework) ──
         * Reference: quant_batch_matmul_v3/arch20/pp_matmul_kernel.h — the
         * 310P A8W8 kernel. Fully non-blocking loop via:
         *   (a) a PRE-ARMED event pool at entry (PpMatmul Process() L166-175:
         *       9 SET_FLAGs) so first-time waits are no-ops;
         *   (b) TRUE PREFETCH — chunk c+1's GM->L1 DMA is issued during
         *       chunk c (loop top), overlapping c's Mmad+VDEQ16+Cast+Add;
         *   (c) a tail drain pool re-collecting the final unconsumed arms
         *       (PpMatmul L447-456) — arms == waits, zero leftover at exit
         *       (G2: leftover armed flags poison the next launch).
         * The old loop-top PIPE_ALL + TQue EnQue/DeQue on the VDEQ16 output
         * are RETIRED (they serialized the next DMA's issue behind the
         * VDEQ16 retire); the VDEQ16 L0C->UB copy and the Cast run in V-pipe
         * program order after the M_V pair — PpMatmul's exact structure for
         * the same l0c_to_ub instruction (its V ops follow the copy with no
         * intermediate barrier, L423-438).
         *
         * Flag map (E0 shared by self pairs — each direction independent,
         * the in-file discipline; E2/E3 carry the cross-iteration slot
         * arms; V_M E0 guards the single-buffer L0C):
         *   MTE2_MTE1 (E2/E3): DMA(chunk c, slot c&1) done — set at issue
         *     time (prefetch/prologue), waited before chunk c's LoadData.
         *   MTE1_MTE2 (E2/E3): L1 slot free — set after the slot's LoadData
         *     (PpMatmul L285), waited before the NEXT DMA into that slot.
         *   V_M (E0): L0C free — set after chunk's Cast (copy read done in
         *     V order), waited before next chunk's Mmad (PpMatmul L439/453
         *     pattern; K_C needs it per-chunk because VDEQ16 runs every
         *     chunk, unlike PpMatmul's per-tile).
         *   MTE1_M / M_V (E0): in-chunk self pairs (L0 loaded / Mmad done). */
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);   /* slot-1 free (pre-arm) */
        SetFlag<HardEvent::V_M>(EVENT_ID0);          /* L0C free (pre-arm) */

        /* prologue DMA: chunk 0 → L1 slot 0 (no slot-free wait — first use).
         * Both x1 and x2 of a chunk share the slot index and are drained
         * together by one MTE2_MTE1 arm. */
        {
            uint32_t curK0 = (kSize_ > kTileSize_) ? kTileSize_ : kSize_;
            IssueChunkDma(0, curK0, x1Offset, x2Offset, nIdx, curSingleN, curSingleM);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);   /* DMA(0) done */
        }

        uint32_t kRemaining = kSize_;
        uint32_t kChunkOff  = 0;
        uint32_t chunkIdx   = 0;
        while (kRemaining > 0) {
            uint32_t curK = (kRemaining > kTileSize_) ? kTileSize_ : kRemaining;
            uint32_t slot = chunkIdx & 1U;

            /* ── prefetch chunk c+1's GM->L1 DMA into slot^1 (overlaps this
             * chunk's Mmad+VDEQ16+Cast+Add — the PpMatmul win). ── */
            if (chunkIdx + 1 < totalChunks) {
                uint32_t nextK = (kRemaining - curK > kTileSize_) ? kTileSize_ : (kRemaining - curK);
                WaitFlag<HardEvent::MTE1_MTE2>(slot ? EVENT_ID2 : EVENT_ID3);
                IssueChunkDma(chunkIdx + 1, nextK, x1Offset, x2Offset, nIdx, curSingleN, curSingleM);
                SetFlag<HardEvent::MTE2_MTE1>(slot ? EVENT_ID2 : EVENT_ID3);
            }

            /* ── compute chunk c ── */
            /* DMA(c) done (prologue/prefetch arm). */
            WaitFlag<HardEvent::MTE2_MTE1>(slot ? EVENT_ID3 : EVENT_ID2);

            /* LoadData L1[slot]→L0A/L0B. L0A/L0B (single-buffer) vs prev
             * Mmad: prev Mmad's retirement was confirmed to the issue
             * stream by the M_V self pair two sections below (scalar issue
             * order transitivity — LoadData(c) is issued after
             * Wait<M_V>(c-1) returned, i.e. after Mmad(c-1) retired). */
            LocalTensor<int4b_t> x1L1 = x1L1Buf_.Get<int8_t>()[slot * x1L1SlotBytes_]
                                            .ReinterpretCast<int4b_t>();
            uint32_t kTileBytesInt8 = curK / INT4_SIZE;
            uint32_t kFracCount = ops::CeilDiv(kTileBytesInt8, 32U);
            LoadData2DParams x1Ldp{};
            x1Ldp.repeatTimes = static_cast<uint8_t>(kFracCount);
            x1Ldp.srcStride = 1;
            LoadData(l0a, x1L1, x1Ldp);
            LocalTensor<int4b_t> x2L1 = x2L1Buf_.Get<int8_t>()[slot * x2L1SlotBytes_]
                                            .ReinterpretCast<int4b_t>();
            LoadData2DParams x2Ldp{};
            x2Ldp.repeatTimes = static_cast<uint8_t>(x2Fractals_);
            x2Ldp.srcStride = 1;
            LoadData(l0b, x2L1, x2Ldp);
            /* L1 slot free for the next DMA into it (PpMatmul L285: set
             * fires when the MTE1 pipe drains past the LoadData). */
            SetFlag<HardEvent::MTE1_MTE2>(slot ? EVENT_ID3 : EVENT_ID2);
            /* L0 loaded (self pair). */
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);

            /* L0C free: prev chunk's VDEQ16 copy done reading (its Cast —
             * V-pipe order after the copy — armed this in the prev iter;
             * chunk 0 consumes the pre-arm). */
            WaitFlag<HardEvent::V_M>(EVENT_ID0);

            /* Mmad: int4 × int4 → int32 in L0C. initC ALWAYS true (mad_s4
             * L0C accumulate device-broken for chunk k<1024 — branch
             * header). m ALWAYS baseM_ (16): partial-fractal m in [4,14]
             * corrupts L0C (device-verified 2026-08-20); stale-L1 rows land
             * in L0C rows VectorCompute never reads. isBias always false. */
            Mmad(l0c, l0a, l0b, MmadParams(baseM_, curSingleN, curK, 0, false, true));

            /* Mmad done → the VDEQ16 copy may read L0C (self pair). */
            SetFlag<HardEvent::M_V>(EVENT_ID0);
            WaitFlag<HardEvent::M_V>(EVENT_ID0);

            /* ── VDEQ16: L0C int32 × u64 scale → UB fp16 (A8W8 discipline) ──
             * blockCount = curSingleN/16, blockLen = 1 — one 16-col fractal
             * per block so each fractal consumes its own 16-uint64 scale
             * group (PpMatmul's nBurst=n/16, lenBurst=m/16 fractal-grid
             * form). Output: NZ fractal-major [nf][16m][16n]. The Cast
             * below runs in V-pipe program order after the copy — the
             * PpMatmul structure (no queue, no barrier on this edge). */
            LocalTensor<half> mmOutUb = vecInQueue_.AllocTensor<half>();
            DataCopyParams dcParams;
            dcParams.blockCount = static_cast<uint16_t>(nFracCnt);
            dcParams.blockLen   = 1;
            dcParams.srcStride  = 0;
            dcParams.dstStride  = 0;

            DataCopyEnhancedParams enParams;
            enParams.deqScale     = DeqScale::VDEQ16;
            enParams.deqTensorAddr = reinterpret_cast<uint64_t>(scaleU64.GetPhyAddr());
            enParams.isRelu       = false;
            enParams.blockMode    = BlockMode::BLOCK_MODE_MATRIX;

            DataCopy(mmOutUb, l0c, dcParams, enParams);
            /* vllm-ascend 310P: PIPE_ALL after L0C->UB DataCopy (empirical
             * rule, restored 2026-08-28 — the first PpMatmul-rework cut ran
             * V-order-only here and hit INTERMITTENT aicore exceptions on
             * multi-chunk multi-block shapes, e.g. M=64 K=512 N=1024: the
             * VDEQ16 copy's completion visibility to later pipe ops is not
             * reliably V-ordered; the full drain also re-covers the UB-slot
             * reuse [copy(c+1) vs Cast(c)] and the L0C edge). The prefetch
             * DMA(c+1) was issued at this chunk's TOP, so it still overlaps
             * Mmad(c)+copy(c) — the main win; only Cast/Add serialize after
             * the drain. */
            PipeBarrier<PIPE_ALL>();

            /* fp16 → fp32 (VDEQ16 semantics kept: one fp16 rounding per
             * chunk, exact fp32 adds). Chunk 0 initializes the accumulator;
             * later chunks Add ping-pong (RULE 30: dst != src). */
            if (chunkIdx == 0) {
                Cast(deqAccF32A_, mmOutUb, RoundMode::CAST_NONE, accCount);
            } else {
                Cast(deqValsF32_, mmOutUb, RoundMode::CAST_NONE, accCount);
            }
            PipeBarrier<PIPE_V>();
            if (chunkIdx > 0) {
                LocalTensor<float> accDstF = (chunkIdx & 1U) ? deqAccF32B_ : deqAccF32A_;
                LocalTensor<float> accSrcF = (chunkIdx & 1U) ? deqAccF32A_ : deqAccF32B_;
                Add(accDstF, accSrcF, deqValsF32_, accCount);
                PipeBarrier<PIPE_V>();
            }
            vecInQueue_.FreeTensor(mmOutUb);

            /* L0C free for the next Mmad: the copy read L0C and this Cast
             * (V order, after the copy) is done — arm for chunk c+1. */
            SetFlag<HardEvent::V_M>(EVENT_ID0);

            kChunkOff += curK;
            kRemaining -= curK;
            chunkIdx++;
        }

        /* Tail drain pool (PpMatmul L447-456): re-collect the final
         * unconsumed arms — the last chunk's MTE1_MTE2 (its slot's LoadData
         * armed but no next DMA into that slot... and the second-to-last
         * chunk's too: the last DMA issued was chunk n-1's, so the Sets
         * from chunks n-2 AND n-1 both lack consumers), and the last
         * chunk's V_M (no next Mmad). Arms == waits across the kernel. */
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::V_M>(EVENT_ID0);
        PipeBarrier<PIPE_ALL>();

        /* Combine MSD high/low rows in fp32 before crossing the GM workspace
         * (K_G Round-7 clone): hi*16 + lo in fp32, compact [nFrac][logicalM]
         * [16] geometry. The compact fp32 geometry has exactly the same byte
         * size as the old full fp16 geometry:
         *   (baseM/2)*N*sizeof(float) == baseM*N*sizeof(half).
         * Therefore workspace tiling and slot offsets stay unchanged. */
        {
            LocalTensor<float> finalAcc = ((chunkIdx - 1) & 1U) ? deqAccF32B_ : deqAccF32A_;
            const uint32_t logicalM = baseM_ / 2;
            const uint32_t nFracCnt = curSingleN / 16;
            for (uint32_t nf = 0; nf < nFracCnt; ++nf) {
                for (uint32_t r = 0; r < logicalM; ++r) {
                    const uint32_t src = nf * baseM_ * 16 + 2 * r * 16;
                    const uint32_t dst = nf * logicalM * 16 + r * 16;
                    Muls(deqValsF32_[dst], finalAcc[src], 16.0f, 16);
                }
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t nf = 0; nf < nFracCnt; ++nf) {
                for (uint32_t r = 0; r < logicalM; ++r) {
                    const uint32_t src = nf * baseM_ * 16 + 2 * r * 16;
                    const uint32_t dst = nf * logicalM * 16 + r * 16;
                    Add(deqProdF32_[dst], deqValsF32_[dst], finalAcc[src + 16], 16);
                }
            }
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            DataCopyCustom(mmOutF32Global_[workSpaceOffset / 2], deqProdF32_, logicalM * curSingleN);
        }

    } else {
        /* ═══ K_G: loop over K-groups, per-group Mmad + VDEQ16, accumulate ═══
         * V3 pipeline rework (numerical stream and I4ZN layout unchanged):
         *  - L1 staging (x1/x2) and the VDEQ16 scale are DOUBLE-SLOTTED;
         *    group g+1's GM->L1 / GM->UB MTE2 copies are issued right after
         *    group g's LoadData retires, so they overlap group g's Mmad +
         *    VDEQ16 + fp16 Add. The post-Mmad guard is the M_V event (same
         *    idiom as the K_C tail sync), NOT a PIPE_ALL barrier, so the
         *    in-flight prefetch of the alternate slot is not drained mid-loop.
         *  - cross-group fp16 accumulation stays in UB (two alternating
         *    regions carved out of tmpBuff_, which VectorCompute re-derives
         *    and rewrites after MMCompute returns). The old per-group GM
         *    round-trip (write mmOut -> read back -> Add -> write, 2 *
         *    baseM*curSingleN*2B per group) collapses to ONE final UB->GM
         *    write. The add order (out0 + out1 + ...) is identical to the old
         *    stream, so the fp16 result is bit-equal.
         *  - the per-iteration loop-top PIPE_ALL barrier keeps the original
         *    single-buffer guards: previous Mmad retired (L0A/L0B free for
         *    LoadData) and previous VDEQ16 done reading L0C (dbL0C=1) before
         *    this iteration's Mmad overwrites it.
         * Hazard note: the prefetch writes L1 slot^1 while LoadData reads
         * slot; slot^1 was last read by loopK-1's LoadData, which retired
         * before loopK-1's Mmad (MTE1_M wait) — long before this issue point. */
        uint32_t kTileBytesInt8 = groupSize_ / INT4_SIZE;
        uint32_t kFracCount = ops::CeilDiv(kTileBytesInt8, 32U);
        uint16_t srcStride = static_cast<uint16_t>(kSize_ / INT4_SIZE / 32U - 1);

        GlobalTensor<int8_t> x1GmInt8;
        x1GmInt8.SetGlobalBuffer(const_cast<__gm__ int8_t*>(
            reinterpret_cast<const __gm__ int8_t*>(x1Global_.GetPhyAddr())));
        LocalTensor<int8_t> x1L1Raw = x1L1Buf_.Get<int8_t>();
        GlobalTensor<int8_t> x2GmInt8;
        if constexpr (weightNz) {
            x2GmInt8.SetGlobalBuffer(const_cast<__gm__ int8_t*>(
                reinterpret_cast<const __gm__ int8_t*>(x2Global_.GetPhyAddr())));
        } else {
            x2GmInt8.SetGlobalBuffer(const_cast<__gm__ int8_t*>(
                reinterpret_cast<const __gm__ int8_t*>(x2ZnGlobal_.GetPhyAddr())));
        }
        LocalTensor<int8_t> x2L1Raw = x2L1Buf_.Get<int8_t>();

        uint32_t totalNG = nSize_ / 16;
        uint32_t ngStart = nIdx * (baseN_ / 16);
        uint32_t ngCount = curSingleN / 16;
        uint32_t kfCount = groupSize_ / 64;
        uint16_t blockCount = static_cast<uint16_t>(ngCount * 16);
        uint64_t x2GmBase = x2Offset + static_cast<uint64_t>(ngStart) * 512U;
        /* L1 slot byte strides (== the per-slot sizes reserved in
         * InitUbBuffer; tail blocks just use fewer rows inside the slot). */
        uint32_t x1SlotBytes = kFracCount * baseM_ * 32U;
        uint32_t x2SlotBytes = kfCount * ngCount * 16U * 32U;
        /* fp16 accumulator regions in tmpBuff_ (max 16*512 half = 16KB each;
         * tmpBuff_ is 128KB and VectorCompute re-derives + rewrites its
         * buffer1_..4_ views after MMCompute returns, so no cross-use).
         * SUPERSEDED 2026-08-21: K_G now dequantizes manually in fp32 and
         * accumulates in fp32 (deqAccF32A_/B_, carved in InitUbBuffer) —
         * kept accCount only as the per-group element count. */
        uint32_t accCount = baseM_ * curSingleN;

        /* prologue: group 0 -> L1 slot 0 (+ group-0 scale -> UB slot 0). */
        {
            /* x1Offset is in int4b_t NIBBLES (mIdx*baseM*kSize_); the x1GmInt8
             * view below is BYTES — convert (the group offset kOffNext already
             * divides by INT4_SIZE; the mIdx part must too). Using the nibble
             * count as a byte count read at 2x the row offset: every mIdx>=1
             * block computed garbage (golden-verified: y rows of mIdx>=1 bands
             * mean_rel~1.0 while mIdx=0 stayed ~2e-3), and large mIdx read
             * past the in-place preprocessed [2M][K/2B] buffer — an
             * allocation-layout-dependent unmapped-page MTE2 fault that hung
             * the kernel (aicore timeout; ATK M=211 K512 N1024). */
            uint64_t gmBaseByte = x1Offset / INT4_SIZE;
            if (curSingleM == baseM_) {
                for (uint32_t j = 0; j < kFracCount; j++) {
                    DataCopy(x1L1Raw[j * baseM_ * 32U],
                             x1GmInt8[gmBaseByte + j * 32U],
                             DataCopyParams{static_cast<uint16_t>(curSingleM), 1,
                                            srcStride, 0});
                }
            } else {
                /* Tail block: per-row copies (blockCount=1, device-verified
                 * via M=1). The strided form with blockCount in [3,15] loads
                 * wrong row data on 310P (2026-08-20: every >=2-token tail
                 * band garbage/inf while 1-token m=2 and full m=16 tails are
                 * correct); only {1,2,16} were ever verified. Rows
                 * [curSingleM,16) stay stale in L1 — garbage L0C rows that
                 * VectorCompute never reads (rows >= 2*curVecBaseM). */
                for (uint32_t j = 0; j < kFracCount; j++) {
                    for (uint32_t r = 0; r < curSingleM; ++r) {
                        DataCopy(x1L1Raw[j * baseM_ * 32U + r * 32U],
                                 x1GmInt8[gmBaseByte + j * 32U +
                                          static_cast<uint64_t>(r) * (kSize_ / INT4_SIZE)],
                                 DataCopyParams{1, 1, 0, 0});
                    }
                }
            }
            for (uint32_t kf = 0; kf < kfCount; kf++) {
                DataCopy(x2L1Raw[kf * ngCount * 16 * 32U],
                         x2GmInt8[x2GmBase + kf * totalNG * 512U],
                         DataCopyParams{blockCount, 1, 0, 0});
            }
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            /* group-0 fp32 scale row -> slot 0 (decoded once per kernel by
             * ScaleDecodePre; supersedes the u64 VDEQ16 scale load). */
            DataCopyExtParams scParams{1, static_cast<uint32_t>(curSingleN * sizeof(float)), 0, 0, 0};
            DataCopyPadCustom(deqScaleRowF32_,
                              x2ScaleF32Global_[static_cast<uint64_t>(nIdx) * baseN_],
                              scParams, DataCopyPadExtParams<float>{});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        }

        for (uint32_t loopK = 0; loopK < groupNum_; loopK++) {
            uint32_t slot = loopK & 1U;
            if (loopK > 0) {
                /* drain: prev Mmad (L0A/L0B free), prev VDEQ16 (L0C free),
                 * prev Add, and THIS group's MTE2 prefetch (slot data ready). */
                PipeBarrier<PIPE_ALL>();
            }
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

            /* LoadData2D: L1 slot -> L0A / L0B (MTE1). */
            LocalTensor<int4b_t> x1L1 =
                x1L1Raw[slot * x1SlotBytes].ReinterpretCast<int4b_t>();
            LoadData2DParams x1Ldp{};
            x1Ldp.repeatTimes = static_cast<uint8_t>(kFracCount);
            x1Ldp.srcStride = 1;
            LoadData(l0a, x1L1, x1Ldp);
            LocalTensor<int4b_t> x2L1 =
                x2L1Raw[slot * x2SlotBytes].ReinterpretCast<int4b_t>();
            uint32_t x2Fractals = ops::CeilDiv(
                curSingleN * groupSize_ / INT4_SIZE, 512U);
            LoadData2DParams x2Ldp{};
            x2Ldp.repeatTimes = static_cast<uint8_t>(x2Fractals);
            x2Ldp.srcStride = 1;
            LoadData(l0b, x2L1, x2Ldp);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);  // L0A/L0B loaded

            /* prefetch group loopK+1 into the alternate slots (issued now so
             * it overlaps this group's Mmad + VDEQ16 + Add). */
            if (loopK + 1 < groupNum_) {
                uint32_t s2 = slot ^ 1U;
                uint64_t kOffNext = static_cast<uint64_t>(loopK + 1) * groupSize_;
                uint64_t gmBaseByte = x1Offset / INT4_SIZE + kOffNext / INT4_SIZE;
                if (curSingleM == baseM_) {
                    for (uint32_t j = 0; j < kFracCount; j++) {
                        DataCopy(x1L1Raw[s2 * x1SlotBytes + j * baseM_ * 32U],
                                 x1GmInt8[gmBaseByte + j * 32U],
                                 DataCopyParams{static_cast<uint16_t>(curSingleM), 1,
                                                srcStride, 0});
                    }
                } else {
                    /* Tail block: per-row copies — see the prologue comment. */
                    for (uint32_t j = 0; j < kFracCount; j++) {
                        for (uint32_t r = 0; r < curSingleM; ++r) {
                            DataCopy(x1L1Raw[s2 * x1SlotBytes + j * baseM_ * 32U + r * 32U],
                                     x1GmInt8[gmBaseByte + j * 32U +
                                              static_cast<uint64_t>(r) * (kSize_ / INT4_SIZE)],
                                     DataCopyParams{1, 1, 0, 0});
                        }
                    }
                }
                uint32_t kfStart = static_cast<uint32_t>(kOffNext / 64U);
                uint64_t wGmOffset = x2GmBase +
                    static_cast<uint64_t>(kfStart) * totalNG * 512U;
                for (uint32_t kf = 0; kf < kfCount; kf++) {
                    DataCopy(x2L1Raw[s2 * x2SlotBytes + kf * ngCount * 16 * 32U],
                             x2GmInt8[wGmOffset + kf * totalNG * 512U],
                             DataCopyParams{blockCount, 1, 0, 0});
                }
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                /* next group's fp32 scale row -> alternate slot. */
                DataCopyExtParams scParams{1, static_cast<uint32_t>(curSingleN * sizeof(float)), 0, 0, 0};
                DataCopyPadCustom(deqScaleRowF32_[s2 * baseN_],
                                  x2ScaleF32Global_[static_cast<uint64_t>(loopK + 1) * nSize_ +
                                                    static_cast<uint64_t>(nIdx) * baseN_],
                                  scParams, DataCopyPadExtParams<float>{});
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            }

            /* Per-group fresh L0C: the group's K-fractals accumulate inside
             * this single k=groupSize_ Mmad; VDEQ16 applies THIS group's
             * scale, cross-group accumulation happens in fp16 (A2/A3 library
             * semantics: L0C accumulation only within a group).
             * m is ALWAYS baseM_ (16) — see the K_C Mmad comment above:
             * partial-fractal m in [4,14] corrupts L0C on 310P (scattered
             * sub-fractal garbage); stale-L1 garbage rows are never read by
             * VectorCompute (rows >= 2*curVecBaseM). */
            Mmad(l0c, l0a, l0b, MmadParams(baseM_, curSingleN, groupSize_, 0, false, true));
            /* Mmad done: L0C valid for VDEQ16. M_V event (NOT PIPE_ALL — a
             * full barrier here would also drain the in-flight MTE2 prefetch
             * and kill the overlap); same idiom as the K_C tail sync. */
            SetFlag<HardEvent::M_V>(EVENT_ID0);
            WaitFlag<HardEvent::M_V>(EVENT_ID0);

            /* this group's fp32 scale row was prefetched one group ahead */
            LocalTensor<float> scaleRow = deqScaleRowF32_[slot * baseN_];
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            PipeBarrier<PIPE_V>();

            /* ── manual dequant + FP32 accumulate (2026-08-21 precision fix) ──
             * VDEQ16 (fp16(int32 x trunc-scale) + fp16 group accumulate) was
             * bit-exact-modelled and shown to fail ATK's double-benchmark
             * ratio on cancellation-heavy shapes (case 4/5/6/13 ratio 2.2-7.8
             * vs <=2.0) and emit ±inf where the ATK golden clamps to ±65504
             * (case 8/15, true values beyond fp16). New numerics (matches the
             * ATK fp32 benchmark up to the trans_quant_param scale-truncation,
             * ratio ~0.3x of the ATK CPU golden's own error):
             *   L0C int32 -> UB -> Cast fp32 -> x (fp32 scale row) -> FP32 acc
             * and the final result is clamped to yType bounds before the
             * fp16 cast (ATK clamps golden/benchmark the same way). */
            LocalTensor<int32_t> mmI32 = vecInQueue_.AllocTensor<int32_t>();
            /* plain CO1->UB int32 copy. Params are the MATRIX FRACTAL GRID
             * (verified arch20 form, quant_batch_matmul_v3_pertoken_arch20.h
             * L392: nBurst = N-fractal count, lenBurst = M-fractal count) and
             * the enhanced params MUST carry BLOCK_MODE_MATRIX explicitly —
             * the default-constructed blockMode (NORMAL) misinterprets the
             * matrix data (verified broken: identity-scale probe returned
             * garbage, zero-scale probe returned clean zeros). */
            DataCopyParams i32Params;
            i32Params.blockCount = static_cast<uint16_t>(curSingleN / 16);
            i32Params.blockLen   = static_cast<uint16_t>(baseM_ / 16);
            i32Params.srcStride  = 0;
            i32Params.dstStride  = 0;
            DataCopyEnhancedParams i32En(BlockMode::BLOCK_MODE_MATRIX, DeqScale::DEQ_NONE,
                                         0, 0, false, pad_t::PAD_NONE, 0);
            DataCopy(mmI32, l0c, i32Params, i32En);
            /* vllm-ascend 310P: PIPE_ALL after L0C->UB DataCopy before DeQue. */
            PipeBarrier<PIPE_ALL>();
            vecInQueue_.EnQue(mmI32);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            mmI32 = vecInQueue_.DeQue<int32_t>();

            /* int32 -> fp32 (exact: |sums| < 2^24) */
            Cast(deqValsF32_, mmI32, RoundMode::CAST_NONE, accCount);
#if QBMM_V200_DBG2
            if (mIdx == 1 && nIdx == 0) {
                PipeBarrier<PIPE_ALL>();
                int32_t i0 = mmI32.GetValue(0); int32_t i1 = mmI32.GetValue(1);
                int32_t i16 = mmI32.GetValue(16); int32_t i256 = mmI32.GetValue(256);
                float s0, s1;
                int32_t sb0 = deqScaleRowF32_.ReinterpretCast<int32_t>().GetValue(0);
                int32_t sb1 = deqScaleRowF32_.ReinterpretCast<int32_t>().GetValue(1);
                s0 = *reinterpret_cast<const float *>(&sb0); s1 = *reinterpret_cast<const float *>(&sb1);
                float v0 = deqValsF32_.GetValue(0);
                AscendC::PRINTF("DBG2 c2 m1: lk=%u i32[0,1,16,256]=%d %d %d %d scale0=%f scale1=%f vals0=%f\n",
                    loopK, i0, i1, i16, i256, s0, s1, v0);
                PipeBarrier<PIPE_ALL>();
            }
#endif
            vecInQueue_.FreeTensor(mmI32);
            PipeBarrier<PIPE_V>();

            /* x scale row. The copied values are NZ FRACTAL-MAJOR
             * ([nf][16 rows][16 cols], NOT row-major) — within fractal nf
             * every row's 16 elements consume scale[nf*16 .. +16). Broadcast
             * per N-fractal (verified arch20 mul_v form: mask 16, repeat =
             * row count, src1RepStride = 0), then FP32 ping-pong accumulate
             * (layout-agnostic full-count Add; RULE 30: dst != src). */
            uint32_t nFracCnt = curSingleN / 16;
            BinaryRepeatParams mulParam(1, 1, 1, 2, 2, 0);   /* 16-elem rows: repStride 2 (8-elem units) */
            LocalTensor<float> accDstF = (loopK & 1U) ? deqAccF32B_ : deqAccF32A_;
            LocalTensor<float> accSrcF = (loopK & 1U) ? deqAccF32A_ : deqAccF32B_;
            for (uint32_t i = 0; i < nFracCnt; ++i) {
                uint32_t base = i * baseM_ * 16;
                if (loopK == 0) {
                    Mul(deqAccF32A_[base], deqValsF32_[base], scaleRow[i * 16],
                        16, baseM_, mulParam);
                } else {
                    Mul(deqProdF32_[base], deqValsF32_[base], scaleRow[i * 16],
                        16, baseM_, mulParam);
                }
            }
            PipeBarrier<PIPE_V>();
            if (loopK > 0) {
                Add(accDstF, accSrcF, deqProdF32_, accCount);
                PipeBarrier<PIPE_V>();
            }
        }

        /* Combine MSD high/low rows in fp32 before crossing the GM workspace.
         * The old path independently cast both rows to fp16, so low-row
         * rounding was amplified by the later high*16+low reconstruction
         * (ATK case 5 worst point: 300.300781 -> 300.25).
         *
         * The compact fp32 geometry has exactly the same byte size as the old
         * full fp16 geometry:
         *   (baseM/2)*N*sizeof(float) == baseM*N*sizeof(half).
         * Therefore workspace tiling and slot offsets stay unchanged. */
        {
            LocalTensor<float> finalAcc = ((groupNum_ - 1) & 1U) ? deqAccF32B_ : deqAccF32A_;
#if QBMM_V200_DBG2
            if (mIdx == 1 && nIdx == 0) {
                PipeBarrier<PIPE_ALL>();
                AscendC::PRINTF("DBG2 c2 m%u final: acc0=%f acc1=%f accB0=%f wsOff=%llu\n", mIdx,
                    deqAccF32A_.GetValue(0), deqAccF32B_.GetValue(0), deqAccF32B_.GetValue(1),
                    (unsigned long long)workSpaceOffset);
                PipeBarrier<PIPE_ALL>();
            }
#endif
            const uint32_t logicalM = baseM_ / 2;
            const uint32_t nFracCnt = curSingleN / 16;
            for (uint32_t nf = 0; nf < nFracCnt; ++nf) {
                for (uint32_t r = 0; r < logicalM; ++r) {
                    const uint32_t src = nf * baseM_ * 16 + 2 * r * 16;
                    const uint32_t dst = nf * logicalM * 16 + r * 16;
                    Muls(deqValsF32_[dst], finalAcc[src], 16.0f, 16);
                }
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t nf = 0; nf < nFracCnt; ++nf) {
                for (uint32_t r = 0; r < logicalM; ++r) {
                    const uint32_t src = nf * baseM_ * 16 + 2 * r * 16;
                    const uint32_t dst = nf * logicalM * 16 + r * 16;
                    Add(deqProdF32_[dst], deqValsF32_[dst], finalAcc[src + 16], 16);
                }
            }
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            DataCopyCustom(mmOutF32Global_[workSpaceOffset / 2], deqProdF32_, logicalM * curSingleN);
        }
        /* NOTE: do NOT SetFlag M_MTE1/V_M here to pre-arm the MMCompute-entry
         * guards — device-verified (G2, 2026-08-18): flags left armed at kernel
         * exit poison the next launch's event state and the second invocation
         * hangs with aicore timeout (507014 / retCode=0x25). Multi-block
         * shapes keep the baseline behavior instead (entry waits fire from
         * each core's 2nd block on; the guards' set/wait pairing balances per
         * iteration, verified by the M<=32 multi-block shapes). */
        // if (coreIdx_ == 0) {
        //     DumpTensor(l0c, 100, 256);
        // }
    }
    cubeCount_++;
}

/* ════════════════════════════════════════════════════════════════
 *  VectorCompute / ComputeDequant / DataCopyYOffset /
 *  DataCopyX1ScaleAndBrcb — shared compact-fp32 V-pipe post-processing
 *  (K_G and K_C both consume the [nFrac][logicalM][16] fp32 workspace)
 * ════════════════════════════════════════════════════════════════ */
template <typename xType, typename wType, typename scaleType, typename yType,
          QuantType quantType, bool bTrans, bool weightNz>
__aicore__ inline void
QuantBatchMatmulV4MsdV200<xType, wType, scaleType, yType, quantType, bTrans, weightNz>::VectorCompute(
    uint32_t mIdx, uint32_t nIdx, uint64_t workSpaceOffset)
{
    uint32_t curCubeSingleN = baseN_;
    if (nIdx == blockDimN_ - 1) { curCubeSingleN = nSize_ - nIdx * baseN_; }
    uint32_t curCubeSingleM = baseM_ / 2;
    uint64_t outOffset = static_cast<uint64_t>(mIdx) * curCubeSingleM * tilingData_->nSize
                       + static_cast<uint64_t>(nIdx) * baseN_;
    if (mIdx == blockDimM_ - 1) { curCubeSingleM = mSize_ - mIdx * curCubeSingleM; }
#ifdef QBMM_V200_DEBUG
    {
        AscendC::PRINTF("V200:blk=%u nSize=%u mSize=%u baseN=%u baseM=%u bdN=%u bdM=%u "
            "coreNum=%u outOffset=%llu workSpaceOffset=%llu\n",
            GetBlockIdx(), nSize_, mSize_, baseN_, baseM_, blockDimN_, blockDimM_, tilingData_->coreNum,
            static_cast<unsigned long long>(outOffset), static_cast<unsigned long long>(workSpaceOffset));
    }
#endif
    uint32_t vecBaseM = tilingData_->ubCalSize / baseN_;
    vecBaseM = vecBaseM < curCubeSingleM ? vecBaseM : curCubeSingleM;
    /* Multi-token tail blocks (curCubeSingleM in [2, baseM_/2)): process ONE
     * token per offsetM iteration — the curVecBaseM==1 path is the only
     * verified multi-row-free form (2026-08-20: >=2-token tails produced
     * garbage/inf with the batched path; 1-token tails and full 8-token
     * blocks are correct). Full blocks keep the verified batched path. */
    if (curCubeSingleM > 1 && curCubeSingleM < baseM_ / 2) { vecBaseM = 1; }
        uint32_t curVecBaseN = baseN_;
        uint64_t yOffset = nIdx * baseN_;
        uint32_t taskRation = GetTaskRation();

        for (uint32_t offsetN = 0; offsetN < curCubeSingleN; offsetN += baseN_) {
            if (offsetN + baseN_ >= curCubeSingleN) { curVecBaseN = curCubeSingleN - offsetN; }
            uint32_t alignBaseN = ops::CeilDiv(curVecBaseN, uint32_t(16)) * 16;
            /* Quant-mode-dependent post-processing source (2026-08-29):
             * K_G (asymmetric): load the external yOffset row — the legacy
             * contract, added in ComputeDequant.
             * K_C (per-channel, symmetric): NO external offset — the kernel
             * internally computes the nibble-split compensation
             * 8*colSum[n]*s2_trunc[n] (ComputeColSumCompNd, ND x2 only) so
             * that out = (x1@x2)*x2Scale*x1Scale exactly, matching the 310P
             * A8W8 PpMatmul discipline. */
            if constexpr (quantType == QuantType::K_G) {
                DataCopyYOffset(curVecBaseN, alignBaseN, yOffset + offsetN);
            } else {
                if constexpr (!weightNz) {
                    ComputeColSumCompNd(curVecBaseN, alignBaseN, yOffset + offsetN);
                } else {
                    /* weightNz K_C: legacy path — the host pre-arranged x2;
                     * compensation would need fractal-addressed colSum. Not
                     * wired yet: fall back to a zero compensation (the caller
                     * keeps the old external-yOffset semantics). */
                    LocalTensor<float> compUb = compBuf_.Get<float>();
                    Duplicate(compUb, 0.0f, alignBaseN);
                    PipeBarrier<PIPE_V>();
                }
            }
            uint32_t curVecBaseM = vecBaseM;
            for (uint32_t offsetM = 0; offsetM < curCubeSingleM; offsetM += vecBaseM) {
            vecCount_++;
            if (taskRation != 0 && vecCount_ % taskRation != subBlockIdx_) { continue; }
            if (offsetM + vecBaseM >= curCubeSingleM) { curVecBaseM = curCubeSingleM - offsetM; }
            uint32_t nFrac = curVecBaseN / 16;
            /* compact fp32 workspace readback (K_G Round-7 geometry; K_C
             * routed through the same path since the 2026-08-27 refactor —
             * both cube paths write the [nFrac][logicalM][16] fp32 layout). */
            LocalTensor<float> mmOutLocal = vecInQueue_.AllocTensor<float>();
            const uint32_t logicalM = baseM_ / 2;
            const uint64_t blockBase = workSpaceOffset / 2;
            const uint32_t firstNFrac = offsetN / 16;
            for (uint32_t r = 0; r < curVecBaseM; ++r) {
                for (uint32_t nf = 0; nf < nFrac; ++nf) {
                    const uint64_t src = blockBase
                        + static_cast<uint64_t>(firstNFrac + nf) * logicalM * 16
                        + (offsetM + r) * 16;
                    DataCopyPadCustom(mmOutLocal[r * alignBaseN + nf * 16], mmOutF32Global_[src],
                                      DataCopyExtParams{1, static_cast<uint32_t>(16 * sizeof(float)), 0, 0, 0},
                                      DataCopyPadExtParams<float>{});
                }
            }
            vecInQueue_.EnQue(mmOutLocal);
            ComputeDequant(mIdx, curVecBaseM, alignBaseN, curVecBaseN, offsetM);
            LocalTensor<yType> yLocal = vecOutQueue_.DeQue<yType>();
            /* UB→GM 2D: per-row DataCopyCustom with alignBaseN src stride,
             * nSize_ dst stride. */
            for (uint32_t r = 0; r < curVecBaseM; ++r) {
                DataCopyCustom(yGlobal_[outOffset + (offsetM + r) * nSize_ + offsetN],
                               yLocal[r * alignBaseN], curVecBaseN);
            }
#ifdef QBMM_V200_DEBUG
            /* P8b: core1 y writeback target in GM (desc=35). Expect -2176. */
            if (GetBlockIdx() == 1 && vecCount_ == 1) {
                AscendC::PipeBarrier<PIPE_ALL>();
                DumpTensor(yGlobal_[outOffset + offsetN], 35, 8);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            /* P8c: core0 y[0] (desc=36) to locate y GM base addr; compare with
             * host npu_out.npu().data_ptr(). */
            if (GetBlockIdx() == 0 && vecCount_ == 1) {
                AscendC::PipeBarrier<PIPE_ALL>();
                DumpTensor(yGlobal_[0], 36, 8);
                DumpTensor(yGlobal_[128], 37, 8);   /* core0 是否写 y[128] (期望 -2176) */
                DumpTensor(yGlobal_[256], 38, 8);   /* core0 是否写 y[256] (边界) */
                AscendC::PipeBarrier<PIPE_ALL>();
            }
#endif
            vecOutQueue_.FreeTensor(yLocal);
        }
        /* K_G only — K_C never allocates yOffsetInUb_ (no DataCopyYOffset). */
        if constexpr (quantType == QuantType::K_G) {
            yOffsetInQueue_.FreeTensor(yOffsetInUb_);
        }
    }
}

template <typename xType, typename wType, typename scaleType, typename yType,
          QuantType quantType, bool bTrans, bool weightNz>
__aicore__ inline void
QuantBatchMatmulV4MsdV200<xType, wType, scaleType, yType, quantType, bTrans, weightNz>::ComputeDequant(
    uint32_t mIdx, uint32_t curVecBaseM, uint32_t alignBaseN, uint32_t curVecBaseN, uint32_t offsetM)
{
    uint32_t computeSize = curVecBaseM * alignBaseN;
    /* compact fp32 workspace input (K_G and K_C share the path since the
     * 2026-08-27 K_C refactor — both cube sides write the compact fp32
     * layout with the hi*16+lo merge already done). */
    LocalTensor<float> mmOutInUb = vecInQueue_.DeQue<float>();
    if (alignBaseN > curVecBaseN) {
        uint32_t tailLen = alignBaseN - curVecBaseN;
        for (uint32_t r = 0; r < curVecBaseM; ++r) {
            Duplicate(mmOutInUb[r * alignBaseN + curVecBaseN], 0.0f, tailLen);
        }
        PipeBarrier<PIPE_V>();
    }
    /* Materialize the compact fp32 workspace input in buffer3_, then
     * buffer2_ = mmOut + additive term (2026-08-29 symmetric-quant rework):
     * K_G (asymmetric): the external yOffset row (legacy contract).
     * K_C (per-channel, symmetric): the kernel-internal nibble-split
     * compensation 8*colSum*s2_trunc (ComputeColSumCompNd) — with it the
     * cube output (x@w - 8*sum_w)*s2 becomes exactly (x@w)*s2, and the rest
     * of the pipeline is the pure symmetric out = (x1@x2)*x2Scale*x1Scale. */
    Muls(buffer3_, mmOutInUb, 1.0f, computeSize);
    PipeBarrier<PIPE_V>();
    vecInQueue_.FreeTensor(mmOutInUb);
    LocalTensor<float> addSrc;
    if constexpr (quantType == QuantType::K_G) {
        addSrc = yOffsetInUb_;
    } else {
        addSrc = compBuf_.Get<float>();
    }
    uint32_t loop = alignBaseN / 64;
    uint8_t blkStride = static_cast<uint8_t>(alignBaseN * sizeof(float) / 32);
    BinaryRepeatParams param(1, 1, 1, blkStride, blkStride, 0);
    uint64_t mask = 64;
    for (uint32_t i = 0; i < loop; i++) {
        uint32_t offset = i * 64;
        Add(buffer2_[offset], buffer3_[offset], addSrc[offset], mask, curVecBaseM, param);
    }
    PipeBarrier<PIPE_V>();
    uint64_t last = alignBaseN % 64;
    if (last > 0) {
        uint32_t offset = loop * 64;
        Add(buffer2_[offset], buffer3_[offset], addSrc[offset], last, curVecBaseM, param);
    }
    PipeBarrier<PIPE_V>();
    DataCopyX1ScaleAndBrcb(mIdx, curVecBaseM, alignBaseN, offsetM);
    Mul(buffer4_, buffer2_, buffer3_, computeSize);
    PipeBarrier<PIPE_V>();
    /* Clamp the FINAL y to yType bounds before the fp16 cast (2026-08-21
     * precision fix): ATK clamps golden & benchmark via torch.clamp(finfo);
     * without this the kernel emits ±inf where the true value exceeds fp16
     * range after the hi*16 amplification (ATK case 8/15: true values
     * 70k-81k, golden = ±65504, kernel was ±inf). buffer2_ is free here
     * (RULE 30: dst != src scratch). */
    if constexpr (IsSameType<yType, half>::value) {
        Maxs(buffer2_, buffer4_, -65504.0f, computeSize);
        PipeBarrier<PIPE_V>();
        Mins(buffer4_, buffer2_, 65504.0f, computeSize);
        PipeBarrier<PIPE_V>();
    }
#ifdef QBMM_V200_DEBUG
    if (GetBlockIdx() == 0 && vecCount_ == 1) {
        AscendC::PipeBarrier<PIPE_ALL>();
        DumpTensor(buffer3_, 19, 8);    /* BroadCast 后 x1Scale (期望 1.0) */
        DumpTensor(buffer4_, 20, 16);   /* ×x1Scale 后 (期望 -2176) */
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    if (GetBlockIdx() == 1 && vecCount_ == 1) {
        AscendC::PipeBarrier<PIPE_ALL>();
        DumpTensor(buffer3_, 33, 16);   /* core 1 Add 合并后 (期望 -2176) */
        AscendC::PipeBarrier<PIPE_ALL>();
    }
#endif
    LocalTensor<yType> yLocalInUb = vecOutQueue_.AllocTensor<yType>();
    /* 310P Cast matrix (api-docs/vector/cast.md Table 5): float→half supports
     * only CAST_NONE / CAST_ODD. CAST_RINT (910B reference) silently produces
     * garbage on 310P. CAST_NONE ≡ CAST_RINT when no precision loss, and
     * -2176.0 is exactly representable in fp16, so output is exact. */
    Cast(yLocalInUb, buffer4_, RoundMode::CAST_NONE, computeSize);
    PipeBarrier<PIPE_V>();
#ifdef QBMM_V200_DEBUG
    /* P7b: yLocalInUb right after Cast (desc=21 core0, desc=34 core1).
     * If -2176 here but 0 in yGlobal → writeback path broken. */
    if (GetBlockIdx() == 0 && vecCount_ == 1) {
        AscendC::PipeBarrier<PIPE_ALL>();
        DumpTensor(yLocalInUb, 21, 16);
        DumpTensor(yLocalInUb[128], 40, 8);   /* Cast 后 yLocal[128] (期望 -2176) */
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    if (GetBlockIdx() == 1 && vecCount_ == 1) {
        AscendC::PipeBarrier<PIPE_ALL>();
        DumpTensor(yLocalInUb, 34, 16);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
#endif
    vecOutQueue_.EnQue(yLocalInUb);
}

template <typename xType, typename wType, typename scaleType, typename yType,
          QuantType quantType, bool bTrans, bool weightNz>
__aicore__ inline void
QuantBatchMatmulV4MsdV200<xType, wType, scaleType, yType, quantType, bTrans, weightNz>::DataCopyYOffset(
    uint32_t curBaseN, uint32_t alignBaseN, uint64_t yOffset)
{
    DataCopyExtParams yOffsetParams{1, static_cast<uint32_t>(curBaseN * sizeof(float)), 0, 0, 0};
    LocalTensor<float> yOffsetLocal = yOffsetInQueue_.AllocTensor<float>();
    DataCopyPadCustom(yOffsetLocal, yOffsetGlobal_[yOffset], yOffsetParams, DataCopyPadExtParams<float>{});
    yOffsetInQueue_.EnQue(yOffsetLocal);
    yOffsetInUb_ = yOffsetInQueue_.DeQue<float>();
}

/* ── K_C symmetric-quant compensation (2026-08-29), scalar implementation ──
 * MsdPre's nibble split (hi = x>>4, lo = (x&0xF)-8) yields 16*hi + lo = x-8,
 * so the cube output after the hi*16+lo merge is (x@w - 8*sum_k w)*s2. This
 * routine builds the additive correction comp[n] = 8*colSum[n]*s2_trunc[n]
 * (ND x2 view: [K, N/8] int32 words, byte(k,j) = lo:W[k,2j], hi:W[k,2j+1];
 * s2_trunc = low 32 bits of the u64 trans_quant_param encoding = the exact
 * fp32 VDEQ16 consumes — both read through the GM int32-scalar primitive
 * verified on this device, w4trans §8.3). The result lands in compBuf_ and
 * feeds the ComputeDequant Add, making the end-to-end pipeline the pure
 * symmetric out = (x1@x2)*x2Scale*x1Scale. */
template <typename xType, typename wType, typename scaleType, typename yType,
          QuantType quantType, bool bTrans, bool weightNz>
__aicore__ inline void
QuantBatchMatmulV4MsdV200<xType, wType, scaleType, yType, quantType, bTrans, weightNz>::ComputeColSumCompNd(
    uint32_t curVecBaseN, uint32_t alignBaseN, uint64_t colBase)
{
    LocalTensor<int32_t> colAcc = colAccBuf_.Get<int32_t>();
    for (uint32_t n = 0; n < alignBaseN; ++n) {
        colAcc.SetValue(n, 0);
    }
    AscendC::PipeBarrier<PIPE_V>();
    /* colSum over the full K: iterate the [K, N/8] int32 word view. Column
     * segment [colBase, colBase+curVecBaseN) -> word span [colBase/8,
     * (colBase+curVecBaseN+7)/8) — curVecBaseN is 16-aligned (alignBaseN
     * rounding upstream), so the span is exact whole words. */
    const uint32_t wordsPerRow = nSize_ / 8U;  /* N%64==0 host-validated */
    const uint32_t wordStart = static_cast<uint32_t>(colBase) / 8U;
    const uint32_t wordEnd = static_cast<uint32_t>(colBase + curVecBaseN) / 8U;
    for (uint32_t k = 0; k < kSize_; ++k) {
        const uint64_t rowBase = static_cast<uint64_t>(k) * wordsPerRow + wordStart;
        for (uint32_t w = 0; w < wordEnd - wordStart; ++w) {
            int32_t word = x2I32Global_.GetValue(rowBase + w);
            /* word covers n = 8*(wordStart+w) .. +7: byte b holds
             * (lo, hi) nibbles of columns 8w'+2b and 8w'+2b+1. */
            for (uint32_t b = 0; b < 4U; ++b) {
                int32_t byteV = (word >> (8U * b)) & 0xFF;
                int32_t lo = byteV & 0xF;
                int32_t hi = (byteV >> 4) & 0xF;
                lo = (lo < 8) ? lo : lo - 16;
                hi = (hi < 8) ? hi : hi - 16;
                const uint32_t base = w * 8U + b * 2U;
                colAcc.SetValue(base, colAcc.GetValue(base) + lo);
                colAcc.SetValue(base + 1U, colAcc.GetValue(base + 1U) + hi);
            }
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
    /* comp[n] = 8 * colSum[n] * s2_trunc[n]; s2_trunc via the int32 view of
     * the u64 scale row (element 2n = the fp32 bits VDEQ16 consumes). */
    LocalTensor<float> compUb = compBuf_.Get<float>();
    for (uint32_t n = 0; n < curVecBaseN; ++n) {
        union { int32_t i; float f; } u;
        u.i = x2ScaleI32Global_.GetValue(2U * static_cast<uint64_t>(colBase + n));
        const float s2Trunc = u.f;
        const float c = 8.0f * static_cast<float>(colAcc.GetValue(n)) * s2Trunc;
        compUb.SetValue(n, c);
    }
    for (uint32_t n = curVecBaseN; n < alignBaseN; ++n) {
        compUb.SetValue(n, 0.0f);
    }
    AscendC::PipeBarrier<PIPE_V>();
}

template <typename xType, typename wType, typename scaleType, typename yType,
          QuantType quantType, bool bTrans, bool weightNz>
__aicore__ inline void
QuantBatchMatmulV4MsdV200<xType, wType, scaleType, yType, quantType, bTrans, weightNz>::DataCopyX1ScaleAndBrcb(
    uint32_t mIdx, uint32_t curBaseM, uint32_t alignBaseN, uint32_t offsetM)
{
    uint64_t x1ScaleOffset = mIdx * baseM_ / 2 + offsetM;
    DataCopyExtParams x1ScaleParams{1, static_cast<uint32_t>(curBaseM * sizeof(float)), 0, 0, 0};
    LocalTensor<float> x1ScaleLocal = x1ScaleInQueue_.AllocTensor<float>();
    DataCopyPadCustom(x1ScaleLocal, x1ScaleGlobal_[x1ScaleOffset], x1ScaleParams, DataCopyPadExtParams<float>{});

    x1ScaleInQueue_.EnQue(x1ScaleLocal);

    x1ScaleLocal = x1ScaleInQueue_.DeQue<float>();
    auto scaleTmp = x1ScaleLocal;

    const uint32_t broadCastDst[2] = {curBaseM, alignBaseN};
    const uint32_t broadCastSrc[2] = {curBaseM, 1};
    BroadCast<float, 2, 1>(buffer3_, scaleTmp, broadCastDst, broadCastSrc, buffer5_);
    x1ScaleInQueue_.FreeTensor(x1ScaleLocal);
}

#endif // QUANT_BATCH_MATMUL_V4_MSD_V200_H
