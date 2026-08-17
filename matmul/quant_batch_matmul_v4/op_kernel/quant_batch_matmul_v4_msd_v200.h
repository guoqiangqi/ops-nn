/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd
 * 310P (V200) variant of QuantBatchMatmulV4Msd.
 *
 * Replaces MatmulImpl + SetQuantVector + FixPipe + CrossCoreSetFlag<PIPE_FIX>
 * with low-level Mmad + VDEQ16 Enhanced DataCopy + intra-core SetFlag/WaitFlag,
 * per 310p-porting-skill guidance.
 */
#ifndef QUANT_BATCH_MATMUL_V4_MSD_V200_H
#define QUANT_BATCH_MATMUL_V4_MSD_V200_H

#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#include "quant_batch_matmul_v4_tiling_data.h"

/* QuantType and MsdPre are shared from the original header */
#include "quant_batch_matmul_v4_msd.h"

using namespace AscendC;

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
    __aicore__ inline void DataCopyX1ScaleAndBrcb(uint32_t mIdx, uint32_t curVecBaseM,
                                                   uint32_t alignBaseN, uint32_t offsetM);

private:
    /* ── GM tensors ── */
    GlobalTensor<xType>     x1Global_;
    GlobalTensor<wType>     x2Global_;
    GlobalTensor<half>      mmOutGlobal_;
    GlobalTensor<scaleType> x1ScaleGlobal_;
    GlobalTensor<uint64_t>  x2ScaleGlobal_;
    GlobalTensor<float>     yOffsetGlobal_;
    GlobalTensor<yType>     yGlobal_;

    /* ── UB queues ── */
    TQue<QuePosition::VECIN, 1>  vecInQueue_;
    TQue<QuePosition::VECOUT, 1> vecOutQueue_;
    TQue<QuePosition::VECIN, 1>  x1ScaleInQueue_;
    TQue<QuePosition::VECIN, 1>  yOffsetInQueue_;
    TBuf<TPosition::VECCALC>     tmpBuff_;

    /* ── L1 / L0A / L0B / L0C buffers ── */
    TBuf<TPosition::A1>  x1L1Buf_;
    TBuf<TPosition::B1>  x2L1Buf_;
    TBuf<TPosition::A2>  l0aBuf_;
    TBuf<TPosition::B2>  l0bBuf_;
    TBuf<TPosition::CO1> l0cBuf_;

    /* ── VDEQ16 scale buffer in UB ── */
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
    uint32_t kTileSize_;  // K dimension per Mmad: groupSize_ for K_G, min(kSize_,4064) for K_C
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
    x1ScaleGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ scaleType *>(x1_scale));
    x2ScaleGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(x2_scale));
    yOffsetGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(y_offset));
    yGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ yType *>(y));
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
        kTileSize_ = (kSize_ > 4064) ? 4064 : kSize_;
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
    pipe_->InitBuffer(yOffsetInQueue_,  1, baseN_ * sizeof(scaleType));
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

    /* VDEQ16 scale buffer: baseN_ uint64 values */
    pipe_->InitBuffer(scaleU64Buf_, baseN_ * sizeof(uint64_t));

    /* L1 / L0A / L0B / L0C buffers — fractal-aligned sizes.
     * int4b_t fractal: 16M × 64K per 512B block (same bytes as int8_t 16M × 32K).
     * x1: ceil(baseM/16) M-fractals × ceil(kTileSize*0.5/32) K-fractals × 512B
     * x2: baseN * kTileSize / INT4_SIZE (already fractal-aligned for typical sizes) */
    uint32_t x1MFrac = ops::CeilDiv(baseM_, 16U) * 16U;   // baseM向上取整到16的倍数
    uint32_t x1KFracInt8 = kTileSize_ / INT4_SIZE;
    uint32_t x1KFracCount = ops::CeilDiv(x1KFracInt8, 32U);  // K分形32字节，求个数
    uint32_t x1L1Size = (x1MFrac / 16U) * x1KFracCount * 512U;
    pipe_->InitBuffer(x1L1Buf_, x1L1Size);
    pipe_->InitBuffer(l0aBuf_, x1L1Size);
    uint32_t x2L1Size = baseN_ * kTileSize_ / INT4_SIZE;
    pipe_->InitBuffer(x2L1Buf_, x2L1Size);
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
        /* Per-block workspace slot. Multi-core: coreIdx picks a distinct slot
         * (cubeCount=0 per core when blockDimN<=coreNum). Single-core serial:
         * cubeCount increments -> slot per block. Both modes disjoint. */
        workSpaceOffset_ = mmBaseBlockOffset * (coreIdx_ + cubeCount_ * tilingData_->coreNum);
        // if (cubeCount_ == 0) {
        //     printf("V200:blk=%d loop0 mIdx=%u nIdx=%u parallNum=%u\n", GetBlockIdx(), mIdx, nIdx, tilingData_->parallNum);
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

        curBlock  += tilingData_->coreNum;
    }
}

/* ════════════════════════════════════════════════════════════════
 *  MMCompute — raw Mmad + VDEQ16 + intra-core sync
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
        /* K_G: wait for previous call's last VDEQ16 to finish reading L0C
         * before this call's Mmad overwrites it. dbL0C=1 (single buffer). */
        if constexpr (quantType == QuantType::K_G) {
            WaitFlag<HardEvent::V_M>(EVENT_ID0);
        }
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

    /* ── load x2_scale (uint64) to UB for VDEQ16 ── */
    LocalTensor<uint64_t> scaleU64 = scaleU64Buf_.Get<uint64_t>();
    DataCopyExtParams scaleParams{1, static_cast<uint32_t>(curSingleN * sizeof(uint64_t)), 0, 0, 0};
    DataCopyPadCustom(scaleU64, x2ScaleGlobal_[nIdx * baseN_], scaleParams, DataCopyPadExtParams<uint64_t>{});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    PipeBarrier<PIPE_V>();

    /* ── get L0A / L0B / L0C tensors from TBuf ── */
    LocalTensor<int4b_t> l0a = l0aBuf_.Get<int4b_t>();
    LocalTensor<int4b_t> l0b = l0bBuf_.Get<int4b_t>();
    LocalTensor<int32_t> l0c = l0cBuf_.Get<int32_t>();

    if constexpr (quantType == QuantType::K_C) {
        /* ═══ K_C: K-split loop (310P Mmad K ≤ 4064) ═══ */
        uint32_t kRemaining = kSize_;
        uint32_t kChunkOff  = 0;
        bool initC = true;
        while (kRemaining > 0) {
            uint32_t curK = (kRemaining > kTileSize_) ? kTileSize_ : kRemaining;

            /* Wait for previous Mmad to finish reading L0A before overwriting.
             * Skip first iteration (no prior Mmad). Without this, MTE1 LoadData
             * writes L0A while M pipe is still reading from the previous Mmad. */
            if (!initC) {
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            }

            /* ── x1: GM → L1 direct (per-K-column, srcStride, int8_t via int4b_t addr) ──
             * Must use x1Global_ (int4b_t) address — preprocessed data is only
             * visible through int4b_t view. x1RawGlobal_ (int8_t SetGlobalBuffer
             * on same x1) reads the ORIGINAL int8 data at a different physical
             * location.
             *
             * ReinterpretCast<int8_t> on x1Global_ gives int8_t view of the
             * int4b_t storage, so DataCopy uses int8_t (supported on 310P)
             * while reading from the correct (int4b_t) address.
             *
             * Byte offsets: int4b_t element i → byte i/2 (INT4_SIZE=2).
             * Each K-column = 64 int4b_t = 32 bytes = 1 block.
             * GM row stride = kSize_ int4b_t = kSize_/2 bytes.
             * srcStride = kSize_/64 - 1 (32B units). dstStride = 0. */
            uint32_t kTileBytesInt8 = curK / INT4_SIZE;
            uint32_t kFracCount = ops::CeilDiv(kTileBytesInt8, 32U);
            uint16_t srcStride = static_cast<uint16_t>(kSize_ / INT4_SIZE / 32U - 1);
            uint64_t gmBaseByte = (x1Offset + kChunkOff) / INT4_SIZE;  /* byte offset */

            GlobalTensor<int8_t> x1GmInt8;
            x1GmInt8.SetGlobalBuffer(const_cast<__gm__ int8_t*>(
                reinterpret_cast<const __gm__ int8_t*>(x1Global_.GetPhyAddr())));
            LocalTensor<int8_t> x1L1Raw = x1L1Buf_.Get<int8_t>();
            for (uint32_t j = 0; j < kFracCount; j++) {
                DataCopy(x1L1Raw[j * baseM_ * 32U],
                         x1GmInt8[gmBaseByte + j * 32U],
                         DataCopyParams{static_cast<uint16_t>(curSingleM), 1,
                                        srcStride, 0});
            }
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

            /* LoadData2D: L1 → L0A (int4b_t view of same bytes) */
            LocalTensor<int4b_t> x1L1 = x1L1Buf_.Get<int4b_t>();
            LoadData2DParams x1Ldp{};
            x1Ldp.repeatTimes = static_cast<uint8_t>(kFracCount);
            x1Ldp.srcStride = 1;
            LoadData(l0a, x1L1, x1Ldp);

            /* ── x2: GM(I4ZN) → L1 → L0B ──
             * I4ZN layout: GM = [KF][NG] 512B fractals (KF=K/64, NG=N/16),
             * fractal(kf,ng) at byte (kf*NG+ng)*512, inner [16 N-row][32 k_byte]
             * K-adjacent (lo=W[2k], hi=W[2k+1]). This is exactly L0B's ZN
             * geometry, so L1→L0B is a plain linear LoadData (transpose=0).
             * GM→L1: per-kf row, ngCount*512B contiguous in GM and L1.
             * 310P: blockLen>8 truncated (verified RULE) → blockLen=1,
             * blockCount=连续32B块数. !bTrans/bTrans index identical.
             * ND input: I4ZN lives in the workspace (in-kernel converted);
             * NZ input: x2Global_ already host-arranged. */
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
            uint32_t kfStart = kChunkOff / 64;
            uint32_t kfCount = curK / 64;
            uint16_t blockCount = static_cast<uint16_t>(ngCount * 16);
            uint64_t wGmOffset = x2Offset + (kfStart * totalNG + ngStart) * 512;
            for (uint32_t kf = 0; kf < kfCount; kf++) {
                DataCopy(x2L1Raw[kf * ngCount * 16 * 32U],
                         x2GmInt8[wGmOffset + kf * totalNG * 512],
                         DataCopyParams{blockCount, 1, 0, 0});
            }
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            LocalTensor<int4b_t> x2L1 = x2L1Buf_.Get<int4b_t>();
            uint32_t x2Fractals = ops::CeilDiv(
                curSingleN * curK / INT4_SIZE, 512U);
            LoadData2DParams x2Ldp{};
            x2Ldp.repeatTimes = static_cast<uint8_t>(x2Fractals);
            x2Ldp.srcStride = 1;
            LoadData(l0b, x2L1, x2Ldp);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);  // L0A/L0B loaded

            /* Mmad: int4 × int4 → int32 in L0C, accumulate across K-chunks.
             * MSD tiling always sets isBias=false (line 413 of msd_tiling.cpp).
             * If bias support is needed, first Mmad should use 4-arg form with
             * cmatrixInitVal=false (bias initializes L0C). */
            Mmad(l0c, l0a, l0b, MmadParams(curSingleM, curSingleN, curK, 0, false, initC));

            /* Signal M→MTE1 so next iteration can wait before overwriting L0A */
            SetFlag<HardEvent::M_MTE1>(EVENT_ID0);

            initC = false;
            kChunkOff += curK;
            kRemaining -= curK;
        }

        /* intra-core sync M→V (replaces CrossCoreSetFlag<PIPE_FIX>) */
        SetFlag<HardEvent::M_V>(EVENT_ID0);
        WaitFlag<HardEvent::M_V>(EVENT_ID0);

        /* VDEQ16: L0C int32 × uint64 scale → UB fp16 */
        LocalTensor<half> mmOutUb = vecInQueue_.AllocTensor<half>();
        DataCopyParams dcParams;
        dcParams.blockCount = 1;
        /* VDEQ16 L0C→UB output is full NZ physical [16M][N] layout:
         * baseM_ rows, so blockLen = baseM_*curSingleN*2B / 512B. */
        dcParams.blockLen   = static_cast<uint16_t>(
            ops::CeilDiv(baseM_ * curSingleN * sizeof(half), 512UL));
        if (dcParams.blockLen == 0) { dcParams.blockLen = 1; }
        dcParams.srcStride  = 0;
        dcParams.dstStride  = 0;

        DataCopyEnhancedParams enParams;
        enParams.deqScale     = DeqScale::VDEQ16;
        enParams.deqTensorAddr = reinterpret_cast<uint64_t>(scaleU64.GetPhyAddr());
        enParams.isRelu       = false;
        enParams.blockMode    = BlockMode::BLOCK_MODE_MATRIX;

        DataCopy(mmOutUb, l0c, dcParams, enParams);
        vecInQueue_.EnQue(mmOutUb);

        /* UB → GM via MTE3 */
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        mmOutUb = vecInQueue_.DeQue<half>();
        /* VDEQ16 output is full NZ physical layout baseM_×curSingleN half. */
        DataCopyCustom(mmOutGlobal_[workSpaceOffset], mmOutUb,
                       baseM_ * curSingleN);
        vecInQueue_.FreeTensor(mmOutUb);

    } else {
        /* ═══ K_G: loop over K-groups, per-group Mmad + VDEQ16, accumulate ═══ */
        for (uint32_t loopK = 0; loopK < groupNum_; loopK++) {
            uint64_t kOff = static_cast<uint64_t>(loopK) * groupSize_;
#ifdef QBMM_V200_DEBUG
            if (GetBlockIdx() == 0 && cubeCount_ == 0) {
                AscendC::PRINTF("V200:KG loopK=%u groupNum=%u kOff=%lu\n",
                    loopK, groupNum_, static_cast<uint64_t>(kOff));
            }
#endif

            /* Wait for previous loopK's Mmad to finish reading L0A before
             * overwriting it. */
            if (loopK > 0) {
                PipeBarrier<PIPE_ALL>();
            }

            /* ── x1: GM → L1 direct (per-K-column, srcStride, int8_t) ──
             * For each K-fractal column j, copy curSingleM rows from GM
             * (strided by kSize_/2 bytes) to L1 (contiguous within fractal).
             * L1 fractal j starts at byte j*512 (16 rows × 32B).
             * srcStride = GM row gap in 32B units = kSize_/64 - 1.
             * dstStride = 0 (rows contiguous within each fractal). */
            uint32_t kTileBytesInt8 = groupSize_ / INT4_SIZE;
            uint32_t kFracCount = ops::CeilDiv(kTileBytesInt8, 32U);
            uint16_t srcStride = static_cast<uint16_t>(kSize_ / INT4_SIZE / 32U - 1);
            uint64_t gmBaseByte = (x1Offset) + kOff / INT4_SIZE;

            GlobalTensor<int8_t> x1GmInt8;
            x1GmInt8.SetGlobalBuffer(const_cast<__gm__ int8_t*>(
                reinterpret_cast<const __gm__ int8_t*>(x1Global_.GetPhyAddr())));
            LocalTensor<int8_t> x1L1Raw = x1L1Buf_.Get<int8_t>();
            /* GM → L1: per-fractal strided DataCopy (no per-fractal sync needed;
             * MTE2_MTE1 sync after the loop ensures all copies complete). */
            for (uint32_t j = 0; j < kFracCount; j++) {
                DataCopy(x1L1Raw[j * baseM_ * 32U],
                        x1GmInt8[gmBaseByte + j * 32U],
                        DataCopyParams{static_cast<uint16_t>(curSingleM), 1,
                                        srcStride, 0});
            }

            /* Sync MTE2→MTE1: ensure GM→L1 DataCopy completes before
             * LoadData2D reads L1. */
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

            /* P2 (desc=10) verified OK: 00×8,11×8,22×8,33×8 | 98 BA DC FE 10 32 54 76 ×4.
             * Removed for P4-only run (L0C dump must run alone). */

            /* LoadData2D: L1 → L0A */
            LocalTensor<int4b_t> x1L1 = x1L1Buf_.Get<int4b_t>();
            LoadData2DParams x1Ldp{};
            x1Ldp.repeatTimes = static_cast<uint8_t>(kFracCount);
            x1Ldp.srcStride = 1;
            LoadData(l0a, x1L1, x1Ldp);
#ifdef QBMM_V200_DEBUG
            /* P2b (desc=52): x1 L1 content after GM->L1, first 64 bytes.
             * Expect hi row bytes (x1 0..63): 00 11 22 ... 77 pattern */
            if (GetBlockIdx() == 0 && cubeCount_ == 0 && loopK == 0) {
                AscendC::PipeBarrier<PIPE_ALL>();
                DumpTensor(x1L1Buf_.Get<int8_t>(), 52, 64);
                /* P2c (desc=53): L0A content after LoadData2D (int4 view).
                 * 64 bytes = 128 int4: m=0 high row k=0..63, m=1 low row k=0..63.
                 * Expect high: 0,0,..,1,1,.. (bytes 0x00 0x11 per k pair). */
                DumpTensor(l0aBuf_.Get<int8_t>(), 53, 64);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
#endif

            /* ── x2: GM(I4ZN) → L1 → L0B ──
             * Same I4ZN scheme as K_C: GM = [KF][NG] 512B fractals (KF=K/64,
             * NG=N/16), fractal(kf,ng) at byte (kf*NG+ng)*512, inner
             * [16 N-row][32 k_byte] K-adjacent. L0B geometry matches, so
             * L1→L0B is a plain linear LoadData. Per-group K offset kOff
             * (int4 elements) maps to kfStart = kOff/64.
             * ND input: I4ZN lives in the workspace (in-kernel converted);
             * NZ input: x2Global_ already host-arranged. */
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
            uint32_t kfStart = kOff / 64;
            uint32_t kfCount = groupSize_ / 64;
            uint16_t blockCount = static_cast<uint16_t>(ngCount * 16);
            uint64_t wGmOffset = x2Offset + (kfStart * totalNG + ngStart) * 512;
#ifdef QBMM_V200_DEBUG
            if (GetBlockIdx() == 0 && cubeCount_ == 0 && loopK == 0) {
                AscendC::PRINTF("V200:x2I4ZN blk=0 loopK=%u totalNG=%u ngStart=%u ngCount=%u kfStart=%u kfCount=%u blockCount=%u wGmOff=%lu\n",
                    loopK, totalNG, ngStart, ngCount, kfStart, kfCount, blockCount,
                    static_cast<uint64_t>(wGmOffset));
            }
#endif
            /* 310P: blockLen>8 bursts truncated to 256B (verified RULE).
             * Emit blockLen=1, blockCount=连续32B块数 (safe up to 256+).
             * Per-kf row: ngCount*512B contiguous in GM and L1. */
            for (uint32_t kf = 0; kf < kfCount; kf++) {
                DataCopy(x2L1Raw[kf * ngCount * 16 * 32U],
                         x2GmInt8[wGmOffset + kf * totalNG * 512],
                         DataCopyParams{blockCount, 1, 0, 0});
            }

            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

#ifdef QBMM_V200_DEBUG
            /* P3b (desc=46): x2 L1 content after I4ZN load, fractal(0,0) start.
             * Expect byte0=0x21 (W[0,0]=1 lo, W[1,0]=2 hi) for 1..7 ramp. */
            if (GetBlockIdx() == 0 && cubeCount_ == 0 && loopK == 0) {
                AscendC::PipeBarrier<PIPE_ALL>();
                DumpTensor(x2L1Buf_.Get<int8_t>(), 46, 32);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
#endif
            /* P3 (desc=11) verified OK: all 0x11. Removed for P4-only run. */
            LocalTensor<int4b_t> x2L1 = x2L1Buf_.Get<int4b_t>();
            LocalTensor<int4b_t> l0b = l0bBuf_.Get<int4b_t>();
            uint32_t x2Fractals = ops::CeilDiv(
                curSingleN * groupSize_ / INT4_SIZE, 512U);
            LoadData2DParams x2Ldp{};
            x2Ldp.repeatTimes = static_cast<uint8_t>(x2Fractals);
            x2Ldp.srcStride = 1;
            LoadData(l0b, x2L1, x2Ldp);

            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            /* Wait for previous iteration's VDEQ16 to finish reading L0C
             * before this Mmad overwrites it. dbL0C=1 (single buffer). */
            if (loopK > 0) {
                PipeBarrier<PIPE_ALL>();
            }

            /* Per-group fresh L0C: the group's K-fractals accumulate inside this
             * single k=groupSize_ Mmad; VDEQ16 applies THIS group's scale, and
             * cross-group accumulation happens in fp16 below (A2/A3 library
             * semantics: L0C accumulation only within a group). */
            bool initC = true;
            LocalTensor<int4b_t> l0a = l0aBuf_.Get<int4b_t>();
            Mmad(l0c, l0a, l0b, MmadParams(curSingleM, curSingleN, groupSize_, 0, false, initC));

#ifdef QBMM_V200_DEBUG
            /* P4b (desc=50): raw L0C int32 after Mmad (loopK=0, K=256).
             * L0C NZ layout [16M][N]: m=0 row0 at l0c[0], n=0..15 first.
             * Compare with Python ref to verify L0B layout. */
            if (GetBlockIdx() == 0 && cubeCount_ == 0 && loopK == 0) {
                AscendC::PipeBarrier<PIPE_ALL>();
                DumpTensor(l0c, 50, 64);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            /* P4c (desc=54): raw L0C for loopK=1 (second K group). Expect
             * col 0..15 = sum_{k=256..511} x1eff[k]*W[k,n] (nIdx=0). */
            if (GetBlockIdx() == 0 && cubeCount_ == 0 && loopK == 1) {
                AscendC::PipeBarrier<PIPE_ALL>();
                DumpTensor(l0c, 54, 64);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
#endif
            /* Mmad done: L0C valid for VDEQ16. vllm-ascend 310P pattern uses
             * PipeBarrier<PIPE_ALL> after Mmad (unified core, no fixpipe). */
            PipeBarrier<PIPE_ALL>();

            /* per-group VDEQ16 with per-group scale.
             * Scale offset: loopK*nSize_ (one scale vector of length nSize_
             * per group), NOT kOff=loopK*groupSize_ (which is the K offset). */
            LocalTensor<uint64_t> grpScale = scaleU64Buf_.Get<uint64_t>();
            DataCopyExtParams grpScaleParams{1, static_cast<uint32_t>(curSingleN * sizeof(uint64_t)), 0, 0, 0};
            DataCopyPadCustom(grpScale, x2ScaleGlobal_[static_cast<uint64_t>(loopK) * nSize_ + static_cast<uint64_t>(nIdx) * baseN_], grpScaleParams, DataCopyPadExtParams<uint64_t>{});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            PipeBarrier<PIPE_V>();
#ifdef QBMM_V200_DEBUG
            if (GetBlockIdx() == 0 && cubeCount_ == 0 && loopK == 0) {
                AscendC::PRINTF("V200:scale done\n");
            }
#endif

            LocalTensor<half> mmOutUb = vecInQueue_.AllocTensor<half>();
            DataCopyParams dcParams;
            dcParams.blockCount = 1;
            /* VDEQ16 (int32→half) L0C→UB: output is the FULL NZ physical
             * layout [16M][N] — L0C holds baseM_=16 rows (Mmad curSingleM rows
             * valid, rest garbage), so output = baseM_ × curSingleN half.
             * blockLen unit = 512B (BLOCK_MODE_MATRIX, half dst, conversion
             * halves input unit): baseM_*curSingleN*2B / 512B = 16 for N=256.
             * Using curSingleM (=2) here truncated output to 2 fractals (32
             * cols) — host saw zeros after col 32. Verified via desc=44/45:
             * fractal rows 2..15 are emitted (as garbage).
             * FIX (2026-08-13): blockCount must be curSingleN/16 with
             * blockLen=1 (one 16-col fractal per block) so VDEQ16 reads one
             * 16-uint64 scale group per fractal. blockCount=1 with blockLen=8
             * only consumed the first scale group -> cols 16+ got wrong scale
             * (non-1.0 x2_scale exposed it). */
            dcParams.blockCount = static_cast<uint16_t>(curSingleN / 16);
            dcParams.blockLen   = 1;
            dcParams.srcStride  = 0;
            dcParams.dstStride  = 0;

            DataCopyEnhancedParams enParams;
            enParams.deqScale     = DeqScale::VDEQ16;
            enParams.deqTensorAddr = reinterpret_cast<uint64_t>(grpScale.GetPhyAddr());
            enParams.isRelu       = false;
            enParams.blockMode    = BlockMode::BLOCK_MODE_MATRIX;

            DataCopy(mmOutUb, l0c, dcParams, enParams);
            /* vllm-ascend 310P: PipeBarrier<PIPE_ALL> after L0C->UB DataCopy
             * (unified core). Ensures VDEQ16 write completes before DeQue. */
            PipeBarrier<PIPE_ALL>();
            vecInQueue_.EnQue(mmOutUb);
#ifdef QBMM_V200_DEBUG
            if (GetBlockIdx() == 0 && cubeCount_ == 0 && loopK == 0) {
                AscendC::PRINTF("V200:VDEQ issued\n");
            }
#endif
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
#ifdef QBMM_V200_DEBUG
            if (GetBlockIdx() == 0 && cubeCount_ == 0 && loopK == 0) {
                AscendC::PRINTF("V200:V_MTE3 done\n");
            }
#endif
            mmOutUb = vecInQueue_.DeQue<half>();
#ifdef QBMM_V200_DEBUG
            /* P10: VDEQ16 output tail (desc=41) — verify full 512 half written
             * (blockLen=4 × 512B = 2048B). Expect -128. */
            if (GetBlockIdx() == 0 && cubeCount_ == 0 && loopK == 0) {
                AscendC::PipeBarrier<PIPE_ALL>();
                DumpTensor(mmOutUb[128], 41, 8);
                DumpTensor(mmOutUb[0], 42, 32);     /* 行0 前 32 列 */
                DumpTensor(mmOutUb[16], 43, 8);     /* offset16: 行0列16 还是 行1? */
                DumpTensor(mmOutUb[32], 44, 8);     /* offset32: 行1? */
                DumpTensor(mmOutUb[256], 45, 8);    /* offset256: 行1 (若行优先) */
                /* P10b (desc=56): mmOutUb[512] = row0 fractal2 (col 32..39)
                 * start. Expect -480 (loopK=0 hi row col32). */
                DumpTensor(mmOutUb[512], 56, 8);
                DumpTensor(mmOutUb[768], 57, 8);    /* row0 fractal3 (col 48) */
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            /* P12 (desc=60): loopK=1 VDEQ16 output col 0..7 and col 48..55.
             * Expect -511 (loopK1 hi col0) and loopK1 col48; if these read as
             * loopK0 values (-544 etc), VDEQ16 did not overwrite mmOutUb. */
            if (GetBlockIdx() == 0 && cubeCount_ == 0 && loopK == 1) {
                AscendC::PipeBarrier<PIPE_ALL>();
                DumpTensor(mmOutUb[0], 60, 8);
                DumpTensor(mmOutUb[768], 61, 8);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            /* P15 (desc=63/64): core1 (nIdx=1) VDEQ16 output and its scale.
             * Multi-core shows col 256+ = inf; check if core1 VDEQ16 wrote
             * valid data or scale is garbage. */
            if (GetBlockIdx() == 1 && cubeCount_ == 0 && loopK == 0) {
                AscendC::PipeBarrier<PIPE_ALL>();
                DumpTensor(mmOutUb[0], 63, 16);
                DumpTensor(grpScale, 64, 8);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            /* P16 (desc=65/66): core1 L0C after Mmad and x2 L1 after load.
             * scale OK but VDEQ16=inf -> suspect L0C garbage (L0A/L0B load). */
            if (GetBlockIdx() == 1 && cubeCount_ == 0 && loopK == 0) {
                AscendC::PipeBarrier<PIPE_ALL>();
                DumpTensor(l0c, 65, 16);
                DumpTensor(x2L1Buf_.Get<int8_t>(), 66, 32);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            /* P17 (desc=67): core1 L0C AFTER VDEQ16 - if L0C changed vs desc=65,
             * another core's Mmad overwrote it (shared L0C race). */
            if (GetBlockIdx() == 1 && cubeCount_ == 0 && loopK == 0) {
                AscendC::PipeBarrier<PIPE_ALL>();
                DumpTensor(l0c, 67, 16);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            /* P18 (desc=68-71): L0C for cores 2,3,4,5 after Mmad (loopK=0).
             * Test die-sharing hypothesis: same-NPU cores share L0C. */
            if ((GetBlockIdx() == 2 || GetBlockIdx() == 3 || GetBlockIdx() == 4 || GetBlockIdx() == 5)
                && cubeCount_ == 0 && loopK == 0) {
                AscendC::PipeBarrier<PIPE_ALL>();
                DumpTensor(l0c, 68 + GetBlockIdx(), 16);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
#endif

            if (loopK == 0) {
                /* VDEQ16 output is full NZ physical layout baseM_×curSingleN
                 * half (row-major within 16×16 fractals); write it all. */
#ifdef QBMM_V200_DEBUG
                if (GetBlockIdx() == 0 && cubeCount_ == 0) {
                    AscendC::PRINTF("V200:before loopK0 writeback\n");
                }
#endif
                DataCopyCustom(mmOutGlobal_[workSpaceOffset], mmOutUb,
                               baseM_ * curSingleN);
#ifdef QBMM_V200_DEBUG
                if (GetBlockIdx() == 0 && cubeCount_ == 0) {
                    AscendC::PRINTF("V200:after loopK0 writeback\n");
                }
#endif
#ifdef QBMM_V200_DEBUG
                /* P9: core0 workspace[128] (desc=39) — verify DataCopyCustom
                 * wrote full 512 half or only 128. Expect -128. */
                if (GetBlockIdx() == 0 && cubeCount_ == 0) {
                    AscendC::PipeBarrier<PIPE_ALL>();
                    DumpTensor(mmOutGlobal_[workSpaceOffset + 128], 39, 8);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
#endif
            } else {
                /* accumulate fp16 in UB then write back.
                 * Don't use vecInQueue_.AllocTensor for prevUb — vecInQueue_ has
                 * BUFFER_NUM=1 and mmOutUb still holds the slot. AllocTensor would
                 * deadlock waiting for a free slot. Use tmpBuff_ instead.
                 * FIX: accCount must cover the FULL NZ output baseM_×curSingleN
                 * (16×256=4096 half). Old curSingleM×curSingleN (2×256=512)
                 * accumulated only fractal 0..1 (col 0..31), dropping loopK=1
                 * contribution for col 32+ (host saw wrong values after col 32). */
                uint32_t accCount = baseM_ * curSingleN;
                LocalTensor<half> prevUb = tmpBuff_.GetWithOffset<half>(accCount, 0);
                DataCopyPadCustom(prevUb, mmOutGlobal_[workSpaceOffset],
                            DataCopyExtParams{1, static_cast<uint32_t>(accCount * sizeof(half)), 0, 0, 0},
                            DataCopyPadExtParams<half>{});
                /* prevUb is an MTE2 GM->UB write; Add (V pipe) reads it.
                 * Sync MTE2->V so Add does not read a half-written buffer
                 * (kernel stalls otherwise in loopK=1 accumulation). */
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                /* 310P RULE 30: no in-place vector ops (dst != src required). */
                LocalTensor<half> tmpHalf = tmpBuff_.GetWithOffset<half>(accCount, accCount * sizeof(half));
#ifdef QBMM_V200_DEBUG
                /* P14: before Add, print prevUb[0..7] and mmOutUb[0..7] via
                 * GetValue (reliable vs DumpTensor which gets swallowed). */
                if (GetBlockIdx() == 0 && cubeCount_ == 0) {
                    AscendC::PRINTF("V200:acc prev[0:8]=");
                    for (uint32_t i = 0; i < 8; i++) {
                        AscendC::PRINTF(" %d", static_cast<int>(prevUb.GetValue(i)));
                    }
                    AscendC::PRINTF("\n");
                    AscendC::PRINTF("V200:acc mmOut[0:8]=");
                    for (uint32_t i = 0; i < 8; i++) {
                        AscendC::PRINTF(" %d", static_cast<int>(mmOutUb.GetValue(i)));
                    }
                    AscendC::PRINTF("\n");
                }
#endif
                Add(tmpHalf, prevUb, mmOutUb, accCount);
                /* Add (V pipe) is async; DataCopyCustom (MTE3) reads tmpHalf.
                 * Without V->MTE3 sync MTE3 reads stale tmpHalf. Also prevUb
                 * load (MTE2 GM->UB) must complete before Add reads it. */
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                DataCopyCustom(mmOutGlobal_[workSpaceOffset], tmpHalf, accCount);
#ifdef QBMM_V200_DEBUG
                /* P13 (desc=62): after loopK=1 accumulation, mmOut[0..7].
                 * Expect -1055 (loopK0 -544 + loopK1 -511 for col0 hi row).
                 * NaN/garbage here means accumulation itself is broken. */
                if (GetBlockIdx() == 0 && cubeCount_ == 0) {
                    AscendC::PipeBarrier<PIPE_ALL>();
                    DumpTensor(mmOutGlobal_[workSpaceOffset], 62, 8);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
#endif
            }
            vecInQueue_.FreeTensor(mmOutUb);
        }
        // if (coreIdx_ == 0) {
        //     DumpTensor(l0c, 100, 256);
        // }
    }
    cubeCount_++;
}

/* ════════════════════════════════════════════════════════════════
 *  VectorCompute / ComputeDequant / DataCopyYOffset /
 *  DataCopyX1ScaleAndBrcb — unchanged V-pipe post-processing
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
        AscendC::PRINTF("V200:blk=%u nSize=%u mSize=%u baseN=%u baseM=%u bdN=%u bdM=%u coreNum=%u outOffset=%llu workSpaceOffset=%llu\n",
            GetBlockIdx(), nSize_, mSize_, baseN_, baseM_, blockDimN_, blockDimM_, tilingData_->coreNum,
            static_cast<unsigned long long>(outOffset), static_cast<unsigned long long>(workSpaceOffset));
    }
#endif
    uint32_t vecBaseM = tilingData_->ubCalSize / baseN_;
    vecBaseM = vecBaseM < curCubeSingleM ? vecBaseM : curCubeSingleM;
    uint32_t curVecBaseN = baseN_;
    uint64_t yOffset = nIdx * baseN_;
    uint32_t taskRation = GetTaskRation();

    for (uint32_t offsetN = 0; offsetN < curCubeSingleN; offsetN += baseN_) {
        if (offsetN + baseN_ >= curCubeSingleN) { curVecBaseN = curCubeSingleN - offsetN; }
        uint32_t alignBaseN = ops::CeilDiv(curVecBaseN, uint32_t(16)) * 16;
        DataCopyYOffset(curVecBaseN, alignBaseN, yOffset + offsetN);
        uint32_t curVecBaseM = vecBaseM;
        uint64_t mmOutOffset = workSpaceOffset + offsetN * baseM_;
        for (uint32_t offsetM = 0; offsetM < curCubeSingleM; offsetM += vecBaseM) {
            vecCount_++;
            if (taskRation != 0 && vecCount_ % taskRation != subBlockIdx_) { continue; }
            if (offsetM + vecBaseM >= curCubeSingleM) { curVecBaseM = curCubeSingleM - offsetM; }
            LocalTensor<half> mmOutLocal = vecInQueue_.AllocTensor<half>();
            /* GM→UB 2D: per-row DataCopyPadCustom with alignBaseN dst stride.
             * Source rows are interleaved (srcDim0 = curVecBaseN * 2).
             * Each row padded to alignBaseN to match consumer's computeSize.
             *
             * 310P NZ-layout readback (VDEQ16 L0C→UB output is [16M][16N]
             * fractal, NOT [2M][N] row-major like the 910B reference):
             *   fractal (mFrac, nf) holds rows mFrac*16..mFrac*16+15 × cols
             *   nf*16..nf*16+15 (256 half). Physical row p = mFrac*16 + rowIn
             *   lives at fractal offset nf*256 + rowIn*16.
             *   Logical output rows: high row = offsetM*2 + 2r,
             *   low row = offsetM*2 + 1 + 2r (row-major high/low interleave).
             * Verified via desc=42..45: mmOutUb[32]=0 (row2 garbage), [256]=-128
             * (fractal1 row0). */
            uint32_t nFrac = curVecBaseN / 16;
            for (uint32_t r = 0; r < curVecBaseM; ++r) {
                uint32_t physRow = offsetM * 2 + 2 * r;
                uint32_t mFrac = physRow / 16;
                uint32_t rowIn = physRow % 16;
                for (uint32_t nf = 0; nf < nFrac; ++nf) {
                    DataCopyPadCustom(mmOutLocal[r * alignBaseN + nf * 16],
                                      mmOutGlobal_[mmOutOffset + mFrac * curVecBaseN * 16 + nf * 256 + rowIn * 16],
                                      DataCopyExtParams{1, static_cast<uint32_t>(16 * sizeof(half)), 0, 0, 0},
                                      DataCopyPadExtParams<half>{});
                }
            }
            for (uint32_t r = 0; r < curVecBaseM; ++r) {
                uint32_t physRow = offsetM * 2 + 1 + 2 * r;
                uint32_t mFrac = physRow / 16;
                uint32_t rowIn = physRow % 16;
                for (uint32_t nf = 0; nf < nFrac; ++nf) {
                    DataCopyPadCustom(mmOutLocal[curVecBaseM * alignBaseN + r * alignBaseN + nf * 16],
                                      mmOutGlobal_[mmOutOffset + mFrac * curVecBaseN * 16 + nf * 256 + rowIn * 16],
                                      DataCopyExtParams{1, static_cast<uint32_t>(16 * sizeof(half)), 0, 0, 0},
                                      DataCopyPadExtParams<half>{});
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
        yOffsetInQueue_.FreeTensor(yOffsetInUb_);
    }
}

template <typename xType, typename wType, typename scaleType, typename yType,
          QuantType quantType, bool bTrans, bool weightNz>
__aicore__ inline void
QuantBatchMatmulV4MsdV200<xType, wType, scaleType, yType, quantType, bTrans, weightNz>::ComputeDequant(
    uint32_t mIdx, uint32_t curVecBaseM, uint32_t alignBaseN, uint32_t curVecBaseN, uint32_t offsetM)
{
    uint32_t computeSize = curVecBaseM * alignBaseN;
    LocalTensor<half> mmOutInUb = vecInQueue_.DeQue<half>();
#ifdef QBMM_V200_DEBUG
    /* P11 (desc=58): VectorCompute readback of mmOut (col 0..47, row-major
     * after NZ regather). Verify col 32+ reads correct VDEQ16 values. */
    if (GetBlockIdx() == 0 && vecCount_ == 1) {
        AscendC::PipeBarrier<PIPE_ALL>();
        DumpTensor(mmOutInUb, 58, 48);
        DumpTensor(mmOutInUb[32], 59, 8);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
#endif
    /* Zero-fill stale tail from DataCopyPadCustom (310P lacks DataCopyPad
     * zero-fill). Tail = alignBaseN - curVecBaseN elements per row.
     * Evidence: api-replacement-table.md line 124-125 recommends Duplicate
     * for masking stale UB tail. Duplicate<half> on 310P has 128-element
     * limit (behavior-differences.md line 157), but tail < 16, so safe.
     * DeQue provides MTE2->V sync, so V pipe (Duplicate) can safely write. */
    if (alignBaseN > curVecBaseN) {
        uint32_t tailLen = alignBaseN - curVecBaseN;
        for (uint32_t r = 0; r < curVecBaseM * 2; ++r) {
            Duplicate(mmOutInUb[r * alignBaseN + curVecBaseN], half(0), tailLen);
        }
        PipeBarrier<PIPE_V>();
    }
    uint32_t castSize = computeSize + ops::CeilDiv(computeSize, HALF_ALIGN) * HALF_ALIGN;
    Cast(buffer1_, mmOutInUb, RoundMode::CAST_NONE, castSize);
    PipeBarrier<PIPE_V>();
    vecInQueue_.FreeTensor(mmOutInUb);
    const float RIGHT_MOVE = 16.0f;
    Muls(buffer2_, buffer1_, RIGHT_MOVE, computeSize);
    PipeBarrier<PIPE_V>();
    uint32_t addStartAddr = ops::CeilDiv(computeSize, HALF_ALIGN) * HALF_ALIGN;
    Add(buffer3_, buffer1_[addStartAddr], buffer2_, computeSize);
    PipeBarrier<PIPE_V>();
    uint32_t loop = alignBaseN / 64;
    uint8_t blkStride = static_cast<uint8_t>(alignBaseN * sizeof(float) / 32);
    BinaryRepeatParams param(1, 1, 1, blkStride, blkStride, 0);
    uint64_t mask = 64;
    for (uint32_t i = 0; i < loop; i++) {
        uint32_t offset = i * 64;
        Add(buffer2_[offset], buffer3_[offset], yOffsetInUb_[offset], mask, curVecBaseM, param);
    }
    PipeBarrier<PIPE_V>();
    uint64_t last = alignBaseN % 64;
    if (last > 0) {
        uint32_t offset = loop * 64;
        Add(buffer2_[offset], buffer3_[offset], yOffsetInUb_[offset], last, curVecBaseM, param);
    }
    PipeBarrier<PIPE_V>();
    DataCopyX1ScaleAndBrcb(mIdx, curVecBaseM, alignBaseN, offsetM);
    Mul(buffer4_, buffer2_, buffer3_, computeSize);
    PipeBarrier<PIPE_V>();
#ifdef QBMM_V200_DEBUG
    if (GetBlockIdx() == 0 && vecCount_ == 1) {
        AscendC::PipeBarrier<PIPE_ALL>();
        DumpTensor(buffer3_, 19, 8);    /* BroadCast 后 x1Scale (期望 1.0) */
        DumpTensor(buffer4_, 20, 16);   /* ×x1Scale 后 (期望 -2176) */
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    if (GetBlockIdx() == 1 && vecCount_ == 1) {
        AscendC::PipeBarrier<PIPE_ALL>();
        DumpTensor(mmOutInUb, 32, 16);  /* core 1 读回的 mmOut 输入 (期望 -128) */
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
