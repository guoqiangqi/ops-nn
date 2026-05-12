/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */

/*!
 * \file sync_batch_norm_gather_stats_with_counts_normal.h
 * \brief Normal template kernel: A-axis multi-core only, no inter-core dependency.
 *
 * Reference: SyncBatchNormGatherStatsWithCounts_design.md section 4.1
 */

#ifndef SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_NORMAL_H_
#define SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_NORMAL_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "sync_batch_norm_gather_stats_with_counts_tiling_data.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"

using namespace AscendC;

// CastTrait: b16 <-> f32 conversion
static constexpr AscendC::Reg::CastTrait kCastTraitF32 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    RoundMode::CAST_NONE
};

// =====================================================================
// 二分累加 utility functions
// =====================================================================

__aicore__ inline uint64_t FindNearestPower2(uint64_t value)
{
    if (value == 0) { return 0; }
    if (value <= 2) { return 1; }
    if (value <= 4) { return 2; }
    const uint64_t num = value - 1;
    const uint64_t pow = 63 - AscendC::ScalarCountLeadingZero(num);
    return static_cast<uint64_t>(1) << pow;
}

__aicore__ inline uint64_t CalLog2(uint64_t value)
{
    uint64_t res = 0;
    while (value > 1) { value >>= 1; res++; }
    return res;
}

__aicore__ inline uint64_t GetCacheID(int64_t idx)
{
    return AscendC::ScalarGetCountOfValue<1>(idx ^ (idx + 1)) - 1;
}


template <typename T>
class SyncBatchNormGatherStatsWithCountsNormal {
    using TilingData = SyncBatchNormGatherStatsWithCountsTilingDataNormal;
    using ComputeT  = float;

    static constexpr bool kNeedCast = !IsSameType<T, ComputeT>::value;
    static constexpr int32_t kRepF32  = 256 / static_cast<int32_t>(sizeof(ComputeT));
    static constexpr uint16_t kRepF32U = static_cast<uint16_t>(kRepF32);

public:
    __aicore__ inline SyncBatchNormGatherStatsWithCountsNormal() {}

    __aicore__ inline void Init(
        GM_ADDR meanAll, GM_ADDR invStdAll, GM_ADDR countAll, GM_ADDR meanBc,
        GM_ADDR countSum, GM_ADDR runningVar,
        GM_ADDR invertStd, GM_ADDR runningVarUpd,
        SyncBatchNormGatherStatsWithCountsTilingDataNormal *tilingData);

    __aicore__ inline void Process();

private:
    // --- MTE data movement (DataCopyPad) ---
    __aicore__ inline void CopyInInvertStdAll(
        int64_t rStart, int64_t rCntCur, int64_t aStart, int64_t aCntCur);
    __aicore__ inline void CopyInMean(
        int64_t rStart, int64_t rCntCur, int64_t aStart, int64_t aCntCur);
    __aicore__ inline void CopyInCountAll(
        int64_t rStart, int64_t rCntCur, int64_t aStart, int64_t aCntCur);
    __aicore__ inline void CopyInPostReduce(int64_t aStart, int64_t aCntCur);
    __aicore__ inline void CopyOutPostReduce(int64_t aBlockIdx, int64_t aCntCur);

    // --- Regbase VF computation ---
    __aicore__ inline void ComputeVarAllSquareEps(
        int64_t rCntCur, int64_t aCntCur, int64_t bufOffsetElems);
    __aicore__ inline void ComputeMeanVarSum(
        int64_t rCntCur, int64_t aCntCur, int64_t bufOffsetElems);
    __aicore__ inline void ComputeMeanVarCount(
        int64_t rCntCur, int64_t aCntCur, int64_t bufOffsetElems);
    __aicore__ inline void MergeTmpBuf(int64_t rCntCur, int64_t tilingOffElems);
    __aicore__ inline void ReduceSum(int64_t rCntCur, int64_t dstOffElems);
    __aicore__ inline void UpdateCache(
        int64_t cacheID, int64_t aUbFactorAlign, int64_t srcOffElems);
    __aicore__ inline void AccumulateReduce(
        int64_t aUbFactorAlign, int64_t dstOffElems, bool isFirst);
    __aicore__ inline void ComputePostReduce(
        int64_t varSumOffElems, int64_t aCntCur);

private:
    TPipe pipe;
    // UB queues (design doc 4.1)
    TQue<QuePosition::VECIN,  2> inQue1_;   // invert_std_all / count_all (DB=2)
    TQue<QuePosition::VECIN,  1> inQue2_;   // mean_all / count_sum
    TQue<QuePosition::VECIN,  1> inQue3_;   // mean_broadcast / running_var
    TQue<QuePosition::VECOUT, 1> outQue1_;  // invert_std output
    TQue<QuePosition::VECOUT, 1> outQue2_;  // running_var_update output
    TBuf<QuePosition::VECCALC> tmpBuf_;     // 2× tmpBufUbSize (head+tail in Phase A)
    TBuf<QuePosition::VECCALC> cacheBuf_;   // binary cache tree

    GlobalTensor<T> preReduceGM_[4];   // meanAll(0), invStdAll(1), countAll(2), meanBc(3)
    GlobalTensor<T> postReduceGM_[2];  // countSum, runningVar
    GlobalTensor<T> reduceOutGM_[2];   // invertStd, runningVarUpd

    const TilingData* tilingData_ = nullptr;
    int64_t blockIdx_ = 0;
    bool needBisection_ = false;
};

// =====================================================================
// Init
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::Init(
    GM_ADDR meanAll, GM_ADDR invStdAll, GM_ADDR countAll, GM_ADDR meanBc,
    GM_ADDR countSum, GM_ADDR runningVar,
    GM_ADDR invertStd, GM_ADDR runningVarUpd,
    SyncBatchNormGatherStatsWithCountsTilingDataNormal *tilingData)
{
    // REGISTER_TILING_DEFAULT(TilingData);
    // GET_TILING_DATA_WITH_STRUCT(TilingData, tilingData, tiling);
    tilingData_ = tilingData;
    blockIdx_ = AscendC::GetBlockIdx();

    // GlobalTensors for 4 preReduceIn inputs
    int64_t preR = tilingData_->r;
    int64_t preA = tilingData_->a;
    int64_t preElem = preR * preA;
    preReduceGM_[0].SetGlobalBuffer((__gm__ T*)meanAll,   preElem);
    preReduceGM_[1].SetGlobalBuffer((__gm__ T*)invStdAll, preElem);
    preReduceGM_[2].SetGlobalBuffer((__gm__ T*)countAll,  preElem);
    preReduceGM_[3].SetGlobalBuffer((__gm__ T*)meanBc,    preElem);

    // GlobalTensors for 2 postReduceIn inputs
    int64_t postA = tilingData_->a;
    postReduceGM_[0].SetGlobalBuffer((__gm__ T*)countSum,   postA);
    postReduceGM_[1].SetGlobalBuffer((__gm__ T*)runningVar, postA);

    // GlobalTensors for 2 outputs
    reduceOutGM_[0].SetGlobalBuffer((__gm__ T*)invertStd,     postA);
    reduceOutGM_[1].SetGlobalBuffer((__gm__ T*)runningVarUpd, postA);

    // Init UB buffers (design doc 4.1.1)
    int64_t preSz  = tilingData_->preReduceUbSize;   // per-block input size (T type)
    int64_t postSz = tilingData_->postReduceUbSize;   // per-block output size (T type)
    int64_t tmpSz  = tilingData_->tmpBufUbSize;        // per-block tmpBuf size (f32)
    int64_t cacheSz = tilingData_->cacheBufUbSize;      // cache tree size (f32), 0 if no bisection
    needBisection_ = (cacheSz != 0);

    if (needBisection_) {
        pipe.InitBuffer(cacheBuf_, cacheSz);
    }
    pipe.InitBuffer(inQue1_, 2, preSz);   // DB always enabled (MTE/vector pipeline)
    pipe.InitBuffer(inQue2_,  1, preSz);
    pipe.InitBuffer(inQue3_,  1, preSz);
    pipe.InitBuffer(outQue1_, 1, postSz);
    pipe.InitBuffer(outQue2_, 1, postSz);
    pipe.InitBuffer(tmpBuf_,  tmpSz * 2);     // 2 blocks for Phase A head+tail
}

// =====================================================================
// Process (design doc 4.1.2)
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::Process()
{
    int64_t aCnt = 0;
    int64_t aStartGM = blockIdx_ * tilingData_->aBlkFactor;
    if (aStartGM < tilingData_->a) {
        aCnt = min(tilingData_->a - aStartGM, tilingData_->aBlkFactor);
    }

    int64_t aLoopCnt = ops::CeilDiv(aCnt, tilingData_->aUbFactor);
    int64_t rLoopCnt = ops::CeilDiv(tilingData_->r, tilingData_->rUbFactor);
    int64_t rUbFactor = tilingData_->rUbFactor;
    int64_t aUbFactorAlign = tilingData_->aUbFactorAlign;

    int64_t bisectionPos  = needBisection_ ? FindNearestPower2(rLoopCnt) : rLoopCnt;
    int64_t bisectionTail = needBisection_ ? (rLoopCnt - bisectionPos) : 0;
    int64_t treeDepth     = needBisection_ ? (CalLog2(bisectionPos) + 1) : 0;

    // tmpBuf_ block 1 offset in float32 elements
    int64_t tilingOffElems = tilingData_->tmpBufUbSize / static_cast<int64_t>(sizeof(ComputeT));

    for (int64_t i = 0; i < aLoopCnt; i++) {
        int64_t aCntCur = (i == aLoopCnt - 1)
            ? (aCnt - i * tilingData_->aUbFactor)
            : tilingData_->aUbFactor;
        int64_t aStart = aStartGM + i * tilingData_->aUbFactor;

        // ================================================================
        // Phase A: tail pairing (only when bisection enabled)
        // ================================================================
        for (int64_t ri = 0; ri < bisectionTail; ri++) {
            int64_t rStart0 = ri * rUbFactor;
            int64_t rStart1 = (ri + bisectionPos) * rUbFactor;
            int64_t rCntCur1 = ((ri + bisectionPos) == rLoopCnt - 1)
                ? (tilingData_->r - (ri + bisectionPos) * rUbFactor)
                : rUbFactor;

            // First chunk: ri → tmpBuf_[0]
            CopyInInvertStdAll(rStart0, rUbFactor, aStart, aCntCur);
            ComputeVarAllSquareEps(rUbFactor, aCntCur, 0);
            CopyInMean(rStart0, rUbFactor, aStart, aCntCur);
            ComputeMeanVarSum(rUbFactor, aCntCur, 0);
            CopyInCountAll(rStart0, rUbFactor, aStart, aCntCur);
            ComputeMeanVarCount(rUbFactor, aCntCur, 0);

            // Second chunk: ri+bisectionPos → tmpBuf_[tilingOffElems]
            CopyInInvertStdAll(rStart1, rCntCur1, aStart, aCntCur);
            ComputeVarAllSquareEps(rCntCur1, aCntCur, tilingOffElems);
            CopyInMean(rStart1, rCntCur1, aStart, aCntCur);
            ComputeMeanVarSum(rCntCur1, aCntCur, tilingOffElems);
            CopyInCountAll(rStart1, rCntCur1, aStart, aCntCur);
            ComputeMeanVarCount(rCntCur1, aCntCur, tilingOffElems);

            // Merge + Reduce + Cache
            MergeTmpBuf(rCntCur1, tilingOffElems);
            ReduceSum(rUbFactor, tilingOffElems);
            UpdateCache(GetCacheID(ri), aUbFactorAlign, tilingOffElems);
        }

        // ================================================================
        // Phase B: main segment (all iterations when no bisection)
        // ================================================================
        int64_t phaseBLimit = needBisection_ ? bisectionPos : rLoopCnt;
        // Accumulator offset (non-bisection): after ReduceSum dst area
        int64_t accOffElems = tilingOffElems + aUbFactorAlign;
        for (int64_t ri = bisectionTail; ri < phaseBLimit; ri++) {
            int64_t rStart = ri * rUbFactor;
            int64_t rCntCur = (ri == rLoopCnt - 1)
                ? (tilingData_->r - ri * rUbFactor)
                : rUbFactor;

            CopyInInvertStdAll(rStart, rCntCur, aStart, aCntCur);
            ComputeVarAllSquareEps(rCntCur, aCntCur, 0);
            CopyInMean(rStart, rCntCur, aStart, aCntCur);
            ComputeMeanVarSum(rCntCur, aCntCur, 0);
            CopyInCountAll(rStart, rCntCur, aStart, aCntCur);
            ComputeMeanVarCount(rCntCur, aCntCur, 0);

            ReduceSum(rCntCur, tilingOffElems);
            if (needBisection_) {
                UpdateCache(GetCacheID(ri), aUbFactorAlign, tilingOffElems);
            } else {
                AccumulateReduce(aUbFactorAlign, accOffElems, ri == bisectionTail);
            }
        }

        // ================================================================
        // Post-reduce
        // ================================================================
        int64_t varSumOff = needBisection_ ? ((treeDepth - 1) * aUbFactorAlign) : accOffElems;

        CopyInPostReduce(aStart, aCntCur);
        ComputePostReduce(varSumOff, aCntCur);
        CopyOutPostReduce(i, aCntCur);
    }
}

// =====================================================================
// CopyInInvertStdAll → inQue1_ (invert_std_all, may be reused by count_all)
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::CopyInInvertStdAll(
    int64_t rStart, int64_t rCntCur, int64_t aStart, int64_t aCntCur)
{
    int64_t ubPerInput = tilingData_->aUbFactor * tilingData_->rUbFactor;
    LocalTensor<T> dst = inQue1_.AllocTensor<T>();

    DataCopyParams copyParams;
    copyParams.blockCount = static_cast<uint16_t>(rCntCur);
    copyParams.blockLen   = static_cast<uint32_t>(aCntCur * sizeof(T));
    copyParams.srcStride  = static_cast<uint32_t>(tilingData_->a * sizeof(T));
    copyParams.dstStride  = static_cast<uint32_t>(tilingData_->aUbFactor * sizeof(T));

    int64_t gmOffset = rStart * tilingData_->a + aStart;
    DataCopyPad(dst, preReduceGM_[1][gmOffset], copyParams, {false, 0, 0, 0});
    inQue1_.EnQue(dst);
}

// =====================================================================
// CopyInMean → inQue2_ (mean_all) + inQue3_ (mean_broadcast)
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::CopyInMean(
    int64_t rStart, int64_t rCntCur, int64_t aStart, int64_t aCntCur)
{
    int64_t ubPerInput = tilingData_->aUbFactor * tilingData_->rUbFactor;

    DataCopyParams copyParams;
    copyParams.blockCount = static_cast<uint16_t>(rCntCur);
    copyParams.blockLen   = static_cast<uint32_t>(aCntCur * sizeof(T));
    copyParams.srcStride  = static_cast<uint32_t>(tilingData_->a * sizeof(T));
    copyParams.dstStride  = static_cast<uint32_t>(tilingData_->aUbFactor * sizeof(T));
    int64_t gmOffset = rStart * tilingData_->a + aStart;

    LocalTensor<T> dst2 = inQue2_.AllocTensor<T>();
    DataCopyPad(dst2, preReduceGM_[0][gmOffset], copyParams, {false, 0, 0, 0});
    inQue2_.EnQue(dst2);

    LocalTensor<T> dst3 = inQue3_.AllocTensor<T>();
    DataCopyPad(dst3, preReduceGM_[3][gmOffset], copyParams, {false, 0, 0, 0});
    inQue3_.EnQue(dst3);
}

// =====================================================================
// CopyInCountAll → inQue1_ (reuse invert_std_all slot)
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::CopyInCountAll(
    int64_t rStart, int64_t rCntCur, int64_t aStart, int64_t aCntCur)
{
    int64_t ubPerInput = tilingData_->aUbFactor * tilingData_->rUbFactor;
    LocalTensor<T> dst = inQue1_.AllocTensor<T>();

    DataCopyParams copyParams;
    copyParams.blockCount = static_cast<uint16_t>(rCntCur);
    copyParams.blockLen   = static_cast<uint32_t>(aCntCur * sizeof(T));
    copyParams.srcStride  = static_cast<uint32_t>(tilingData_->a * sizeof(T));
    copyParams.dstStride  = static_cast<uint32_t>(tilingData_->aUbFactor * sizeof(T));

    int64_t gmOffset = rStart * tilingData_->a + aStart;
    DataCopyPad(dst, preReduceGM_[2][gmOffset], copyParams, {false, 0, 0, 0});
    inQue1_.EnQue(dst);
}

// =====================================================================
// ComputeVarAllSquareEps — var_all = (1/inv_std)² - ε → tmpBuf_[bufOff]
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::ComputeVarAllSquareEps(
    int64_t rCntCur, int64_t aCntCur, int64_t bufOff)
{
    int32_t totalElems = static_cast<int32_t>(rCntCur * aCntCur);
    int64_t aUbFactorAlign = tilingData_->aUbFactorAlign;

    LocalTensor<T> inData = inQue1_.DeQue<T>();
    LocalTensor<ComputeT> buf = tmpBuf_.Get<ComputeT>(
        static_cast<int32_t>(rCntCur * aUbFactorAlign));

    ComputeT eps = static_cast<ComputeT>(tilingData_->epsilon);

    __ubuf__ T* inPtr = (__ubuf__ T*)inData.GetPhyAddr();
    __ubuf__ ComputeT* bufPtr = (__ubuf__ ComputeT*)buf.GetPhyAddr() + bufOff;

    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<T> tReg;
        AscendC::Reg::RegTensor<ComputeT> invStdReg, onesReg;
        AscendC::Reg::RegTensor<ComputeT> varReg, varSqReg, varSqEpsReg;
        AscendC::Reg::MaskReg maskReg;
        uint32_t remaining = static_cast<uint32_t>(totalElems);
        uint16_t repeatTime = static_cast<uint16_t>(
            (static_cast<uint32_t>(totalElems) + kRepF32U - 1) / kRepF32U);

        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t offset = static_cast<int32_t>(i) * kRepF32;
            maskReg = AscendC::Reg::UpdateMask<ComputeT>(remaining);

            if constexpr (kNeedCast) {
                AscendC::Reg::DataCopy<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    tReg, inPtr + offset);
                AscendC::Reg::Cast<ComputeT, T, kCastTraitF32>(
                    invStdReg, tReg, maskReg);
            } else {
                AscendC::Reg::DataCopy(invStdReg, inPtr + offset);
            }
            AscendC::Reg::Duplicate(onesReg, 1.0f);
            AscendC::Reg::Div(varReg, onesReg, invStdReg, maskReg);
            AscendC::Reg::Mul(varSqReg, varReg, varReg, maskReg);
            AscendC::Reg::Adds(varSqEpsReg, varSqReg, -eps, maskReg);

            AscendC::Reg::DataCopy(bufPtr + offset, varSqEpsReg, maskReg);
        }
    }

    inQue1_.FreeTensor(inData);
}

// =====================================================================
// ComputeMeanVarSum — diff² = (mean - mean_bc)², add to tmpBuf_[bufOff]
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::ComputeMeanVarSum(
    int64_t rCntCur, int64_t aCntCur, int64_t bufOff)
{
    int32_t totalElems = static_cast<int32_t>(rCntCur * aCntCur);
    int64_t aUbFactorAlign = tilingData_->aUbFactorAlign;

    LocalTensor<T> meanIn  = inQue2_.DeQue<T>();
    LocalTensor<T> meanBIn = inQue3_.DeQue<T>();
    LocalTensor<ComputeT> buf = tmpBuf_.Get<ComputeT>(
        static_cast<int32_t>(rCntCur * aUbFactorAlign));

    __ubuf__ T* meanPtr  = (__ubuf__ T*)meanIn.GetPhyAddr();
    __ubuf__ T* meanBPtr = (__ubuf__ T*)meanBIn.GetPhyAddr();
    __ubuf__ ComputeT* bufPtr = (__ubuf__ ComputeT*)buf.GetPhyAddr() + bufOff;

    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<T> tReg;
        AscendC::Reg::RegTensor<ComputeT> meanReg, meanBReg, diffReg, diffSqReg;
        AscendC::Reg::RegTensor<ComputeT> existReg;
        AscendC::Reg::MaskReg maskReg;
        uint32_t remaining = static_cast<uint32_t>(totalElems);
        uint16_t repeatTime = static_cast<uint16_t>(
            (static_cast<uint32_t>(totalElems) + kRepF32U - 1) / kRepF32U);

        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t offset = static_cast<int32_t>(i) * kRepF32;
            maskReg = AscendC::Reg::UpdateMask<ComputeT>(remaining);

            // Load mean, mean_bc
            if constexpr (kNeedCast) {
                AscendC::Reg::DataCopy<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    tReg, meanPtr + offset);
                AscendC::Reg::Cast<ComputeT, T, kCastTraitF32>(
                    meanReg, tReg, maskReg);
                AscendC::Reg::DataCopy<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    tReg, meanBPtr + offset);
                AscendC::Reg::Cast<ComputeT, T, kCastTraitF32>(
                    meanBReg, tReg, maskReg);
            } else {
                AscendC::Reg::DataCopy(meanReg, meanPtr + offset);
                AscendC::Reg::DataCopy(meanBReg, meanBPtr + offset);
            }

            // diff² = (mean - mean_bc)²
            AscendC::Reg::Sub(diffReg, meanReg, meanBReg, maskReg);
            AscendC::Reg::Mul(diffSqReg, diffReg, diffReg, maskReg);

            // Add to existing tmpBuf_ data
            AscendC::Reg::DataCopy(existReg, bufPtr + offset);
            AscendC::Reg::Add(existReg, existReg, diffSqReg, maskReg);
            AscendC::Reg::DataCopy(bufPtr + offset, existReg, maskReg);
        }
    }

    inQue2_.FreeTensor(meanIn);
    inQue3_.FreeTensor(meanBIn);
}

// =====================================================================
// ComputeMeanVarCount — × count_all, add to tmpBuf_[bufOff]
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::ComputeMeanVarCount(
    int64_t rCntCur, int64_t aCntCur, int64_t bufOff)
{
    int32_t totalElems = static_cast<int32_t>(rCntCur * aCntCur);
    int64_t aUbFactorAlign = tilingData_->aUbFactorAlign;

    LocalTensor<T> cntIn = inQue1_.DeQue<T>();
    LocalTensor<ComputeT> buf = tmpBuf_.Get<ComputeT>(
        static_cast<int32_t>(rCntCur * aUbFactorAlign));

    __ubuf__ T* cntPtr = (__ubuf__ T*)cntIn.GetPhyAddr();
    __ubuf__ ComputeT* bufPtr = (__ubuf__ ComputeT*)buf.GetPhyAddr() + bufOff;

    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<T> tReg;
        AscendC::Reg::RegTensor<ComputeT> cntReg, existReg;
        AscendC::Reg::MaskReg maskReg;
        uint32_t remaining = static_cast<uint32_t>(totalElems);
        uint16_t repeatTime = static_cast<uint16_t>(
            (static_cast<uint32_t>(totalElems) + kRepF32U - 1) / kRepF32U);

        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t offset = static_cast<int32_t>(i) * kRepF32;
            maskReg = AscendC::Reg::UpdateMask<ComputeT>(remaining);

            // Load count
            if constexpr (kNeedCast) {
                AscendC::Reg::DataCopy<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    tReg, cntPtr + offset);
                AscendC::Reg::Cast<ComputeT, T, kCastTraitF32>(
                    cntReg, tReg, maskReg);
            } else {
                AscendC::Reg::DataCopy(cntReg, cntPtr + offset);
            }

            // Multiply existing data by count
            AscendC::Reg::DataCopy(existReg, bufPtr + offset);
            AscendC::Reg::Mul(existReg, existReg, cntReg, maskReg);
            AscendC::Reg::DataCopy(bufPtr + offset, existReg, maskReg);
        }
    }

    inQue1_.FreeTensor(cntIn);
}

// =====================================================================
// MergeTmpBuf — tmpBuf_[0] += tmpBuf_[tilingOffElems] (Phase A merge)
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::MergeTmpBuf(
    int64_t rCntCur, int64_t tilingOffElems)
{
    int32_t totalElems = static_cast<int32_t>(rCntCur * tilingData_->aUbFactorAlign);

    LocalTensor<ComputeT> buf = tmpBuf_.Get<ComputeT>(
        static_cast<int32_t>(rCntCur * tilingData_->aUbFactorAlign));
    __ubuf__ ComputeT* ptr0   = (__ubuf__ ComputeT*)buf.GetPhyAddr();
    __ubuf__ ComputeT* ptrOff = ptr0 + tilingOffElems;

    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<ComputeT> val0, valOff;
        AscendC::Reg::MaskReg maskReg;
        uint32_t remaining = static_cast<uint32_t>(totalElems);
        uint16_t repeatTime = static_cast<uint16_t>(
            (static_cast<uint32_t>(totalElems) + kRepF32U - 1) / kRepF32U);

        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t offset = static_cast<int32_t>(i) * kRepF32;
            maskReg = AscendC::Reg::UpdateMask<ComputeT>(remaining);

            AscendC::Reg::DataCopy(val0,  ptr0 + offset);
            AscendC::Reg::DataCopy(valOff, ptrOff + offset);
            AscendC::Reg::Add(val0, val0, valOff, maskReg);
            AscendC::Reg::DataCopy(ptr0 + offset, val0, maskReg);
        }
    }
}

// =====================================================================
// ReduceSum — RA模式沿R轴归约: src=tmpBuf_[0], dst=tmpBuf_[dstOff]
//   isReuseSource=true: src数据不被后续依赖, API可复用src内存做临时空间
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::ReduceSum(
    int64_t rCntCur, int64_t dstOffElems)
{
    int32_t aUFA = static_cast<int32_t>(tilingData_->aUbFactorAlign);
    int32_t totalBufElems = static_cast<int32_t>(
        2 * tilingData_->tmpBufUbSize / sizeof(ComputeT));
    LocalTensor<ComputeT> fullBuf = tmpBuf_.Get<ComputeT>(totalBufElems);

    uint32_t srcShape[] = {
        static_cast<uint32_t>(rCntCur),
        static_cast<uint32_t>(aUFA)};
    AscendC::ReduceSum<ComputeT, Pattern::Reduce::RA, true>(
        fullBuf[dstOffElems], fullBuf, srcShape, true);
}

// =====================================================================
// UpdateCache — 从 tmpBuf_[srcOffElems] 读取 reduce 结果合并到缓存树 (regbase VF)
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::UpdateCache(
    int64_t cacheID, int64_t aUbFactorAlign, int64_t srcOffElems)
{
    int32_t totalElems = static_cast<int32_t>(aUbFactorAlign);
    int32_t totalBufElems = static_cast<int32_t>(
        2 * tilingData_->tmpBufUbSize / sizeof(ComputeT));
    LocalTensor<ComputeT> fullBuf = tmpBuf_.Get<ComputeT>(totalBufElems);
    int32_t cacheBufElems = static_cast<int32_t>(
        tilingData_->cacheBufUbSize / sizeof(ComputeT));
    LocalTensor<ComputeT> cacheBuf = cacheBuf_.Get<ComputeT>(cacheBufElems);

    __ubuf__ ComputeT* srcPtr   = (__ubuf__ ComputeT*)fullBuf.GetPhyAddr() + srcOffElems;
    __ubuf__ ComputeT* cachePtr = (__ubuf__ ComputeT*)cacheBuf.GetPhyAddr();

    int32_t dimAlign  = static_cast<int32_t>(aUbFactorAlign);
    int32_t cacheIdI32 = static_cast<int32_t>(cacheID);
    uint16_t cacheIdU16 = static_cast<uint16_t>(cacheID);

    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<ComputeT> aReg, bReg;
        AscendC::Reg::MaskReg maskReg;
        uint32_t remaining = static_cast<uint32_t>(totalElems);
        uint16_t repeatTime = static_cast<uint16_t>(
            (static_cast<uint32_t>(totalElems) + kRepF32U - 1) / kRepF32U);

        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t offset = static_cast<int32_t>(i) * kRepF32;
            maskReg = AscendC::Reg::UpdateMask<ComputeT>(remaining);

            AscendC::Reg::DataCopy(aReg, srcPtr + offset);
            for (uint16_t j = 0; j < cacheIdU16; ++j) {
                int32_t jOff = offset + static_cast<int32_t>(j) * dimAlign;
                AscendC::Reg::DataCopy(bReg, cachePtr + jOff);
                AscendC::Reg::Add<ComputeT, AscendC::Reg::MaskMergeMode::ZEROING>(
                    aReg, aReg, bReg, maskReg);
            }
            int32_t dstOff = offset + cacheIdI32 * dimAlign;
            AscendC::Reg::DataCopy(cachePtr + dstOff, aReg, maskReg);
        }
    }
}

// =====================================================================
// AccumulateReduce — 非二分路径累加跨R迭代的Reduce结果 (regbase VF)
//   src = tmpBuf_[srcOffElems] (ReduceSum输出), acc = tmpBuf_[accOffElems]
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::AccumulateReduce(
    int64_t aUbFactorAlign, int64_t accOffElems, bool isFirst)
{
    int32_t totalElems = static_cast<int32_t>(aUbFactorAlign);
    int32_t totalBufElems = static_cast<int32_t>(
        2 * tilingData_->tmpBufUbSize / sizeof(ComputeT));
    LocalTensor<ComputeT> fullBuf = tmpBuf_.Get<ComputeT>(totalBufElems);

    __ubuf__ ComputeT* bufPtr = (__ubuf__ ComputeT*)fullBuf.GetPhyAddr();
    // src: ReduceSum output is at bufPtr (offset 0 of the allocated tensor)
    //   but we need to point into fullBuf at the correct offset
    //   Actually, src data was written by ReduceSum to fullBuf[dstOffElems]
    //   dstOffElems = accOffElems - aUbFactorAlign (since accOffElems = tilingOff + aUFA)
    //   and ReduceSum dst = tilingOffElems
    // But the caller passes accOffElems = tilingOffElems + aUFA
    // So src (ReduceSum output) = tilingOffElems = accOffElems - aUFA
    int64_t srcOff = accOffElems - aUbFactorAlign;

    __ubuf__ ComputeT* srcPtr = bufPtr + srcOff;
    __ubuf__ ComputeT* accPtr = bufPtr + accOffElems;

    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<ComputeT> srcReg, accReg;
        AscendC::Reg::MaskReg maskReg;
        uint32_t remaining = static_cast<uint32_t>(totalElems);
        uint16_t repeatTime = static_cast<uint16_t>(
            (static_cast<uint32_t>(totalElems) + kRepF32U - 1) / kRepF32U);

        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t offset = static_cast<int32_t>(i) * kRepF32;
            maskReg = AscendC::Reg::UpdateMask<ComputeT>(remaining);

            if (isFirst) {
                AscendC::Reg::DataCopy(srcReg, srcPtr + offset);
                AscendC::Reg::DataCopy(accPtr + offset, srcReg, maskReg);
            } else {
                AscendC::Reg::DataCopy(srcReg, srcPtr + offset);
                AscendC::Reg::DataCopy(accReg, accPtr + offset);
                AscendC::Reg::Add(accReg, accReg, srcReg, maskReg);
                AscendC::Reg::DataCopy(accPtr + offset, accReg, maskReg);
            }
        }
    }
}

// =====================================================================
// CopyInPostReduce → inQue2_ (count_sum) + inQue3_ (running_var)
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::CopyInPostReduce(
    int64_t aStart, int64_t aCntCur)
{
    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen   = static_cast<uint32_t>(aCntCur * sizeof(T));
    copyParams.srcStride  = 0;
    copyParams.dstStride  = 0;

    LocalTensor<T> dst2 = inQue2_.AllocTensor<T>();
    DataCopyPad(dst2, postReduceGM_[0][aStart], copyParams, {false, 0, 0, 0});
    inQue2_.EnQue(dst2);

    LocalTensor<T> dst3 = inQue3_.AllocTensor<T>();
    DataCopyPad(dst3, postReduceGM_[1][aStart], copyParams, {false, 0, 0, 0});
    inQue3_.EnQue(dst3);
}

// =====================================================================
// ComputePostReduce — 读取 var_sum，计算两个输出
//   varSumOffElems: 二分时=cacheBuf_树根偏移, 非二分时=tmpBuf_累加器偏移
//   invert_std = 1 / sqrt(var_sum / count_sum + ε)           → outQue1_
//   running_var_new = rv×(1-m) + var_sum/(count_sum-1)×m    → outQue2_
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::ComputePostReduce(
    int64_t varSumOffElems, int64_t aCntCur)
{
    ComputeT m   = static_cast<ComputeT>(tilingData_->momentum);
    ComputeT eps = static_cast<ComputeT>(tilingData_->epsilon);
    ComputeT one = static_cast<ComputeT>(1.0f);
    int32_t cnt  = static_cast<int32_t>(aCntCur);

    LocalTensor<T> cntSumT = inQue2_.DeQue<T>();
    LocalTensor<T> runVarT = inQue3_.DeQue<T>();

    // var_sum source: cacheBuf_ (bisection) or tmpBuf_ (non-bisection)
    __ubuf__ ComputeT* varSumPtr;
    if (needBisection_) {
        int32_t cacheBufElems = static_cast<int32_t>(
            tilingData_->cacheBufUbSize / sizeof(ComputeT));
        LocalTensor<ComputeT> cacheFull = cacheBuf_.Get<ComputeT>(cacheBufElems);
        varSumPtr = (__ubuf__ ComputeT*)cacheFull.GetPhyAddr() + varSumOffElems;
    } else {
        int32_t tmpBufElems = static_cast<int32_t>(
            2 * tilingData_->tmpBufUbSize / sizeof(ComputeT));
        LocalTensor<ComputeT> tmpFull = tmpBuf_.Get<ComputeT>(tmpBufElems);
        varSumPtr = (__ubuf__ ComputeT*)tmpFull.GetPhyAddr() + varSumOffElems;
    }
    int32_t tmpBufElems = static_cast<int32_t>(
        tilingData_->tmpBufUbSize * 2 / sizeof(ComputeT));
    LocalTensor<ComputeT> tmpFull = tmpBuf_.Get<ComputeT>(tmpBufElems);

    __ubuf__ T* cntSumPtr  = (__ubuf__ T*)cntSumT.GetPhyAddr();
    __ubuf__ T* runVarPtr  = (__ubuf__ T*)runVarT.GetPhyAddr();
    __ubuf__ ComputeT* tmpPtr = (__ubuf__ ComputeT*)tmpFull.GetPhyAddr();

    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<T> tReg;
        AscendC::Reg::RegTensor<ComputeT> varSumReg, cntSumReg, runVarReg;
        AscendC::Reg::RegTensor<ComputeT> invStdReg, onesReg, sqrtReg;
        AscendC::Reg::RegTensor<ComputeT> unbiasedReg, runVarUpdReg;
        AscendC::Reg::MaskReg maskReg;
        uint32_t remaining = static_cast<uint32_t>(cnt);
        uint16_t repeatTime = static_cast<uint16_t>(
            (static_cast<uint32_t>(cnt) + kRepF32U - 1) / kRepF32U);

        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t offset = static_cast<int32_t>(i) * kRepF32;
            maskReg = AscendC::Reg::UpdateMask<ComputeT>(remaining);

            // Load var_sum from cache
            AscendC::Reg::DataCopy(varSumReg, varSumPtr + offset);

            // Load count_sum
            if constexpr (kNeedCast) {
                AscendC::Reg::DataCopy<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    tReg, cntSumPtr + offset);
                AscendC::Reg::Cast<ComputeT, T, kCastTraitF32>(
                    cntSumReg, tReg, maskReg);
            } else {
                AscendC::Reg::DataCopy(cntSumReg, cntSumPtr + offset);
            }

            // Load running_var
            if constexpr (kNeedCast) {
                AscendC::Reg::DataCopy<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    tReg, runVarPtr + offset);
                AscendC::Reg::Cast<ComputeT, T, kCastTraitF32>(
                    runVarReg, tReg, maskReg);
            } else {
                AscendC::Reg::DataCopy(runVarReg, runVarPtr + offset);
            }

            // --- invert_std = 1 / sqrt(var_sum / count_sum + ε) ---
            AscendC::Reg::Div(invStdReg, varSumReg, cntSumReg, maskReg);
            AscendC::Reg::Adds(invStdReg, invStdReg, eps, maskReg);
            AscendC::Reg::Sqrt(sqrtReg, invStdReg, maskReg);
            AscendC::Reg::Duplicate(onesReg, 1.0f);
            AscendC::Reg::Div(invStdReg, onesReg, sqrtReg, maskReg);
            AscendC::Reg::DataCopy(tmpPtr + offset, invStdReg, maskReg);  // invStd → tmp[0]

            // --- unbiased_var = var_sum / (count_sum - 1) ---
            AscendC::Reg::Adds(cntSumReg, cntSumReg, -one, maskReg);
            AscendC::Reg::Div(unbiasedReg, varSumReg, cntSumReg, maskReg);

            // --- running_var_new = rv×(1-m) + unbiased_var×m ---
            AscendC::Reg::Muls(runVarReg, runVarReg, one - m, maskReg);
            AscendC::Reg::Muls(unbiasedReg, unbiasedReg, m, maskReg);
            AscendC::Reg::Add(runVarUpdReg, runVarReg, unbiasedReg, maskReg);
            AscendC::Reg::DataCopy(tmpPtr + cnt + offset, runVarUpdReg, maskReg);  // rvUpd → tmp[cnt]
        }
    }

    // Membase cast f32 → T, write to output queues
    LocalTensor<T> outInvStd = outQue1_.AllocTensor<T>();
    LocalTensor<T> outRunVar = outQue2_.AllocTensor<T>();
    AscendC::Cast(outInvStd, tmpFull[0], RoundMode::CAST_NONE, cnt);
    AscendC::Cast(outRunVar, tmpFull[cnt], RoundMode::CAST_NONE, cnt);

    outQue1_.EnQue<T>(outInvStd);
    outQue2_.EnQue<T>(outRunVar);
    inQue2_.FreeTensor(cntSumT);
    inQue3_.FreeTensor(runVarT);
}

// =====================================================================
// CopyOutPostReduce — DeQue + MTE3 DataCopyPad for both outputs
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::CopyOutPostReduce(
    int64_t aBlockIdx, int64_t aCntCur)
{
    int64_t aStart = tilingData_->aBlkFactor * aBlockIdx;

    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen   = static_cast<uint32_t>(aCntCur * sizeof(T));
    copyParams.srcStride  = 0;
    copyParams.dstStride  = 0;

    LocalTensor<T> src0 = outQue1_.DeQue<T>();
    DataCopyPad(reduceOutGM_[0][aStart], src0, copyParams);
    outQue1_.FreeTensor(src0);

    LocalTensor<T> src1 = outQue2_.DeQue<T>();
    DataCopyPad(reduceOutGM_[1][aStart], src1, copyParams);
    outQue2_.FreeTensor(src1);
}

#endif  // SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_NORMAL_H_
