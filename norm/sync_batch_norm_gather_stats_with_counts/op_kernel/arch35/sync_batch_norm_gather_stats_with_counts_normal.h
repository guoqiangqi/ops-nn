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
#include "op_kernel/arch35/sync_batch_norm_gather_stats_with_counts_tiling_data.h"

using namespace AscendC;

// =====================================================================
// 二分累加 utility functions (design doc 1.1.2 / 4.1.2)
// =====================================================================

__aicore__ inline uint64_t FindNearestPower2(uint64_t value)
{
    if (value == 0) {
        return 0;
    }
    if (value <= 2) {
        return 1;
    }
    if (value <= 4) {
        return 2;
    }
    const uint64_t num = value - 1;
    const uint64_t pow = 63 - AscendC::ScalarCountLeadingZero(num);
    return (static_cast<uint64_t>(1) << pow);
}

__aicore__ inline uint64_t CalLog2(uint64_t value)
{
    uint64_t res = 0;
    while (value > 1) {
        value >>= 1;
        res++;
    }
    return res;
}

__aicore__ inline uint64_t GetCacheID(int64_t idx)
{
    return AscendC::ScalarGetCountOfValue<1>(idx ^ (idx + 1)) - 1;
}


// Regbase CastTrait: b16 <-> f32 conversion
static constexpr AscendC::Reg::CastTrait kCastTraitF32 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::Reg::RoundMode::CAST_NONE
};


template <typename T>
class SyncBatchNormGatherStatsWithCountsNormal {
    using TilingData = SyncBatchNormGatherStatsWithCountsTilingDataNormal;
    using ComputeT  = float;

    static constexpr bool kNeedCast = !IsSameType<T, ComputeT>::value;
    static constexpr int32_t kRepF32 = 256 / static_cast<int32_t>(sizeof(ComputeT));  // 64
    static constexpr uint16_t kRepF32U = static_cast<uint16_t>(kRepF32);  // 64 (uint16_t for VF loop)

public:
    __aicore__ inline SyncBatchNormGatherStatsWithCountsNormal() {}

    __aicore__ inline void Init(
        GM_ADDR meanAll, GM_ADDR invStdAll, GM_ADDR countAll, GM_ADDR meanBc,
        GM_ADDR countSum, GM_ADDR runningVar,
        GM_ADDR invertStd, GM_ADDR runningVarUpd,
        GM_ADDR workspace, GM_ADDR tiling);

    __aicore__ inline void Process();

private:
    // MTE data movement (DataCopyPad)
    __aicore__ inline void CopyInPreReduceIn(
        int64_t rStart, int64_t rCntCur, int64_t aStart, int64_t aCntCur);
    __aicore__ inline void CopyInPostReduceIn(int64_t aStart, int64_t aCntCur);
    __aicore__ inline void CopyReduceOut(int64_t aBlockIdx, int64_t aCntCur);

    // Regbase VF computation (design doc 4.1 VF pseudocode)
    __aicore__ inline void ComputePreReduce(int64_t rCntCur, int64_t aCntCur);
    __aicore__ inline void ComputePreReduce2(
        int64_t rCntCur2, int64_t aCntCur, int64_t rCntCur1);
    __aicore__ inline void DuplicateTmpBuf(int64_t rCntCur);
    __aicore__ inline void ReduceSum(int64_t rCntCur);
    __aicore__ inline void UpdateCache(
        int64_t cacheID, int64_t aUbFactorAlign);
    __aicore__ inline void ComputePostReduce(int64_t cacheOffset, int64_t aCntCur);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN,  2> preReduceInQue_;   // double buffer
    TQue<QuePosition::VECIN,  1> postReduceInQue_;
    TQue<QuePosition::VECOUT, 1> reduceOutQue_;
    TBuf<QuePosition::VECCALC> tmpBuf_;
    TBuf<QuePosition::VECCALC> binaryCacheBuf_;

    GlobalTensor<T> preReduceGM_[4];   // meanAll, invStdAll, countAll, meanBc
    GlobalTensor<T> postReduceGM_[2];  // countSum, runningVar
    GlobalTensor<T> reduceOutGM_[2];   // invertStd, runningVarUpd

    const TilingData* tilingData_ = nullptr;
    int64_t blockIdx_ = 0;
};

// =====================================================================
// Init
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::Init(
    GM_ADDR meanAll, GM_ADDR invStdAll, GM_ADDR countAll, GM_ADDR meanBc,
    GM_ADDR countSum, GM_ADDR runningVar,
    GM_ADDR invertStd, GM_ADDR runningVarUpd,
    GM_ADDR /*workspace*/, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(TilingData);
    GET_TILING_DATA_WITH_STRUCT(TilingData, tilingData, tiling);
    tilingData_ = &tilingData;

    blockIdx_ = AscendC::GetBlockIdx();

    int64_t preR = tilingData_->r;
    int64_t preA = tilingData_->a;
    int64_t preElem = preR * preA;
    preReduceGM_[0].SetGlobalBuffer((__gm__ T*)meanAll,   preElem);
    preReduceGM_[1].SetGlobalBuffer((__gm__ T*)invStdAll, preElem);
    preReduceGM_[2].SetGlobalBuffer((__gm__ T*)countAll,  preElem);
    preReduceGM_[3].SetGlobalBuffer((__gm__ T*)meanBc,    preElem);

    int64_t postA = tilingData_->a;
    postReduceGM_[0].SetGlobalBuffer((__gm__ T*)countSum,   postA);
    postReduceGM_[1].SetGlobalBuffer((__gm__ T*)runningVar, postA);

    reduceOutGM_[0].SetGlobalBuffer((__gm__ T*)invertStd,     postA);
    reduceOutGM_[1].SetGlobalBuffer((__gm__ T*)runningVarUpd, postA);

    // preReduceInQue_: double buffer (2) for bisection ping/pong
    pipe.InitBuffer(preReduceInQue_,  2,
        tilingData_->preReduceUbSize * 4);
    pipe.InitBuffer(postReduceInQue_, 1,
        tilingData_->posReduceUbSize * 2);
    pipe.InitBuffer(reduceOutQue_,    1,
        tilingData_->posReduceUbSize * 2);

    pipe.InitBuffer(tmpBuf_, tilingData_->tmpBufUbSize);
    pipe.InitBuffer(binaryCacheBuf_, tilingData_->cacheBufUbSize);
}

// =====================================================================
// Process (design doc 4.1.2 -- 二分累加)
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::Process()
{
    int64_t aCnt = 0;
    int64_t aStartGM = blockIdx_ * tilingData_->aBlkFactor;
    if (aStartGM < tilingData_->a) {
        aCnt = std::min(tilingData_->a - aStartGM, tilingData_->aBlkFactor);
    }

    int64_t aLoopCnt = AscendC::CeilDiv(aCnt, tilingData_->aUbFactor);
    int64_t rLoopCnt = AscendC::CeilDiv(tilingData_->r, tilingData_->rUbFactor);

    int64_t bisectionPos  = FindNearestPower2(rLoopCnt);
    int64_t bisectionTail = rLoopCnt - bisectionPos;
    int64_t treeDepth     = CalLog2(bisectionPos) + 1;
    int64_t rUbFactor     = tilingData_->rUbFactor;
    int64_t aUbFactorAlign = tilingData_->aUbFactorAlign;

    for (int64_t i = 0; i < aLoopCnt; i++) {
        int64_t aCntCur = (i == aLoopCnt - 1)
            ? (aCnt - i * tilingData_->aUbFactor)
            : tilingData_->aUbFactor;
        int64_t aStart = aStartGM + i * tilingData_->aUbFactor;

        // Phase A: tail pairing
        for (int64_t ri = 0; ri < bisectionTail; ri++) {
            int64_t rStart0 = ri * rUbFactor;
            int64_t rStart1 = (ri + bisectionPos) * rUbFactor;
            int64_t rCntCur1 = ((ri + bisectionPos) == rLoopCnt - 1)
                ? (tilingData_->r - (ri + bisectionPos) * rUbFactor)
                : rUbFactor;

            CopyInPreReduceIn(rStart0, rUbFactor, aStart, aCntCur);
            DuplicateTmpBuf(rUbFactor);
            ComputePreReduce(rUbFactor, aCntCur);

            CopyInPreReduceIn(rStart1, rCntCur1, aStart, aCntCur);
            ComputePreReduce2(rCntCur1, aCntCur, rUbFactor);

            ReduceSum(rUbFactor);
            int64_t cacheID = GetCacheID(ri);
            UpdateCache(cacheID, aUbFactorAlign);
        }

        // Phase B: main segment independent
        for (int64_t ri = bisectionTail; ri < bisectionPos; ri++) {
            int64_t rStart = ri * rUbFactor;
            int64_t rCntCur = (ri == rLoopCnt - 1)
                ? (tilingData_->r - ri * rUbFactor)
                : rUbFactor;

            CopyInPreReduceIn(rStart, rCntCur, aStart, aCntCur);
            ComputePreReduce(rCntCur, aCntCur);

            ReduceSum(rCntCur);
            int64_t cacheID = GetCacheID(ri);
            UpdateCache(cacheID, aUbFactorAlign);
        }

        // Post-reduce
        int64_t cacheOffset = (treeDepth - 1) * aUbFactorAlign;
        CopyInPostReduceIn(aStart, aCntCur);
        ComputePostReduce(cacheOffset, aCntCur);
        CopyReduceOut(i, aCntCur);
    }
}

// =====================================================================
// CopyInPreReduceIn (MTE2 DataCopyPad -- 4 inputs)
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::CopyInPreReduceIn(
    int64_t rStart, int64_t rCntCur, int64_t aStart, int64_t aCntCur)
{
    int64_t ubPerInput = tilingData_->aUbFactor * tilingData_->rUbFactor;
    LocalTensor<T> dst = preReduceInQue_.AllocTensor<T>();
    // UB layout: [mean_all | inv_std_all | count_all | mean_broadcast]

    DataCopyParams copyParams;
    copyParams.blockCount = static_cast<uint16_t>(rCntCur);
    copyParams.blockLen   = static_cast<uint32_t>(aCntCur * sizeof(T));
    copyParams.srcStride  = static_cast<uint32_t>(tilingData_->a * sizeof(T));
    copyParams.dstStride  = static_cast<uint32_t>(tilingData_->aUbFactor * sizeof(T));

    for (int k = 0; k < 4; k++) {
        LocalTensor<T> dstK = dst[k * ubPerInput];
        int64_t gmOffset = rStart * tilingData_->a + aStart;
        DataCopyPad(dstK, preReduceGM_[k][gmOffset], copyParams, {false, 0, 0, 0});
    }
    preReduceInQue_.EnQue(dst);
}

// =====================================================================
// ComputePreReduce -- reduce前elewise计算 (regbase VF)
//   b16 input: DataCopy+DIST_UNPACK_B16 load, Reg::Cast in VEC_SCOPE
//   weighted = ((1/inv_std)² - ε + (mean - mean_bc)²) × count_all → tmpBuf_
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::ComputePreReduce(
    int64_t rCntCur, int64_t aCntCur)
{
    int64_t ubPerInput = tilingData_->aUbFactor * tilingData_->rUbFactor;

    LocalTensor<T> preIn = preReduceInQue_.DeQue<T>();
    LocalTensor<T> mean  = preIn[0 * ubPerInput];
    LocalTensor<T> invS  = preIn[1 * ubPerInput];
    LocalTensor<T> cnt   = preIn[2 * ubPerInput];
    LocalTensor<T> meanB = preIn[3 * ubPerInput];

    int64_t aUbFactorAlign = tilingData_->aUbFactorAlign;
    LocalTensor<ComputeT> buf = tmpBuf_.Get<ComputeT>(
        static_cast<int32_t>(rCntCur * aUbFactorAlign));

    int32_t totalElems = static_cast<int32_t>(rCntCur * aCntCur);
    ComputeT eps = static_cast<ComputeT>(tilingData_->epsilon);

    __ubuf__ T* invSPtr  = (__ubuf__ T*)invS.GetPhyAddr();
    __ubuf__ T* meanPtr  = (__ubuf__ T*)mean.GetPhyAddr();
    __ubuf__ T* cntPtr   = (__ubuf__ T*)cnt.GetPhyAddr();
    __ubuf__ T* meanBPtr = (__ubuf__ T*)meanB.GetPhyAddr();
    __ubuf__ ComputeT* bufPtr = (__ubuf__ ComputeT*)buf.GetPhyAddr();

    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<T> tReg;
        AscendC::Reg::RegTensor<ComputeT> invStdReg, onesReg;
        AscendC::Reg::RegTensor<ComputeT> varAllReg, varAllSqReg, varAllSqEpsReg;
        AscendC::Reg::RegTensor<ComputeT> meanReg, meanBReg, meanSubReg, meanVarReg;
        AscendC::Reg::RegTensor<ComputeT> meanVarSumReg, cntReg, weightedReg;
        AscendC::Reg::MaskReg maskReg;
        uint32_t remaining = static_cast<uint32_t>(totalElems);
        uint16_t repeatTime = static_cast<uint16_t>(
            (static_cast<uint32_t>(totalElems) + kRepF32U - 1) / kRepF32U);

        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t offset = static_cast<int32_t>(i) * kRepF32;
            maskReg = AscendC::Reg::UpdateMask<ComputeT>(remaining);

            // --- Step 1: var_all = (1/inv_std)² - ε ---
            if constexpr (kNeedCast) {
                AscendC::Reg::DataCopy<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    tReg, invSPtr + offset);
                AscendC::Reg::Cast<ComputeT, T, kCastTraitF32>(
                    invStdReg, tReg, maskReg);
            } else {
                AscendC::Reg::DataCopy(invStdReg, invSPtr + offset);
            }
            AscendC::Reg::Duplicate(onesReg, 1.0f);
            AscendC::Reg::Div(varAllReg, onesReg, invStdReg, maskReg);
            AscendC::Reg::Mul(varAllSqReg, varAllReg, varAllReg, maskReg);
            AscendC::Reg::Adds(varAllSqEpsReg, varAllSqReg, -eps, maskReg);

            // --- Step 2: diff² = (mean - mean_broadcast)² ---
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
            AscendC::Reg::Sub(meanSubReg, meanReg, meanBReg, maskReg);
            AscendC::Reg::Mul(meanVarReg, meanSubReg, meanSubReg, maskReg);

            // var + diff²
            AscendC::Reg::Add(meanVarSumReg, varAllSqEpsReg, meanVarReg, maskReg);

            // --- Step 3: weighted = above × count_all ---
            if constexpr (kNeedCast) {
                AscendC::Reg::DataCopy<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    tReg, cntPtr + offset);
                AscendC::Reg::Cast<ComputeT, T, kCastTraitF32>(
                    cntReg, tReg, maskReg);
            } else {
                AscendC::Reg::DataCopy(cntReg, cntPtr + offset);
            }
            AscendC::Reg::Mul(weightedReg, meanVarSumReg, cntReg, maskReg);

            // Store to tmpBuf_
            AscendC::Reg::DataCopy(bufPtr + offset, weightedReg, maskReg);

        }
    }

    preReduceInQue_.FreeTensor(preIn);
}

// =====================================================================
// ComputePreReduce2 -- Phase A: compute and ADD to existing tmpBuf_ (regbase VF)
//   rCntCur2: second chunk size,  rCntCur1: first chunk size (= rUbFactor)
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::ComputePreReduce2(
    int64_t rCntCur2, int64_t aCntCur, int64_t rCntCur1)
{
    int64_t ubPerInput = tilingData_->aUbFactor * tilingData_->rUbFactor;

    LocalTensor<T> preIn = preReduceInQue_.DeQue<T>();
    LocalTensor<T> mean  = preIn[0 * ubPerInput];
    LocalTensor<T> invS  = preIn[1 * ubPerInput];
    LocalTensor<T> cnt   = preIn[2 * ubPerInput];
    LocalTensor<T> meanB = preIn[3 * ubPerInput];

    int64_t aUbFactorAlign = tilingData_->aUbFactorAlign;
    LocalTensor<ComputeT> buf = tmpBuf_.Get<ComputeT>(
        static_cast<int32_t>(rCntCur1 * aUbFactorAlign));

    int32_t elemCnt2 = static_cast<int32_t>(rCntCur2 * aCntCur);
    ComputeT eps = static_cast<ComputeT>(tilingData_->epsilon);

    __ubuf__ T* invSPtr  = (__ubuf__ T*)invS.GetPhyAddr();
    __ubuf__ T* meanPtr  = (__ubuf__ T*)mean.GetPhyAddr();
    __ubuf__ T* cntPtr   = (__ubuf__ T*)cnt.GetPhyAddr();
    __ubuf__ T* meanBPtr = (__ubuf__ T*)meanB.GetPhyAddr();
    __ubuf__ ComputeT* bufPtr = (__ubuf__ ComputeT*)buf.GetPhyAddr();

    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<T> tReg;
        AscendC::Reg::RegTensor<ComputeT> invStdReg, onesReg;
        AscendC::Reg::RegTensor<ComputeT> varAllReg, varAllSqReg, varAllSqEpsReg;
        AscendC::Reg::RegTensor<ComputeT> meanReg, meanBReg, meanSubReg, meanVarReg;
        AscendC::Reg::RegTensor<ComputeT> meanVarSumReg, cntReg, weightedReg;
        AscendC::Reg::RegTensor<ComputeT> existReg;
        AscendC::Reg::MaskReg maskReg;
        uint32_t remaining = static_cast<uint32_t>(elemCnt2);
        uint16_t repeatTime = static_cast<uint16_t>(
            (static_cast<uint32_t>(elemCnt2) + kRepF32U - 1) / kRepF32U);

        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t offset = static_cast<int32_t>(i) * kRepF32;
            maskReg = AscendC::Reg::UpdateMask<ComputeT>(remaining);

            // --- Step 1: var_all = (1/inv_std)² - ε ---
            if constexpr (kNeedCast) {
                AscendC::Reg::DataCopy<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    tReg, invSPtr + offset);
                AscendC::Reg::Cast<ComputeT, T, kCastTraitF32>(
                    invStdReg, tReg, maskReg);
            } else {
                AscendC::Reg::DataCopy(invStdReg, invSPtr + offset);
            }
            AscendC::Reg::Duplicate(onesReg, 1.0f);
            AscendC::Reg::Div(varAllReg, onesReg, invStdReg, maskReg);
            AscendC::Reg::Mul(varAllSqReg, varAllReg, varAllReg, maskReg);
            AscendC::Reg::Adds(varAllSqEpsReg, varAllSqReg, -eps, maskReg);

            // --- Step 2: diff² = (mean - mean_broadcast)² ---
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
            AscendC::Reg::Sub(meanSubReg, meanReg, meanBReg, maskReg);
            AscendC::Reg::Mul(meanVarReg, meanSubReg, meanSubReg, maskReg);

            AscendC::Reg::Add(meanVarSumReg, varAllSqEpsReg, meanVarReg, maskReg);

            // --- Step 3: × count_all ---
            if constexpr (kNeedCast) {
                AscendC::Reg::DataCopy<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    tReg, cntPtr + offset);
                AscendC::Reg::Cast<ComputeT, T, kCastTraitF32>(
                    cntReg, tReg, maskReg);
            } else {
                AscendC::Reg::DataCopy(cntReg, cntPtr + offset);
            }
            AscendC::Reg::Mul(weightedReg, meanVarSumReg, cntReg, maskReg);

            // Load existing tmpBuf_ data and add
            AscendC::Reg::DataCopy(existReg, bufPtr + offset);
            AscendC::Reg::Add(weightedReg, weightedReg, existReg, maskReg);

            // Store back to tmpBuf_
            AscendC::Reg::DataCopy(bufPtr + offset, weightedReg, maskReg);

        }
    }

    preReduceInQue_.FreeTensor(preIn);
}

// =====================================================================
// DuplicateTmpBuf -- 将 tmpBuf_ 清零 (regbase VF)
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::DuplicateTmpBuf(
    int64_t rCntCur)
{
    int32_t totalElems = static_cast<int32_t>(rCntCur * tilingData_->aUbFactorAlign);
    LocalTensor<ComputeT> buf = tmpBuf_.Get<ComputeT>(totalElems);
    __ubuf__ ComputeT* bufPtr = (__ubuf__ ComputeT*)buf.GetPhyAddr();

    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<ComputeT> zeroReg;
        AscendC::Reg::MaskReg maskReg;
        AscendC::Reg::Duplicate(zeroReg, static_cast<ComputeT>(0));
        uint32_t remaining = static_cast<uint32_t>(totalElems);
        uint16_t repeatTime = static_cast<uint16_t>(
            (static_cast<uint32_t>(totalElems) + kRepF32U - 1) / kRepF32U);

        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t offset = static_cast<int32_t>(i) * kRepF32;
            maskReg = AscendC::Reg::UpdateMask<ComputeT>(remaining);
            AscendC::Reg::DataCopy(bufPtr + offset, zeroReg, maskReg);
        }
    }
}

// =====================================================================
// ReduceSum -- 对 tmpBuf_ 沿R轴reduce (membase, output overwrites input head)
//   Input:  (rCntCur, aUbFactorAlign) in tmpBuf_
//   Output: (1, aUbFactorAlign) at tmpBuf_[0]
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::ReduceSum(
    int64_t rCntCur)
{
    int32_t totalElems = static_cast<int32_t>(rCntCur * tilingData_->aUbFactorAlign);
    LocalTensor<ComputeT> buf = tmpBuf_.Get<ComputeT>(totalElems);

    ReduceSum<ComputeT, ReducePattern::Reduce::RA, false>(
        buf, buf, tilingData_->aUbFactorAlign, rCntCur);
}

// =====================================================================
// UpdateCache -- 将 reduce 结果合并到二分累加缓存树 (regbase VF)
//   cacheID: cache tree layer index
//   aUbFactorAlign: aligned A-axis size (= reduce output size in f32)
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::UpdateCache(
    int64_t cacheID, int64_t aUbFactorAlign)
{
    int32_t totalElems = static_cast<int32_t>(aUbFactorAlign);
    LocalTensor<ComputeT> srcBuf = tmpBuf_.Get<ComputeT>(totalElems);
    int32_t cacheBufElems = static_cast<int32_t>(
        tilingData_->cacheBufUbSize / sizeof(ComputeT));
    LocalTensor<ComputeT> cacheBuf = binaryCacheBuf_.Get<ComputeT>(cacheBufElems);

    __ubuf__ ComputeT* srcPtr   = (__ubuf__ ComputeT*)srcBuf.GetPhyAddr();
    __ubuf__ ComputeT* cachePtr = (__ubuf__ ComputeT*)cacheBuf.GetPhyAddr();

    int32_t dimAlign   = static_cast<int32_t>(aUbFactorAlign);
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

            // aReg = src[offset]  (reduce后的结果)
            AscendC::Reg::DataCopy(aReg, srcPtr + offset);

            // 累加缓存树中已有结果
            for (uint16_t j = 0; j < cacheIdU16; ++j) {
                int32_t jOff = offset + static_cast<int32_t>(j) * dimAlign;
                AscendC::Reg::DataCopy(bReg, cachePtr + jOff);
                AscendC::Reg::Add<ComputeT, AscendC::Reg::MaskMergeMode::ZEROING>(
                    aReg, aReg, bReg, maskReg);
            }

            // 写入缓存树 cachePtr[offset + cacheID * aUbFactorAlign]
            int32_t dstOff = offset + cacheIdI32 * dimAlign;
            AscendC::Reg::DataCopy(cachePtr + dstOff, aReg, maskReg);

        }
    }
}

// =====================================================================
// CopyInPostReduceIn (MTE2 DataCopyPad -- 2 inputs)
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::CopyInPostReduceIn(
    int64_t aStart, int64_t aCntCur)
{
    int64_t singleSz = tilingData_->posReduceUbSize / static_cast<int64_t>(sizeof(T));
    LocalTensor<T> dst = postReduceInQue_.AllocTensor<T>();
    // UB layout: [count_sum | running_var]

    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen   = static_cast<uint32_t>(aCntCur * sizeof(T));
    copyParams.srcStride  = 0;
    copyParams.dstStride  = 0;

    for (int k = 0; k < 2; k++) {
        LocalTensor<T> dstK = dst[k * singleSz];
        DataCopyPad(dstK, postReduceGM_[k][aStart], copyParams, {false, 0, 0, 0});
    }
    postReduceInQue_.EnQue(dst);
}

// =====================================================================
// ComputePostReduce -- reduce后计算
//   b16 inputs loaded via DIST_UNPACK_B16 + Reg::Cast in VEC_SCOPE
//   (avoids membase Cast that would require extra UB space)
//   invert_std = 1 / sqrt(var_sum / count_sum + ε)
//   running_var_new = running_var×(1-m) + unbiased_var×m
//   其中 unbiased_var = var_sum / (count_sum - 1)
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::ComputePostReduce(
    int64_t cacheOffset, int64_t aCntCur)
{
    ComputeT m   = static_cast<ComputeT>(tilingData_->momentum);
    ComputeT eps = static_cast<ComputeT>(tilingData_->epsilon);
    ComputeT one = static_cast<ComputeT>(1.0f);
    int32_t  cnt = static_cast<int32_t>(aCntCur);
    int64_t singleSz = tilingData_->posReduceUbSize / static_cast<int64_t>(sizeof(T));

    // DeQue postReduceIn (T type)
    LocalTensor<T> postIn  = postReduceInQue_.DeQue<T>();
    LocalTensor<T> cntSumT = postIn[0 * singleSz];
    LocalTensor<T> runVarT = postIn[1 * singleSz];

    // Read var_sum from binaryCacheBuf_ root (float32)
    int32_t cacheBufElems = static_cast<int32_t>(
        tilingData_->cacheBufUbSize / sizeof(ComputeT));
    LocalTensor<ComputeT> cacheFull = binaryCacheBuf_.Get<ComputeT>(cacheBufElems);

    // tmpBuf_ for f32 result intermediates: [invStdF32(0*cnt) | runVarUpdF32(1*cnt)]
    int32_t tmpBufElems = static_cast<int32_t>(
        tilingData_->tmpBufUbSize / sizeof(ComputeT));
    LocalTensor<ComputeT> bufFull = tmpBuf_.Get<ComputeT>(tmpBufElems);

    // Alloc output (T)
    LocalTensor<T> out = reduceOutQue_.AllocTensor<T>();

    __ubuf__ ComputeT* varSumPtr = (__ubuf__ ComputeT*)(cacheFull.GetPhyAddr()) + cacheOffset;
    __ubuf__ T* cntSumPtr = (__ubuf__ T*)cntSumT.GetPhyAddr();
    __ubuf__ T* runVarPtr = (__ubuf__ T*)runVarT.GetPhyAddr();
    __ubuf__ ComputeT* tmpPtr = (__ubuf__ ComputeT*)bufFull.GetPhyAddr();
    // tmpPtr offsets: 0*cnt=invStdF32, 1*cnt=runVarUpdF32

    int32_t cntI32 = cnt;
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<T> tReg;
        AscendC::Reg::RegTensor<ComputeT> varSumReg, cntSumReg, runVarReg;
        AscendC::Reg::RegTensor<ComputeT> invStdReg, runVarUpdReg;
        AscendC::Reg::RegTensor<ComputeT> onesReg, tmpReg;
        AscendC::Reg::MaskReg maskReg;
        uint32_t remaining = static_cast<uint32_t>(cntI32);
        uint16_t repeatTime = static_cast<uint16_t>(
            (static_cast<uint32_t>(cntI32) + kRepF32U - 1) / kRepF32U);

        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t offset = static_cast<int32_t>(i) * kRepF32;
            maskReg = AscendC::Reg::UpdateMask<ComputeT>(remaining);

            // Load var_sum from cache (always f32)
            AscendC::Reg::DataCopy(varSumReg, varSumPtr + offset);

            // Load count_sum: T → f32 via DIST_UNPACK_B16 + Cast
            if constexpr (kNeedCast) {
                AscendC::Reg::DataCopy<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    tReg, cntSumPtr + offset);
                AscendC::Reg::Cast<ComputeT, T, kCastTraitF32>(
                    cntSumReg, tReg, maskReg);
            } else {
                AscendC::Reg::DataCopy(cntSumReg, cntSumPtr + offset);
            }

            // Load running_var: T → f32 via DIST_UNPACK_B16 + Cast
            if constexpr (kNeedCast) {
                AscendC::Reg::DataCopy<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    tReg, runVarPtr + offset);
                AscendC::Reg::Cast<ComputeT, T, kCastTraitF32>(
                    runVarReg, tReg, maskReg);
            } else {
                AscendC::Reg::DataCopy(runVarReg, runVarPtr + offset);
            }

            // Step 3: invert_std = 1 / sqrt(var_sum / count_sum + ε)
            AscendC::Reg::Div(invStdReg, varSumReg, cntSumReg, maskReg);
            AscendC::Reg::Adds(invStdReg, invStdReg, eps, maskReg);
            AscendC::Reg::Sqrt(tmpReg, invStdReg, maskReg);
            AscendC::Reg::Duplicate(onesReg, 1.0f);
            AscendC::Reg::Div(invStdReg, onesReg, tmpReg, maskReg);
            // Store invStd f32 → tmpPtr[0*cnt]
            AscendC::Reg::DataCopy(tmpPtr + 0 * cntI32 + offset, invStdReg, maskReg);

            // Step 4: unbiased_var = var_sum / (count_sum - 1)
            AscendC::Reg::Adds(cntSumReg, cntSumReg, -one, maskReg);
            AscendC::Reg::Div(runVarUpdReg, varSumReg, cntSumReg, maskReg);

            // Step 5: running_var_new = running_var×(1-m) + unbiased_var×m
            AscendC::Reg::Muls(runVarReg, runVarReg, one - m, maskReg);
            AscendC::Reg::Muls(runVarUpdReg, runVarUpdReg, m, maskReg);
            AscendC::Reg::Add(runVarUpdReg, runVarReg, runVarUpdReg, maskReg);
            // Store runVarUpd f32 → tmpPtr[1*cnt]
            AscendC::Reg::DataCopy(tmpPtr + 1 * cntI32 + offset, runVarUpdReg, maskReg);

        }
    }

    // Membase: cast f32 results back to T and write to output
    LocalTensor<T> invStdT    = out[0 * singleSz];
    LocalTensor<T> runVarUpdT = out[1 * singleSz];
    AscendC::Cast(invStdT,    bufFull[0 * cnt], RoundMode::CAST_NONE, cnt);
    AscendC::Cast(runVarUpdT, bufFull[1 * cnt], RoundMode::CAST_NONE, cnt);

    reduceOutQue_.EnQue<T>(out);
    postReduceInQue_.FreeTensor(postIn);
}

// =====================================================================
// CopyReduceOut (MTE3 DataCopyPad -- 2 outputs)
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::CopyReduceOut(
    int64_t aBlockIdx, int64_t aCntCur)
{
    int64_t singleSz = tilingData_->posReduceUbSize / static_cast<int64_t>(sizeof(T));
    int64_t aStart   = tilingData_->aBlkFactor * aBlockIdx;

    LocalTensor<T> src = reduceOutQue_.DeQue<T>();

    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen   = static_cast<uint32_t>(aCntCur * sizeof(T));
    copyParams.srcStride  = 0;
    copyParams.dstStride  = 0;

    for (int k = 0; k < 2; k++) {
        LocalTensor<T> srcK = src[k * singleSz];
        DataCopyPad(reduceOutGM_[k][aStart], srcK, copyParams);
    }
    reduceOutQue_.FreeTensor(src);
}

#endif  // SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_NORMAL_H_
