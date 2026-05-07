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

constexpr int32_t NORMAL_BUFFER_NUM = 1;  // no double buffer

template <typename T>
class SyncBatchNormGatherStatsWithCountsNormal {
    using TilingData = SyncBatchNormGatherStatsWithCountsTilingDataNormal;
    using ComputeT  = float;

public:
    __aicore__ inline SyncBatchNormGatherStatsWithCountsNormal() {}

    __aicore__ inline void Init(
        GM_ADDR meanAll, GM_ADDR invStdAll, GM_ADDR countAll, GM_ADDR meanBc,
        GM_ADDR countSum, GM_ADDR runningVar,
        GM_ADDR invertStd, GM_ADDR runningVarUpd,
        GM_ADDR workspace, GM_ADDR tiling);

    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyInPreReduceIn(
        int64_t rStart, int64_t rCntCur, int64_t aStart, int64_t aCntCur);
    __aicore__ inline void ComputePreReduce(int64_t rCntCur, int64_t aCntCur);
    __aicore__ inline void ReduceSumR(int64_t rCntCur, int64_t iterIdx);
    __aicore__ inline void CopyInPostReduceIn(int64_t aStart, int64_t aCntCur);
    __aicore__ inline void ComputePostReduce(int64_t cacheOffset, int64_t aCntCur);
    __aicore__ inline void CopyReduceOut(int64_t aBlockIdx, int64_t aCntCur);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN,  NORMAL_BUFFER_NUM> preReduceInQue_;
    TQue<QuePosition::VECIN,  NORMAL_BUFFER_NUM> postReduceInQue_;
    TQue<QuePosition::VECOUT, NORMAL_BUFFER_NUM> reduceOutQue_;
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
    // Tiling data
    REGISTER_TILING_DEFAULT(TilingData);
    GET_TILING_DATA_WITH_STRUCT(TilingData, tilingData, tiling);
    tilingData_ = &tilingData;

    blockIdx_ = AscendC::GetBlockIdx();

    // --- Set GlobalTensor for 4 preReduceIn inputs ---
    int64_t preR = tilingData_->r;
    int64_t preA = tilingData_->a;
    int64_t preElem = preR * preA;
    preReduceGM_[0].SetGlobalBuffer((__gm__ T*)meanAll,   preElem);
    preReduceGM_[1].SetGlobalBuffer((__gm__ T*)invStdAll, preElem);
    preReduceGM_[2].SetGlobalBuffer((__gm__ T*)countAll,  preElem);
    preReduceGM_[3].SetGlobalBuffer((__gm__ T*)meanBc,    preElem);

    // --- Set GlobalTensor for 2 postReduceIn inputs ---
    int64_t postA = tilingData_->a;
    postReduceGM_[0].SetGlobalBuffer((__gm__ T*)countSum,   postA);
    postReduceGM_[1].SetGlobalBuffer((__gm__ T*)runningVar, postA);

    // --- Set GlobalTensor for 2 outputs ---
    reduceOutGM_[0].SetGlobalBuffer((__gm__ T*)invertStd,     postA);
    reduceOutGM_[1].SetGlobalBuffer((__gm__ T*)runningVarUpd, postA);

    // --- Init UB buffers (design doc 4.1.1) ---
    pipe.InitBuffer(preReduceInQue_,  NORMAL_BUFFER_NUM,
        tilingData_->preReduceUbSize * 4);
    pipe.InitBuffer(postReduceInQue_, NORMAL_BUFFER_NUM,
        tilingData_->posReduceUbSize * 2);
    pipe.InitBuffer(reduceOutQue_,    NORMAL_BUFFER_NUM,
        tilingData_->posReduceUbSize * 2);

    pipe.InitBuffer(tmpBuf_, tilingData_->tmpBufUbSize);
    pipe.InitBuffer(binaryCacheBuf_, tilingData_->cacheBufUbSize);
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
        aCnt = std::min(tilingData_->a - aStartGM, tilingData_->aBlkFactor);
    }

    int64_t aLoopCnt = AscendC::CeilDiv(aCnt, tilingData_->aUbFactor);
    int64_t rLoopCnt = AscendC::CeilDiv(tilingData_->r, tilingData_->rUbFactor);

    for (int64_t i = 0; i < aLoopCnt; i++) {
        int64_t aCntCur = (i == aLoopCnt - 1)
            ? (aCnt - i * tilingData_->aUbFactor)
            : tilingData_->aUbFactor;
        int64_t aStart = aStartGM + i * tilingData_->aUbFactor;

        // --- R-axis loop: CopyIn → Compute → ReduceSum ---
        for (int64_t j = 0; j < rLoopCnt; j++) {
            int64_t rCntCur = (j == rLoopCnt - 1)
                ? (tilingData_->r - j * tilingData_->rUbFactor)
                : tilingData_->rUbFactor;
            int64_t rStart = j * tilingData_->rUbFactor;

            CopyInPreReduceIn(rStart, rCntCur, aStart, aCntCur);
            ComputePreReduce(rCntCur, aCntCur);
            ReduceSumR(rCntCur, j);
        }

        // --- Post-reduce: CopyIn → Compute → CopyOut ---
        int64_t cacheOffset = (AscendC::GetCacheTreeDepth(rLoopCnt) - 1)
                              * tilingData_->aUbFactorAlign;
        CopyInPostReduceIn(aStart, aCntCur);
        ComputePostReduce(cacheOffset, aCntCur);
        CopyReduceOut(i, aCntCur);
    }
}

// =====================================================================
// CopyInPreReduceIn — CopyIn: AllocTensor → DataCopyPad → EnQue
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::CopyInPreReduceIn(
    int64_t rStart, int64_t rCntCur, int64_t aStart, int64_t aCntCur)
{
    int64_t ubPerInput = tilingData_->aUbFactor * tilingData_->rUbFactor;
    LocalTensor<T> dst = preReduceInQue_.AllocTensor<T>();
    // UB layout: [mean_all | inv_std_all | count_all | mean_broadcast]
    // Each occupies ubPerInput elements

    DataCopyParams copyParams;
    copyParams.blockCount = static_cast<uint16_t>(rCntCur);
    copyParams.blockLen   = static_cast<uint32_t>(aCntCur * sizeof(T));
    copyParams.srcStride  = static_cast<uint32_t>(tilingData_->a * sizeof(T));
    copyParams.dstStride  = static_cast<uint32_t>(tilingData_->aUbFactor * sizeof(T));

    for (int k = 0; k < 4; k++) {
        // dst region for input k within the alloc'd block
        LocalTensor<T> dstK = dst[k * ubPerInput];
        int64_t gmOffset = rStart * tilingData_->a + aStart;
        // DataCopyPad with pad params: {isPad=false, leftPad=0, rightPad=0, padVal=0}
        DataCopyPad(dstK, preReduceGM_[k][gmOffset], copyParams, {false, 0, 0, 0});
    }
    preReduceInQue_.EnQue(dst);
}

// =====================================================================
// ComputePreReduce — DeQue inputs → VF compute → FreeTensor inputs
//   Step 1: var = (1/inv_std)² - ε
//   Step 2: weighted = (var + (mean - meanBc)²) × countAll → tmpBuf_
//
//   UB usage during compute:
//     tmpBuf_           : float32, holds var result (step 1) then final result
//     binaryCacheBuf_: float32, temporary for mean/meanBc cast (step 2)
//                      (binaryCacheBuf_ idle until ReduceSumR)
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::ComputePreReduce(
    int64_t rCntCur, int64_t aCntCur)
{
    int32_t elemCnt    = static_cast<int32_t>(rCntCur * aCntCur);
    int64_t ubPerInput = tilingData_->aUbFactor * tilingData_->rUbFactor;

    LocalTensor<T> preIn = preReduceInQue_.DeQue<T>();
    LocalTensor<T> mean  = preIn[0 * ubPerInput];  // mean_all
    LocalTensor<T> invS  = preIn[1 * ubPerInput];  // inv_std_all
    LocalTensor<T> cnt   = preIn[2 * ubPerInput];  // count_all
    LocalTensor<T> meanB = preIn[3 * ubPerInput];  // mean_broadcast

    // tmpBuf_: float32 for var result (step 1) and final weighted sum
    LocalTensor<ComputeT> buf = tmpBuf_.Get<ComputeT>(
        static_cast<int32_t>(rCntCur * tilingData_->aUbFactorAlign));

    // binaryCacheBuf_: float32 temp for mean/meanBc/cnt cast (step 2)
    LocalTensor<ComputeT> bCache = binaryCacheBuf_.Get<ComputeT>(elemCnt * 2);

    ComputeT eps = static_cast<ComputeT>(tilingData_->epsilon);

    // Step 1: recover var_all from inv_std
    //   Cast invS(fp16) → buf(f32) → reciprocal → square → -ε
    AscendC::Cast(buf, invS, RoundMode::CAST_NONE, elemCnt);
    AscendC::Reciprocal(buf, buf, elemCnt);
    AscendC::Mul(buf, buf, buf, elemCnt);
    AscendC::Subs(buf, buf, eps, elemCnt);

    // Step 2: diff = mean - meanBc → diff²
    //   Cast mean → bCache[0:elemCnt], meanBc → bCache[elemCnt:2*elemCnt]
    LocalTensor<ComputeT> meanF32  = bCache[0 * elemCnt];
    LocalTensor<ComputeT> meanBF32 = bCache[1 * elemCnt];
    AscendC::Cast(meanF32,  mean,  RoundMode::CAST_NONE, elemCnt);
    AscendC::Cast(meanBF32, meanB, RoundMode::CAST_NONE, elemCnt);

    AscendC::Sub(meanF32, meanF32, meanBF32, elemCnt);   // diff in meanF32
    AscendC::Mul(meanF32, meanF32, meanF32, elemCnt);     // diff² in meanF32

    // var + diff² → tmpBuf_
    AscendC::Add(buf, buf, meanF32, elemCnt);

    // Cast cnt → meanBF32 (reuse), then weighted = var_contrib × cnt
    AscendC::Cast(meanBF32, cnt, RoundMode::CAST_NONE, elemCnt);
    AscendC::Mul(buf, buf, meanBF32, elemCnt);

    preReduceInQue_.FreeTensor(preIn);
}

// =====================================================================
// ReduceSumR — AscendC ReduceSum with 二分累加
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::ReduceSumR(
    int64_t rCntCur, int64_t iterIdx)
{
    LocalTensor<ComputeT> buf = tmpBuf_.Get<ComputeT>(
        static_cast<int32_t>(rCntCur * tilingData_->aUbFactorAlign));
    int32_t cacheElems = static_cast<int32_t>(
        tilingData_->cacheBufUbSize / sizeof(ComputeT));
    LocalTensor<ComputeT> cache = binaryCacheBuf_.Get<ComputeT>(cacheElems);

    ReduceSum<ComputeT, ReducePattern::Reduce::RA, true>(
        cache, buf, tilingData_->aUbFactorAlign, rCntCur,
        iterIdx, GetCacheTreeDepth(rCntCur));
}

// =====================================================================
// CopyInPostReduceIn — CopyIn: AllocTensor → DataCopyPad → EnQue
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::CopyInPostReduceIn(
    int64_t aStart, int64_t aCntCur)
{
    int64_t singleSz = tilingData_->posReduceUbSize / static_cast<int64_t>(sizeof(T));
    LocalTensor<T> dst = postReduceInQue_.AllocTensor<T>();
    // UB layout: [count_sum | running_var], each singleSz elements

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
// ComputePostReduce — DeQue inputs → compute → AllocTensor+EnQue output
//   Step 3: invert_std = 1 / sqrt(var_sum/count_sum + ε)
//   Step 4: unbiased_var = var_sum / (count_sum - 1)
//   Step 5: running_var_new = running_var×(1-m) + unbiased_var×m
//
//   UB usage: uses tmpBuf_ as float32 temp for cntSum/runVar cast + intermediates
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::ComputePostReduce(
    int64_t cacheOffset, int64_t aCntCur)
{
    ComputeT m   = static_cast<ComputeT>(tilingData_->momentum);
    ComputeT eps = static_cast<ComputeT>(tilingData_->epsilon);
    ComputeT one = static_cast<ComputeT>(1.0f);
    int32_t  cnt = static_cast<int32_t>(aCntCur);
    int64_t singleSz  = tilingData_->posReduceUbSize / static_cast<int64_t>(sizeof(T));

    // DeQue postReduceIn (fp16)
    LocalTensor<T> postIn   = postReduceInQue_.DeQue<T>();
    LocalTensor<T> cntSumT  = postIn[0 * singleSz];
    LocalTensor<T> runVarT  = postIn[1 * singleSz];

    // Read reduce result from binary cache tree root
    int32_t cacheElems = static_cast<int32_t>(
        tilingData_->cacheBufUbSize / sizeof(ComputeT));
    LocalTensor<ComputeT> cacheFull = binaryCacheBuf_.Get<ComputeT>(cacheElems);
    LocalTensor<ComputeT> varSum = cacheFull[cacheOffset];

    // Buffers from tmpBuf_ for float32 intermediates
    LocalTensor<ComputeT> bufFull = tmpBuf_.Get<ComputeT>(
        static_cast<int32_t>(tilingData_->tmpBufUbSize / sizeof(ComputeT)));
    LocalTensor<ComputeT> cntSumF32 = bufFull[0 * cnt];      // count_sum (f32)
    LocalTensor<ComputeT> runVarF32 = bufFull[1 * cnt];      // running_var (f32)
    LocalTensor<ComputeT> work      = bufFull[2 * cnt];      // scratch area

    // Cast postReduceIn from original dtype to float32
    AscendC::Cast(cntSumF32, cntSumT, RoundMode::CAST_NONE, cnt);
    AscendC::Cast(runVarF32, runVarT, RoundMode::CAST_NONE, cnt);

    // Alloc output (T)
    LocalTensor<T> out = reduceOutQue_.AllocTensor<T>();
    LocalTensor<T> invStdT    = out[0 * singleSz];
    LocalTensor<T> runVarUpdT = out[1 * singleSz];

    // Cast output buffers to float32 view within the allocated T memory
    // (we cast back to T before EnQue)
    LocalTensor<ComputeT> invStd    = work;                      // reuse work
    LocalTensor<ComputeT> runVarUpd = bufFull[3 * cnt];          // another scratch

    // Step 3: invert_std = 1/sqrt(var_sum/count_sum + ε)
    AscendC::Div(invStd, varSum, cntSumF32, cnt);
    AscendC::Adds(invStd, invStd, eps, cnt);
    AscendC::Rsqrt(invStd, invStd, cnt);

    // Step 4: unbiased_var = var_sum / (count_sum - 1)
    AscendC::Subs(cntSumF32, cntSumF32, one, cnt);
    AscendC::Div(runVarUpd, varSum, cntSumF32, cnt);

    // Step 5: running_var_new = running_var×(1-m) + unbiased_var×m
    AscendC::Muls(runVarF32, runVarF32, one - m, cnt);
    AscendC::Muls(runVarUpd, runVarUpd, m, cnt);
    AscendC::Add(runVarUpd, runVarF32, runVarUpd, cnt);

    // Cast float32 results back to T for output
    AscendC::Cast(invStdT,    invStd,    RoundMode::CAST_NONE, cnt);
    AscendC::Cast(runVarUpdT, runVarUpd, RoundMode::CAST_NONE, cnt);

    reduceOutQue_.EnQue<T>(out);
    postReduceInQue_.FreeTensor(postIn);
}

// =====================================================================
// CopyReduceOut — DeQue → DataCopyPad → FreeTensor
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
