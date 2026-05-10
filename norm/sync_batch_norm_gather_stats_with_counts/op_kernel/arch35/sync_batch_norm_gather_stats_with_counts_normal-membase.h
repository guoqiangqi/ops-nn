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
    __aicore__ inline void ComputePreReduce2(
        int64_t rCntCur2, int64_t aCntCur, int64_t rCntCur1);
    __aicore__ inline void DuplicateTmpBuf(int64_t rCntCur);
    __aicore__ inline void ReduceSumR(
        int64_t rCntCur, int64_t iterIdx, int64_t treeDepth);
    __aicore__ inline void CopyInPostReduceIn(int64_t aStart, int64_t aCntCur);
    __aicore__ inline void ComputePostReduce(int64_t cacheOffset, int64_t aCntCur);
    __aicore__ inline void CopyReduceOut(int64_t aBlockIdx, int64_t aCntCur);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN,  2> preReduceInQue_;   // double buffer for bisection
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

    // Set GlobalTensor for 4 preReduceIn inputs
    int64_t preR = tilingData_->r;
    int64_t preA = tilingData_->a;
    int64_t preElem = preR * preA;
    preReduceGM_[0].SetGlobalBuffer((__gm__ T*)meanAll,   preElem);
    preReduceGM_[1].SetGlobalBuffer((__gm__ T*)invStdAll, preElem);
    preReduceGM_[2].SetGlobalBuffer((__gm__ T*)countAll,  preElem);
    preReduceGM_[3].SetGlobalBuffer((__gm__ T*)meanBc,    preElem);

    // Set GlobalTensor for 2 postReduceIn inputs
    int64_t postA = tilingData_->a;
    postReduceGM_[0].SetGlobalBuffer((__gm__ T*)countSum,   postA);
    postReduceGM_[1].SetGlobalBuffer((__gm__ T*)runningVar, postA);

    // Set GlobalTensor for 2 outputs
    reduceOutGM_[0].SetGlobalBuffer((__gm__ T*)invertStd,     postA);
    reduceOutGM_[1].SetGlobalBuffer((__gm__ T*)runningVarUpd, postA);

    // Init UB buffers (design doc 4.1.1)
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
// Process (design doc 4.1.2 — 二分累加)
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

    // 二分累加 parameters
    int64_t bisectionPos  = FindNearestPower2(rLoopCnt);
    int64_t bisectionTail = rLoopCnt - bisectionPos;
    int64_t treeDepth     = CalLog2(bisectionPos) + 1;
    int64_t rUbFactor     = tilingData_->rUbFactor;

    for (int64_t i = 0; i < aLoopCnt; i++) {
        int64_t aCntCur = (i == aLoopCnt - 1)
            ? (aCnt - i * tilingData_->aUbFactor)
            : tilingData_->aUbFactor;
        int64_t aStart = aStartGM + i * tilingData_->aUbFactor;

        // Phase A: tail pairing (前 bisectionTail 次迭代)
        // 将 R[ri] 和 R[ri + bisectionPos] 配对，Add合并后做一次规约
        for (int64_t ri = 0; ri < bisectionTail; ri++) {
            int64_t rStart0 = ri * rUbFactor;
            int64_t rStart1 = (ri + bisectionPos) * rUbFactor;
            int64_t rCntCur1 = ((ri + bisectionPos) == rLoopCnt - 1)
                ? (tilingData_->r - (ri + bisectionPos) * rUbFactor)
                : rUbFactor;

            // First chunk: CopyIn → zero tmpBuf → Compute
            CopyInPreReduceIn(rStart0, rUbFactor, aStart, aCntCur);
            DuplicateTmpBuf(rUbFactor);
            ComputePreReduce(rUbFactor, aCntCur);

            // Second chunk: CopyIn → Compute + Add to tmpBuf_
            CopyInPreReduceIn(rStart1, rCntCur1, aStart, aCntCur);
            ComputePreReduce2(rCntCur1, aCntCur, rUbFactor);

            // Reduce + Cache
            ReduceSumR(rUbFactor, ri, treeDepth);
        }

        // Phase B: main segment independent (后续 bisectionPos - bisectionTail 次迭代)
        for (int64_t ri = bisectionTail; ri < bisectionPos; ri++) {
            int64_t rStart = ri * rUbFactor;
            int64_t rCntCur = (ri == rLoopCnt - 1)
                ? (tilingData_->r - ri * rUbFactor)
                : rUbFactor;

            CopyInPreReduceIn(rStart, rCntCur, aStart, aCntCur);
            ComputePreReduce(rCntCur, aCntCur);
            ReduceSumR(rCntCur, ri, treeDepth);
        }

        // Post-reduce: CopyIn → Compute → CopyOut
        // 从缓存树根节点读取最终 reduce 结果
        int64_t cacheOffset = (treeDepth - 1) * tilingData_->aUbFactorAlign;
        CopyInPostReduceIn(aStart, aCntCur);
        ComputePostReduce(cacheOffset, aCntCur);
        CopyReduceOut(i, aCntCur);
    }
}

// =====================================================================
// CopyInPreReduceIn — 搬运 PreReduce的4个输入到UB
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
// ComputePreReduce — reduce前elewise计算
//   公式: weighted = (var_all_square_ε + (mean - mean_broadcast)²) × count_all
//   结果写入 tmpBuf_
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
    //   var_all = (1/inv_std)² → var_all_square_ε = var_all - ε
    AscendC::Cast(buf, invS, RoundMode::CAST_NONE, elemCnt);
    AscendC::Reciprocal(buf, buf, elemCnt);
    AscendC::Mul(buf, buf, buf, elemCnt);
    AscendC::Subs(buf, buf, eps, elemCnt);

    // Step 2: diff² = (mean - meanBc)²
    LocalTensor<ComputeT> meanF32  = bCache[0 * elemCnt];
    LocalTensor<ComputeT> meanBF32 = bCache[1 * elemCnt];
    AscendC::Cast(meanF32,  mean,  RoundMode::CAST_NONE, elemCnt);
    AscendC::Cast(meanBF32, meanB, RoundMode::CAST_NONE, elemCnt);

    AscendC::Sub(meanF32, meanF32, meanBF32, elemCnt);   // diff in meanF32
    AscendC::Mul(meanF32, meanF32, meanF32, elemCnt);     // diff² in meanF32

    // buf = var_all_square_ε + diff²
    AscendC::Add(buf, buf, meanF32, elemCnt);

    // weighted = buf × count_all
    AscendC::Cast(meanBF32, cnt, RoundMode::CAST_NONE, elemCnt);  // reuse meanBF32
    AscendC::Mul(buf, buf, meanBF32, elemCnt);

    preReduceInQue_.FreeTensor(preIn);
}

// =====================================================================
// ComputePreReduce2 — Phase A tail: compute + ADD to existing tmpBuf_ data
//   与 ComputePreReduce 相同计算，但结果累加到 tmpBuf_ 已有数据上
//   rCntCur2: 第二块(尾块)的有效行数, rCntCur1: 第一块的行数(标准块大小)
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::ComputePreReduce2(
    int64_t rCntCur2, int64_t aCntCur, int64_t rCntCur1)
{
    int32_t elemCnt2   = static_cast<int32_t>(rCntCur2 * aCntCur);
    int64_t ubPerInput = tilingData_->aUbFactor * tilingData_->rUbFactor;

    LocalTensor<T> preIn = preReduceInQue_.DeQue<T>();
    LocalTensor<T> mean  = preIn[0 * ubPerInput];  // mean_all
    LocalTensor<T> invS  = preIn[1 * ubPerInput];  // inv_std_all
    LocalTensor<T> cnt   = preIn[2 * ubPerInput];  // count_all
    LocalTensor<T> meanB = preIn[3 * ubPerInput];  // mean_broadcast

    // Existing tmpBuf_ data from first chunk (rCntCur1 rows)
    LocalTensor<ComputeT> buf = tmpBuf_.Get<ComputeT>(
        static_cast<int32_t>(rCntCur1 * tilingData_->aUbFactorAlign));

    // Temp buffer: need 3 separate areas to avoid overwrite
    // [varWork | meanF32 | meanBF32]
    LocalTensor<ComputeT> bCache = binaryCacheBuf_.Get<ComputeT>(elemCnt2 * 3);

    ComputeT eps = static_cast<ComputeT>(tilingData_->epsilon);

    // Step 1: recover var from inv_std → varWork
    LocalTensor<ComputeT> varWork = bCache[0 * elemCnt2];
    AscendC::Cast(varWork, invS, RoundMode::CAST_NONE, elemCnt2);
    AscendC::Reciprocal(varWork, varWork, elemCnt2);
    AscendC::Mul(varWork, varWork, varWork, elemCnt2);
    AscendC::Subs(varWork, varWork, eps, elemCnt2);

    // Step 2: (mean - meanBc)²
    LocalTensor<ComputeT> meanF32  = bCache[1 * elemCnt2];
    LocalTensor<ComputeT> meanBF32 = bCache[2 * elemCnt2];
    AscendC::Cast(meanF32,  mean,  RoundMode::CAST_NONE, elemCnt2);
    AscendC::Cast(meanBF32, meanB, RoundMode::CAST_NONE, elemCnt2);
    AscendC::Sub(meanF32, meanF32, meanBF32, elemCnt2);
    AscendC::Mul(meanF32, meanF32, meanF32, elemCnt2);

    // varWork += diff²
    AscendC::Add(varWork, varWork, meanF32, elemCnt2);

    // varWork *= count
    AscendC::Cast(meanBF32, cnt, RoundMode::CAST_NONE, elemCnt2);
    AscendC::Mul(varWork, varWork, meanBF32, elemCnt2);

    // buf[0:rCntCur2][:] += varWork  (累加到 tmpBuf_ 已有数据)
    AscendC::Add(buf, buf, varWork, elemCnt2);

    preReduceInQue_.FreeTensor(preIn);
}

// =====================================================================
// DuplicateTmpBuf — 将 tmpBuf_ 清零（Phase A 使用前初始化）
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::DuplicateTmpBuf(
    int64_t rCntCur)
{
    int32_t elemCnt = static_cast<int32_t>(rCntCur * tilingData_->aUbFactorAlign);
    LocalTensor<ComputeT> buf = tmpBuf_.Get<ComputeT>(elemCnt);
    AscendC::Duplicate(buf, ComputeT(0), elemCnt);
}

// =====================================================================
// ReduceSumR — AscendC ReduceSum + 二分累加缓存树
//   treeDepth: 缓存树深度 = CalLog2(bisectionPos) + 1
// =====================================================================
template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<T>::ReduceSumR(
    int64_t rCntCur, int64_t iterIdx, int64_t treeDepth)
{
    LocalTensor<ComputeT> buf = tmpBuf_.Get<ComputeT>(
        static_cast<int32_t>(rCntCur * tilingData_->aUbFactorAlign));
    LocalTensor<ComputeT> cache = binaryCacheBuf_.Get<ComputeT>(
        static_cast<int32_t>(tilingData_->cacheBufUbSize / sizeof(ComputeT)));

    ReduceSum<ComputeT, ReducePattern::Reduce::RA, true>(
        cache, buf, tilingData_->aUbFactorAlign, rCntCur,
        iterIdx, treeDepth);
}

// =====================================================================
// CopyInPostReduceIn — 搬运 PostReduce的2个输入(count_sum, running_var)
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
// ComputePostReduce — reduce节点后的vector计算
//   Step 3: invert_std = 1 / sqrt(var_sum / count_sum + ε)
//   Step 4: unbiased_var = var_sum / (count_sum - 1)
//   Step 5: running_var_new = running_var×(1-m) + unbiased_var×m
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

    // DeQue postReduceIn
    LocalTensor<T> postIn  = postReduceInQue_.DeQue<T>();
    LocalTensor<T> cntSumT = postIn[0 * singleSz];
    LocalTensor<T> runVarT = postIn[1 * singleSz];

    // Read reduce result from binary cache tree root
    LocalTensor<ComputeT> cacheFull = binaryCacheBuf_.Get<ComputeT>(
        static_cast<int32_t>(tilingData_->cacheBufUbSize / sizeof(ComputeT)));
    LocalTensor<ComputeT> varSum = cacheFull[cacheOffset];

    // Buffers from tmpBuf_ for float32 intermediates
    LocalTensor<ComputeT> bufFull = tmpBuf_.Get<ComputeT>(
        static_cast<int32_t>(tilingData_->tmpBufUbSize / sizeof(ComputeT)));
    LocalTensor<ComputeT> cntSumF32 = bufFull[0 * cnt];      // count_sum (f32)
    LocalTensor<ComputeT> runVarF32 = bufFull[1 * cnt];      // running_var (f32)
    LocalTensor<ComputeT> work      = bufFull[2 * cnt];      // scratch

    // Cast postReduceIn from original dtype to float32
    AscendC::Cast(cntSumF32, cntSumT, RoundMode::CAST_NONE, cnt);
    AscendC::Cast(runVarF32, runVarT, RoundMode::CAST_NONE, cnt);

    // Alloc output (T)
    LocalTensor<T> out = reduceOutQue_.AllocTensor<T>();
    LocalTensor<T> invStdT    = out[0 * singleSz];
    LocalTensor<T> runVarUpdT = out[1 * singleSz];

    // Float32 views for compute (within alloc'd T memory, cast back before EnQue)
    LocalTensor<ComputeT> invStd    = work;              // reuse work
    LocalTensor<ComputeT> runVarUpd = bufFull[3 * cnt];  // another scratch

    // Step 3: invert_std = 1 / sqrt(var_sum / count_sum + ε)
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
