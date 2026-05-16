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
 * \file sync_batch_norm_gather_stats_with_counts.h
 * \brief Kernel 主类（arch35 / Ascend950 / regbase VF）
 *
 * 设计依据：sync_batch_norm_design.md §十一。
 *  - 双 pattern 路径：isTailR=0 → ARA (C≥2)；isTailR=1 → AR (C=1)
 *  - Vector 计算全部走 regbase VF（AscendC::Reg::*）
 *  - MTE 搬运用 DataCopyPad
 *  - Reduce 用 AscendC::ReduceSum + Pattern::Reduce::AR / RA
 *  - 二分累加缓存树由 cacheBuf 承担
 *
 * UB buffer 类别（详见 §6.2）：
 *  - TQue（带 EnQue/DeQue 自动管理 MTE↔V 同步）：
 *      • inQueReuse_  (VECIN,  N=2) 复用槽：pre 阶段 invStdAll/countAll；post 阶段 countSum/runningVar
 *      • inQueMean_   (VECIN,  N=1) meanAll
 *      • inQueMeanBc_ (VECIN,  N=1) meanBroadcast
 *      • outQueDt_    (VECOUT, N=2) invStd / rv_update D_T 落点
 *  - TBuf（V 内部累加 / cache tree，无 MTE 依赖）：
 *      • tmpBuf0Buf_  pre slot 0 累加；post fp32 invStd/rv_update 中间结果
 *      • tmpBuf1Buf_  pre slot 1 累加；post fp32 unbiased + ReduceSum dst
 *      • cacheBufBuf_ 16KB 二分累加缓存树
 */

#ifndef SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_H
#define SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "sync_batch_norm_gather_stats_with_counts_tiling_data.h"
#include "sync_batch_norm_gather_stats_with_counts_tiling_key.h"

namespace NsSyncBatchNormGatherStatsWithCounts {

using namespace AscendC;

// ─────────────────────────── 编译期常量 ───────────────────────────
constexpr int32_t  kBlockSize       = 32;                       // UB block size (bytes)
constexpr int32_t  kFp32PerBlock    = kBlockSize / sizeof(float);  // 8 fp32 / block
constexpr int32_t  kVfLaneFp32      = 64;                       // VL_F32, fp32 lane 数 per VF repeat
constexpr uint16_t kVfLaneFp32U     = static_cast<uint16_t>(kVfLaneFp32);
constexpr int32_t  kCacheBufBytes   = 16 * 1024;                // 二分缓存树 16KB（详见设计 §九）

// 队列深度（与 host tiling §6.1 的 UB budget 一致）
constexpr int32_t  kInQueReuseDepth = 2;                        // pre invStdAll↔countAll DB
constexpr int32_t  kInQueMeanDepth  = 1;
constexpr int32_t  kInQueBcDepth    = 1;
constexpr int32_t  kOutQueDtDepth   = 2;                        // post invStd→rv_update 流水

// Cast trait（设计 §11.5 共享常量）；扩位 / 缩位必须分别配置：
//   - b16 → fp32（扩位）：不需 round / sat
//   - fp32 → b16（缩位）：必须 round；NO_SAT
//   注：RoundMode 不在 Reg 命名空间，是顶层 AscendC::RoundMode
static constexpr AscendC::Reg::CastTrait kCastTraitB16ToF32 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_NONE};
static constexpr AscendC::Reg::CastTrait kCastTraitF32ToB16 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT};

template <typename D_T>
__aicore__ inline constexpr bool NeedCast()
{
    return !AscendC::IsSameType<D_T, float>::value;
}

template <typename T>
__aicore__ inline T MinT(T a, T b)
{
    return a < b ? a : b;
}

template <typename T>
__aicore__ inline T MaxT(T a, T b)
{
    return a > b ? a : b;
}

// ─────────────────────────── 数值工具 ───────────────────────────
// FindNearestPower2(v): ≤ v 的最大 2 的幂；v ≥ 1
__aicore__ inline int64_t FindNearestPower2(int64_t v)
{
    if (v <= 1) return 1;
    int64_t p = 1;
    while ((p << 1) <= v) {
        p <<= 1;
    }
    return p;
}

// CalLog2(x): ⌊log2(x)⌋, 用于 cacheCount 计算
__aicore__ inline int64_t CalLog2(int64_t x)
{
    int64_t r = 0;
    while ((int64_t{1} << (r + 1)) <= x) {
        r++;
    }
    return r;
}

// GetCacheID(idx): 二分累加 cache tree 层级 id（见 reduce-bisection-algorithm §2.4）
__aicore__ inline uint64_t GetCacheID(int64_t idx)
{
    return AscendC::ScalarGetCountOfValue<1>(static_cast<uint64_t>(idx ^ (idx + 1))) - 1;
}

// ============================================================================
// Kernel 主类
// ============================================================================
template <typename D_T, bool isTailR>
class SyncBatchNormGatherStatsWithCounts {
public:
    __aicore__ inline SyncBatchNormGatherStatsWithCounts() {}

    __aicore__ inline void Init(
        GM_ADDR mean_all, GM_ADDR invert_std_all, GM_ADDR count_all, GM_ADDR mean_bc,
        GM_ADDR count_sum, GM_ADDR running_var,
        GM_ADDR invert_std_out, GM_ADDR running_var_out,
        const SyncBatchNormGatherStatsWithCountsTilingData* tilingData);

    __aicore__ inline void Process();

private:
    // ─── 顶层调度 ───
    __aicore__ inline void ProcessOneAChunk(int64_t aOff, int64_t aLen);
    __aicore__ inline void ProcessOneRChunk(int64_t aOff, int64_t aLen,
                                            int64_t rChunkIdx, int32_t slot);
    __aicore__ inline void MergeTmpBuf();
    __aicore__ inline void ReduceSumOnTmpBuf0(int64_t aLen);
    __aicore__ inline void DoCaching(uint64_t cacheLevel, int64_t aLen);
    __aicore__ inline void ClearCacheTree();
    __aicore__ inline void PostElewiseAndCopyOut(int64_t aOff, int64_t aLen);

    // ─── MTE helpers ───
    __aicore__ inline void CopyInPreSlot(LocalTensor<D_T>& dstLocal,
                                         const GlobalTensor<D_T>& srcGm,
                                         int64_t gmOff, int64_t rLen, int64_t aLen);
    __aicore__ inline void CopyInVec(LocalTensor<D_T>& dstLocal,
                                     const GlobalTensor<D_T>& srcGm,
                                     int64_t gmOff, int64_t aLen);
    __aicore__ inline void CopyOutVec(GlobalTensor<D_T>& dstGm, int64_t gmOff,
                                      LocalTensor<D_T>& srcLocal, int64_t aLen);

    // ─── Vector VF helpers（§11.5 / §11.6）───
    // 约定：D_T 端 in/out 用 LocalTensor<D_T>&（来自/送往 Que）；fp32 中间值用 __ubuf__ float*（tmpBuf 内部）
    __aicore__ inline void ComputeVarSquareEpsVF(LocalTensor<D_T>& invStdAllLocal,
                                                 __ubuf__ float* dstUb,
                                                 uint32_t totalElems, float eps);
    __aicore__ inline void ComputeMeanVarAccumVF(LocalTensor<D_T>& meanAllLocal,
                                                  LocalTensor<D_T>& meanBcLocal,
                                                  __ubuf__ float* dstUb,
                                                  uint32_t totalElems);
    __aicore__ inline void ComputeMulCountAllVF(LocalTensor<D_T>& countAllLocal,
                                                 __ubuf__ float* dstUb,
                                                 uint32_t totalElems);
    __aicore__ inline void ComputeInvertStdAndUnbiasedVF(LocalTensor<D_T>& countSumLocal,
                                                          __ubuf__ float* varSumUb,
                                                          __ubuf__ float* invStdF32Ub,
                                                          __ubuf__ float* unbiasedF32Ub,
                                                          uint32_t aLen, float eps);
    __aicore__ inline void ComputeEmaUpdateVF(LocalTensor<D_T>& runningVarLocal,
                                              __ubuf__ float* unbiasedF32Ub,
                                              __ubuf__ float* outF32Ub,
                                              uint32_t aLen, float mom);
    __aicore__ inline void CastF32ToDtVF(__ubuf__ float* srcUb,
                                          LocalTensor<D_T>& dstLocal,
                                          uint32_t aLen);

    // ─── 形状一致：rSplit 方向尾段清 0（§11.2）+ tail R LastR padding 清 0（§11.1）───
    __aicore__ inline void ClearChunkExtensionVf(__ubuf__ float* base,
                                                  uint32_t aBundleEntries,
                                                  uint32_t rUbFactor,
                                                  uint32_t rLen,
                                                  uint32_t innerRProdAlign);
    __aicore__ inline void ClearTmpBuf0TailRPadVf(uint32_t validR);

    __aicore__ inline int64_t ChunkRLen(int64_t rChunkIdx) const
    {
        const int64_t rTotal = tilingData_->axisShape[1];
        const int64_t r0 = rChunkIdx * tilingData_->rUbFactor;
        const int64_t left = rTotal - r0;
        return left < tilingData_->rUbFactor ? left : tilingData_->rUbFactor;
    }

    __aicore__ inline __ubuf__ float* TmpBufSlot(int32_t slot)
    {
        return (slot == 0) ? tmpBuf0Ub_ : tmpBuf1Ub_;
    }

private:
    // ─── TilingData 指针（VF 内禁止访问；在 Init 中已 cache 为局部成员变量） ───
    const SyncBatchNormGatherStatsWithCountsTilingData* tilingData_ = nullptr;

    // ─── VF 外缓存的局部成员（[[ascendc-op-dev-rules]] §4.1：VF 不可访问类成员）───
    int64_t aUbFactor_      = 0;
    int64_t aUbFactorAlign_ = 0;
    int64_t rUbFactor_      = 0;
    int64_t cTotal_         = 0;     // 实际 C 维大小：ARA=axisShape[2]，AR=1
    int64_t kTotal_         = 0;     // = axisShape[1]
    // cacheBuf 每层 stride（fp32 lane 数）= CeilAlign(aUbFactorAlign_, kFp32PerBlock)。
    //   AR 路径 aUbFactorAlign_=1，VF DataCopy 要求 32B 对齐，cacheBuf 单独把每层 stride
    //   抬到 8 lane=32B 避免非对齐访问；ARA 路径 aUbFactorAlign_ 本就是 bsElem 倍数
    //   (fp32:8 / b16:16)，cacheLevelStride_ == aUbFactorAlign_，行为不变。
    int64_t cacheLevelStride_ = 0;
    float   eps_            = 0.0f;
    float   mom_            = 0.0f;

    // ─── GM tensors ───
    GlobalTensor<D_T> meanAllGm_;
    GlobalTensor<D_T> invertStdAllGm_;
    GlobalTensor<D_T> countAllGm_;
    GlobalTensor<D_T> meanBcGm_;
    GlobalTensor<D_T> countSumGm_;
    GlobalTensor<D_T> runningVarGm_;
    GlobalTensor<D_T> invertStdOutGm_;
    GlobalTensor<D_T> runningVarOutGm_;

    // ─── UB I/O：TQue ───
    TPipe pipe_;
    TQue<QuePosition::VECIN,  kInQueReuseDepth> inQueReuse_;   // invStdAll↔countAll（pre）/ countSum↔runningVar（post）
    TQue<QuePosition::VECIN,  kInQueMeanDepth>  inQueMean_;    // meanAll
    TQue<QuePosition::VECIN,  kInQueBcDepth>    inQueMeanBc_;  // meanBroadcast
    TQue<QuePosition::VECOUT, kOutQueDtDepth>   outQueDt_;     // invStd / rv_update D_T 落点

    // ─── UB 中间计算：TBuf ───
    TBuf<TPosition::VECCALC> tmpBuf0Buf_;     // tmpBufUbSize：pre slot 0 / post invStd or rv_update fp32
    TBuf<TPosition::VECCALC> tmpBuf1Buf_;     // tmpBufUbSize：pre slot 1 / post unbiased fp32 / ReduceSum dst
    TBuf<TPosition::VECCALC> cacheBufBuf_;    // 16KB 二分累加 cache tree

    // tmpBuf / cacheBuf 的 LocalTensor / __ubuf__ 缓存（VF 用）
    LocalTensor<float> tmpBuf0Local_;
    LocalTensor<float> tmpBuf1Local_;
    __ubuf__ float* tmpBuf0Ub_  = nullptr;
    __ubuf__ float* tmpBuf1Ub_  = nullptr;
    __ubuf__ float* cacheBufUb_ = nullptr;
};

// ============================================================================
// Init
// ============================================================================
template <typename D_T, bool isTailR>
__aicore__ inline void SyncBatchNormGatherStatsWithCounts<D_T, isTailR>::Init(
    GM_ADDR mean_all, GM_ADDR invert_std_all, GM_ADDR count_all, GM_ADDR mean_bc,
    GM_ADDR count_sum, GM_ADDR running_var,
    GM_ADDR invert_std_out, GM_ADDR running_var_out,
    const SyncBatchNormGatherStatsWithCountsTilingData* tilingData)
{
    tilingData_ = tilingData;

    // VF 外提取局部成员（[[ascendc-op-dev-rules]] §4.3）
    aUbFactor_      = tilingData_->aUbFactor;
    aUbFactorAlign_ = tilingData_->aUbFactorAlign;
    rUbFactor_      = tilingData_->rUbFactor;
    kTotal_         = tilingData_->axisShape[1];
    cTotal_         = isTailR ? int64_t{1} : tilingData_->axisShape[2];
    cacheLevelStride_ = (aUbFactorAlign_ + kFp32PerBlock - 1) / kFp32PerBlock * kFp32PerBlock;
    eps_            = tilingData_->epsilon;
    mom_            = tilingData_->momentum;

    // GM 全局张量绑定
    const int64_t preTotal = kTotal_ * cTotal_;
    meanAllGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(mean_all), preTotal);
    invertStdAllGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(invert_std_all), preTotal);
    countAllGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(count_all), preTotal);
    meanBcGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(mean_bc), preTotal);
    countSumGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(count_sum), cTotal_);
    runningVarGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(running_var), cTotal_);
    invertStdOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(invert_std_out), cTotal_);
    runningVarOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(running_var_out), cTotal_);

    // UB sizes
    const uint32_t preReduceUbSize  = static_cast<uint32_t>(tilingData_->preReduceUbSize);
    const uint32_t postReduceUbSize = static_cast<uint32_t>(tilingData_->postReduceUbSize);
    const uint32_t tmpBufUbSize     = static_cast<uint32_t>(tilingData_->tmpBufUbSize);
    const uint32_t cacheBufUbSize   = static_cast<uint32_t>(tilingData_->cacheBufUbSize);

    // ── TQue：(queue, bufNum, bytesPerBuf) ──
    pipe_.InitBuffer(inQueReuse_,   kInQueReuseDepth, preReduceUbSize);
    pipe_.InitBuffer(inQueMean_,    kInQueMeanDepth,  preReduceUbSize);
    pipe_.InitBuffer(inQueMeanBc_,  kInQueBcDepth,    preReduceUbSize);
    pipe_.InitBuffer(outQueDt_,     kOutQueDtDepth,   postReduceUbSize);

    // ── TBuf：中间计算 buffer ──
    pipe_.InitBuffer(tmpBuf0Buf_,  tmpBufUbSize);
    pipe_.InitBuffer(tmpBuf1Buf_,  tmpBufUbSize);
    pipe_.InitBuffer(cacheBufBuf_, cacheBufUbSize);

    tmpBuf0Local_ = tmpBuf0Buf_.template Get<float>();
    tmpBuf1Local_ = tmpBuf1Buf_.template Get<float>();
    tmpBuf0Ub_    = (__ubuf__ float*)tmpBuf0Local_.GetPhyAddr();
    tmpBuf1Ub_    = (__ubuf__ float*)tmpBuf1Local_.GetPhyAddr();
    cacheBufUb_   = (__ubuf__ float*)cacheBufBuf_.template Get<float>().GetPhyAddr();

    (void)cacheBufUbSize;
}

// ============================================================================
// Process
// ============================================================================
template <typename D_T, bool isTailR>
__aicore__ inline void SyncBatchNormGatherStatsWithCounts<D_T, isTailR>::Process()
{
    const int64_t blockIdx = AscendC::GetBlockIdx();
    if (blockIdx >= tilingData_->usedCoreNum) {
        return;
    }

    const int64_t aBlkStart = blockIdx * tilingData_->aBlkFactor;
    const int64_t aBlkEnd   = MinT(aBlkStart + tilingData_->aBlkFactor, cTotal_);

    // 按 aUbFactor 在 [aBlkStart, aBlkEnd) 内切 chunk；aBlkSplit == aSplit
    const int64_t aChunkCnt = (aBlkEnd - aBlkStart + aUbFactor_ - 1) / aUbFactor_;
    for (int64_t aChunkIdx = 0; aChunkIdx < aChunkCnt; ++aChunkIdx) {
        const int64_t aOff = aBlkStart + aChunkIdx * aUbFactor_;
        const int64_t aLenLeft = aBlkEnd - aOff;
        const int64_t aLen = MinT(aUbFactor_, aLenLeft);
        ProcessOneAChunk(aOff, aLen);
    }
}

template <typename D_T, bool isTailR>
__aicore__ inline void SyncBatchNormGatherStatsWithCounts<D_T, isTailR>::ProcessOneAChunk(
    int64_t aOff, int64_t aLen)
{
    ClearCacheTree();

    const int64_t rLoopCntTotal = tilingData_->rLoopCntTotal;
    const int64_t bisectionPos  = FindNearestPower2(rLoopCntTotal);
    const int64_t bisectionTail = rLoopCntTotal - bisectionPos;

    // ── Phase A：头尾配对 (i, i+bisectionPos)
    for (int64_t i = 0; i < bisectionTail; ++i) {
        const int64_t rLenMain = ChunkRLen(i);
        const int64_t rLenTail = ChunkRLen(i + bisectionPos);
        ProcessOneRChunk(aOff, aLen, i,                /*slot=*/0);
        ProcessOneRChunk(aOff, aLen, i + bisectionPos, /*slot=*/1);
        MergeTmpBuf();
        if constexpr (isTailR) {
            // §11.1.4 关键陷阱：必须用 max
            ClearTmpBuf0TailRPadVf(static_cast<uint32_t>(MaxT(rLenMain, rLenTail)));
        }
        ReduceSumOnTmpBuf0(aLen);
        DoCaching(GetCacheID(i), aLen);
    }
    // ── Phase B：主段独立
    for (int64_t i = bisectionTail; i < bisectionPos; ++i) {
        const int64_t rLenCur = ChunkRLen(i);
        ProcessOneRChunk(aOff, aLen, i, /*slot=*/0);
        if constexpr (isTailR) {
            ClearTmpBuf0TailRPadVf(static_cast<uint32_t>(rLenCur));
        }
        ReduceSumOnTmpBuf0(aLen);
        DoCaching(GetCacheID(i), aLen);
    }

    // ── Post-elewise + CopyOut
    PostElewiseAndCopyOut(aOff, aLen);
}

template <typename D_T, bool isTailR>
__aicore__ inline void SyncBatchNormGatherStatsWithCounts<D_T, isTailR>::ProcessOneRChunk(
    int64_t aOff, int64_t aLen, int64_t rChunkIdx, int32_t slot)
{
    const int64_t rLen = ChunkRLen(rChunkIdx);
    const int64_t rOff = rChunkIdx * rUbFactor_;

    // GM 偏移：ARA 用 axisStride[1]=C；AR 用 axisStride[1]=1（cTotal_==1）
    const int64_t off_kc = rOff * tilingData_->axisStride[1] + aOff;

    const uint32_t bundleElems = static_cast<uint32_t>(rLen * aUbFactorAlign_);
    __ubuf__ float* dstTmp = TmpBufSlot(slot);

    // ─── (1) invert_std_all：alloc → CopyIn → enque → deque → VF → free ───
    {
        LocalTensor<D_T> invStdLocal = inQueReuse_.template AllocTensor<D_T>();
        CopyInPreSlot(invStdLocal, invertStdAllGm_, off_kc, rLen, aLen);
        inQueReuse_.EnQue(invStdLocal);
    }
    {
        LocalTensor<D_T> invStdLocal = inQueReuse_.template DeQue<D_T>();
        ComputeVarSquareEpsVF(invStdLocal, dstTmp, bundleElems, eps_);
        inQueReuse_.FreeTensor(invStdLocal);
    }

    // ─── (2) mean_all + mean_broadcast：合并 CopyIn / 合并 VF ───
    {
        LocalTensor<D_T> meanLocal = inQueMean_.template AllocTensor<D_T>();
        LocalTensor<D_T> bcLocal   = inQueMeanBc_.template AllocTensor<D_T>();
        CopyInPreSlot(meanLocal, meanAllGm_, off_kc, rLen, aLen);
        CopyInPreSlot(bcLocal,   meanBcGm_,  off_kc, rLen, aLen);
        inQueMean_.EnQue(meanLocal);
        inQueMeanBc_.EnQue(bcLocal);
    }
    {
        LocalTensor<D_T> meanLocal = inQueMean_.template DeQue<D_T>();
        LocalTensor<D_T> bcLocal   = inQueMeanBc_.template DeQue<D_T>();
        ComputeMeanVarAccumVF(meanLocal, bcLocal, dstTmp, bundleElems);
        inQueMean_.FreeTensor(meanLocal);
        inQueMeanBc_.FreeTensor(bcLocal);
    }

    // ─── (3) count_all：复用 inQueReuse_ 第二槽 ───
    {
        LocalTensor<D_T> cntLocal = inQueReuse_.template AllocTensor<D_T>();
        CopyInPreSlot(cntLocal, countAllGm_, off_kc, rLen, aLen);
        inQueReuse_.EnQue(cntLocal);
    }
    {
        LocalTensor<D_T> cntLocal = inQueReuse_.template DeQue<D_T>();
        ComputeMulCountAllVF(cntLocal, dstTmp, bundleElems);
        inQueReuse_.FreeTensor(cntLocal);
    }

    // ─── (4) rSplit 方向 [rLen, rUbFactor) 尾段填 0（§11.2）───
    ClearChunkExtensionVf(dstTmp,
                          /*aBundleEntries=*/static_cast<uint32_t>(aUbFactorAlign_),
                          /*rUbFactor=*/    static_cast<uint32_t>(rUbFactor_),
                          /*rLen=*/         static_cast<uint32_t>(rLen),
                          /*innerRProdAlign=*/1);
}

// ============================================================================
// MTE helpers
// ============================================================================
template <typename D_T, bool isTailR>
__aicore__ inline void SyncBatchNormGatherStatsWithCounts<D_T, isTailR>::CopyInPreSlot(
    LocalTensor<D_T>& dstLocal,
    const GlobalTensor<D_T>& srcGm,
    int64_t gmOff, int64_t rLen, int64_t aLen)
{
    AscendC::DataCopyExtParams params;
    AscendC::DataCopyPadExtParams<D_T> padParams{false, 0, 0, 0};
    if constexpr (isTailR) {
        // AR (C=1)：UB = [A=1, R_inner_align]，burst 尾 = R
        params.blockCount = 1;
        params.blockLen   = static_cast<uint32_t>(rLen * sizeof(D_T));
        params.srcStride  = 0;
        params.dstStride  = 0;
    } else {
        // ARA (C≥2)：UB = [R_outer, A_inner]，burst 尾 = A
        //
        // ⚠ dstStride 必须按 aUbFactorAlign 反算，不能写死 0：
        //   kernel 后续读 tmpBuf 用 aUbFactorAlign × sizeof(D_T) 的行距，
        //   dstStride=0 让 DataCopyPad 以 CeilAlign(blockLen,32) 紧贴堆叠。
        //   aLen == aUbFactorAlign 时两者相等（典型场景）；
        //   尾核 aLen < aUbFactorAlign 时若不补 dstStride，行距塌成 CeilAlign(blockLen,32)，
        //   除第 0 行外所有 burst 都落在 kernel 读取窗口外，结果错乱（见设计 §十 尾核 case）。
        const uint32_t blockLenBytes  = static_cast<uint32_t>(aLen) * sizeof(D_T);
        const uint32_t blockLenAlign  = (blockLenBytes + kBlockSize - 1) / kBlockSize * kBlockSize;
        const uint32_t rowStrideBytes = static_cast<uint32_t>(aUbFactorAlign_) * sizeof(D_T);
        params.blockCount = static_cast<uint16_t>(rLen);
        params.blockLen   = blockLenBytes;
        params.srcStride  = static_cast<uint32_t>((cTotal_ - aLen) * sizeof(D_T));
        params.dstStride  = (rowStrideBytes - blockLenAlign) / kBlockSize;
    }
    AscendC::DataCopyPad(dstLocal, srcGm[gmOff], params, padParams);
}

template <typename D_T, bool isTailR>
__aicore__ inline void SyncBatchNormGatherStatsWithCounts<D_T, isTailR>::CopyInVec(
    LocalTensor<D_T>& dstLocal,
    const GlobalTensor<D_T>& srcGm,
    int64_t gmOff, int64_t aLen)
{
    AscendC::DataCopyExtParams params;
    AscendC::DataCopyPadExtParams<D_T> padParams{false, 0, 0, 0};
    params.blockCount = 1;
    params.blockLen   = static_cast<uint32_t>(aLen * sizeof(D_T));
    params.srcStride  = 0;
    params.dstStride  = 0;
    AscendC::DataCopyPad(dstLocal, srcGm[gmOff], params, padParams);
}

template <typename D_T, bool isTailR>
__aicore__ inline void SyncBatchNormGatherStatsWithCounts<D_T, isTailR>::CopyOutVec(
    GlobalTensor<D_T>& dstGm, int64_t gmOff,
    LocalTensor<D_T>& srcLocal, int64_t aLen)
{
    AscendC::DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen   = static_cast<uint32_t>(aLen * sizeof(D_T));
    params.srcStride  = 0;
    params.dstStride  = 0;
    AscendC::DataCopyPad(dstGm[gmOff], srcLocal, params);
}

// ============================================================================
// Vector VF helpers — §11.5 / §11.6
// ============================================================================

// ── §11.5.1：invert_std_all → 1/x → x² → −ε ──
template <typename D_T, bool isTailR>
__aicore__ inline void SyncBatchNormGatherStatsWithCounts<D_T, isTailR>::ComputeVarSquareEpsVF(
    LocalTensor<D_T>& invStdAllLocal, __ubuf__ float* dstUb, uint32_t totalElems, float eps)
{
    if (totalElems == 0) return;
    __ubuf__ D_T* invStdAllUb = (__ubuf__ D_T*)invStdAllLocal.GetPhyAddr();

    uint32_t remaining = totalElems;
    uint16_t repeatTime = static_cast<uint16_t>((totalElems + kVfLaneFp32U - 1) / kVfLaneFp32U);

    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<float> f32Reg;
        AscendC::Reg::RegTensor<float> oneReg;
        AscendC::Reg::RegTensor<D_T>   srcReg;
        AscendC::Reg::MaskReg          maskReg;
        AscendC::Reg::Duplicate(oneReg, 1.0f);

        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t offset = static_cast<int32_t>(i) * kVfLaneFp32;
            maskReg = AscendC::Reg::UpdateMask<float>(remaining);

            if constexpr (NeedCast<D_T>()) {
                AscendC::Reg::DataCopy<D_T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    srcReg, invStdAllUb + offset);
                AscendC::Reg::Cast<float, D_T, kCastTraitB16ToF32>(f32Reg, srcReg, maskReg);
            } else {
                AscendC::Reg::DataCopy(f32Reg, reinterpret_cast<__ubuf__ float*>(invStdAllUb) + offset);
            }

            // 1/x → x² → −ε
            AscendC::Reg::Div(f32Reg, oneReg, f32Reg, maskReg);
            AscendC::Reg::Mul(f32Reg, f32Reg, f32Reg, maskReg);
            AscendC::Reg::Adds(f32Reg, f32Reg, -eps, maskReg);

            AscendC::Reg::DataCopy(dstUb + offset, f32Reg, maskReg);
        }
    }
}

// ── §11.5.2：(mean_all − mean_bc)² += tmpBuf ──
template <typename D_T, bool isTailR>
__aicore__ inline void SyncBatchNormGatherStatsWithCounts<D_T, isTailR>::ComputeMeanVarAccumVF(
    LocalTensor<D_T>& meanAllLocal, LocalTensor<D_T>& meanBcLocal,
    __ubuf__ float* dstUb, uint32_t totalElems)
{
    if (totalElems == 0) return;
    __ubuf__ D_T* meanAllUb = (__ubuf__ D_T*)meanAllLocal.GetPhyAddr();
    __ubuf__ D_T* meanBcUb  = (__ubuf__ D_T*)meanBcLocal.GetPhyAddr();

    uint32_t remaining = totalElems;
    uint16_t repeatTime = static_cast<uint16_t>((totalElems + kVfLaneFp32U - 1) / kVfLaneFp32U);

    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<float> meanF32, bcF32, dstF32;
        AscendC::Reg::RegTensor<D_T>   meanSrc, bcSrc;
        AscendC::Reg::MaskReg          maskReg;

        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t offset = static_cast<int32_t>(i) * kVfLaneFp32;
            maskReg = AscendC::Reg::UpdateMask<float>(remaining);

            if constexpr (NeedCast<D_T>()) {
                AscendC::Reg::DataCopy<D_T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    meanSrc, meanAllUb + offset);
                AscendC::Reg::DataCopy<D_T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    bcSrc, meanBcUb + offset);
                AscendC::Reg::Cast<float, D_T, kCastTraitB16ToF32>(meanF32, meanSrc, maskReg);
                AscendC::Reg::Cast<float, D_T, kCastTraitB16ToF32>(bcF32,   bcSrc,   maskReg);
            } else {
                AscendC::Reg::DataCopy(meanF32, reinterpret_cast<__ubuf__ float*>(meanAllUb) + offset);
                AscendC::Reg::DataCopy(bcF32,   reinterpret_cast<__ubuf__ float*>(meanBcUb)  + offset);
            }

            AscendC::Reg::Sub(meanF32, meanF32, bcF32, maskReg);
            AscendC::Reg::Mul(meanF32, meanF32, meanF32, maskReg);

            AscendC::Reg::DataCopy(dstF32, dstUb + offset);
            AscendC::Reg::Add(dstF32, dstF32, meanF32, maskReg);
            AscendC::Reg::DataCopy(dstUb + offset, dstF32, maskReg);
        }
    }
}

// ── §11.5.3：×= count_all ──
template <typename D_T, bool isTailR>
__aicore__ inline void SyncBatchNormGatherStatsWithCounts<D_T, isTailR>::ComputeMulCountAllVF(
    LocalTensor<D_T>& countAllLocal, __ubuf__ float* dstUb, uint32_t totalElems)
{
    if (totalElems == 0) return;
    __ubuf__ D_T* countAllUb = (__ubuf__ D_T*)countAllLocal.GetPhyAddr();

    uint32_t remaining = totalElems;
    uint16_t repeatTime = static_cast<uint16_t>((totalElems + kVfLaneFp32U - 1) / kVfLaneFp32U);

    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<float> cntF32, dstF32;
        AscendC::Reg::RegTensor<D_T>   cntSrc;
        AscendC::Reg::MaskReg          maskReg;

        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t offset = static_cast<int32_t>(i) * kVfLaneFp32;
            maskReg = AscendC::Reg::UpdateMask<float>(remaining);

            if constexpr (NeedCast<D_T>()) {
                AscendC::Reg::DataCopy<D_T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    cntSrc, countAllUb + offset);
                AscendC::Reg::Cast<float, D_T, kCastTraitB16ToF32>(cntF32, cntSrc, maskReg);
            } else {
                AscendC::Reg::DataCopy(cntF32, reinterpret_cast<__ubuf__ float*>(countAllUb) + offset);
            }

            AscendC::Reg::DataCopy(dstF32, dstUb + offset);
            AscendC::Reg::Mul(dstF32, dstF32, cntF32, maskReg);
            AscendC::Reg::DataCopy(dstUb + offset, dstF32, maskReg);
        }
    }
}

// ── §11.6.1：invert_std 链 + 准备 unbiased ──
template <typename D_T, bool isTailR>
__aicore__ inline void
SyncBatchNormGatherStatsWithCounts<D_T, isTailR>::ComputeInvertStdAndUnbiasedVF(
    LocalTensor<D_T>& countSumLocal,
    __ubuf__ float* varSumUb,
    __ubuf__ float* invStdF32Ub, __ubuf__ float* unbiasedF32Ub,
    uint32_t aLen, float eps)
{
    if (aLen == 0) return;
    __ubuf__ D_T* countSumUb = (__ubuf__ D_T*)countSumLocal.GetPhyAddr();

    uint32_t remaining = aLen;
    uint16_t repeatTime = static_cast<uint16_t>((aLen + kVfLaneFp32U - 1) / kVfLaneFp32U);

    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<float> varReg, cntReg, invReg, unbReg, oneReg;
        AscendC::Reg::RegTensor<D_T>   cntSrc;
        AscendC::Reg::MaskReg          maskReg;
        AscendC::Reg::Duplicate(oneReg, 1.0f);

        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t offset = static_cast<int32_t>(i) * kVfLaneFp32;
            maskReg = AscendC::Reg::UpdateMask<float>(remaining);

            AscendC::Reg::DataCopy(varReg, varSumUb + offset);
            if constexpr (NeedCast<D_T>()) {
                AscendC::Reg::DataCopy<D_T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    cntSrc, countSumUb + offset);
                AscendC::Reg::Cast<float, D_T, kCastTraitB16ToF32>(cntReg, cntSrc, maskReg);
            } else {
                AscendC::Reg::DataCopy(cntReg, reinterpret_cast<__ubuf__ float*>(countSumUb) + offset);
            }

            // 分支 A：invert_std = 1 / √(varSum / count_sum + ε)
            AscendC::Reg::Div(invReg, varReg, cntReg, maskReg);
            AscendC::Reg::Adds(invReg, invReg, eps, maskReg);
            AscendC::Reg::Sqrt(invReg, invReg, maskReg);
            AscendC::Reg::Div(invReg, oneReg, invReg, maskReg);
            AscendC::Reg::DataCopy(invStdF32Ub + offset, invReg, maskReg);

            // 分支 B：unbiased = varSum / (count_sum − 1)
            AscendC::Reg::Adds(cntReg, cntReg, -1.0f, maskReg);
            AscendC::Reg::Div(unbReg, varReg, cntReg, maskReg);
            AscendC::Reg::DataCopy(unbiasedF32Ub + offset, unbReg, maskReg);
        }
    }
}

// ── §11.6.2：EMA 融合 (1-m)*rv + m*unbiased ──
template <typename D_T, bool isTailR>
__aicore__ inline void SyncBatchNormGatherStatsWithCounts<D_T, isTailR>::ComputeEmaUpdateVF(
    LocalTensor<D_T>& runningVarLocal, __ubuf__ float* unbiasedF32Ub,
    __ubuf__ float* outF32Ub, uint32_t aLen, float mom)
{
    if (aLen == 0) return;
    __ubuf__ D_T* runningVarUb = (__ubuf__ D_T*)runningVarLocal.GetPhyAddr();

    const float oneMinusMom = 1.0f - mom;
    uint32_t remaining = aLen;
    uint16_t repeatTime = static_cast<uint16_t>((aLen + kVfLaneFp32U - 1) / kVfLaneFp32U);

    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<float> rvF32, unbReg, outReg;
        AscendC::Reg::RegTensor<D_T>   rvSrc;
        AscendC::Reg::MaskReg          maskReg;

        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t offset = static_cast<int32_t>(i) * kVfLaneFp32;
            maskReg = AscendC::Reg::UpdateMask<float>(remaining);

            if constexpr (NeedCast<D_T>()) {
                AscendC::Reg::DataCopy<D_T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    rvSrc, runningVarUb + offset);
                AscendC::Reg::Cast<float, D_T, kCastTraitB16ToF32>(rvF32, rvSrc, maskReg);
            } else {
                AscendC::Reg::DataCopy(rvF32, reinterpret_cast<__ubuf__ float*>(runningVarUb) + offset);
            }
            AscendC::Reg::DataCopy(unbReg, unbiasedF32Ub + offset);

            AscendC::Reg::Muls(rvF32,  rvF32,  oneMinusMom, maskReg);
            AscendC::Reg::Muls(unbReg, unbReg, mom,         maskReg);
            AscendC::Reg::Add (outReg, rvF32,  unbReg,      maskReg);

            AscendC::Reg::DataCopy(outF32Ub + offset, outReg, maskReg);
        }
    }
}

// ── §11.6.3：fp32 → D_T 写入 outDt LocalTensor ──
// 仅 NeedCast<D_T>() 路径调用；fp32 D_T 直接走 outQue 的 fp32 视图，不进这里。
//
// ⚠ b16 store 必须用 StoreDist::DIST_PACK_B32：
//   Cast<b16, float, RegLayout::ZERO> 把 64 个 b16 结果放在每个 fp32 lane 的低 16 位
//   （即偶数 b16 lane 0/2/4/...，奇数 b16 lane 是 0）。
//   默认 StoreDist::DIST_NORM 当作 dense b16 (128 lane) 输出，
//   会把奇数 lane 的 0 混入 UB —— 表现为输出 idx 0 正确、idx 1.. 起全错。
//   DIST_PACK_B32 把 b16 从 fp32-slot lane 重新打包成 dense b16 写到 UB。
//   配对：LoadDist::DIST_UNPACK_B16（load）↔ StoreDist::DIST_PACK_B32（store）。
template <typename D_T, bool isTailR>
__aicore__ inline void SyncBatchNormGatherStatsWithCounts<D_T, isTailR>::CastF32ToDtVF(
    __ubuf__ float* srcUb, LocalTensor<D_T>& dstLocal, uint32_t aLen)
{
    if (aLen == 0) return;
    __ubuf__ D_T* dstUb = (__ubuf__ D_T*)dstLocal.GetPhyAddr();

    uint32_t remaining = aLen;
    uint16_t repeatTime = static_cast<uint16_t>((aLen + kVfLaneFp32U - 1) / kVfLaneFp32U);

    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<float> f32Reg;
        AscendC::Reg::RegTensor<D_T>   dstReg;
        AscendC::Reg::MaskReg          maskReg;
        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t offset = static_cast<int32_t>(i) * kVfLaneFp32;
            maskReg = AscendC::Reg::UpdateMask<float>(remaining);
            AscendC::Reg::DataCopy(f32Reg, srcUb + offset);
            AscendC::Reg::Cast<D_T, float, kCastTraitF32ToB16>(dstReg, f32Reg, maskReg);
            AscendC::Reg::DataCopy<D_T, AscendC::Reg::StoreDist::DIST_PACK_B32>(
                dstUb + offset, dstReg, maskReg);
        }
    }
}

// ============================================================================
// 形状一致清零（§11.1 / §11.2）
// ============================================================================

// ── §11.2：rSplit 方向 [rLen, rUbFactor) 段填 0 ──
// 两条 pattern 几何不同，必须分流：
//   - AR  (isTailR=1, A 外、R 内)：每个 A entry 内部 R 方向 [rLen, rUbFactor) 段清零
//   - ARA (isTailR=0, R 外、A 内)：rows [rLen, rUbFactor) 在 tmpBuf 里是连续区，
//                                  起点 rLen*aBundleEntries，长度 (rUbFactor-rLen)*aBundleEntries
// 本算子 innerRProdAlign == 1, aBundleEntries = aUbFactorAlign_
template <typename D_T, bool isTailR>
__aicore__ inline void SyncBatchNormGatherStatsWithCounts<D_T, isTailR>::ClearChunkExtensionVf(
    __ubuf__ float* base, uint32_t aBundleEntries,
    uint32_t rUbFactor, uint32_t rLen, uint32_t innerRProdAlign)
{
    if (rLen >= rUbFactor) return;   // full chunk，零开销 early return

    if constexpr (isTailR) {
        // ── AR (A 外、R 内)：a 外环 stride = rUbFactor*innerRProdAlign ──
        const uint32_t extStart = rLen * innerRProdAlign;
        const uint32_t extLanes = (rUbFactor - rLen) * innerRProdAlign;
        const uint32_t aStride  = rUbFactor * innerRProdAlign;
        const uint32_t repPerA  = (extLanes + kVfLaneFp32 - 1) / kVfLaneFp32;
        const uint16_t aU16     = static_cast<uint16_t>(aBundleEntries);
        const uint16_t rU16     = static_cast<uint16_t>(repPerA);

        __VEC_SCOPE__ {
            AscendC::Reg::RegTensor<float> zeroReg;
            AscendC::Reg::Duplicate(zeroReg, 0.0f);

            for (uint16_t a = 0; a < aU16; ++a) {
                int32_t aOff = static_cast<int32_t>(a) * static_cast<int32_t>(aStride);
                uint32_t remaining = extLanes;
                for (uint16_t r = 0; r < rU16; ++r) {
                    int32_t rOff = static_cast<int32_t>(r) * kVfLaneFp32;
                    auto mask = AscendC::Reg::UpdateMask<float>(remaining);
                    AscendC::Reg::DataCopy(base + aOff + static_cast<int32_t>(extStart) + rOff,
                                           zeroReg, mask);
                }
            }
        }
    } else {
        // ── ARA (R 外、A 内)：尾段是连续 (rUbFactor-rLen)*aBundleEntries 个 fp32 ──
        (void)innerRProdAlign;     // ARA 路径用不到
        const uint32_t startOff   = rLen * aBundleEntries;
        const uint32_t totalLanes = (rUbFactor - rLen) * aBundleEntries;
        const uint16_t repeatTime = static_cast<uint16_t>(
            (totalLanes + kVfLaneFp32U - 1) / kVfLaneFp32U);
        uint32_t remaining = totalLanes;

        __VEC_SCOPE__ {
            AscendC::Reg::RegTensor<float> zeroReg;
            AscendC::Reg::Duplicate(zeroReg, 0.0f);
            for (uint16_t i = 0; i < repeatTime; ++i) {
                int32_t offset = static_cast<int32_t>(i) * kVfLaneFp32;
                auto mask = AscendC::Reg::UpdateMask<float>(remaining);
                AscendC::Reg::DataCopy(base + static_cast<int32_t>(startOff) + offset,
                                       zeroReg, mask);
            }
        }
    }
}

// ── §11.1：tail R 时每行末尾 padding 段清 0（LastR 方向） ──
template <typename D_T, bool isTailR>
__aicore__ inline void SyncBatchNormGatherStatsWithCounts<D_T, isTailR>::ClearTmpBuf0TailRPadVf(
    uint32_t validR)
{
    if constexpr (!isTailR) {
        (void)validR;
        return;
    }
    constexpr uint32_t BS_INPUT = kBlockSize / sizeof(D_T);   // b16=16，fp32=8
    const uint32_t rowStride = (validR + BS_INPUT - 1) / BS_INPUT * BS_INPUT;
    if (validR >= rowStride) return;

    const uint32_t partialBlockIdx     = validR / kFp32PerBlock;
    const uint32_t partialStartInBlock = validR % kFp32PerBlock;
    const uint32_t padEnd              = rowStride - partialBlockIdx * kFp32PerBlock;

    const uint16_t rowCntU16  = static_cast<uint16_t>(aUbFactorAlign_);
    const int32_t  rowStrideI = static_cast<int32_t>(rUbFactor_);  // tmpBuf 行间距 = rUbFactor
    const int32_t  windowOff  = static_cast<int32_t>(partialBlockIdx * kFp32PerBlock);

    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<float> zeroReg;
        AscendC::Reg::Duplicate(zeroReg, 0.0f);

        uint32_t cntEnd   = padEnd;
        uint32_t cntStart = partialStartInBlock;
        auto maskEnd   = AscendC::Reg::UpdateMask<float>(cntEnd);
        auto maskStart = AscendC::Reg::UpdateMask<float>(cntStart);
        auto allMask   = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::MaskReg notStart, padMask;
        AscendC::Reg::Not(notStart, maskStart, allMask);
        AscendC::Reg::And(padMask, maskEnd, notStart, allMask);

        for (uint16_t row = 0; row < rowCntU16; ++row) {
            int32_t rowOff = static_cast<int32_t>(row) * rowStrideI;
            AscendC::Reg::DataCopy(tmpBuf0Ub_ + rowOff + windowOff, zeroReg, padMask);
        }
    }
}

// ============================================================================
// MergeTmpBuf / ReduceSum / Caching / PostElewise
// ============================================================================

// MergeTmpBuf: tmpBuf0 += tmpBuf1（按 padded 大小 rUbFactor × aUbFactorAlign 全部位置）
template <typename D_T, bool isTailR>
__aicore__ inline void SyncBatchNormGatherStatsWithCounts<D_T, isTailR>::MergeTmpBuf()
{
    const uint32_t totalElems = static_cast<uint32_t>(rUbFactor_ * aUbFactorAlign_);
    if (totalElems == 0) return;
    uint32_t remaining = totalElems;
    uint16_t repeatTime = static_cast<uint16_t>((totalElems + kVfLaneFp32U - 1) / kVfLaneFp32U);

    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<float> a, b;
        AscendC::Reg::MaskReg maskReg;
        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t offset = static_cast<int32_t>(i) * kVfLaneFp32;
            maskReg = AscendC::Reg::UpdateMask<float>(remaining);
            AscendC::Reg::DataCopy(a, tmpBuf0Ub_ + offset);
            AscendC::Reg::DataCopy(b, tmpBuf1Ub_ + offset);
            AscendC::Reg::Add(a, a, b, maskReg);
            AscendC::Reg::DataCopy(tmpBuf0Ub_ + offset, a, maskReg);
        }
    }
}

template <typename D_T, bool isTailR>
__aicore__ inline void SyncBatchNormGatherStatsWithCounts<D_T, isTailR>::ReduceSumOnTmpBuf0(
    int64_t aLen)
{
    (void)aLen;
    // ReduceSum src/dst 不可重叠（[[ascendc-op-dev-rules]] §6.4）
    //   src = tmpBuf0（merged result）；dst = tmpBuf1（merge 已吸收，安全覆盖）
    //
    // srcShape 顺序与 pattern 选择都需匹配 UB 物理布局，否则要么算错、要么走慢路径：
    //   - ARA (isTailR=0)：UB = [K_outer, C_inner]，K 是外轴 → Pattern::RA, srcShape={K, C}
    //   - AR  (isTailR=1)：UB = [1_outer, K_inner]，K 是内轴 → Pattern::AR, srcShape={1, K}
    //     （内轴归约可走 srcShape[1]*sizeof(T)%32==0 的对齐快速路径）
    if constexpr (isTailR) {
        uint32_t srcShape[] = {static_cast<uint32_t>(aUbFactorAlign_),  // outer = 1
                               static_cast<uint32_t>(rUbFactor_)};       // inner = K
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, /*isReuseSource=*/true>(
            tmpBuf1Local_, tmpBuf0Local_, srcShape, /*srcInnerPad=*/true);
    } else {
        uint32_t srcShape[] = {static_cast<uint32_t>(rUbFactor_),         // outer = K
                               static_cast<uint32_t>(aUbFactorAlign_)};    // inner = C
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, /*isReuseSource=*/true>(
            tmpBuf1Local_, tmpBuf0Local_, srcShape, /*srcInnerPad=*/true);
    }
}

// 二分缓存树：把 ReduceSum dst (tmpBuf1 前 aUbFactorAlign 个 lane) 写入 cacheBuf 的 cacheLevel 层
//   算法见 reduce-bisection-algorithm.md §3.2：
//     for j in [0, cacheLevel)：当前结果 += cache[j]
//     cache[cacheLevel] = 当前结果（覆盖）
//   →   level 0 直接覆盖写；高层吸收所有低层后覆盖写
template <typename D_T, bool isTailR>
__aicore__ inline void SyncBatchNormGatherStatsWithCounts<D_T, isTailR>::DoCaching(
    uint64_t cacheLevel, int64_t aLen)
{
    (void)aLen;
    // laneN：valid lane 数（reduce 后 A bundle 真实大小）；用于 mask / repeatTime
    // levelStride：cacheBuf 每层 stride，CeilAlign 到 32B（kFp32PerBlock=8 lane）
    //   VF DataCopy 强制 32B 对齐；AR 下 aUbFactorAlign_=1 不能直接当 stride 用，
    //   否则 cacheBufUb_ + cacheLevel*1 非对齐，HW 访存出错。
    const uint32_t laneN       = static_cast<uint32_t>(aUbFactorAlign_);
    const int32_t  levelStride = static_cast<int32_t>(cacheLevelStride_);
    if (laneN == 0) return;
    const int32_t levelOff = static_cast<int32_t>(cacheLevel) * levelStride;

    uint32_t remaining = laneN;
    uint16_t repeatTime = static_cast<uint16_t>((laneN + kVfLaneFp32U - 1) / kVfLaneFp32U);

    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<float> aReg, bReg;
        AscendC::Reg::MaskReg maskReg;
        const uint16_t cacheLvlU16 = static_cast<uint16_t>(cacheLevel);

        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t offset = static_cast<int32_t>(i) * kVfLaneFp32;
            maskReg = AscendC::Reg::UpdateMask<float>(remaining);

            // 1) 加载本轮 ReduceSum 结果
            AscendC::Reg::DataCopy(aReg, tmpBuf1Ub_ + offset);

            // 2) 吸收所有低层 cache[0..cacheLevel-1]
            for (uint16_t j = 0; j < cacheLvlU16; ++j) {
                int32_t jOff = static_cast<int32_t>(j) * levelStride + offset;
                AscendC::Reg::DataCopy(bReg, cacheBufUb_ + jOff);
                AscendC::Reg::Add(aReg, aReg, bReg, maskReg);
            }

            // 3) 覆盖写入 cache[cacheLevel]
            AscendC::Reg::DataCopy(cacheBufUb_ + levelOff + offset, aReg, maskReg);
        }
    }
}

// ClearCacheTree: 把 cacheBuf 全清 0（每个 aChunk 一次）
template <typename D_T, bool isTailR>
__aicore__ inline void SyncBatchNormGatherStatsWithCounts<D_T, isTailR>::ClearCacheTree()
{
    const uint32_t totalLanes = kCacheBufBytes / sizeof(float);
    uint32_t remaining = totalLanes;
    uint16_t repeatTime = static_cast<uint16_t>((totalLanes + kVfLaneFp32U - 1) / kVfLaneFp32U);
    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<float> zeroReg;
        AscendC::Reg::MaskReg maskReg;
        AscendC::Reg::Duplicate(zeroReg, 0.0f);
        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t offset = static_cast<int32_t>(i) * kVfLaneFp32;
            maskReg = AscendC::Reg::UpdateMask<float>(remaining);
            AscendC::Reg::DataCopy(cacheBufUb_ + offset, zeroReg, maskReg);
        }
    }
}

// ─── Post-elewise + CopyOut ───
//
// 流水：
//   alloc countSum → CopyIn → enque → deque
//     → alloc out(invStd) → ComputeInvertStdAndUnbiasedVF（写 fp32 → tmpBuf0 / outQue 视图）
//     → (b16 only) Cast fp32 → out → enque → free countSum
//   alloc out(invStd) → deque → CopyOut → free
//   alloc rv → CopyIn → enque → deque
//     → alloc out(rv_upd) → ComputeEmaUpdateVF
//     → (b16 only) Cast → enque → free rv
//   alloc out(rv_upd) → deque → CopyOut → free
template <typename D_T, bool isTailR>
__aicore__ inline void SyncBatchNormGatherStatsWithCounts<D_T, isTailR>::PostElewiseAndCopyOut(
    int64_t aOff, int64_t aLen)
{
    const int64_t bisectionPos = FindNearestPower2(tilingData_->rLoopCntTotal);
    const int64_t treeDepth    = CalLog2(bisectionPos) + 1;
    // rootOff 用 cacheLevelStride_（与 DoCaching 一致），AR 路径下 stride=8 而非
    // aUbFactorAlign_=1，否则 cacheBuf 根偏移非 32B 对齐。
    const int32_t rootOff      = static_cast<int32_t>((treeDepth - 1) * cacheLevelStride_);
    __ubuf__ float* varSumUb   = cacheBufUb_ + rootOff;
    const uint32_t aLenU       = static_cast<uint32_t>(aLen);

    // ── 1. CopyIn count_sum ──
    {
        LocalTensor<D_T> cs = inQueReuse_.template AllocTensor<D_T>();
        CopyInVec(cs, countSumGm_, aOff, aLen);
        inQueReuse_.EnQue(cs);
    }

    // ── 2. Compute invStd / unbiased ──
    {
        LocalTensor<D_T> cs       = inQueReuse_.template DeQue<D_T>();
        LocalTensor<D_T> outLocal = outQueDt_.template AllocTensor<D_T>();

        if constexpr (NeedCast<D_T>()) {
            // b16：先 fp32 → tmpBuf0，再 cast → outLocal
            ComputeInvertStdAndUnbiasedVF(cs, varSumUb,
                                          tmpBuf0Ub_, tmpBuf1Ub_, aLenU, eps_);
            CastF32ToDtVF(tmpBuf0Ub_, outLocal, aLenU);
        } else {
            // fp32：outLocal 直接当 fp32 写
            __ubuf__ float* outF32 = (__ubuf__ float*)outLocal.GetPhyAddr();
            ComputeInvertStdAndUnbiasedVF(cs, varSumUb,
                                          outF32, tmpBuf1Ub_, aLenU, eps_);
        }
        outQueDt_.EnQue(outLocal);
        inQueReuse_.FreeTensor(cs);
    }

    // ── 3. CopyOut invStd ──
    {
        LocalTensor<D_T> outLocal = outQueDt_.template DeQue<D_T>();
        CopyOutVec(invertStdOutGm_, aOff, outLocal, aLen);
        outQueDt_.FreeTensor(outLocal);
    }

    // ── 4. CopyIn running_var ──
    {
        LocalTensor<D_T> rv = inQueReuse_.template AllocTensor<D_T>();
        CopyInVec(rv, runningVarGm_, aOff, aLen);
        inQueReuse_.EnQue(rv);
    }

    // ── 5. Compute rv_update = (1-m)*rv + m*unbiased ──
    {
        LocalTensor<D_T> rv       = inQueReuse_.template DeQue<D_T>();
        LocalTensor<D_T> outLocal = outQueDt_.template AllocTensor<D_T>();

        if constexpr (NeedCast<D_T>()) {
            ComputeEmaUpdateVF(rv, tmpBuf1Ub_, tmpBuf0Ub_, aLenU, mom_);
            CastF32ToDtVF(tmpBuf0Ub_, outLocal, aLenU);
        } else {
            __ubuf__ float* outF32 = (__ubuf__ float*)outLocal.GetPhyAddr();
            ComputeEmaUpdateVF(rv, tmpBuf1Ub_, outF32, aLenU, mom_);
        }
        outQueDt_.EnQue(outLocal);
        inQueReuse_.FreeTensor(rv);
    }

    // ── 6. CopyOut rv_update ──
    {
        LocalTensor<D_T> outLocal = outQueDt_.template DeQue<D_T>();
        CopyOutVec(runningVarOutGm_, aOff, outLocal, aLen);
        outQueDt_.FreeTensor(outLocal);
    }
}

}  // namespace NsSyncBatchNormGatherStatsWithCounts

#endif  // SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_H

