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
 * \file euclidean_norm.h
 * \brief EuclideanNorm 算子 kernel 类实现（v2：支持多轴 UB bundle）。
 *
 * 数学：y = sqrt( sum( x^2 ) along axes )
 *
 * 几何骨架：reduce-normal-pattern-design.md normal 模板。
 *   - aSplit / rSplit 可向外 climb（tiling 阶段算好），UB 内可含多根 A/R 轴
 *   - CopyIn 用 DataCopyPad + LoopMode（loop1/loop2）覆盖最内 4 根 UB 轴；
 *     超过 4 根时外层 host for 拆掉余下的
 *   - 所有 UB 元素数公式统一用 aUbFactorAlign × innerAProdAlign × rUbFactor × innerRProdAlign
 *
 * 4 dtype 路径（编译期 if constexpr 分发）：
 *   fp16 / bf16：LoadAlign DIST_UNPACK_B16 + Cast→fp32 / fp32→Cast + StoreAlign DIST_PACK_B32
 *   fp32：     LoadAlign / StoreAlign 直通
 *   int32：    LoadAlign + Cast→fp32 / fp32→Cast(trunc) + StoreAlign
 */
#ifndef OPS_NORM_EUCLIDEAN_NORM_H_
#define OPS_NORM_EUCLIDEAN_NORM_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adv_api/reduce/reduce.h"
#include "euclidean_norm_tiling_data.h"
#include "euclidean_norm_tiling_key.h"

namespace NsEuclideanNorm {

using namespace AscendC;

// ─── 常量 ───
constexpr uint32_t kVlBytes      = 256;                            // VL = 256B
constexpr uint32_t kRepF32       = kVlBytes / sizeof(float);       // = 64
constexpr uint16_t kRepF32U      = static_cast<uint16_t>(kRepF32);
constexpr uint32_t kBlockBytes   = 32;                             // 32B
constexpr uint32_t kBlockF32     = kBlockBytes / sizeof(float);    // = 8

// UB 内一根轴的描述（innermost-first 排列）
struct UBAxisDesc {
    int32_t gmIdx;          // 该轴在 tilingdata.axisShape / axisStride 中的下标
    int64_t ubSize;         // 该轴在 UB 中的有效长度（split 轴为 aLen/rLen，其它为整根 axisShape）
    int64_t paddedSize;     // 该轴在 UB 中的占位长度（含 LastA/LastR 行宽 CeilAlign / split 轴 rUbFactor·aUbFactor[Align]）
    int64_t gmStride;       // 该轴在 GM 上的 stride（元素，来自 axisStride）
};

template <typename DType, bool isTailR>
class EuclideanNormKernel {
public:
    using D_T      = DType;
    using ComputeT = float;

    static constexpr bool kIsFp32   = std::is_same_v<D_T, float>;
    static constexpr bool kIsInt32  = std::is_same_v<D_T, int32_t>;
    static constexpr bool kIsB16    = (sizeof(D_T) == 2);    // fp16 / bf16
    static constexpr bool kNeedCast = !kIsFp32;

    // CastTrait：X → fp32（扩位，硬件不读 sat / round，按 Cast_regbase_detail §3.3 推荐模板用 UNKNOWN + CAST_NONE）
    static constexpr AscendC::Reg::CastTrait kCastTraitToFp32{
        AscendC::Reg::RegLayout::ZERO,
        AscendC::Reg::SatMode::UNKNOWN,
        AscendC::Reg::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_NONE
    };
    // CastTrait：fp32 → X（硬件不允许 CAST_NONE）
    //   int32：CAST_TRUNC（与 TensorFlow reduce_euclidean_norm(int32) trunc-to-zero 一致）
    //   fp16/bf16：CAST_RINT
    static constexpr AscendC::Reg::CastTrait kCastTraitFromFp32{
        AscendC::Reg::RegLayout::ZERO,
        AscendC::Reg::SatMode::NO_SAT,
        AscendC::Reg::MaskMergeMode::ZEROING,
        kIsInt32 ? AscendC::RoundMode::CAST_TRUNC : AscendC::RoundMode::CAST_RINT
    };

    __aicore__ inline EuclideanNormKernel() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const EuclideanNormTilingData* td);
    __aicore__ inline void Process();

private:
    // ─── 主流程 ───
    __aicore__ inline void DoOneAChunk(int64_t outerGmOff, int64_t aLen);
    __aicore__ inline void PostElewiseAndCopyOut(int64_t outerOutOff, int64_t aLen);

    // ─── CopyIn ───
    __aicore__ inline int32_t BuildUBAxes(int64_t aLen, int64_t rLen, UBAxisDesc out[]);
    __aicore__ inline void DoCopyInTile(int64_t baseGmOff, int64_t aLen, int64_t rLen,
                                        AscendC::LocalTensor<D_T>& preInLocal);

    // ─── VF ───
    __aicore__ inline void CastSquareVf(AscendC::LocalTensor<D_T>& preIn, uint32_t slot);
    __aicore__ inline void ClearChunkExtensionVf(uint32_t slot, int64_t rLen);
    __aicore__ inline void ClearLastRPadVf(int64_t validR);
    __aicore__ inline void MergeTmpBufVf();
    __aicore__ inline void ReduceRPattern();
    __aicore__ inline void ClearCacheTreeVf();
    __aicore__ inline void DoCachingVf(uint16_t cacheID);

    // ─── 辅助 ───
    __aicore__ inline int32_t LastAAxis() const;
    __aicore__ inline int32_t LastRAxis() const;
    __aicore__ inline int64_t RLenOfChunk(int64_t rChunkIdx) const;
    __aicore__ inline int64_t MaxRLenOfPair(int64_t i, int64_t j) const;
    __aicore__ inline int64_t UnravelOuterR(int64_t rIdx, int64_t& rChunkIdxOut, int64_t& rLenOut) const;
    __aicore__ inline uint16_t GetCacheID(int64_t idx) const;
    __aicore__ inline uint64_t FindNearestPower2(uint64_t v) const;
    __aicore__ inline uint64_t CalLog2(uint64_t v) const;
    __aicore__ inline uint32_t LastBurstAlignElems() const;

    // ─── tilingdata 镜像 ───
    int32_t axisNum_         = 0;
    int64_t axisShape_[EUCLIDEAN_NORM_MAX_AXIS_NUM]  = {0};
    int64_t axisStride_[EUCLIDEAN_NORM_MAX_AXIS_NUM] = {0};
    int32_t aSplit_          = 0;
    int32_t rSplit_          = 0;
    int32_t aBlkSplit_       = 0;
    int64_t aBlkFactor_      = 0;
    int32_t usedCoreNum_     = 0;
    int64_t aBlkStart_       = 0;
    int64_t aBlkEnd_         = 0;
    int64_t aUbFactor_       = 0;
    int64_t aUbFactorAlign_  = 0;
    int64_t rUbFactor_       = 0;      // valid R count（GM dense 步距 / RLenOfChunk）
    int64_t rUbFactorAlign_  = 0;      // padded R count（UB stride / ReduceSum srcShape[1] / totalElems）
    int64_t innerAProd_      = 0;
    int64_t innerAProdAlign_ = 0;
    int64_t innerRProd_      = 0;
    int64_t innerRProdAlign_ = 0;
    int64_t rLoopCntTotal_   = 0;
    int64_t bisectionPos_    = 0;
    int64_t bisectionTail_   = 0;
    int64_t cacheCount_      = 0;
    int64_t tmpSlotElems_    = 0;
    int64_t cacheBufElems_   = 0;     // = cacheBufUbSize / sizeof(float)，用于 ClearCacheTreeVf

    // 输出端 stride（A 轴 dense 排列）
    int64_t outStride_[EUCLIDEAN_NORM_MAX_AXIS_NUM] = {0};

    // ─── GM + UB ───
    GlobalTensor<D_T>    xGm_;
    GlobalTensor<D_T>    yGm_;
    TPipe                pipe_;
    TQue<QuePosition::VECIN,  2> preInQue_;
    TBuf<QuePosition::VECCALC>   tmpBuf_;
    TBuf<QuePosition::VECCALC>   cacheBuf_;
    TQue<QuePosition::VECOUT, 1> outQue_;
};

// ════════════════════════════════════════════════════════════════════════════
// 工具函数
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, bool isTailR>
__aicore__ inline int32_t EuclideanNormKernel<DType, isTailR>::LastAAxis() const
{
    for (int32_t i = axisNum_ - 1; i >= 0; --i) {
        if (i % 2 == 0) return i;
    }
    return 0;
}

template <typename DType, bool isTailR>
__aicore__ inline int32_t EuclideanNormKernel<DType, isTailR>::LastRAxis() const
{
    for (int32_t i = axisNum_ - 1; i >= 0; --i) {
        if (i % 2 == 1) return i;
    }
    return 1;
}

template <typename DType, bool isTailR>
__aicore__ inline uint32_t EuclideanNormKernel<DType, isTailR>::LastBurstAlignElems() const
{
    // 最内层 UB 轴（burst tail）的 padded UB 行宽（元素）
    //   tail R: burst tail = LastR；若 rSplit == LastR，size = rUbFactor，否则 = axisShape[LastR]
    //   tail A: burst tail = LastA；若 aSplit == LastA，size = aUbFactor，否则 = axisShape[LastA]
    int64_t sz;
    if constexpr (isTailR) {
        const int32_t lastR = LastRAxis();
        sz = (rSplit_ == lastR) ? rUbFactor_ : axisShape_[lastR];
    } else {
        const int32_t lastA = LastAAxis();
        sz = (aSplit_ == lastA) ? aUbFactor_ : axisShape_[lastA];
    }
    const int64_t bsElem = static_cast<int64_t>(kBlockBytes) / static_cast<int64_t>(sizeof(D_T));
    return static_cast<uint32_t>((sz + bsElem - 1) / bsElem * bsElem);
}

template <typename DType, bool isTailR>
__aicore__ inline uint64_t EuclideanNormKernel<DType, isTailR>::FindNearestPower2(uint64_t v) const
{
    if (v == 0) return 0;
    if (v <= 2) return 1;
    if (v <= 4) return 2;
    const uint64_t num = v - 1;
    const uint64_t pow = 63 - AscendC::ScalarCountLeadingZero(num);
    return static_cast<uint64_t>(1) << pow;
}

template <typename DType, bool isTailR>
__aicore__ inline uint64_t EuclideanNormKernel<DType, isTailR>::CalLog2(uint64_t v) const
{
    uint64_t res = 0;
    while (v > 1) { v >>= 1; ++res; }
    return res;
}

template <typename DType, bool isTailR>
__aicore__ inline uint16_t EuclideanNormKernel<DType, isTailR>::GetCacheID(int64_t idx) const
{
    const uint64_t v = static_cast<uint64_t>(idx);
    return static_cast<uint16_t>(AscendC::ScalarGetCountOfValue<1>(v ^ (v + 1)) - 1);
}

template <typename DType, bool isTailR>
__aicore__ inline int64_t EuclideanNormKernel<DType, isTailR>::RLenOfChunk(int64_t rChunkIdx) const
{
    const int64_t rAxisSize = axisShape_[rSplit_];
    const int64_t start = rChunkIdx * rUbFactor_;
    return (start + rUbFactor_ > rAxisSize) ? (rAxisSize - start) : rUbFactor_;
}

template <typename DType, bool isTailR>
__aicore__ inline int64_t EuclideanNormKernel<DType, isTailR>::MaxRLenOfPair(int64_t i, int64_t j) const
{
    int64_t li, lj, dummy;
    UnravelOuterR(i, dummy, li);
    UnravelOuterR(j, dummy, lj);
    return (li > lj) ? li : lj;
}

// rIdx → 多维 (外层 R axis indices, rSplit 上的 chunk idx)；返回外层 R 贡献的 GM 偏移
template <typename DType, bool isTailR>
__aicore__ inline int64_t EuclideanNormKernel<DType, isTailR>::UnravelOuterR(
    int64_t rIdx, int64_t& rChunkIdxOut, int64_t& rLenOut) const
{
    const int64_t rChunksOnSplit = (axisShape_[rSplit_] + rUbFactor_ - 1) / rUbFactor_;
    rChunkIdxOut = rIdx % rChunksOnSplit;
    int64_t cur  = rIdx / rChunksOnSplit;
    int64_t gmOff = 0;
    // 外层 R 轴（idx < rSplit_ 且 axisType=R），从内到外遍历做 unravel
    for (int32_t i = rSplit_ - 1; i >= 0; --i) {
        if (i % 2 == 1) {
            const int64_t sz = axisShape_[i];
            const int64_t ix = cur % sz;
            cur /= sz;
            gmOff += ix * axisStride_[i];
        }
    }
    rLenOut = RLenOfChunk(rChunkIdxOut);
    return gmOff + rChunkIdxOut * rUbFactor_ * axisStride_[rSplit_];
}

// ════════════════════════════════════════════════════════════════════════════
// Init
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, bool isTailR>
__aicore__ inline void EuclideanNormKernel<DType, isTailR>::Init(
    GM_ADDR x, GM_ADDR y, const EuclideanNormTilingData* td)
{
    axisNum_ = td->axisNum;
    for (int32_t i = 0; i < EUCLIDEAN_NORM_MAX_AXIS_NUM; ++i) {
        axisShape_[i]  = td->axisShape[i];
        axisStride_[i] = td->axisStride[i];
    }
    aSplit_          = td->aSplitAxisIdx;
    rSplit_          = td->rSplitAxisIdx;
    aBlkSplit_       = td->aBlkSplitAxisIdx;
    aBlkFactor_      = td->aBlkFactor;
    usedCoreNum_     = td->usedCoreNum;
    aUbFactor_       = td->aUbFactor;
    aUbFactorAlign_  = td->aUbFactorAlign;
    rUbFactor_       = td->rUbFactor;
    rUbFactorAlign_  = td->rUbFactorAlign;
    innerAProd_      = td->innerAProd;
    innerAProdAlign_ = td->innerAProdAlign;
    innerRProd_      = td->innerRProd;
    innerRProdAlign_ = td->innerRProdAlign;
    rLoopCntTotal_   = td->rLoopCntTotal;
    tmpSlotElems_    = td->tmpBufUbSize / static_cast<int64_t>(sizeof(float));
    cacheBufElems_   = td->cacheBufUbSize / static_cast<int64_t>(sizeof(float));

    bisectionPos_  = static_cast<int64_t>(FindNearestPower2(static_cast<uint64_t>(rLoopCntTotal_)));
    bisectionTail_ = rLoopCntTotal_ - bisectionPos_;
    cacheCount_    = static_cast<int64_t>(CalLog2(static_cast<uint64_t>(bisectionPos_))) + 1;

    // 输出端 stride：output 上仅 A 轴 dense 排列、顺序与 input 一致
    {
        int64_t acc = 1;
        for (int32_t i = axisNum_ - 1; i >= 0; --i) {
            if (i % 2 == 0) {
                outStride_[i] = acc;
                acc *= axisShape_[i];
            }
        }
    }

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(x));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(y));

    pipe_.InitBuffer(preInQue_, /*bufNum=*/2, td->preReduceUbSize);
    pipe_.InitBuffer(tmpBuf_,   td->tmpBufUbSize * 2);
    pipe_.InitBuffer(cacheBuf_, td->cacheBufUbSize);
    pipe_.InitBuffer(outQue_,   /*bufNum=*/1, td->postReduceUbSize);
}

// ════════════════════════════════════════════════════════════════════════════
// Process: blockIdx 解码 + 外层 A loop（outerA + 中间 A + aChunk）
//
// blockIdx 映射：
//   slicesAtBlk = CeilDiv(axisShape[aBlkSplit], aBlkFactor)
//   sliceIdx    = blockIdx % slicesAtBlk
//   outerFlat   = blockIdx / slicesAtBlk
// outerFlat 反推为 (idx < aBlkSplit 的 A 轴) 的多维 multi-idx，
//   累加到 outerGmOff_base / outerOutOff_base，作为本核所有 chunk 的 GM/Out 基准。
// 早退条件 = blockIdx >= usedCoreNum_（防止多余核走 stale 状态）。
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, bool isTailR>
__aicore__ inline void EuclideanNormKernel<DType, isTailR>::Process()
{
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx >= static_cast<int64_t>(usedCoreNum_)) return;

    const int64_t aBlkAxisSize = axisShape_[aBlkSplit_];
    const int64_t slicesAtBlk  = (aBlkAxisSize + aBlkFactor_ - 1) / aBlkFactor_;
    const int64_t sliceIdx     = blockIdx % slicesAtBlk;
    const int64_t outerFlat    = blockIdx / slicesAtBlk;

    aBlkStart_ = sliceIdx * aBlkFactor_;
    aBlkEnd_   = aBlkStart_ + aBlkFactor_;
    if (aBlkEnd_ > aBlkAxisSize) aBlkEnd_ = aBlkAxisSize;

    // ─── 反推 outerFlat → idx < aBlkSplit 的 A 轴 multi-idx ───
    // 约定：从最内 outerA 到最外 outerA（i = aBlkSplit-1 → 0）依次取 mod/div
    int64_t outerGmOff_base  = 0;
    int64_t outerOutOff_base = 0;
    {
        int64_t cur = outerFlat;
        for (int32_t i = aBlkSplit_ - 1; i >= 0; --i) {
            if (i % 2 == 0) {     // A axis
                const int64_t sz = axisShape_[i];
                const int64_t ix = cur % sz;
                cur /= sz;
                outerGmOff_base  += ix * axisStride_[i];
                outerOutOff_base += ix * outStride_[i];
            }
        }
    }

    const bool sameRoot = (aBlkSplit_ == aSplit_);
    // 中间 A 轴乘积（aBlkSplit < idx < aSplit, axisType=A）
    int64_t middleAProd = 1;
    for (int32_t i = aBlkSplit_ + 1; i < aSplit_; ++i) {
        if (i % 2 == 0) middleAProd *= axisShape_[i];
    }

    const int64_t aBlkRange = sameRoot ? 1 : (aBlkEnd_ - aBlkStart_);
    const int64_t aChunkCnt = sameRoot
        ? ((aBlkEnd_ - aBlkStart_ + aUbFactor_ - 1) / aUbFactor_)
        : ((axisShape_[aSplit_] + aUbFactor_ - 1) / aUbFactor_);

    for (int64_t midFlat = 0; midFlat < middleAProd; ++midFlat) {
        // unravel middle A flat 到 GM offset 与 output offset 贡献，叠加 outerA 基准
        int64_t midGmOff   = outerGmOff_base;
        int64_t midOutOff  = outerOutOff_base;
        int64_t cur        = midFlat;
        for (int32_t i = aSplit_ - 1; i > aBlkSplit_; --i) {
            if (i % 2 == 0) {
                const int64_t sz = axisShape_[i];
                const int64_t ix = cur % sz;
                cur /= sz;
                midGmOff  += ix * axisStride_[i];
                midOutOff += ix * outStride_[i];
            }
        }

        for (int64_t aBlkValIdx = 0; aBlkValIdx < aBlkRange; ++aBlkValIdx) {
            int64_t outerGmOff  = midGmOff;
            int64_t outerOutOff = midOutOff;
            if (!sameRoot) {
                const int64_t aBlkVal = aBlkStart_ + aBlkValIdx;
                outerGmOff  += aBlkVal * axisStride_[aBlkSplit_];
                outerOutOff += aBlkVal * outStride_[aBlkSplit_];
            }

            for (int64_t aChunk = 0; aChunk < aChunkCnt; ++aChunk) {
                int64_t aChunkStart;
                int64_t aLen;
                if (sameRoot) {
                    aChunkStart = aBlkStart_ + aChunk * aUbFactor_;
                    const int64_t aEnd = aChunkStart + aUbFactor_;
                    aLen = (aEnd > aBlkEnd_) ? (aBlkEnd_ - aChunkStart) : aUbFactor_;
                } else {
                    aChunkStart = aChunk * aUbFactor_;
                    const int64_t aEnd = aChunkStart + aUbFactor_;
                    aLen = (aEnd > axisShape_[aSplit_]) ? (axisShape_[aSplit_] - aChunkStart) : aUbFactor_;
                }
                if (aLen <= 0) continue;

                const int64_t chunkGmOff  = outerGmOff  + aChunkStart * axisStride_[aSplit_];
                const int64_t chunkOutOff = outerOutOff + aChunkStart * outStride_[aSplit_];

                DoOneAChunk(chunkGmOff, aLen);
                PostElewiseAndCopyOut(chunkOutOff, aLen);
            }
        }
    }
}

// ────────────────────────────────────────────────────────────────────────────
// 单 A chunk 完整流程：清缓存树 → Phase A 配对 → Phase B 单块
// ────────────────────────────────────────────────────────────────────────────
template <typename DType, bool isTailR>
__aicore__ inline void EuclideanNormKernel<DType, isTailR>::DoOneAChunk(
    int64_t outerGmOff, int64_t aLen)
{
    ClearCacheTreeVf();

    // Phase A：主-尾配对
    for (int64_t i = 0; i < bisectionTail_; ++i) {
        // 主块 slot=0
        {
            int64_t rChunk = 0, rLen = 0;
            const int64_t rOff = UnravelOuterR(i, rChunk, rLen);
            auto preIn = preInQue_.AllocTensor<D_T>();
            DoCopyInTile(outerGmOff + rOff, aLen, rLen, preIn);
            preInQue_.EnQue(preIn);
            auto deq = preInQue_.DeQue<D_T>();
            CastSquareVf(deq, /*slot=*/0U);
            preInQue_.FreeTensor(deq);
            if (rLen < rUbFactor_) ClearChunkExtensionVf(0U, rLen);
        }
        // 尾块 slot=1
        {
            int64_t rChunk = 0, rLen = 0;
            const int64_t rOff = UnravelOuterR(i + bisectionPos_, rChunk, rLen);
            auto preIn = preInQue_.AllocTensor<D_T>();
            DoCopyInTile(outerGmOff + rOff, aLen, rLen, preIn);
            preInQue_.EnQue(preIn);
            auto deq = preInQue_.DeQue<D_T>();
            CastSquareVf(deq, /*slot=*/1U);
            preInQue_.FreeTensor(deq);
            if (rLen < rUbFactor_) ClearChunkExtensionVf(1U, rLen);
        }
        MergeTmpBufVf();
        if constexpr (isTailR) {
            ClearLastRPadVf(MaxRLenOfPair(i, i + bisectionPos_));
        }
        ReduceRPattern();
        DoCachingVf(GetCacheID(i));
    }
    // Phase B：单块
    for (int64_t i = bisectionTail_; i < bisectionPos_; ++i) {
        int64_t rChunk = 0, rLen = 0;
        const int64_t rOff = UnravelOuterR(i, rChunk, rLen);
        auto preIn = preInQue_.AllocTensor<D_T>();
        DoCopyInTile(outerGmOff + rOff, aLen, rLen, preIn);
        preInQue_.EnQue(preIn);
        auto deq = preInQue_.DeQue<D_T>();
        CastSquareVf(deq, /*slot=*/0U);
        preInQue_.FreeTensor(deq);
        if (rLen < rUbFactor_) ClearChunkExtensionVf(0U, rLen);
        if constexpr (isTailR) {
            ClearLastRPadVf(rLen);
        }
        ReduceRPattern();
        DoCachingVf(GetCacheID(i));
    }
}

// ════════════════════════════════════════════════════════════════════════════
// BuildUBAxes：根据 aSplit/rSplit/isTailR 枚举 UB 内轴（innermost→outermost）
//
// 返回值 = UB 内轴数 K（2 ≤ K ≤ axisNum）
// 每个 UBAxisDesc 含 actual ubSize 与 paddedSize：
//   - split 轴（aSplit/rSplit）：ubSize = aLen/rLen，paddedSize = aUbFactor[Align]/rUbFactor
//   - burst-tail 整根（tail-R 下 LastR != rSplit，tail-A 下 LastA != aSplit）：
//        ubSize = axisShape[i]，paddedSize = CeilAlign(axisShape[i], bsElem)
//   - 其他普通轴：ubSize = paddedSize = axisShape[i]
//
// out[0] 是 burst 尾轴（最内层 stride 1），out[K-1] 是 UB 内最外侧轴。
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, bool isTailR>
__aicore__ inline int32_t EuclideanNormKernel<DType, isTailR>::BuildUBAxes(
    int64_t aLen, int64_t rLen, UBAxisDesc out[])
{
    int32_t k = 0;
    const int32_t lastA = LastAAxis();
    const int32_t lastR = LastRAxis();
    const int64_t bsElem = static_cast<int64_t>(kBlockBytes) / static_cast<int64_t>(sizeof(D_T));

    if constexpr (isTailR) {
        // 内 bundle = R bundle（innermost first：从大 idx 到 rSplit）
        for (int32_t i = axisNum_ - 1; i >= rSplit_; --i) {
            if (i % 2 != 1) continue;
            int64_t actual;
            int64_t padded;
            if (i == rSplit_) {
                actual = rLen;
                padded = rUbFactorAlign_;                            // tail-R + rSplit==lastR: CeilAlign；
                                                                     // tail-R + rSplit!=lastR: = rUbFactor（rSplit 是外层 R）
            } else if (i == lastR) {
                actual = axisShape_[i];
                padded = (actual + bsElem - 1) / bsElem * bsElem;    // 内层 LastR 行宽 block-align
            } else {
                actual = axisShape_[i];
                padded = actual;
            }
            out[k].gmIdx      = i;
            out[k].ubSize     = actual;
            out[k].paddedSize = padded;
            out[k].gmStride   = axisStride_[i];
            ++k;
        }
        // 外 bundle = A bundle（tail-R 下 LastA 无 burst-tail 对齐）
        for (int32_t i = axisNum_ - 1; i >= aSplit_; --i) {
            if (i % 2 != 0) continue;
            int64_t actual;
            int64_t padded;
            if (i == aSplit_) {
                actual = aLen;
                padded = aUbFactor_;                                  // tail-R: aUbFactorAlign == aUbFactor
            } else {
                actual = axisShape_[i];
                padded = actual;
            }
            out[k].gmIdx      = i;
            out[k].ubSize     = actual;
            out[k].paddedSize = padded;
            out[k].gmStride   = axisStride_[i];
            ++k;
        }
    } else {
        // 内 bundle = A bundle（innermost first：从大 idx 到 aSplit）
        for (int32_t i = axisNum_ - 1; i >= aSplit_; --i) {
            if (i % 2 != 0) continue;
            int64_t actual;
            int64_t padded;
            if (i == aSplit_) {
                actual = aLen;
                padded = (i == lastA) ? aUbFactorAlign_ : aUbFactor_;  // tail-A 下若 aSplit==LastA, 用 align 版
            } else if (i == lastA) {
                actual = axisShape_[i];
                padded = (actual + bsElem - 1) / bsElem * bsElem;     // 内层 LastA 行宽 block-align
            } else {
                actual = axisShape_[i];
                padded = actual;
            }
            out[k].gmIdx      = i;
            out[k].ubSize     = actual;
            out[k].paddedSize = padded;
            out[k].gmStride   = axisStride_[i];
            ++k;
        }
        // 外 bundle = R bundle（tail-A 下 LastR 无 burst-tail 对齐）
        for (int32_t i = axisNum_ - 1; i >= rSplit_; --i) {
            if (i % 2 != 1) continue;
            int64_t actual;
            int64_t padded;
            if (i == rSplit_) {
                actual = rLen;
                padded = rUbFactorAlign_;     // tail-A 下 = rUbFactor（rSplit 不是 burst tail）
            } else {
                actual = axisShape_[i];
                padded = actual;
            }
            out[k].gmIdx      = i;
            out[k].ubSize     = actual;
            out[k].paddedSize = padded;
            out[k].gmStride   = axisStride_[i];
            ++k;
        }
    }
    return k;
}

// ════════════════════════════════════════════════════════════════════════════
// DoCopyInTile：用 DataCopyPad + LoopMode（可选 host for）把一块 GM tile 装入 preIn
//
// UB 内轴最多 4 根用 DataCopyPad+LoopMode 一次性搞定；超过的部分 host for 拆。
//
// 行宽以 paddedSize × sizeof(D_T) 为节奏（与下游 VF 一致）：
//   - dstStride = (paddedSize[0] × s − CeilAlign(blockLen, 32)) / 32（partial chunk 时 > 0）
//   - loop1/2DstStride 用 ubStride[k] = ∏ paddedSize[0..k-1] × s 累积
//   - host for 同样按 ubStride[k] 步进
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, bool isTailR>
__aicore__ inline void EuclideanNormKernel<DType, isTailR>::DoCopyInTile(
    int64_t baseGmOff, int64_t aLen, int64_t rLen,
    AscendC::LocalTensor<D_T>& preInLocal)
{
    UBAxisDesc ubAxes[EUCLIDEAN_NORM_MAX_AXIS_NUM];
    const int32_t K = BuildUBAxes(aLen, rLen, ubAxes);

    // ─── 准备 DataCopyPad + LoopMode 参数（仅基于 ubAxes[0..min(K,4))）───
    DataCopyExtParams extParams;
    LoopModeParams    loopParams;
    loopParams.loop1Size = 0;
    loopParams.loop1SrcStride = 0;
    loopParams.loop1DstStride = 0;
    loopParams.loop2Size = 0;
    loopParams.loop2SrcStride = 0;
    loopParams.loop2DstStride = 0;
    DataCopyPadExtParams<D_T> padParams{true, 0, 0, static_cast<D_T>(0)};

    const int64_t dtBytes = static_cast<int64_t>(sizeof(D_T));
    extParams.blockLen = static_cast<uint32_t>(ubAxes[0].ubSize * dtBytes);
    const int64_t copyPadBytes  = (static_cast<int64_t>(extParams.blockLen) + kBlockBytes - 1) / kBlockBytes * kBlockBytes;
    const int64_t target0Bytes  = ubAxes[0].paddedSize * dtBytes;
    extParams.dstStride = static_cast<uint32_t>((target0Bytes - copyPadBytes) / static_cast<int64_t>(kBlockBytes));

    if (K >= 2) {
        extParams.blockCount = static_cast<uint16_t>(ubAxes[1].ubSize);
        extParams.srcStride  = static_cast<uint32_t>(
            ubAxes[1].gmStride * dtBytes - static_cast<int64_t>(extParams.blockLen));
    } else {
        extParams.blockCount = 1;
        extParams.srcStride  = 0;
    }

    // 每层 ubAxes[i] 在 UB 上的字节步长 = ∏ paddedSize[0..i-1] × sizeof(D_T)
    //   stride[0] = sizeof(D_T)（元素步长）；stride[k] (k≥1) = stride[k-1] × paddedSize[k-1]
    int64_t ubStride[EUCLIDEAN_NORM_MAX_AXIS_NUM];
    ubStride[0] = dtBytes;
    for (int32_t i = 1; i < K; ++i) {
        ubStride[i] = ubStride[i - 1] * ubAxes[i - 1].paddedSize;
    }

    if (K >= 3) {
        loopParams.loop1Size      = static_cast<uint32_t>(ubAxes[2].ubSize);
        loopParams.loop1SrcStride = static_cast<uint64_t>(ubAxes[2].gmStride) * static_cast<uint64_t>(dtBytes);
        loopParams.loop1DstStride = static_cast<uint64_t>(ubStride[2]);
        loopParams.loop2Size      = 1;     // ★ 哪怕外层不用，也必须 ≥ 1，loop2Size==0 会让整批搬运 0 次
    }
    if (K >= 4) {
        loopParams.loop2Size      = static_cast<uint32_t>(ubAxes[3].ubSize);
        loopParams.loop2SrcStride = static_cast<uint64_t>(ubAxes[3].gmStride) * static_cast<uint64_t>(dtBytes);
        loopParams.loop2DstStride = static_cast<uint64_t>(ubStride[3]);
    }

    const bool useLoopMode = (K >= 3);
    if (useLoopMode) {
        SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
    }

    // host for 拆 ubAxes[4..K)；如无超过 4 根，outerProd=1，循环一次。
    int64_t outerProd = 1;
    for (int32_t k = 4; k < K; ++k) outerProd *= ubAxes[k].ubSize;

    for (int64_t outerFlat = 0; outerFlat < outerProd; ++outerFlat) {
        int64_t addGmOffElem  = 0;
        int64_t addUbOffBytes = 0;
        int64_t cur = outerFlat;
        for (int32_t k = 4; k < K; ++k) {
            const int64_t sz = ubAxes[k].ubSize;
            const int64_t ix = cur % sz;
            cur /= sz;
            addGmOffElem  += ix * ubAxes[k].gmStride;
            addUbOffBytes += ix * ubStride[k];
        }
        const int64_t ubOffElems = addUbOffBytes / dtBytes;
        DataCopyPad(preInLocal[ubOffElems], xGm_[baseGmOff + addGmOffElem], extParams, padParams);
    }

    if (useLoopMode) {
        ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    }
}

// ════════════════════════════════════════════════════════════════════════════
// CastSquareVf：Load → (Cast→fp32) → Square → Store(tmpBuf[slot])
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, bool isTailR>
__aicore__ inline void EuclideanNormKernel<DType, isTailR>::CastSquareVf(
    AscendC::LocalTensor<D_T>& preIn, uint32_t slot)
{
    auto tmpAll   = tmpBuf_.Get<float>();
    auto tmpSlot  = tmpAll[static_cast<int32_t>(slot) * static_cast<int32_t>(tmpSlotElems_)];

    __ubuf__ D_T*   srcPtr = reinterpret_cast<__ubuf__ D_T*>(preIn.GetPhyAddr());
    __ubuf__ float* dstPtr = reinterpret_cast<__ubuf__ float*>(tmpSlot.GetPhyAddr());

    // 整个 UB tile 元素数（按 padded 占用 —— rUbFactorAlign 覆盖 rSplit==lastR 时的 burst tail pad）
    const uint32_t totalElems = static_cast<uint32_t>(
        aUbFactorAlign_ * innerAProdAlign_ * rUbFactorAlign_ * innerRProdAlign_);
    const uint16_t repeatTime = static_cast<uint16_t>((totalElems + kRepF32U - 1) / kRepF32U);

    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<float> f32Reg;
        AscendC::Reg::MaskReg mask;
        uint32_t remaining = totalElems;

        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
            mask = AscendC::Reg::UpdateMask<float>(remaining);

            if constexpr (kIsFp32) {
                AscendC::Reg::LoadAlign(f32Reg, srcPtr + off);
            } else if constexpr (kIsB16) {
                AscendC::Reg::RegTensor<D_T> b16Reg;
                AscendC::Reg::LoadAlign<D_T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    b16Reg, srcPtr + off);
                AscendC::Reg::Cast<float, D_T, kCastTraitToFp32>(f32Reg, b16Reg, mask);
            } else {  // int32
                AscendC::Reg::RegTensor<int32_t> iReg;
                AscendC::Reg::LoadAlign(iReg, srcPtr + off);
                AscendC::Reg::Cast<float, int32_t, kCastTraitToFp32>(f32Reg, iReg, mask);
            }

            // ★ pre-elewise: x²
            AscendC::Reg::Mul(f32Reg, f32Reg, f32Reg, mask);

            AscendC::Reg::StoreAlign(dstPtr + off, f32Reg, mask);
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// §11.4 ClearChunkExtensionVf：rSplit 方向 [rLen, rUbFactor) 段填 0.0f
//   tail R / tail A 都需要；rLen < rUbFactor 时才生效。
//
// 几何分两种：
//   tail-R（UB = [A_bundle 外, R_bundle 内]，rSplit 在 R_bundle 外端）：
//     每个 A bundle 入口（共 aUbFactorAlign × innerAProdAlign 个）内，
//     清 R_bundle 中 rSplit 方向 [rLen × innerRProdAlign, rUbFactor × innerRProdAlign) 段。
//   tail-A（UB = [R_bundle 外, A_bundle 内]，rSplit 在 UB 最外层）：
//     UB 是 [rSplit × inner_R × A_bundle]，每个 rSplit 切片 = cellElems lanes，
//     要清的是 [rLen × cellElems, rUbFactor × cellElems) 单段连续。
//     cellElems = aUbFactorAlign × innerAProdAlign × innerRProdAlign，
//     在 tail-A 下 aUbFactorAlign × innerAProdAlign 必是 bsElem 倍数（CeilAlign 已在 tiling 注入），
//     所以 cellElems 是 fp32 的 8-lane 倍数，StoreAlign 起点 32B 对齐。
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, bool isTailR>
__aicore__ inline void EuclideanNormKernel<DType, isTailR>::ClearChunkExtensionVf(
    uint32_t slot, int64_t rLen)
{
    if (rLen >= rUbFactor_) return;

    auto tmpAll  = tmpBuf_.Get<float>();
    auto tmpSlot = tmpAll[static_cast<int32_t>(slot) * static_cast<int32_t>(tmpSlotElems_)];
    __ubuf__ float* base = reinterpret_cast<__ubuf__ float*>(tmpSlot.GetPhyAddr());

    if constexpr (isTailR) {
        // EuclideanNorm 满足 fast path：pre_elewise = square, pad_value = 0, identity = 0
        //   → square(0) = 0 = sum.identity → DataCopyPad 写入的 padValue 经 CastSquare 后已等价 identity
        //   → 只需清 CeilAlign(rLen×innerRPA, bsElem_fp32) 之后的 tail（dstStride 跳过的未初始化段）
        //   head 区段 [rLen×innerRPA, CeilAlign(...)) 由 DataCopyPad isPad=true 兜底
        //   起点天然 32B 对齐，全程 StoreAlign（详见 [[reduce-normal-pattern-design]] §11.4.3.A）
        const uint32_t aBundleEntries  = static_cast<uint32_t>(aUbFactorAlign_ * innerAProdAlign_);
        const uint32_t innerRPA        = static_cast<uint32_t>(innerRProdAlign_);
        const uint32_t rLenInner       = static_cast<uint32_t>(rLen) * innerRPA;
        const uint32_t extStart        = (rLenInner + kBlockF32 - 1) / kBlockF32 * kBlockF32;   // CeilAlign 到 fp32 block
        const uint32_t aStride         = static_cast<uint32_t>(rUbFactorAlign_) * innerRPA;   // padded UB 步距
        if (extStart >= aStride) return;        // head 已覆盖所有 pad lane，无 tail 需清
        const uint32_t extLanes        = aStride - extStart;
        const uint32_t repPerA         = (extLanes + kRepF32 - 1) / kRepF32;
        const uint16_t aU16            = static_cast<uint16_t>(aBundleEntries);

        __VEC_SCOPE__ {
            AscendC::Reg::RegTensor<float> idReg;
            AscendC::Reg::Duplicate(idReg, 0.0f);

            for (uint16_t a = 0; a < aU16; ++a) {
                int32_t  aOff      = static_cast<int32_t>(a) * static_cast<int32_t>(aStride);
                uint32_t remaining = extLanes;
                for (uint16_t r = 0; r < static_cast<uint16_t>(repPerA); ++r) {
                    int32_t off = aOff + static_cast<int32_t>(extStart) + static_cast<int32_t>(r) * static_cast<int32_t>(kRepF32);
                    auto mask  = AscendC::Reg::UpdateMask<float>(remaining);
                    AscendC::Reg::StoreAlign(base + off, idReg, mask);
                }
            }
        }
    } else {
        // tail-A：rSplit 在 UB 最外层，单段连续清零
        const uint32_t cellElems  = static_cast<uint32_t>(
            aUbFactorAlign_ * innerAProdAlign_ * innerRProdAlign_);
        const uint32_t startElem  = static_cast<uint32_t>(rLen) * cellElems;
        const uint32_t totalClear = (static_cast<uint32_t>(rUbFactor_) - static_cast<uint32_t>(rLen)) * cellElems;
        const uint32_t repCount   = (totalClear + kRepF32 - 1) / kRepF32;

        __VEC_SCOPE__ {
            AscendC::Reg::RegTensor<float> idReg;
            AscendC::Reg::Duplicate(idReg, 0.0f);
            AscendC::Reg::MaskReg mask;
            uint32_t remaining = totalClear;
            for (uint16_t i = 0; i < static_cast<uint16_t>(repCount); ++i) {
                int32_t off = static_cast<int32_t>(startElem) +
                              static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
                mask = AscendC::Reg::UpdateMask<float>(remaining);
                AscendC::Reg::StoreAlign(base + off, idReg, mask);
            }
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// §11.3 ClearLastRPadVf：tail R only；专清「内层 LastR 整根 CeilAlign 行内 padding」
//
// 几何：rSplit < LastR 时 LastR 整根在 UB 内，每个 LastR 切片占 CeilAlign(axisShape[LastR], bsElem) lanes
//       行宽 = CeilAlign(axisShape[LastR], bsElem)；valid 列 = axisShape[LastR]
//       行数 = total_elems / rowAlign
//
// rSplit == LastR 时：rSplit 自身就是 burst tail，行内 padding 概念跟 ClearChunkExt 重合
//       且 rLen 不一定 bsElem 对齐 → StoreAlign 会越界。早退由 ClearChunkExt 兜底。
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, bool isTailR>
__aicore__ inline void EuclideanNormKernel<DType, isTailR>::ClearLastRPadVf(int64_t validR)
{
    if constexpr (!isTailR) {
        (void)validR;
        return;
    }
    const int32_t lastR = LastRAxis();
    if (rSplit_ == lastR) {
        (void)validR;
        return;     // 由 ClearChunkExtensionVf 兜底
    }

    auto tmpAll = tmpBuf_.Get<float>();
    __ubuf__ float* base = reinterpret_cast<__ubuf__ float*>(tmpAll.GetPhyAddr());

    const int64_t lastRActive = axisShape_[lastR];
    const int64_t bsElem = static_cast<int64_t>(kBlockBytes) / static_cast<int64_t>(sizeof(D_T));
    const int64_t rowAlignElems = (lastRActive + bsElem - 1) / bsElem * bsElem;
    if (lastRActive >= rowAlignElems) return;       // 行宽刚好对齐，无 padding

    const uint32_t totalElems = static_cast<uint32_t>(
        aUbFactorAlign_ * innerAProdAlign_ * rUbFactorAlign_ * innerRProdAlign_);
    const uint32_t rowAlign  = static_cast<uint32_t>(rowAlignElems);
    const uint32_t rowCnt    = totalElems / rowAlign;
    const uint32_t validCols = static_cast<uint32_t>(lastRActive);
    const uint32_t extLanes  = rowAlign - validCols;
    const uint32_t repPerR   = (extLanes + kRepF32 - 1) / kRepF32;

    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<float> idReg;
        AscendC::Reg::Duplicate(idReg, 0.0f);

        for (uint16_t row = 0; row < static_cast<uint16_t>(rowCnt); ++row) {
            int32_t rowOff = static_cast<int32_t>(row) * static_cast<int32_t>(rowAlign);
            uint32_t remaining = extLanes;
            for (uint16_t r = 0; r < static_cast<uint16_t>(repPerR); ++r) {
                int32_t off = rowOff + static_cast<int32_t>(validCols) + static_cast<int32_t>(r) * static_cast<int32_t>(kRepF32);
                auto mask  = AscendC::Reg::UpdateMask<float>(remaining);
                AscendC::Reg::StoreAlign(base + off, idReg, mask);
            }
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// MergeTmpBufVf：tmpBuf[0] += tmpBuf[1]
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, bool isTailR>
__aicore__ inline void EuclideanNormKernel<DType, isTailR>::MergeTmpBufVf()
{
    auto tmpAll = tmpBuf_.Get<float>();
    __ubuf__ float* p0 = reinterpret_cast<__ubuf__ float*>(tmpAll.GetPhyAddr());
    __ubuf__ float* p1 = p0 + tmpSlotElems_;

    const uint32_t totalElems = static_cast<uint32_t>(
        aUbFactorAlign_ * innerAProdAlign_ * rUbFactorAlign_ * innerRProdAlign_);
    const uint16_t repeatTime = static_cast<uint16_t>((totalElems + kRepF32U - 1) / kRepF32U);

    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<float> aReg, bReg;
        AscendC::Reg::MaskReg mask;
        uint32_t remaining = totalElems;
        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
            mask = AscendC::Reg::UpdateMask<float>(remaining);
            AscendC::Reg::LoadAlign(aReg, p0 + off);
            AscendC::Reg::LoadAlign(bReg, p1 + off);
            AscendC::Reg::Add(aReg, aReg, bReg, mask);
            AscendC::Reg::StoreAlign(p0 + off, aReg, mask);
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// ReduceRPattern：AscendC::ReduceSum<fp32, AR/RA>
//   src = tmpBuf[0]，dst = tmpBuf[1]（src/dst 不可重叠）
//
// srcShape 顺序：{外层维, 内层维}。
//   tail R：UB=[A_bundle, R_bundle]，外=A_bundle 元素数，内=R_bundle 元素数（含 LastR align）→ Pattern=AR
//   tail A：UB=[R_bundle, A_bundle]，外=R_bundle，内=A_bundle → Pattern=RA
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, bool isTailR>
__aicore__ inline void EuclideanNormKernel<DType, isTailR>::ReduceRPattern()
{
    auto tmpAll = tmpBuf_.Get<float>();
    auto src    = tmpAll;
    auto dst    = tmpAll[static_cast<int32_t>(tmpSlotElems_)];

    const uint32_t aBundle = static_cast<uint32_t>(aUbFactorAlign_ * innerAProdAlign_);
    const uint32_t rBundle = static_cast<uint32_t>(rUbFactorAlign_ * innerRProdAlign_);   // padded（ReduceSum srcInnerPad=true 要求）

    if constexpr (isTailR) {
        uint32_t srcShape[2] = {aBundle, rBundle};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, /*isReuseSource=*/true>(
            dst, src, srcShape, /*srcInnerPad=*/true);
    } else {
        uint32_t srcShape[2] = {rBundle, aBundle};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, /*isReuseSource=*/true>(
            dst, src, srcShape, /*srcInnerPad=*/true);
    }
}

// ════════════════════════════════════════════════════════════════════════════
// ClearCacheTreeVf：整个 cacheBuf 清 0（容量从 tilingdata cacheBufUbSize 下发）
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, bool isTailR>
__aicore__ inline void EuclideanNormKernel<DType, isTailR>::ClearCacheTreeVf()
{
    __ubuf__ float* base = reinterpret_cast<__ubuf__ float*>(cacheBuf_.Get<float>().GetPhyAddr());
    const uint32_t totalElems = static_cast<uint32_t>(cacheBufElems_);
    const uint16_t repeatTime = static_cast<uint16_t>((totalElems + kRepF32U - 1) / kRepF32U);

    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<float> zReg;
        AscendC::Reg::Duplicate(zReg, 0.0f);
        AscendC::Reg::MaskReg mask;
        uint32_t remaining = totalElems;
        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
            mask = AscendC::Reg::UpdateMask<float>(remaining);
            AscendC::Reg::StoreAlign(base + off, zReg, mask);
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// DoCachingVf：ReduceSum 结果（tmpBuf[1] 前 laneN 个 fp32）→ 缓存树 level cacheID
//   laneN = aUbFactorAlign × innerAProdAlign（v2：含多 A 轴 bundle 因子）
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, bool isTailR>
__aicore__ inline void EuclideanNormKernel<DType, isTailR>::DoCachingVf(uint16_t cacheID)
{
    auto tmpAll = tmpBuf_.Get<float>();
    __ubuf__ float* srcPtr   = reinterpret_cast<__ubuf__ float*>(tmpAll[static_cast<int32_t>(tmpSlotElems_)].GetPhyAddr());
    __ubuf__ float* cachePtr = reinterpret_cast<__ubuf__ float*>(cacheBuf_.Get<float>().GetPhyAddr());

    const uint32_t laneN       = static_cast<uint32_t>(aUbFactorAlign_ * innerAProdAlign_);
    const uint32_t levelStride = (laneN + kBlockF32 - 1) / kBlockF32 * kBlockF32;
    const int32_t  levelOff    = static_cast<int32_t>(cacheID) * static_cast<int32_t>(levelStride);
    const uint16_t repeatTime  = static_cast<uint16_t>((laneN + kRepF32U - 1) / kRepF32U);
    const uint16_t cacheLvlU16 = cacheID;

    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<float> aReg, bReg;
        AscendC::Reg::MaskReg mask;
        uint32_t remaining = laneN;
        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
            mask = AscendC::Reg::UpdateMask<float>(remaining);

            AscendC::Reg::LoadAlign(aReg, srcPtr + off);

            for (uint16_t j = 0; j < cacheLvlU16; ++j) {
                int32_t jOff = static_cast<int32_t>(j) * static_cast<int32_t>(levelStride) + off;
                AscendC::Reg::LoadAlign(bReg, cachePtr + jOff);
                AscendC::Reg::Add(aReg, aReg, bReg, mask);
            }
            AscendC::Reg::StoreAlign(cachePtr + levelOff + off, aReg, mask);
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// PostElewiseAndCopyOut：读树根 → vSqrt → Cast→D_T → outBuf → DataCopyPad
//
// CopyOut 通用字段映射（reduce-normal-pattern-design §8.2.2）：
//   blockLen   = axisShape[LastA] * sizeof(D_T)
//   blockCount = (aLen × innerAProd) / axisShape[LastA]   // 用 actual，外层 A 多根塌成一维
//   srcStride  = 0（UB 行间距自动 = blockLen 向上 32B 对齐 = aUbFactorAlign × innerAProdAlign）
//   dstStride  = 0
// ════════════════════════════════════════════════════════════════════════════
template <typename DType, bool isTailR>
__aicore__ inline void EuclideanNormKernel<DType, isTailR>::PostElewiseAndCopyOut(
    int64_t outerOutOff, int64_t aLen)
{
    const uint32_t laneN       = static_cast<uint32_t>(aUbFactorAlign_ * innerAProdAlign_);
    const uint32_t levelStride = (laneN + kBlockF32 - 1) / kBlockF32 * kBlockF32;
    const int32_t  rootOff     = static_cast<int32_t>(cacheCount_ - 1) * static_cast<int32_t>(levelStride);

    __ubuf__ float* rootPtr = reinterpret_cast<__ubuf__ float*>(cacheBuf_.Get<float>().GetPhyAddr()) + rootOff;

    auto outLocal = outQue_.AllocTensor<D_T>();
    __ubuf__ D_T* outPtr = reinterpret_cast<__ubuf__ D_T*>(outLocal.GetPhyAddr());

    const uint16_t repeatTime = static_cast<uint16_t>((laneN + kRepF32U - 1) / kRepF32U);

    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<float> f32Reg;
        AscendC::Reg::MaskReg mask;
        uint32_t remaining = laneN;
        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
            mask = AscendC::Reg::UpdateMask<float>(remaining);

            AscendC::Reg::LoadAlign(f32Reg, rootPtr + off);
            AscendC::Reg::Sqrt(f32Reg, f32Reg, mask);

            if constexpr (kIsFp32) {
                AscendC::Reg::StoreAlign(outPtr + off, f32Reg, mask);
            } else if constexpr (kIsB16) {
                AscendC::Reg::RegTensor<D_T> b16Reg;
                AscendC::Reg::Cast<D_T, float, kCastTraitFromFp32>(b16Reg, f32Reg, mask);
                AscendC::Reg::StoreAlign<D_T, AscendC::Reg::StoreDist::DIST_PACK_B32>(
                    outPtr + off, b16Reg, mask);
            } else {  // int32
                AscendC::Reg::RegTensor<int32_t> iReg;
                AscendC::Reg::Cast<int32_t, float, kCastTraitFromFp32>(iReg, f32Reg, mask);
                AscendC::Reg::StoreAlign(outPtr + off, iReg, mask);
            }
        }
    }
    outQue_.EnQue(outLocal);

    // MTE3：单次 DataCopyPad（通用 §8.2.2）
    auto outDeq = outQue_.DeQue<D_T>();
    const int32_t lastA      = LastAAxis();
    const int64_t lastASize  = axisShape_[lastA];
    DataCopyExtParams outParams;
    outParams.blockLen   = static_cast<uint32_t>(lastASize * static_cast<int64_t>(sizeof(D_T)));
    // blockCount = (aLen × innerAProd) / axisShape[LastA]
    //   若 aSplit == LastA: innerAProd=1, aLen 在 LastA 上 → blockCount = aLen / lastASize?
    //     注意：当 aSplit==LastA 时整个 A bundle 就是 aSplit chunk 自身（一根轴），
    //           blockCount 应该是 1（UB 上是 aLen 个连续元素，一次搬出）；blockLen 改 aLen × sizeof。
    if (aSplit_ == lastA) {
        outParams.blockLen   = static_cast<uint32_t>(aLen * static_cast<int64_t>(sizeof(D_T)));
        outParams.blockCount = 1;
    } else {
        outParams.blockCount = static_cast<uint16_t>(aLen * innerAProd_ / lastASize);
    }
    outParams.srcStride  = 0;
    outParams.dstStride  = 0;
    DataCopyPad(yGm_[outerOutOff], outDeq, outParams);
    outQue_.FreeTensor(outDeq);
}

} // namespace NsEuclideanNorm

#endif // OPS_NORM_EUCLIDEAN_NORM_H_
