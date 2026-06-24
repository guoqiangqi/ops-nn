/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the CANN Open Software License, Version 1.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

#pragma once

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "reduce_log_sum_tiling_data.h"

using namespace AscendC;

template <typename D_T, bool isTailR>
class ReduceLogSumKernel {
public:
    // ─── Reducer constants ───
    static constexpr float kIdentity = 0.0f;
    static constexpr bool kNeedsBisection = true;
    static constexpr bool kIsFastPath = true;

    // ─── UB layout constants ───
    static constexpr int32_t VL_F32 = 64;
    static constexpr int32_t BS_F32 = 8;
    static constexpr int32_t BLOCK_BYTES = 32;

    struct OuterIdx {
        int64_t aIdx[9];
        int64_t aOff;
        int64_t aLen;
    };

    struct UBAxisDesc {
        int32_t gmIdx;
        int64_t ubSize;
        int64_t paddedSize;
        int64_t gmStride;
    };

    // ─── Init ───
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ReduceLogSumTilingData* td)
    {
        td_ = td;

        axisNum_ = td->axisNum;
        aSplitAxisIdx_ = td->aSplitAxisIdx;
        rSplitAxisIdx_ = td->rSplitAxisIdx;
        aUbFactor_ = td->aUbFactor;
        aUbFactorAlign_ = td->aUbFactorAlign;
        rUbFactor_ = td->rUbFactor;
        rUbFactorAlign_ = td->rUbFactorAlign;
        innerAProd_ = td->innerAProd;
        innerAProdAlign_ = td->innerAProdAlign;
        innerRProd_ = td->innerRProd;
        innerRProdAlign_ = td->innerRProdAlign;
        rLoopCntTotal_ = td->rLoopCntTotal;
        aLoopCntTotal_ = td->aLoopCntTotal;
        aSplitChunkCnt_ = td->aSplitChunkCnt;
        aBigCoreLoopCnt_ = td->aBigCoreLoopCnt;
        aSmallCoreLoopCnt_ = td->aSmallCoreLoopCnt;
        aBigCoreCnt_ = td->aBigCoreCnt;
        usedCoreNum_ = td->usedCoreNum;
        preReduceUbSize_ = td->preReduceUbSize;
        postReduceUbSize_ = td->postReduceUbSize;
        tmpBufUbSize_ = td->tmpBufUbSize;
        cacheBufUbSize_ = td->cacheBufUbSize;

        for (int32_t i = 0; i < 9; ++i) {
            axisShape_[i] = td->axisShape[i];
            axisStride_[i] = td->axisStride[i];
        }

        // Derived geometry
        aBundleEntries_ = static_cast<uint32_t>(aUbFactorAlign_ * innerAProdAlign_);
        rBundleFull_ = static_cast<uint32_t>(rUbFactorAlign_ * innerRProdAlign_);
        totalElemsPerSlot_ = aBundleEntries_ * rBundleFull_;

        // Outer R product: product of R axes outside rSplitAxisIdx
        outerRProd_ = 1;
        for (int32_t k = 0; k < rSplitAxisIdx_; k += 2) {
            if (k + 1 < axisNum_) {
                outerRProd_ *= axisShape_[k + 1];
            }
        }
        int64_t rChunkCnt = (axisShape_[rSplitAxisIdx_] + rUbFactor_ - 1) / rUbFactor_;
        outerRProd_ *= rChunkCnt;
        // outerRProd_ should equal rLoopCntTotal_

        // Last A/R indices
        lastAIdx_ = (axisNum_ - 1) % 2 == 0 ? axisNum_ - 1 : axisNum_ - 2;
        lastRIdx_ = (axisNum_ - 1) % 2 == 1 ? axisNum_ - 1 : axisNum_ - 2;

        hasMultiR_ = false;
        {
            int32_t rCount = 0;
            for (int32_t i = 0; i < axisNum_; ++i) {
                if (i % 2 == 1)
                    ++rCount;
            }
            hasMultiR_ = (rCount > 1);
        }

        // Global tensors
        xGm_ = (__gm__ D_T*)x;
        yGm_ = (__gm__ D_T*)y;

        // Init buffers
        InitBuffer(preIn_, static_cast<uint32_t>(preReduceUbSize_));
        InitBuffer(tmpBuf_, static_cast<uint32_t>(tmpBufUbSize_ * 2));
        InitBuffer(cacheBuf_, static_cast<uint32_t>(cacheBufUbSize_));
        InitBuffer(outBuf_, static_cast<uint32_t>(postReduceUbSize_));
    }

    // ─── Process ───
    __aicore__ inline void Process()
    {
        int64_t blockIdx = GetBlockIdx();
        if (blockIdx >= usedCoreNum_)
            return;

        // blockIdx → [aLoopStart, aLoopEnd)
        int64_t aLoopStart, aLoopEnd;
        if (blockIdx < aBigCoreCnt_) {
            aLoopStart = blockIdx * aBigCoreLoopCnt_;
            aLoopEnd = aLoopStart + aBigCoreLoopCnt_;
        } else {
            aLoopStart = aBigCoreCnt_ * aBigCoreLoopCnt_ + (blockIdx - aBigCoreCnt_) * aSmallCoreLoopCnt_;
            aLoopEnd = aLoopStart + aSmallCoreLoopCnt_;
        }

        // Cache UB pointers for VF
        __ubuf__ D_T* preInUb = preIn_.GetView<D_T>().GetPhyAddr();
        __ubuf__ float* tmp0Ub = tmpBuf_.GetView<float>().GetPhyAddr();
        __ubuf__ float* tmp1Ub = (__ubuf__ float*)((uintptr_t)tmpBuf_.GetPhyAddr() + tmpBufUbSize_);
        __ubuf__ D_T* outUb = outBuf_.GetView<D_T>().GetPhyAddr();

        uint32_t aBundle = aBundleEntries_;
        uint32_t rBundle = rBundleFull_;
        uint32_t totalE = totalElemsPerSlot_;
        uint32_t dimAAlign = aBundle;

        int64_t rUbF = rUbFactor_;
        int64_t rUbFAlign = rUbFactorAlign_;
        uint32_t innerRPA = static_cast<uint32_t>(innerRProdAlign_);

        uint64_t bisectionPos = FindNearestPower2(static_cast<uint64_t>(rLoopCntTotal_));
        uint64_t bisectionTail = rLoopCntTotal_ - bisectionPos;

        for (int64_t aLoopIdx = aLoopStart; aLoopIdx < aLoopEnd; ++aLoopIdx) {
            OuterIdx idx = UnravelALoop(aLoopIdx);

            ClearCacheTree();

            // ─── Phase A: main-tail pairing ───
            for (int64_t i = 0; i < static_cast<int64_t>(bisectionTail); ++i) {
                // --- Main slot (tmpBuf[0]) ---
                int64_t rLenMain = RLenOfChunk(i);
                DoCopyInTile(GmInputOffset(idx, i), idx.aLen, rLenMain, preInUb, rUbF);
                CastPreElewiseVf(tmp0Ub, preInUb, totalE);
                if (rLenMain < rUbF) {
                    ClearChunkExtensionVf(tmp0Ub, aBundle, innerRPA, static_cast<uint32_t>(rUbF),
                                          static_cast<uint32_t>(rUbFAlign), rLenMain);
                }

                // --- Tail slot (tmpBuf[1]) ---
                int64_t rLenTail = RLenOfChunk(i + bisectionPos);
                DoCopyInTile(GmInputOffset(idx, i + bisectionPos), idx.aLen, rLenTail, preInUb, rUbF);
                CastPreElewiseVf(tmp1Ub, preInUb, totalE);
                if (rLenTail < rUbF) {
                    ClearChunkExtensionVf(tmp1Ub, aBundle, innerRPA, static_cast<uint32_t>(rUbF),
                                          static_cast<uint32_t>(rUbFAlign), rLenTail);
                }

                MergeTmpBufVf(tmp0Ub, tmp1Ub, totalE);
                ReduceOnTmpBuf0(aBundle, rBundle);
                DoCaching(GetCacheID(i), dimAAlign);
            }

            // ─── Phase B: independent ───
            for (int64_t i = static_cast<int64_t>(bisectionTail); i < static_cast<int64_t>(bisectionPos); ++i) {
                int64_t rLen = RLenOfChunk(i);
                DoCopyInTile(GmInputOffset(idx, i), idx.aLen, rLen, preInUb, rUbF);
                CastPreElewiseVf(tmp0Ub, preInUb, totalE);
                if (rLen < rUbF) {
                    ClearChunkExtensionVf(tmp0Ub, aBundle, innerRPA, static_cast<uint32_t>(rUbF),
                                          static_cast<uint32_t>(rUbFAlign), rLen);
                }
                ReduceOnTmpBuf0(aBundle, rBundle);
                DoCaching(GetCacheID(i), dimAAlign);
            }

            // ─── Post-elewise: log + cast back ───
            __ubuf__ float* root = GetCacheRoot();
            PostElewiseVf(root, outUb, dimAAlign);

            // ─── CopyOut ───
            int64_t gmOutOff = GmOutputOffset(idx);
            DoCopyOutTile(gmOutOff, idx);
        }
    }

private:
    // ─── Tiling data fields ───
    const ReduceLogSumTilingData* td_;
    int32_t axisNum_;
    int32_t aSplitAxisIdx_;
    int32_t rSplitAxisIdx_;
    int64_t axisShape_[9];
    int64_t axisStride_[9];
    int64_t aUbFactor_;
    int64_t aUbFactorAlign_;
    int64_t rUbFactor_;
    int64_t rUbFactorAlign_;
    int64_t innerAProd_;
    int64_t innerAProdAlign_;
    int64_t innerRProd_;
    int64_t innerRProdAlign_;
    int64_t rLoopCntTotal_;
    int64_t aLoopCntTotal_;
    int64_t aSplitChunkCnt_;
    int64_t aBigCoreLoopCnt_;
    int64_t aSmallCoreLoopCnt_;
    int32_t aBigCoreCnt_;
    int32_t usedCoreNum_;
    int64_t preReduceUbSize_;
    int64_t postReduceUbSize_;
    int64_t tmpBufUbSize_;
    int64_t cacheBufUbSize_;

    // ─── Derived members ───
    uint32_t aBundleEntries_;
    uint32_t rBundleFull_;
    uint32_t totalElemsPerSlot_;
    int64_t outerRProd_;
    int32_t lastRIdx_;
    int32_t lastAIdx_;
    bool hasMultiR_;

    // ─── Buffers ───
    TBuf<TPosition::VECCALC> preIn_;
    TBuf<TPosition::VECCALC> tmpBuf_;
    TBuf<TPosition::VECCALC> cacheBuf_;
    TBuf<TPosition::VECCALC> outBuf_;
    GlobalTensor<D_T> xGm_;
    GlobalTensor<D_T> yGm_;

    // ═══════════════════════════════════════════════
    //  Geometry helpers
    // ═══════════════════════════════════════════════

    __aicore__ inline OuterIdx UnravelALoop(int64_t aLoopIdx)
    {
        OuterIdx idx = {};
        int64_t rem = aLoopIdx;

        int64_t aSplitChunkIdx = rem % aSplitChunkCnt_;
        rem /= aSplitChunkCnt_;

        for (int32_t k = aSplitAxisIdx_ - 2; k >= 0; k -= 2) {
            idx.aIdx[k] = rem % axisShape_[k];
            rem /= axisShape_[k];
        }

        idx.aOff = aSplitChunkIdx * aUbFactor_;
        idx.aLen = min(aUbFactor_, axisShape_[aSplitAxisIdx_] - idx.aOff);
        return idx;
    }

    __aicore__ inline int64_t GmInputOffset(const OuterIdx& idx, int64_t rIdx)
    {
        int64_t off = 0;

        // Outer A axis contributions (excluding aSplit axis)
        for (int32_t k = 0; k < aSplitAxisIdx_; k += 2) {
            off += idx.aIdx[k] * axisStride_[k];
        }
        off += idx.aOff * axisStride_[aSplitAxisIdx_];

        // Unravel rIdx to get outer R indices and rSplit chunk
        int64_t rChunkCnt = (axisShape_[rSplitAxisIdx_] + rUbFactor_ - 1) / rUbFactor_;
        int64_t rChunkIdx = rIdx % rChunkCnt;
        int64_t rem = rIdx / rChunkCnt;

        off += rChunkIdx * rUbFactor_ * axisStride_[rSplitAxisIdx_];

        for (int32_t k = rSplitAxisIdx_ - 2; k >= 1; k -= 2) {
            int64_t rOuterIdx = rem % axisShape_[k];
            rem /= axisShape_[k];
            off += rOuterIdx * axisStride_[k];
        }

        return off;
    }

    __aicore__ inline void UnravelR(int64_t rIdx, int64_t* rOuterIdx, int64_t& rChunk)
    {
        int64_t rChunkCnt = (axisShape_[rSplitAxisIdx_] + rUbFactor_ - 1) / rUbFactor_;
        rChunk = rIdx % rChunkCnt;
        int64_t rem = rIdx / rChunkCnt;

        for (int32_t k = rSplitAxisIdx_ - 2; k >= 1; k -= 2) {
            rOuterIdx[k] = rem % axisShape_[k];
            rem /= axisShape_[k];
        }
    }

    __aicore__ inline int64_t RLenOfChunk(int64_t rIdx)
    {
        int64_t rChunkCnt = (axisShape_[rSplitAxisIdx_] + rUbFactor_ - 1) / rUbFactor_;
        int64_t chunkIdx = rIdx % rChunkCnt;
        int64_t rOff = chunkIdx * rUbFactor_;
        return min(rUbFactor_, axisShape_[rSplitAxisIdx_] - rOff);
    }

    __aicore__ inline int64_t GmOutputOffset(const OuterIdx& idx)
    {
        // Output strides for A axes (dense, no R axes)
        int64_t outStride[9] = {0};
        int64_t prod = 1;
        for (int32_t k = lastAIdx_; k >= 0; k -= 2) {
            outStride[k] = prod;
            prod *= axisShape_[k];
        }

        int64_t off = 0;
        for (int32_t k = 0; k < aSplitAxisIdx_; k += 2) {
            off += idx.aIdx[k] * outStride[k];
        }
        off += idx.aOff * outStride[aSplitAxisIdx_];
        return off;
    }

    // ═══════════════════════════════════════════════
    //  BuildUBAxes  +  DoCopyInTile
    // ═══════════════════════════════════════════════

    __aicore__ inline int32_t BuildUBAxes(int64_t aLen, int64_t rLen, UBAxisDesc* ubAxes)
    {
        int32_t k = 0;
        const int64_t bsElem = BLOCK_BYTES / static_cast<int64_t>(sizeof(D_T));

        if constexpr (isTailR) {
            // Inner bundle = R bundle: rSplit .. lastR
            for (int32_t i = axisNum_ - 1; i >= rSplitAxisIdx_; --i) {
                if (i % 2 != 1)
                    continue;
                int64_t actual, padded;
                if (i == rSplitAxisIdx_) {
                    actual = rLen;
                    padded = rUbFactorAlign_;
                } else if (i == lastRIdx_) {
                    actual = axisShape_[i];
                    padded = (actual + bsElem - 1) / bsElem * bsElem;
                } else {
                    actual = axisShape_[i];
                    padded = actual;
                }
                ubAxes[k] = {i, actual, padded, axisStride_[i]};
                ++k;
            }
            // Outer bundle = A bundle: aSplit .. lastA
            for (int32_t i = axisNum_ - 1; i >= aSplitAxisIdx_; --i) {
                if (i % 2 != 0)
                    continue;
                ubAxes[k] = {i, (i == aSplitAxisIdx_) ? aLen : axisShape_[i],
                             (i == aSplitAxisIdx_) ? aUbFactor_ : axisShape_[i], axisStride_[i]};
                ++k;
            }
        } else {
            // tail-A: inner bundle = A bundle
            for (int32_t i = axisNum_ - 1; i >= aSplitAxisIdx_; --i) {
                if (i % 2 != 0)
                    continue;
                int64_t actual, padded;
                if (i == aSplitAxisIdx_) {
                    actual = aLen;
                    padded = (i == lastAIdx_) ? aUbFactorAlign_ : aUbFactor_;
                } else if (i == lastAIdx_) {
                    actual = axisShape_[i];
                    padded = (actual + bsElem - 1) / bsElem * bsElem;
                } else {
                    actual = axisShape_[i];
                    padded = actual;
                }
                ubAxes[k] = {i, actual, padded, axisStride_[i]};
                ++k;
            }
            // Outer bundle = R bundle: rSplit .. lastR
            for (int32_t i = axisNum_ - 1; i >= rSplitAxisIdx_; --i) {
                if (i % 2 != 1)
                    continue;
                ubAxes[k] = {i, (i == rSplitAxisIdx_) ? rLen : axisShape_[i],
                             (i == rSplitAxisIdx_) ? rUbFactorAlign_ : axisShape_[i], axisStride_[i]};
                ++k;
            }
        }
        return k;
    }

    __aicore__ inline void DoCopyInTile(int64_t baseGmOff, int64_t aLen, int64_t rLen, __ubuf__ D_T* dst,
                                        int64_t paddedSize)
    {
        (void)paddedSize;
        UBAxisDesc axes[9];
        const int32_t K = BuildUBAxes(aLen, rLen, axes);
        const int32_t dt = static_cast<int32_t>(sizeof(D_T));

        // ── Axis 0 (innermost burst tail) → blockLen ──
        DataCopyExtParams ext{};
        ext.blockLen = static_cast<uint32_t>(axes[0].ubSize * dt);

        // rightPadding for partial tail axis
        uint32_t misalign = ext.blockLen & 0x1Fu;
        uint8_t rPad = (misalign == 0) ? 0 : static_cast<uint8_t>((32u - misalign) / dt);
        DataCopyPadExtParams<D_T> padParams{true, 0, rPad, D_T(0)};

        int64_t copyPadBytes = (ext.blockLen + 31) / 32 * 32; // CeilAlign to 32B
        ext.dstStride = (axes[0].paddedSize * dt - static_cast<int64_t>(copyPadBytes)) / 32;

        // ── Axis 1 → blockCount, srcStride (gap) ──
        if (K >= 2) {
            ext.blockCount = static_cast<uint16_t>(axes[1].ubSize);
            ext.srcStride = axes[1].gmStride * dt - static_cast<int64_t>(ext.blockLen);
        } else {
            ext.blockCount = 1;
            ext.srcStride = 0;
        }

        // ── UB byte strides ──
        int64_t ubStride[9];
        ubStride[0] = dt;
        for (int32_t i = 1; i < K; ++i) {
            ubStride[i] = ubStride[i - 1] * axes[i - 1].paddedSize;
        }

        // ── Loop mode for axes 2 and 3 ──
        LoopModeParams lp{};
        bool useLoopMode = (K >= 3);
        if (K >= 3) {
            lp.loop1Size = static_cast<uint32_t>(axes[2].ubSize);
            lp.loop1SrcStride = axes[2].gmStride * dt;
            lp.loop1DstStride = ubStride[2];
            lp.loop2Size = 1;
        }
        if (K >= 4) {
            lp.loop2Size = static_cast<uint32_t>(axes[3].ubSize);
            lp.loop2SrcStride = axes[3].gmStride * dt;
            lp.loop2DstStride = ubStride[3];
        }

        if (useLoopMode) {
            SetLoopModePara(lp, DataCopyMVType::OUT_TO_UB);
        }

        // ── Axes 4+ → host for ──
        int64_t outerProd = 1;
        for (int32_t k = 4; k < K; ++k) {
            outerProd *= axes[k].ubSize;
        }

        LocalTensor<D_T> dstLocal = preIn_.GetView<D_T>();

        for (int64_t flat = 0; flat < outerProd; ++flat) {
            int64_t addGm = 0, addUb = 0, cur = flat;
            for (int32_t k = 4; k < K; ++k) {
                int64_t ix = cur % axes[k].ubSize;
                cur /= axes[k].ubSize;
                addGm += ix * axes[k].gmStride;
                addUb += ix * ubStride[k];
            }
            DataCopyPad(dstLocal[addUb / dt], xGm_[baseGmOff + addGm], ext, padParams);
        }

        if (useLoopMode) {
            ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
        }
    }

    // ═══════════════════════════════════════════════
    //  CastPreElewiseVf  (D_T → fp32)
    // ═══════════════════════════════════════════════

    __aicore__ inline void CastPreElewiseVf(__ubuf__ float* buf, __ubuf__ D_T* src, uint32_t totalElems)
    {
        constexpr bool kNeedCast = !AscendC::IsSameType<D_T, float>::value;

        static constexpr AscendC::Reg::CastTrait kCastB16ToF32 = {
            AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_NONE};

        uint32_t remaining = totalElems;
        uint16_t repeatTime = static_cast<uint16_t>((totalElems + VL_F32 - 1) / VL_F32);

        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<D_T> srcReg;
            AscendC::Reg::RegTensor<float> f32Reg;
            AscendC::Reg::MaskReg mask;

            for (uint16_t i = 0; i < repeatTime; ++i) {
                int32_t off = static_cast<int32_t>(i) * VL_F32;
                mask = AscendC::Reg::UpdateMask<float>(remaining);

                if constexpr (kNeedCast) {
                    AscendC::Reg::LoadAlign<D_T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(srcReg, src + off);
                    AscendC::Reg::Cast<float, D_T, kCastB16ToF32>(f32Reg, srcReg, mask);
                } else {
                    AscendC::Reg::LoadAlign(f32Reg, reinterpret_cast<__ubuf__ float*>(src) + off);
                }

                AscendC::Reg::StoreAlign(buf + off, f32Reg, mask);
            }
        }
    }

    // ═══════════════════════════════════════════════
    //  ReduceOnTmpBuf0
    // ═══════════════════════════════════════════════

    __aicore__ inline void ReduceOnTmpBuf0(uint32_t aBundle, uint32_t rBundle)
    {
        auto tmp0 = tmpBuf_.GetView<float>();
        auto tmp1 = tmpBuf_.GetView<float>(tmpBufUbSize_ / sizeof(float));

        if constexpr (isTailR) {
            constexpr auto Pattern = AscendC::Pattern::Reduce::AR;
            uint32_t srcShape[2] = {aBundle, rBundle};
            AscendC::ReduceSum<float, Pattern, true>(tmp1, tmp0, srcShape, true);
        } else {
            constexpr auto Pattern = AscendC::Pattern::Reduce::RA;
            uint32_t srcShape[2] = {rBundle, aBundle};
            AscendC::ReduceSum<float, Pattern, true>(tmp1, tmp0, srcShape, true);
        }
    }

    // ═══════════════════════════════════════════════
    //  Cache tree (bisection)
    // ═══════════════════════════════════════════════

    __aicore__ inline void ClearCacheTree()
    {
        // Clear entire cacheBuf to identity (0.0f)
        uint32_t cacheElems = static_cast<uint32_t>(cacheBufUbSize_ / sizeof(float));
        uint16_t repeatTime = static_cast<uint16_t>((cacheElems + VL_F32 - 1) / VL_F32);

        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<float> idReg;
            AscendC::Reg::MaskReg mask;
            AscendC::Reg::Duplicate(idReg, kIdentity);
            __ubuf__ float* cache = cacheBuf_.GetView<float>().GetPhyAddr();

            uint32_t remaining = cacheElems;
            for (uint16_t i = 0; i < repeatTime; ++i) {
                int32_t off = static_cast<int32_t>(i) * VL_F32;
                mask = AscendC::Reg::UpdateMask<float>(remaining);
                AscendC::Reg::StoreAlign(cache + off, idReg, mask);
            }
        }
    }

    __aicore__ inline int64_t GetCacheID(int64_t idx)
    {
        return static_cast<int64_t>(AscendC::count_ones(idx ^ (idx + 1))) - 1;
    }

    __aicore__ inline void DoCaching(int64_t cacheID, uint32_t dimAAlign)
    {
        __ubuf__ float* src = (__ubuf__ float*)((uintptr_t)tmpBuf_.GetPhyAddr() + tmpBufUbSize_);
        __ubuf__ float* cache = cacheBuf_.GetView<float>().GetPhyAddr();

        constexpr uint32_t BLOCK_F32 = 8;
        const uint32_t levelStride = (dimAAlign + BLOCK_F32 - 1) / BLOCK_F32 * BLOCK_F32;

        uint32_t remaining = dimAAlign;
        uint16_t repeatTime = static_cast<uint16_t>((dimAAlign + VL_F32 - 1) / VL_F32);
        const uint16_t cacheIDU16 = static_cast<uint16_t>(cacheID);

        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<float> aReg, bReg;
            AscendC::Reg::MaskReg mask;

            for (uint16_t i = 0; i < repeatTime; ++i) {
                int32_t off = static_cast<int32_t>(i) * VL_F32;
                mask = AscendC::Reg::UpdateMask<float>(remaining);

                // Load reduce result (from tmpBuf[1])
                AscendC::Reg::LoadAlign(aReg, src + off);

                // Absorb all lower cache levels
                for (uint16_t j = 0; j < cacheIDU16; ++j) {
                    int32_t jOff = static_cast<int32_t>(j) * static_cast<int32_t>(levelStride) + off;
                    AscendC::Reg::LoadAlign(bReg, cache + jOff);
                    AscendC::Reg::Add(aReg, aReg, bReg, mask);
                }

                // Write to current level
                int32_t dstOff = static_cast<int32_t>(cacheID) * static_cast<int32_t>(levelStride) + off;
                AscendC::Reg::StoreAlign(cache + dstOff, aReg, mask);
            }
        }
    }

    __aicore__ inline __ubuf__ float* GetCacheRoot()
    {
        uint64_t bisectionPos = FindNearestPower2(static_cast<uint64_t>(rLoopCntTotal_));
        uint64_t cacheCount = 0;
        {
            uint64_t v = bisectionPos;
            while (v > 1) {
                v >>= 1;
                cacheCount++;
            }
            cacheCount++;
        }
        if (cacheCount == 0)
            cacheCount = 1;

        constexpr uint32_t BLOCK_F32 = 8;
        uint32_t dimAAlign = aBundleEntries_;
        uint32_t levelStride = (dimAAlign + BLOCK_F32 - 1) / BLOCK_F32 * BLOCK_F32;

        __ubuf__ float* cache = cacheBuf_.GetView<float>().GetPhyAddr();
        return cache + (cacheCount - 1) * levelStride;
    }

    __aicore__ inline uint64_t FindNearestPower2(uint64_t value)
    {
        if (value == 0)
            return 0;
        if (value <= 2)
            return 1;
        if (value <= 4)
            return 2;
        const uint64_t num = value - 1;
        const uint64_t pow = 63 - AscendC::ScalarCountLeadingZero(num);
        return static_cast<uint64_t>(1) << pow;
    }

    // ═══════════════════════════════════════════════
    //  ClearChunkExtensionVf  (partial R chunk)
    // ═══════════════════════════════════════════════

    __aicore__ inline void ClearChunkExtensionVf(__ubuf__ float* slotBase, uint32_t aBundleEntries, uint32_t innerRPA,
                                                 uint32_t rUbFactor, uint32_t rUbFactorAlign, int64_t rLen)
    {
        constexpr uint32_t BS_TMP = 8; // 32 / sizeof(float)

        if constexpr (isTailR) {
            const uint32_t rLenInner = static_cast<uint32_t>(rLen) * innerRPA;
            const uint32_t extStart = (rLenInner + BS_TMP - 1) / BS_TMP * BS_TMP;
            const uint32_t aStride = rUbFactorAlign * innerRPA;
            if (extStart >= aStride)
                return;

            const uint32_t extLanes = aStride - extStart;
            const uint32_t repPerA = (extLanes + VL_F32 - 1) / VL_F32;
            const uint16_t aU16 = static_cast<uint16_t>(aBundleEntries);

            __VEC_SCOPE__
            {
                AscendC::Reg::RegTensor<float> idReg;
                AscendC::Reg::Duplicate(idReg, kIdentity);

                for (uint16_t a = 0; a < aU16; ++a) {
                    int32_t aOff = static_cast<int32_t>(a) * static_cast<int32_t>(aStride);
                    uint32_t remaining = extLanes;
                    for (uint16_t r = 0; r < static_cast<uint16_t>(repPerA); ++r) {
                        int32_t off = aOff + static_cast<int32_t>(extStart) + static_cast<int32_t>(r) * VL_F32;
                        auto mask = AscendC::Reg::UpdateMask<float>(remaining);
                        AscendC::Reg::StoreAlign(slotBase + off, idReg, mask);
                    }
                }
            }
        } else {
            // tail-A: contiguous extension block
            // cellElems = aUbFactorAlign * innerAProdAlign * innerRProdAlign
            //          = aBundleEntries * innerRProdAlign (since aBundleEntries
            //            already includes innerAProdAlign)
            const uint32_t cellElems = aBundleEntries * static_cast<uint32_t>(innerRProdAlign_);
            const uint32_t startElem = static_cast<uint32_t>(rLen) * cellElems;
            const uint32_t totalClear = (rUbFactor - static_cast<uint32_t>(rLen)) * cellElems;
            const uint32_t repCount = (totalClear + VL_F32 - 1) / VL_F32;

            __VEC_SCOPE__
            {
                AscendC::Reg::RegTensor<float> idReg;
                AscendC::Reg::Duplicate(idReg, kIdentity);
                AscendC::Reg::MaskReg mask;
                uint32_t remaining = totalClear;
                for (uint16_t i = 0; i < static_cast<uint16_t>(repCount); ++i) {
                    int32_t off = static_cast<int32_t>(startElem) + static_cast<int32_t>(i) * VL_F32;
                    mask = AscendC::Reg::UpdateMask<float>(remaining);
                    AscendC::Reg::StoreAlign(slotBase + off, idReg, mask);
                }
            }
        }
    }

    // ═══════════════════════════════════════════════
    //  MergeTmpBufVf
    // ═══════════════════════════════════════════════

    __aicore__ inline void MergeTmpBufVf(__ubuf__ float* p0, __ubuf__ float* p1, uint32_t totalElems)
    {
        uint32_t remaining = totalElems;
        uint16_t repeatTime = static_cast<uint16_t>((totalElems + VL_F32 - 1) / VL_F32);

        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<float> aReg, bReg;
            AscendC::Reg::MaskReg mask;

            for (uint16_t i = 0; i < repeatTime; ++i) {
                int32_t off = static_cast<int32_t>(i) * VL_F32;
                mask = AscendC::Reg::UpdateMask<float>(remaining);
                AscendC::Reg::LoadAlign(aReg, p0 + off);
                AscendC::Reg::LoadAlign(bReg, p1 + off);
                AscendC::Reg::Add(aReg, aReg, bReg, mask);
                AscendC::Reg::StoreAlign(p0 + off, aReg, mask);
            }
        }
    }

    // ═══════════════════════════════════════════════
    //  PostElewiseVf  (Log + cast back)
    // ═══════════════════════════════════════════════

    __aicore__ inline void PostElewiseVf(__ubuf__ float* src, __ubuf__ D_T* dst, uint32_t aTotal)
    {
        constexpr bool kNeedCast = !AscendC::IsSameType<D_T, float>::value;

        // f32->b16 cast trait (narrowing: must set sat+round)
        static constexpr AscendC::Reg::CastTrait kCastF32ToB16 = {
            AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT, AscendC::Reg::MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_RINT};

        uint32_t remaining = aTotal;
        uint16_t repeatTime = static_cast<uint16_t>((aTotal + VL_F32 - 1) / VL_F32);

        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<float> f32Reg;
            AscendC::Reg::RegTensor<D_T> b16Reg;
            AscendC::Reg::MaskReg mask;

            for (uint16_t i = 0; i < repeatTime; ++i) {
                int32_t off = static_cast<int32_t>(i) * VL_F32;
                mask = AscendC::Reg::UpdateMask<float>(remaining);

                // 1) Load fp32
                AscendC::Reg::LoadAlign(f32Reg, src + off);

                // 2) vlog
                AscendC::Reg::Ln(f32Reg, f32Reg, mask);

                // 3) Store (with cast if needed)
                if constexpr (kNeedCast) {
                    AscendC::Reg::Cast<D_T, float, kCastF32ToB16>(b16Reg, f32Reg, mask);
                    AscendC::Reg::StoreAlign<D_T, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst + off, b16Reg, mask);
                } else {
                    AscendC::Reg::StoreAlign(reinterpret_cast<__ubuf__ float*>(dst) + off, f32Reg, mask);
                }
            }
        }
    }

    // ═══════════════════════════════════════════════
    //  CopyOut  (3 paths)
    // ═══════════════════════════════════════════════

    __aicore__ inline void DoCopyOutTile(int64_t baseGmOff, const OuterIdx& idx)
    {
        LocalTensor<D_T> outTensor = outBuf_.GetView<D_T>();

        if constexpr (isTailR) {
            // Path 1: tail-R single burst
            int64_t blockLen = idx.aLen * innerAProd_ * sizeof(D_T);
            DataCopyExtParams cp{1, static_cast<uint32_t>(blockLen), 0, 0, 0};
            DataCopyPad(yGm_ + baseGmOff, outTensor, cp);
        } else {
            if (aSplitAxisIdx_ == lastAIdx_) {
                // Path 2: tail-A + aSplit==LastA, single burst
                int64_t blockLen = idx.aLen * sizeof(D_T);
                DataCopyExtParams cp{1, static_cast<uint32_t>(blockLen), 0, 0, 0};
                DataCopyPad(yGm_ + baseGmOff, outTensor, cp);
            } else {
                // Path 3: tail-A + aSplit!=LastA, multi burst
                int64_t blockLen = axisShape_[lastAIdx_] * sizeof(D_T);
                int64_t blockCount = (idx.aLen * innerAProd_) / axisShape_[lastAIdx_];
                DataCopyExtParams cp{static_cast<uint16_t>(blockCount), static_cast<uint32_t>(blockLen), 0, 0, 0};
                DataCopyPad(yGm_ + baseGmOff, outTensor, cp);
            }
        }
    }
};
