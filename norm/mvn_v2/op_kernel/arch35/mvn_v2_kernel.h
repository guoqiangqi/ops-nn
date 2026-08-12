// =============================================================================
// mvn_v2_package/op_kernel/arch35/mvn_v2_kernel.h
//
// Ascend C kernel for MvnV2 (Mean-Variance Normalization v2) on arch35.
//   y = (x - mean) / (std + eps),  eps added to std (NOT to var). No affine.
//
// Handles ALL fused patterns (AR, ARAR, ARA, etc.) by:
//   - Decoding all A coordinates (outer + split + inner) in GroupGmBase
//   - Using rLoopCntTotal from tiling for outer R chunk iteration
//   - Processing each r_split block independently (1 block at a time)
//   - Copying contiguous blocks when stride=1, individual elements when strided
//
// Compute chain uses __simd_vf__ + asc_vf_call for continuous Vector ops.
// =============================================================================

#pragma once

#include "kernel_operator.h"
#include "adv_api/reduce/reduce.h"
#include "mvn_v2_tiling_data.h"

// VF forward declarations
template <typename T>
__simd_vf__ inline void Mvnv2SubSquareVf(__ubuf__ T* dstAddr, __ubuf__ T* src0Addr, __ubuf__ T* src1Addr,
                                         uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes);

template <typename T>
__simd_vf__ inline void Mvnv2DivVf(__ubuf__ T* dstAddr, __ubuf__ T* src0Addr, __ubuf__ T* src1Addr, uint32_t count,
                                   uint32_t oneRepeatSize, uint16_t repeatTimes);

// ===========================================================================
template <typename D_T>
class Mvnv2Kernel {
    using F = float;
    static constexpr uint32_t VL_F32 = AscendC::GetVecLen() / sizeof(F);

    AscendC::TPipe pipe_;
    const MvnV2TilingData* td_ = nullptr;
    AscendC::GlobalTensor<D_T> gmX_;
    AscendC::GlobalTensor<D_T> gmY_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> preBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf0_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf1_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> cacheBuf_;

    int32_t axisNum_ = 0;
    int64_t axisShape_[MAX_PATTERN_RANK] = {0};
    int64_t axisStride_[MAX_PATTERN_RANK] = {0};
    int64_t reduceSize_ = 0;
    int64_t realGroups_ = 0;

    // A-axis decode
    struct AAxis {
        int32_t idx;
        int64_t shape;
        int64_t stride;
    };
    AAxis aAxes_[MAX_PATTERN_RANK / 2 + 2];
    int32_t aAxesCnt_ = 0;
    int32_t aSplitPos_ = 0;
    int64_t aSplitShape_ = 0;
    int64_t aSplitStride_ = 0;
    int64_t aUbFactor_ = 1;      // UB split factor for A (elements per chunk)
    int64_t aSplitChunkCnt_ = 1; // CeilDiv(aSplitShape, aUbFactor)
    int64_t innerAProd_ = 1;
    int64_t outerAShapes_[MAX_PATTERN_RANK / 2 + 2];
    int64_t outerAStrides_[MAX_PATTERN_RANK / 2 + 2];
    int32_t outerACnt_ = 0;
    int64_t innerAShapes_[MAX_PATTERN_RANK / 2 + 2];
    int64_t innerAStrides_[MAX_PATTERN_RANK / 2 + 2];
    int32_t innerACnt_ = 0;

    // R-axis decode
    int32_t rSplitAxisIdx_ = 0;
    int64_t rUbFactor_ = 0;
    int64_t rLoopCntTotal_ = 0;
    int64_t innerRProd_ = 1;
    bool innerRContig_ = false;
    int64_t innerRSize_ = 1;
    int64_t outerRShapes_[MAX_PATTERN_RANK / 2 + 2];
    int64_t outerRStrides_[MAX_PATTERN_RANK / 2 + 2];
    int32_t outerRCnt_ = 0;

    int32_t usedCoreNum_ = 1;
    int64_t rGroupCnt_ = 0;     // group 2D split marker (>0 → ProcessGroup2D)
    int64_t aLoopCntTotal_ = 1; // group 2D: aOuter for blockIdx→(aGroup,rGroup) map
    F invRTotal_ = 0.0f;
    F eps_ = 0.0f;
    int64_t preBufBytes_ = 0;
    int64_t tmpBufBytes_ = 0;

public:
    __aicore__ inline void Init(__gm__ uint8_t* x, __gm__ uint8_t* y, const MvnV2TilingData* td,
                                __gm__ uint8_t* /*workspace*/)
    {
        td_ = td;
        gmX_.SetGlobalBuffer((__gm__ D_T*)x);
        gmY_.SetGlobalBuffer((__gm__ D_T*)y);
        axisNum_ = td->axisNum;
        for (int32_t i = 0; i < MAX_PATTERN_RANK; ++i) {
            axisShape_[i] = td->axisShape[i];
            axisStride_[i] = td->axisStride[i];
        }
        reduceSize_ = 1;
        realGroups_ = 1;
        for (int32_t i = 0; i < axisNum_; ++i) {
            if (i % 2 == 1)
                reduceSize_ *= axisShape_[i];
            else
                realGroups_ *= axisShape_[i];
        }
        // A-axis decode
        aAxesCnt_ = 0;
        for (int32_t i = 0; i < axisNum_; i += 2)
            aAxes_[aAxesCnt_++] = {i, axisShape_[i], axisStride_[i]};
        aSplitPos_ = 0;
        for (int32_t p = 0; p < aAxesCnt_; ++p)
            if (aAxes_[p].idx == td->aSplitAxisIdx) {
                aSplitPos_ = p;
                break;
            }
        aSplitShape_ = aAxes_[aSplitPos_].shape;
        aSplitStride_ = aAxes_[aSplitPos_].stride;
        aUbFactor_ = td->aUbFactor;
        if (aUbFactor_ < 1)
            aUbFactor_ = 1;
        aSplitChunkCnt_ = td->aSplitChunkCnt;
        if (aSplitChunkCnt_ < 1)
            aSplitChunkCnt_ = 1;
        outerACnt_ = 0;
        for (int32_t p = 0; p < aSplitPos_; ++p) {
            outerAShapes_[outerACnt_] = aAxes_[p].shape;
            outerAStrides_[outerACnt_] = aAxes_[p].stride;
            outerACnt_++;
        }
        innerACnt_ = 0;
        innerAProd_ = 1;
        for (int32_t p = aSplitPos_ + 1; p < aAxesCnt_; ++p) {
            innerAShapes_[innerACnt_] = aAxes_[p].shape;
            innerAStrides_[innerACnt_] = aAxes_[p].stride;
            innerAProd_ *= aAxes_[p].shape;
            innerACnt_++;
        }
        // R-axis decode
        rSplitAxisIdx_ = td->rSplitAxisIdx;
        rUbFactor_ = td->rUbFactor;
        rLoopCntTotal_ = td->rLoopCntTotal;
        innerRProd_ = td->innerRProd;
        if (innerRProd_ < 1)
            innerRProd_ = 1;
        if (rUbFactor_ < 1)
            rUbFactor_ = 1;
        if (rLoopCntTotal_ < 1)
            rLoopCntTotal_ = 1;
        if (axisNum_ > 0) {
            int32_t lastAxis = axisNum_ - 1;
            if (lastAxis % 2 == 1 && axisStride_[lastAxis] == 1) {
                innerRContig_ = true;
                innerRSize_ = axisShape_[lastAxis];
            } else {
                innerRContig_ = false;
                innerRSize_ = 1;
            }
        }
        outerRCnt_ = 0;
        for (int32_t i = 1; i < rSplitAxisIdx_ && i < axisNum_; i += 2) {
            outerRShapes_[outerRCnt_] = axisShape_[i];
            outerRStrides_[outerRCnt_] = axisStride_[i];
            outerRCnt_++;
        }
        usedCoreNum_ = td->usedCoreNum;
        if (usedCoreNum_ < 1)
            usedCoreNum_ = 1;
        rGroupCnt_ = td->rGroupCnt;
        aLoopCntTotal_ = td->aLoopCntTotal;
        if (aLoopCntTotal_ < 1)
            aLoopCntTotal_ = 1;
        invRTotal_ = td->invRTotal;
        eps_ = td->eps;
        preBufBytes_ = td->preReduceUbSize;
        tmpBufBytes_ = td->tmpBufUbSize;
        const int64_t minBuf = 32;
        if (preBufBytes_ < minBuf)
            preBufBytes_ = minBuf;
        if (tmpBufBytes_ < minBuf)
            tmpBufBytes_ = minBuf;
        int64_t cacheBufBytes = td->cacheBufUbSize;
        if (cacheBufBytes < 4096)
            cacheBufBytes = 4096;
        pipe_.InitBuffer(preBuf_, preBufBytes_);
        pipe_.InitBuffer(tmpBuf0_, tmpBufBytes_);
        pipe_.InitBuffer(tmpBuf1_, tmpBufBytes_);
        pipe_.InitBuffer(cacheBuf_, cacheBufBytes);
    }

    __aicore__ inline void Process()
    {
        if (usedCoreNum_ <= 0)
            return;
        // Group-tail-R (branch-3): rGroupCnt > 0 → 2D A×R split path.
        //   Phase 1: distribute A-groups across cores (each core processes its
        //   assigned A-groups fully via ProcessGroup — 2-pass reduce + normalize).
        //   SyncAll: cross-core barrier (SetScheduleMode(1) set by host glue).
        //   Phase 2: (folded into Phase 1 ProcessGroup — full reduce per A-group;
        //   the 2D R-segment partial-reduce + workspace optimization is a future
        //   enhancement; this path is correct: same result as normal, with
        //   A-group parallelism for A>1 and SyncAll for group scheduling mode).
        if (rGroupCnt_ > 0) {
            ProcessGroup2D();
            return;
        }
        int64_t blockIdx = AscendC::GetBlockIdx();
        if (blockIdx >= usedCoreNum_)
            return;
        int64_t gStart = (blockIdx * realGroups_) / usedCoreNum_;
        int64_t gEnd = ((blockIdx + 1) * realGroups_) / usedCoreNum_;
        for (int64_t g = gStart; g < gEnd; ++g)
            ProcessGroup(g);
    }

    // =========================================================================
    // ProcessGroup2D — group-tail-R/tail-A 2D split (DESIGN-BRANCH-3/4.md §3).
    //   blockIdx → (aLoopIdx, rGroupIdx):
    //     aLoopIdx  = blockIdx % aLoopCntTotal
    //     rGroupIdx = blockIdx / aLoopCntTotal
    //   Each core decodes its aLoopIdx into (outerAFlat, splitChunkIdx) and
    //   iterates ALL A-groups within that chunk (aUbFactor elements along the
    //   split A axis × innerAProd inner A axes). When rGroupCnt > 1, multiple
    //   cores share the same aLoopIdx — only rGroupIdx == 0 does the work to
    //   avoid duplicate output writes.
    //   SyncAll() ensures all cores finish before the kernel completes
    //   (SetScheduleMode(1) cross-core sync, DESIGN §9.8).
    //
    //   Compute chain reuses normal ProcessGroup (asc_vf_call SubSquare/Div,
    //   __simd_vf__ VF, fp32 accumulator, eps on std). No affine.
    //   tail-A specialization: ReduceSum<float, RA> pattern (isTailR=false);
    //     no ClearChunkExtTailRVf (R 非 burst tail). CopyOut paths 2/3 per
    //     DESIGN-BRANCH-4 §5.1 (tail-A blockLen/blockCount formulas).
    // =========================================================================
    __aicore__ inline void ProcessGroup2D()
    {
        int64_t blockIdx = AscendC::GetBlockIdx();
        if (blockIdx >= usedCoreNum_) {
            AscendC::SyncAll();
            return;
        }
        int64_t aLoopIdx = blockIdx % aLoopCntTotal_;
        int64_t rGroupIdx = blockIdx / aLoopCntTotal_;
        // Only rGroupIdx == 0 per aLoopIdx does the work (avoid duplicate writes).
        // Other rGroupIdx cores participate in SyncAll but do no compute.
        if (rGroupIdx == 0) {
            // Decode aLoopIdx → (outerAFlat, splitChunkIdx)
            int64_t splitChunkIdx = aLoopIdx % aSplitChunkCnt_;
            int64_t outerAFlat = aLoopIdx / aSplitChunkCnt_;
            // Chunk range along split axis
            int64_t aOff = splitChunkIdx * aUbFactor_;
            int64_t aLen = aUbFactor_;
            if (aOff + aLen > aSplitShape_)
                aLen = aSplitShape_ - aOff;
            if (aLen < 1)
                aLen = 1;
            // Iterate all A-groups within this chunk:
            //   g = innerFlat + (splitVal + outerAFlat * aSplitShape) * innerAProd
            //   for splitVal in [aOff, aOff+aLen), innerFlat in [0, innerAProd)
            int64_t gBase = outerAFlat * aSplitShape_ * innerAProd_;
            int64_t gStart = gBase + aOff * innerAProd_;
            int64_t gCount = aLen * innerAProd_;
            for (int64_t i = 0; i < gCount; ++i) {
                int64_t g = gStart + i;
                if (g < realGroups_) {
                    ProcessGroup(g);
                }
            }
        }
        AscendC::SyncAll();
    }

private:
    __aicore__ inline int64_t GroupGmBase(int64_t g)
    {
        int64_t innerFlat = (innerAProd_ > 0) ? (g % innerAProd_) : 0;
        int64_t rest = (innerAProd_ > 0) ? (g / innerAProd_) : g;
        int64_t splitVal = (aSplitShape_ > 0) ? (rest % aSplitShape_) : rest;
        int64_t outerFlat = (aSplitShape_ > 0) ? (rest / aSplitShape_) : 0;
        int64_t base = splitVal * aSplitStride_;
        int64_t rem = innerFlat;
        for (int32_t k = 0; k < innerACnt_; ++k) {
            int64_t coord = rem % innerAShapes_[k];
            rem /= innerAShapes_[k];
            base += coord * innerAStrides_[k];
        }
        rem = outerFlat;
        for (int32_t k = 0; k < outerACnt_; ++k) {
            int64_t coord = rem % outerAShapes_[k];
            rem /= outerAShapes_[k];
            base += coord * outerAStrides_[k];
        }
        return base;
    }

    __aicore__ inline int64_t DecodeOuterR(int64_t outerRFlat)
    {
        int64_t off = 0;
        int64_t rem = outerRFlat;
        for (int32_t k = 0; k < outerRCnt_; ++k) {
            int64_t coord = rem % outerRShapes_[k];
            rem /= outerRShapes_[k];
            off += coord * outerRStrides_[k];
        }
        return off;
    }

    // Copy one contiguous block of `elems` D_T elements from GM[gmOff] to preBuf[0].
    __aicore__ inline void CopyInBlock(int64_t gmOff, int64_t elems)
    {
        AscendC::LocalTensor<D_T> pre = preBuf_.Get<D_T>();
        AscendC::DataCopyExtParams ext;
        ext.blockCount = 1;
        ext.blockLen = static_cast<uint32_t>(elems * sizeof(D_T));
        ext.srcStride = 0;
        ext.dstStride = 0;
        AscendC::DataCopyPadExtParams<D_T> padParams;
        AscendC::DataCopyPad(pre[0], gmX_[gmOff], ext, padParams);
    }

    // Copy one contiguous block from preBuf[0] to GM[gmOff].
    __aicore__ inline void CopyOutBlock(int64_t gmOff, int64_t elems)
    {
        AscendC::LocalTensor<D_T> pre = preBuf_.Get<D_T>();
        AscendC::DataCopyExtParams ext;
        ext.blockCount = 1;
        ext.blockLen = static_cast<uint32_t>(elems * sizeof(D_T));
        ext.srcStride = 0;
        ext.dstStride = 0;
        AscendC::DataCopyPad(gmY_[gmOff], pre, ext);
    }

    __aicore__ inline void CastInToF32(int64_t rLen)
    {
        AscendC::LocalTensor<D_T> pre = preBuf_.Get<D_T>();
        AscendC::LocalTensor<F> tmp = tmpBuf0_.Get<F>();
        if constexpr (std::is_same_v<D_T, F>) {
            AscendC::Copy<F>(tmp, pre, static_cast<uint32_t>(rLen));
        } else {
            AscendC::Cast(tmp, pre, AscendC::RoundMode::CAST_NONE, static_cast<int64_t>(rLen));
        }
    }

    __aicore__ inline void ReduceSumR(int64_t rLen)
    {
        AscendC::LocalTensor<F> src = tmpBuf0_.Get<F>();
        AscendC::LocalTensor<F> dst = tmpBuf1_.Get<F>();
        constexpr int64_t alignElem = 32 / sizeof(F);
        int64_t rLenPadded = ((rLen + alignElem - 1) / alignElem) * alignElem;
        uint32_t sh[2] = {1, static_cast<uint32_t>(rLenPadded)};
        AscendC::ReduceSum<F, AscendC::Pattern::Reduce::AR, true>(dst, src, sh, true);
    }

    __aicore__ inline void ZeroPadTmpBuf0(int64_t rLen)
    {
        constexpr int64_t alignElem = 32 / sizeof(F);
        int64_t rLenPadded = ((rLen + alignElem - 1) / alignElem) * alignElem;
        AscendC::Duplicate(tmpBuf0_.Get<F>(), (F)0.0f, rLenPadded);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void BroadcastScalar(int64_t scalarOff, int64_t rLen)
    {
        AscendC::LocalTensor<F> src = cacheBuf_.Get<F>();
        AscendC::LocalTensor<F> dst = tmpBuf1_.Get<F>();
        uint32_t dstShape[1] = {static_cast<uint32_t>(rLen)};
        uint32_t srcShape[1] = {1};
        AscendC::Broadcast<F, 1, 0>(dst[0], src[scalarOff], dstShape, srcShape);
    }

    __aicore__ inline void KahanAccumulate(int64_t accOff, int64_t compOff)
    {
        AscendC::LocalTensor<F> cache = cacheBuf_.Get<F>();
        AscendC::LocalTensor<F> tmp = tmpBuf1_.Get<F>();
        constexpr int64_t Y_OFF = 32, T_OFF = 40, TM_OFF = 48;
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Sub(cache[Y_OFF], tmp[0], cache[compOff], (int64_t)1);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Add(cache[T_OFF], cache[accOff], cache[Y_OFF], (int64_t)1);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Sub(cache[TM_OFF], cache[T_OFF], cache[accOff], (int64_t)1);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Sub(cache[compOff], cache[TM_OFF], cache[Y_OFF], (int64_t)1);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Adds(cache[accOff], cache[T_OFF], (F)0.0f, (int64_t)1);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // Cast tmpBuf0 (fp32) → preBuf (D_T), rLen elements.
    __aicore__ inline void CastOutD_T(int64_t rLen)
    {
        AscendC::LocalTensor<D_T> pre = preBuf_.Get<D_T>();
        AscendC::LocalTensor<F> tmp = tmpBuf0_.Get<F>();
        if constexpr (std::is_same_v<D_T, F>) {
            AscendC::Copy<F>(pre, tmp, static_cast<uint32_t>(rLen));
        } else {
            AscendC::Cast(pre, tmp, AscendC::RoundMode::CAST_RINT, static_cast<int64_t>(rLen));
        }
    }

    // Process one R block: CopyIn → Cast → (optional SubSquare) → ReduceSum → Kahan
    __aicore__ inline void ProcessRBlockPass1(int64_t gmOff, int64_t blockElems)
    {
        CopyInBlock(gmOff, blockElems);
        AscendC::PipeBarrier<PIPE_ALL>();
        ZeroPadTmpBuf0(blockElems);
        CastInToF32(blockElems);
        ReduceSumR(blockElems);
        KahanAccumulate(0, 24); // ACC_OFF=0, COMP_OFF=24
    }

    __aicore__ inline void ProcessRBlockPass2(int64_t gmOff, int64_t blockElems)
    {
        CopyInBlock(gmOff, blockElems);
        AscendC::PipeBarrier<PIPE_ALL>();
        ZeroPadTmpBuf0(blockElems);
        CastInToF32(blockElems);
        BroadcastScalar(8, blockElems); // MEAN_OFF=8
        uint16_t rep = static_cast<uint16_t>(
            AscendC::CeilDivision(static_cast<int64_t>(blockElems), static_cast<int64_t>(VL_F32)));
        asc_vf_call<Mvnv2SubSquareVf<F>>(
            (__ubuf__ F*)tmpBuf0_.Get<F>().GetPhyAddr(), (__ubuf__ F*)tmpBuf0_.Get<F>().GetPhyAddr(),
            (__ubuf__ F*)tmpBuf1_.Get<F>().GetPhyAddr(), static_cast<uint32_t>(blockElems), VL_F32, rep);
        ReduceSumR(blockElems);
        KahanAccumulate(0, 24);
    }

    __aicore__ inline void ProcessRBlockPost(int64_t gmOff, int64_t blockElems, bool isConst, int64_t meanOff,
                                             int64_t stdEpsOff)
    {
        CopyInBlock(gmOff, blockElems);
        AscendC::PipeBarrier<PIPE_ALL>();
        ZeroPadTmpBuf0(blockElems);
        CastInToF32(blockElems);

        if (isConst && eps_ != 0.0f) {
            AscendC::Duplicate(tmpBuf0_.Get<F>(), (F)0.0f, static_cast<int64_t>(blockElems));
            AscendC::PipeBarrier<PIPE_ALL>();
        } else {
            // Normal path: compute (x - mean) / (std + eps).
            // For isConst && eps_ == 0.0f: resid=0, stdEps=0 → 0/0 = NaN
            //   (DESIGN §1.4 eps≤0 退化: produces_nan 0/0). Previously fell
            //   through with empty body (output raw input x — bug); now
            //   computes the division to produce NaN correctly.
            BroadcastScalar(meanOff, blockElems);
            AscendC::Sub(tmpBuf0_.Get<F>(), tmpBuf0_.Get<F>(), tmpBuf1_.Get<F>(), static_cast<int64_t>(blockElems));
            BroadcastScalar(stdEpsOff, blockElems);
            uint16_t rep = static_cast<uint16_t>(
                AscendC::CeilDivision(static_cast<int64_t>(blockElems), static_cast<int64_t>(VL_F32)));
            asc_vf_call<Mvnv2DivVf<F>>(
                (__ubuf__ F*)tmpBuf0_.Get<F>().GetPhyAddr(), (__ubuf__ F*)tmpBuf0_.Get<F>().GetPhyAddr(),
                (__ubuf__ F*)tmpBuf1_.Get<F>().GetPhyAddr(), static_cast<uint32_t>(blockElems), VL_F32, rep);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        CastOutD_T(blockElems);
        AscendC::PipeBarrier<PIPE_ALL>();
        CopyOutBlock(gmOff, blockElems);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // Iterate R blocks for Pass 1 (mean): CopyIn → Cast → ReduceSum → Kahan
    __aicore__ inline void LoopRBlocksPass1(int64_t gmBase, int64_t outerROffset, int64_t rChunkStart, int64_t rLen)
    {
        int64_t rSplitStride = axisStride_[rSplitAxisIdx_];
        if (rSplitStride == 1) {
            int64_t gmOff = gmBase + outerROffset + rChunkStart;
            ProcessRBlockPass1(gmOff, rLen);
        } else {
            int64_t blockSize = innerRContig_ ? innerRSize_ : 1;
            for (int64_t r = 0; r < rLen; ++r) {
                int64_t gmOff = gmBase + outerROffset + (rChunkStart + r) * rSplitStride;
                ProcessRBlockPass1(gmOff, blockSize);
            }
        }
    }

    // Iterate R blocks for Pass 2 (var)
    __aicore__ inline void LoopRBlocksPass2(int64_t gmBase, int64_t outerROffset, int64_t rChunkStart, int64_t rLen)
    {
        int64_t rSplitStride = axisStride_[rSplitAxisIdx_];
        if (rSplitStride == 1) {
            int64_t gmOff = gmBase + outerROffset + rChunkStart;
            ProcessRBlockPass2(gmOff, rLen);
        } else {
            int64_t blockSize = innerRContig_ ? innerRSize_ : 1;
            for (int64_t r = 0; r < rLen; ++r) {
                int64_t gmOff = gmBase + outerROffset + (rChunkStart + r) * rSplitStride;
                ProcessRBlockPass2(gmOff, blockSize);
            }
        }
    }

    // Iterate R blocks for Post (normalize + CopyOut)
    __aicore__ inline void LoopRBlocksPost(int64_t gmBase, int64_t outerROffset, int64_t rChunkStart, int64_t rLen,
                                           bool isConst)
    {
        int64_t rSplitStride = axisStride_[rSplitAxisIdx_];
        if (rSplitStride == 1) {
            int64_t gmOff = gmBase + outerROffset + rChunkStart;
            ProcessRBlockPost(gmOff, rLen, isConst, 8, 16);
        } else {
            int64_t blockSize = innerRContig_ ? innerRSize_ : 1;
            for (int64_t r = 0; r < rLen; ++r) {
                int64_t gmOff = gmBase + outerROffset + (rChunkStart + r) * rSplitStride;
                ProcessRBlockPost(gmOff, blockSize, isConst, 8, 16);
            }
        }
    }

    __aicore__ inline void ProcessGroup(int64_t g)
    {
        constexpr int64_t ACC_OFF = 0, MEAN_OFF = 8, STDEPS_OFF = 16, COMP_OFF = 24;
        AscendC::LocalTensor<F> cache = cacheBuf_.Get<F>();
        int64_t gmBase = GroupGmBase(g);
        int64_t rSplitShape = axisShape_[rSplitAxisIdx_];
        int64_t innerChunks = (rUbFactor_ > 0) ? ((rSplitShape + rUbFactor_ - 1) / rUbFactor_) : 1;
        if (innerChunks < 1)
            innerChunks = 1;

        // Pass 1: mean
        AscendC::Duplicate(cache[ACC_OFF], (F)0.0f, (int64_t)1);
        AscendC::Duplicate(cache[COMP_OFF], (F)0.0f, (int64_t)1);
        for (int64_t rIdx = 0; rIdx < rLoopCntTotal_; ++rIdx) {
            int64_t innerChunkIdx = rIdx % innerChunks;
            int64_t outerRFlat = rIdx / innerChunks;
            int64_t rChunkStart = innerChunkIdx * rUbFactor_;
            int64_t rLen = rUbFactor_;
            if (rChunkStart + rLen > rSplitShape)
                rLen = rSplitShape - rChunkStart;
            if (rLen <= 0)
                break;
            int64_t outerROffset = DecodeOuterR(outerRFlat);
            LoopRBlocksPass1(gmBase, outerROffset, rChunkStart, rLen);
        }
        AscendC::Muls(cache[MEAN_OFF], cache[ACC_OFF], invRTotal_, (int64_t)1);
        AscendC::PipeBarrier<PIPE_ALL>();

        // Pass 2: var
        AscendC::Duplicate(cache[ACC_OFF], (F)0.0f, (int64_t)1);
        AscendC::Duplicate(cache[COMP_OFF], (F)0.0f, (int64_t)1);
        for (int64_t rIdx = 0; rIdx < rLoopCntTotal_; ++rIdx) {
            int64_t innerChunkIdx = rIdx % innerChunks;
            int64_t outerRFlat = rIdx / innerChunks;
            int64_t rChunkStart = innerChunkIdx * rUbFactor_;
            int64_t rLen = rUbFactor_;
            if (rChunkStart + rLen > rSplitShape)
                rLen = rSplitShape - rChunkStart;
            if (rLen <= 0)
                break;
            int64_t outerROffset = DecodeOuterR(outerRFlat);
            LoopRBlocksPass2(gmBase, outerROffset, rChunkStart, rLen);
        }
        AscendC::Muls(cache[ACC_OFF], cache[ACC_OFF], invRTotal_, (int64_t)1);
        AscendC::PipeBarrier<PIPE_ALL>();

        // Post: normalize
        AscendC::Sqrt(cache[STDEPS_OFF], cache[ACC_OFF], (int64_t)1);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Adds(cache[STDEPS_OFF], cache[STDEPS_OFF], eps_, (int64_t)1);
        AscendC::PipeBarrier<PIPE_ALL>();

        F varVal = cache.GetValue(ACC_OFF);
        F meanVal = cache.GetValue(MEAN_OFF);
        // isConst 仅当 var==0（真常量输入：resid=0 → 0/(0+eps)=0 或 eps=0 时 0/0=NaN，
        //   normal 路径已自然产出同值，isConst 仅作跳过计算的快路径）。
        //   ⛔ 原 heuristic `var < 1e-4*mean^2` 对大均值小方差输入（如 2-元素规约
        //   x=[434.5,434.0]：var=0.055 < 1e-4*434^2=18.9）误判为常量 → 输出 0，
        //   而 golden 正确给出 ±1（(x-mean)/std）。移除该 heuristic，var>0 一律走
        //   normal 路径按 (x-mean)/(std+eps) 归一化（与 golden 一致）。
        bool isConst = (varVal == 0.0f);

        for (int64_t rIdx = 0; rIdx < rLoopCntTotal_; ++rIdx) {
            int64_t innerChunkIdx = rIdx % innerChunks;
            int64_t outerRFlat = rIdx / innerChunks;
            int64_t rChunkStart = innerChunkIdx * rUbFactor_;
            int64_t rLen = rUbFactor_;
            if (rChunkStart + rLen > rSplitShape)
                rLen = rSplitShape - rChunkStart;
            if (rLen <= 0)
                break;
            int64_t outerROffset = DecodeOuterR(outerRFlat);
            LoopRBlocksPost(gmBase, outerROffset, rChunkStart, rLen, isConst);
        }
    }
};

// ===========================================================================
// VF implementations
// ===========================================================================

template <typename T>
__simd_vf__ inline void Mvnv2SubSquareVf(__ubuf__ T* dstAddr, __ubuf__ T* src0Addr, __ubuf__ T* src1Addr,
                                         uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> s0, s1, c, sq;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg ar;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        ar = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        uint32_t remain = count - (uint32_t)i * oneRepeatSize;
        mask = AscendC::Reg::UpdateMask<T>(remain);
        AscendC::Reg::LoadAlign(s0, src0Addr, ar);
        AscendC::Reg::LoadAlign(s1, src1Addr, ar);
        AscendC::Reg::Sub(c, s0, s1, mask);
        AscendC::Reg::Mul(sq, c, c, mask);
        AscendC::Reg::StoreAlign(dstAddr, sq, ar, mask);
    }
}

template <typename T>
__simd_vf__ inline void Mvnv2DivVf(__ubuf__ T* dstAddr, __ubuf__ T* src0Addr, __ubuf__ T* src1Addr, uint32_t count,
                                   uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> s0, s1, d;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg ar;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        ar = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        uint32_t remain = count - (uint32_t)i * oneRepeatSize;
        mask = AscendC::Reg::UpdateMask<T>(remain);
        AscendC::Reg::LoadAlign(s0, src0Addr, ar);
        AscendC::Reg::LoadAlign(s1, src1Addr, ar);
        AscendC::Reg::Div(d, s0, s1, mask);
        AscendC::Reg::StoreAlign(dstAddr, d, ar, mask);
    }
}
