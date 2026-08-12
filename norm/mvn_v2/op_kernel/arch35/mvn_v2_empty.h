// =============================================================================
// mvn_v2_package/op_kernel/arch35/mvn_v2_empty.h
//
// Ascend C empty-tensor kernel for MvnV2 (Mean-Variance Normalization v2).
//   Handles the empty-tensor short-circuit branch (tilingKey=2, DESIGN-BRANCH-2).
//
//   Two sub-classes (distinguished by usedCoreNum from tiling):
//     EMPTY_A (usedCoreNum == 0): A-axis==0 → output empty tensor (shape has
//       0-dim). Kernel全核早退: if (blockIdx >= usedCoreNum_=0) return; zero
//       compute, zero IO.
//     EMPTY_R (usedCoreNum > 0): R-axis==0, ∀A>0 → mean of empty R = 0/0 = NaN
//       (Reducer::empty_r_output_value). NaN propagates to y=NaN (§1.4). Kernel
//       short-circuits the full reduce chain: Duplicate(NaN) → CopyOut, skipping
//       Cast/Reduce/Sub/Square/Sqrt/Adds/Div/Cast + post_op (NaN is final).
//
//   Per DESIGN-BRANCH-2.md §3 / §5 / §10.9.7:
//     - No preInBuf / cacheBuf / tmpBuf (empty不读 preReduceInput、无跨循环累加器)
//     - Single outBuf (TBuf<VECCALC>, depth=1, no double-buffer)
//     - V(Duplicate) → MTE3(CopyOut) order
//     - No cross-core sync (no SyncAll)
//     - aUbFactor ≤ 64KB/sizeof(D_T) (single-buf 64KB cap, §2.2)
//
//   Continuous Vector compute uses __simd_vf__ + asc_vf_call (§10.0 / §10.9.7).
// =============================================================================

#pragma once

#include "kernel_operator.h"
#include "mvn_v2_tiling_data.h"

// VF forward declaration
template <typename T>
__simd_vf__ inline void Mvnv2DuplicateEmptyRVf(__ubuf__ T* dstAddr, T fillValue, uint32_t count, uint32_t oneRepeatSize,
                                               uint16_t repeatTimes);

// ===========================================================================
// Mvnv2EmptyKernel — empty-tensor short-circuit kernel (DESIGN-BRANCH-2 §5)
//
//   Template parameter:
//     D_T : device dtype (fp16 / fp32, via DTYPE_X compile-time instantiation)
//
//   No isTailR template parameter (empty branch doesn't care about tail-R/A).
//
//   Init:  SetGlobalBuffer(xGm/yGm); InitBuffer(outBuf, postReduceUbSize).
//          ⛔ 不分配 preInBuf / cacheBuf / tmpBuf (empty不读、无累加器).
//   Process:
//          EMPTY_A: if (blockIdx >= usedCoreNum_=0) return;  ★ 全核早退
//          EMPTY_R: blockIdx → [aStart,aEnd) 大小核映射
//                   for (aOff = aStart; aOff < aEnd; aOff += aUbFactor):
//                       aLen = Min(aUbFactor, aEnd - aOff)
//                       asc_vf_call<Mvnv2DuplicateEmptyRVf>(outBuf, NaN)  // V
//                       DataCopyPad(yGm[aOff], outBuf, p)                 // MTE3
// ===========================================================================
template <typename D_T>
class Mvnv2EmptyKernel {
    AscendC::TPipe pipe_;
    const MvnV2TilingData* td_ = nullptr;
    AscendC::GlobalTensor<D_T> gmX_;
    AscendC::GlobalTensor<D_T> gmY_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> outBuf_;

    int32_t usedCoreNum_ = 0;
    int64_t aTotal_ = 0;
    int64_t aUbFactor_ = 0;
    int32_t aBigCoreCnt_ = 0;
    int64_t aBigCoreLoopCnt_ = 0;
    int64_t aSmallCoreLoopCnt_ = 0;

public:
    __aicore__ inline void Init(__gm__ uint8_t* x, __gm__ uint8_t* y, const MvnV2TilingData* td,
                                __gm__ uint8_t* /*workspace*/)
    {
        td_ = td;
        gmX_.SetGlobalBuffer((__gm__ D_T*)x);
        gmY_.SetGlobalBuffer((__gm__ D_T*)y);

        usedCoreNum_ = td->usedCoreNum;
        aTotal_ = td->axisShape[0]; // EMPTY_R: aTotal; EMPTY_A: 0
        aUbFactor_ = td->aUbFactor;
        aBigCoreCnt_ = td->aBigCoreCnt;
        aBigCoreLoopCnt_ = td->aBigCoreLoopCnt;
        aSmallCoreLoopCnt_ = td->aSmallCoreLoopCnt;

        // Allocate outBuf (postReduceUbSize bytes, blockSize-aligned).
        // EMPTY_A: postReduceUbSize=0 → guard to 32 (minimum alloc).
        // EMPTY_R: postReduceUbSize=CeilAlign(aUbFactor×sizeof(D_T), blockSize).
        // ⛔ 不分配 preInBuf / cacheBuf / tmpBuf (empty不读、无累加器, §10.9.7).
        int64_t outBufBytes = td->postReduceUbSize;
        if (outBufBytes < 32)
            outBufBytes = 32; // minimum alloc guard
        pipe_.InitBuffer(outBuf_, outBufBytes);
    }

    __aicore__ inline void Process()
    {
        // ★ EMPTY_A: usedCoreNum_==0 → 全核早退 (zero compute, zero IO)
        if (usedCoreNum_ <= 0)
            return;
        int64_t blockIdx = AscendC::GetBlockIdx();
        if (blockIdx >= usedCoreNum_)
            return;

        // ─── EMPTY_R: Duplicate(NaN) fixate output path (§5.2) ───
        // blockIdx → [aStart, aEnd) big/small core mapping (§2.2, by element count)
        int64_t aStart, aEnd;
        if (blockIdx < aBigCoreCnt_) {
            aStart = blockIdx * aBigCoreLoopCnt_ * aUbFactor_;
            aEnd = aStart + aBigCoreLoopCnt_ * aUbFactor_;
        } else {
            int64_t smallIdx = blockIdx - aBigCoreCnt_;
            aStart = aBigCoreCnt_ * aBigCoreLoopCnt_ * aUbFactor_ + smallIdx * aSmallCoreLoopCnt_ * aUbFactor_;
            aEnd = aStart + aSmallCoreLoopCnt_ * aUbFactor_;
        }
        // aTotal floor (§2.2 不能整除兜底)
        if (aEnd > aTotal_)
            aEnd = aTotal_;

        // NaN value (AscendC kernel-side, no std::numeric_limits)
        D_T nanValue = static_cast<D_T>(AscendC::NumericLimits<float>::QuietNaN());

        for (int64_t aOff = aStart; aOff < aEnd; aOff += aUbFactor_) {
            int64_t aLen = aUbFactor_;
            int64_t remain = aEnd - aOff;
            if (aLen > remain)
                aLen = remain;
            if (aLen <= 0)
                break;

            AscendC::LocalTensor<D_T> outTensor = outBuf_.Get<D_T>();

            // DuplicateEmptyROutputVf: mean empty_r_output_value=NaN → y=NaN
            //   跳过 post_op (NaN 已是最终结果, §5.2 / reduce-empty-tensor.md §3.5)
            //   NaN bit pattern 由 asc_vf_call → Reg::Duplicate 广播至 aLen 个 D_T.
            constexpr uint32_t VL_D_T = AscendC::GetVecLen() / sizeof(D_T);
            uint32_t dupCount = static_cast<uint32_t>(aLen);
            uint16_t dupRep = static_cast<uint16_t>((dupCount + VL_D_T - 1) / VL_D_T);
            if (dupRep < 1)
                dupRep = 1;
            asc_vf_call<Mvnv2DuplicateEmptyRVf<D_T>>((__ubuf__ D_T*)outTensor.GetPhyAddr(), nanValue, dupCount, VL_D_T,
                                                     dupRep);

            // CopyOut: GM y 上 A 轴 dense (§3.2 / §5.2)
            AscendC::DataCopyExtParams p;
            p.blockCount = 1;
            p.blockLen = static_cast<uint32_t>(aLen * sizeof(D_T));
            p.srcStride = 0;
            p.dstStride = 0;
            AscendC::DataCopyPad(gmY_[aOff], outTensor, p);
        }
    }
};

// ===========================================================================
// DuplicateEmptyROutputVf — EMPTY_R NaN fixate VF (DESIGN-BRANCH-2 §5.2 / §11.1 VF #9)
//
//   Broadcasts a scalar fillValue (NaN) to `count` D_T elements in UB.
//   Chain length 1 (Duplicate + StoreAlign, ≤ 7 per reduce-vf-rules.md).
//
//   Uses __simd_vf__ + asc_vf_call (continuous Vector compute, §10.0).
// ===========================================================================
template <typename T>
__simd_vf__ inline void Mvnv2DuplicateEmptyRVf(__ubuf__ T* dstAddr, T fillValue, uint32_t count, uint32_t oneRepeatSize,
                                               uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> d;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg ar;
    // Broadcast fillValue (NaN) into register once; StoreAlign per repeat.
    Duplicate(d, fillValue);
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        ar = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        uint32_t remain = count - (uint32_t)i * oneRepeatSize;
        mask = AscendC::Reg::UpdateMask<T>(remain);
        AscendC::Reg::StoreAlign(dstAddr, d, ar, mask);
    }
};
