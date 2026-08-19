/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// =============================================================================
// ascend_requant_package/op_kernel/arch35/ascend_requant_kernel.h
// =============================================================================
//
// ROLE: Ascend C kernel implementation for AscendRequant on arch35 (Ascend 950).
//   Implements y = SaturateInt8(Round_rne(x * scale)) with optional ReLU.
//   Dtypes: x=int32, req_scale=uint64 → y=int8 (spec.yaml fixed combination).
//
// Design: DESIGN-BRANCH-0.md §2 (tiling) / §3 (pipeline) / §5 (VF chain)
//
// Pipeline: CopyIn(MTE2) → Compute(V) → CopyOut(MTE3), TBuf single-buffer P=3.
//   B0: x int32, B1: req_scale uint64, B2: y int8
//   Sync: MTE2_V / V_MTE3 / MTE3_MTE2 (three sync pairs)
//
// VF: RequantVF<int32_t, uint64_t, int8_t> — single __simd_vf__ chain:
//   LoadAlign int32 → LoadAlign int64(reinterpret uint64) →
//   Cast(int32→fp32) → Cast(int64→fp32, SIGNED) →
//   Compares(int64<0) → Adds(2^64 where neg) → Select(corrected|original) →
//   Mul(fp32) → Cast(fp32→half, RINT+SAT) → Cast(half→int8, RINT+SAT) →
//   optional Maxs(0) → StoreAlign int8 (PACK4_B32)
//
// =============================================================================

#pragma once
#include "kernel_operator.h"
#include "ascend_requant_tiling_data.h"
#include "ascend_requant_struct.h" // ASCENDC_TPL macros — codegen parses these at source level to instantiate ascend_requant<4>/<8> (matches scale_custom_kernel.h include of scale_custom_struct.h)

// ---------------------------------------------------------------------------
// CastTrait constants for RequantVF (defined in impl headers, redefine here)
// ---------------------------------------------------------------------------
// int32→float: rndMergeCast path, needs roundMode + mrgMode
constexpr AscendC::Reg::CastTrait kCastF32FromS32 = {AscendC::Reg::RegLayout::UNKNOWN, AscendC::Reg::SatMode::NO_SAT,
                                                     AscendC::Reg::MaskMergeMode::ZEROING,
                                                     AscendC::RoundMode::CAST_NONE};
// int64→float: rndLayoutMergeCast path (RegTraitNumTwo src), needs roundMode + mrgMode
// CAST_RINT required (CAST_NONE→HYBRID not supported by vcvt s642f32)
constexpr AscendC::Reg::CastTrait kCastF32FromS64 = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
                                                     AscendC::Reg::MaskMergeMode::ZEROING,
                                                     AscendC::RoundMode::CAST_RINT};
// float→half: rndSatLayoutMergeCast path, needs all 4 (RINT + SAT + ZERO + ZEROING)
constexpr AscendC::Reg::CastTrait kCastH16FromF32RndSat = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::SAT,
                                                           AscendC::Reg::MaskMergeMode::ZEROING,
                                                           AscendC::RoundMode::CAST_RINT};
// half→int8: rndSatLayoutMergeCast path, needs all 4 (RINT + SAT + ZERO + ZEROING)
constexpr AscendC::Reg::CastTrait kCastS8FromH16RndSat = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::SAT,
                                                          AscendC::Reg::MaskMergeMode::ZEROING,
                                                          AscendC::RoundMode::CAST_RINT};

// ---------------------------------------------------------------------------
// Forward declaration of the RequantVF vector function
//
// DO_RELU template parameter controls whether the ReLU (Maxs with 0) step
// is compiled into the VF chain. This eliminates the previous runtime
// doRelu branch inside the __simd_vf__ body — the branch is now resolved
// at compile time via a constexpr conditional on DO_RELU.
// ---------------------------------------------------------------------------
template <typename XT, typename ST, typename YT, bool DO_RELU>
__simd_vf__ inline void RequantVF(__ubuf__ YT* dstAddr, __ubuf__ XT* src0Addr, __ubuf__ ST* src1Addr, uint32_t count,
                                  uint32_t oneRepeatSize, uint16_t repeatTimes);

// ---------------------------------------------------------------------------
// GetCoreRange — compute per-core tile range [start, end)
// ---------------------------------------------------------------------------
__aicore__ inline void GetCoreRange(int64_t coreId, int64_t tilesMain, int64_t coresTail, int64_t& start, int64_t& end)
{
    if (coreId < coresTail) {
        start = coreId * (tilesMain + 1);
        end = start + tilesMain + 1;
    } else {
        start = coresTail * (tilesMain + 1) + (coreId - coresTail) * tilesMain;
        end = start + tilesMain;
    }
}

// ---------------------------------------------------------------------------
// GetUBSplitRange — inner chunk size for a given outer tile
// ---------------------------------------------------------------------------
__aicore__ inline int64_t GetUBSplitRange(int64_t aOOff, int64_t aO, int64_t aI, int64_t aITail)
{
    return (aOOff == aO - 1) ? aITail : aI;
}

// ---------------------------------------------------------------------------
// FlatToEffectiveCoord — map flat tile index to multi-dim coordinates
// ---------------------------------------------------------------------------
__aicore__ inline bool FlatToEffectiveCoord(int64_t flat, const int64_t* maxBroShape, int64_t rank, int64_t splitAxis,
                                            int64_t aI, int64_t aO, int64_t* effCoord)
{
    for (int64_t d = 0; d < rank; d++)
        effCoord[d] = 0;
    if (aO <= 0)
        return false;
    int64_t aOOff = flat % aO;
    int64_t outer = flat / aO;
    for (int64_t d = splitAxis - 1; d >= 0; d--) {
        effCoord[d] = outer % maxBroShape[d];
        outer /= maxBroShape[d];
    }
    effCoord[splitAxis] = aOOff * aI;
    return true;
}

// ---------------------------------------------------------------------------
// CalcInputOffset / CalcOutputOffset — flat GM offset from strides
// ---------------------------------------------------------------------------
__aicore__ inline int64_t CalcInputOffset(const int64_t* effCoord, const int64_t* strides, int64_t rank)
{
    int64_t offset = 0;
    for (int64_t d = 0; d < rank; d++)
        offset += effCoord[d] * strides[d];
    return offset;
}

__aicore__ inline int64_t CalcOutputOffset(const int64_t* effCoord, const int64_t* strides, int64_t rank)
{
    int64_t offset = 0;
    for (int64_t d = 0; d < rank; d++)
        offset += effCoord[d] * strides[d];
    return offset;
}

// ===========================================================================
// class AscendRequantKernel<RANK, DO_RELU>
//
// Template: RANK (4 for branch-0, 8 for branch-1)
//          DO_RELU (true when relu_flag attr is true, false otherwise)
// Dtypes fixed: x=int32_t, req_scale=uint64_t, y=int8_t
// ===========================================================================
template <int64_t RANK, bool DO_RELU>
class AscendRequantKernel {
    static constexpr int64_t ND = (RANK <= 5) ? RANK : 5;
    // VL = b32 elements per repeat (8 on dav_3510, GetVecLen()/4)
    static constexpr uint32_t VL = AscendC::GetVecLen() / sizeof(int32_t);

    using XT = int32_t;  // x dtype
    using ST = uint64_t; // req_scale dtype
    using YT = int8_t;   // y dtype

    AscendC::TPipe pipe_;
    const AscendRequantTilingData<RANK>* td_;
    AscendC::GlobalTensor<XT> gmX_; // x
    AscendC::GlobalTensor<ST> gmS_; // req_scale
    AscendC::GlobalTensor<YT> gmY_; // y
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_[PHYS_NODES];
    // NDDMA params per input (typed)
    AscendC::MultiCopyParams<XT, ND> nddmaX_;
    AscendC::MultiCopyParams<ST, ND> nddmaS_;
    int64_t nddmaOuterItersX_;
    int64_t nddmaOuterItersS_;
    int64_t nddmaDims_;

public:
    __aicore__ inline void Init(GM_ADDR inputs[MAX_INPUT_SLOTS], GM_ADDR outputs[MAX_OUTPUT_SLOTS],
                                const AscendRequantTilingData<RANK>* td)
    {
        td_ = td;
        gmX_.SetGlobalBuffer((__gm__ XT*)inputs[0]);
        gmS_.SetGlobalBuffer((__gm__ ST*)inputs[1]);
        gmY_.SetGlobalBuffer((__gm__ YT*)outputs[0]);

        for (int i = 0; i < PHYS_NODES; i++)
            pipe_.InitBuffer(buf_[i], td_->perBufBytes);

        // Pre-compute NDDMA params for x (int32) and req_scale (uint64)
        const int64_t* dstShape = td_->maxBroShape;
        int64_t k = td_->split.axis;
        nddmaDims_ = (RANK - k <= ND) ? (RANK - k) : ND;

        InitNddmaParams<XT>(nddmaX_, nddmaOuterItersX_, dstShape, k);
        InitNddmaParams<ST>(nddmaS_, nddmaOuterItersS_, dstShape, k);
    }

    __aicore__ inline void Process()
    {
        int32_t evMTE2toV = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
        int32_t evVtoMTE3 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
        int32_t evMTE3toMTE2 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2));

        int64_t start, end;
        GetCoreRange(AscendC::GetBlockIdx(), td_->multicore.tilesMain, td_->multicore.coresTail, start, end);

        int64_t innerCount = 1;
        for (int64_t d = td_->split.axis + 1; d < RANK; d++)
            innerCount *= td_->maxBroShape[d];

        int64_t coord[8] = {};
        for (int64_t flat = start; flat < end; flat++) {
            int64_t aISeg = GetUBSplitRange(flat % td_->split.aO, td_->split.aO, td_->split.aI, td_->split.aITail);
            int64_t count = aISeg * innerCount;
            FlatToEffectiveCoord(flat, td_->maxBroShape, RANK, td_->split.axis, td_->split.aI, td_->split.aO, coord);

            // Cross-round: wait for previous CopyOut → this CopyIn
            if (flat != start)
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);

            // S1a: CopyIn x → B0 (MTE2)
            CopyInBrcX(coord, 0, aISeg);
            // S1b: CopyIn req_scale → B1 (MTE2)
            CopyInBrcS(coord, 1, aISeg);
            // MTE2→V sync (B0/B1 written by MTE2, read by V)
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);

            // S2: Compute (V) — RequantVF single chain
            // DO_RELU is a compile-time constant (from tilingKey dispatch);
            // the VF chain branches at compile time, no runtime if(doRelu).
            uint16_t rep = AscendC::CeilDivision(static_cast<uint32_t>(count), VL);
            asc_vf_call<RequantVF<XT, ST, YT, DO_RELU>>(
                (__ubuf__ YT*)buf_[2].Get<YT>().GetPhyAddr(), (__ubuf__ XT*)buf_[0].Get<XT>().GetPhyAddr(),
                (__ubuf__ ST*)buf_[1].Get<ST>().GetPhyAddr(), static_cast<uint32_t>(count), VL, rep);

            // V→MTE3 sync (B2 written by V, read by MTE3)
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);

            // S3: CopyOut y → GM (MTE3)
            CopyOutOne(coord, 0, 2, aISeg);

            // Cross-round: signal CopyOut done → next CopyIn
            if (flat != end - 1)
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);
        }
    }

private:
    // -----------------------------------------------------------------------
    // InitNddmaParams — pre-compute NDDMA loop descriptor for one input type
    // -----------------------------------------------------------------------
    template <typename T>
    __aicore__ inline void InitNddmaParams(AscendC::MultiCopyParams<T, ND>& params, int64_t& outerIters,
                                           const int64_t* dstShape, int64_t k)
    {
        int64_t inner = 1;
        int64_t nd = 0;
        for (int64_t d = RANK - 1; d >= k && nd < ND; d--) {
            params.loopInfo.loopSize[nd] = (d == k) ? 0 : dstShape[d];
            params.loopInfo.loopSrcStride[nd] = td_->inputStrides[(std::is_same_v<T, XT>) ? 0 : 1][d];
            params.loopInfo.loopDstStride[nd] = inner;
            params.loopInfo.loopLpSize[nd] = 0;
            params.loopInfo.loopRpSize[nd] = 0;
            inner *= (d == k) ? td_->split.aI : dstShape[d];
            nd++;
        }
        for (; nd < ND; nd++) {
            params.loopInfo.loopSize[nd] = 1;
            params.loopInfo.loopSrcStride[nd] = 0;
            params.loopInfo.loopDstStride[nd] = inner;
            params.loopInfo.loopLpSize[nd] = 0;
            params.loopInfo.loopRpSize[nd] = 0;
        }
        outerIters = 1;
        for (int64_t d = k; d < RANK - nddmaDims_; d++)
            outerIters *= (d == k) ? td_->split.aI : dstShape[d];
    }

    // -----------------------------------------------------------------------
    // CopyInBrcX — NDDMA copy x (int32) from GM to B0 with broadcast
    // -----------------------------------------------------------------------
    __aicore__ inline void CopyInBrcX(const int64_t* coord, int slot, int64_t aISeg)
    {
        int64_t k = td_->split.axis;
        int64_t off = CalcInputOffset(coord, td_->inputStrides[0], RANK);
        const int64_t* dstShape = td_->maxBroShape;

        auto params = nddmaX_;
        int64_t kNd = RANK - 1 - k;
        int64_t inner = 1;
        for (int64_t nd = 0; nd < ND; nd++) {
            if (nd == kNd)
                params.loopInfo.loopSize[nd] = aISeg;
            params.loopInfo.loopDstStride[nd] = inner;
            inner *= params.loopInfo.loopSize[nd];
        }

        static constexpr AscendC::NdDmaConfig cfg = {false, AscendC::NdDmaConfig::unsetPad,
                                                     AscendC::NdDmaConfig::unsetPad, false};
        if constexpr (RANK <= 5) {
            AscendC::DataCopy<XT, ND, cfg>(buf_[slot].Get<XT>(), gmX_[off], params);
        } else {
            AscendC::LocalTensor<XT> buf = buf_[slot].Get<XT>();
            for (int64_t oi = 0; oi < nddmaOuterItersX_; oi++) {
                int64_t elemAdj = 0, tmp = oi;
                for (int64_t d = RANK - nddmaDims_ - 1; d >= k; d--) {
                    int64_t sz = (d == k) ? aISeg : dstShape[d];
                    elemAdj += (tmp % sz) * td_->inputStrides[0][d];
                    tmp /= sz;
                }
                AscendC::DataCopy<XT, ND, cfg>(buf[oi * inner], gmX_[off + elemAdj], params);
            }
        }
    }

    // -----------------------------------------------------------------------
    // CopyInBrcS — NDDMA copy req_scale (uint64) from GM to B1 with broadcast
    // -----------------------------------------------------------------------
    __aicore__ inline void CopyInBrcS(const int64_t* coord, int slot, int64_t aISeg)
    {
        int64_t k = td_->split.axis;
        int64_t off = CalcInputOffset(coord, td_->inputStrides[1], RANK);
        const int64_t* dstShape = td_->maxBroShape;

        auto params = nddmaS_;
        int64_t kNd = RANK - 1 - k;
        int64_t inner = 1;
        for (int64_t nd = 0; nd < ND; nd++) {
            if (nd == kNd)
                params.loopInfo.loopSize[nd] = aISeg;
            params.loopInfo.loopDstStride[nd] = inner;
            inner *= params.loopInfo.loopSize[nd];
        }

        static constexpr AscendC::NdDmaConfig cfg = {false, AscendC::NdDmaConfig::unsetPad,
                                                     AscendC::NdDmaConfig::unsetPad, false};
        if constexpr (RANK <= 5) {
            AscendC::DataCopy<ST, ND, cfg>(buf_[slot].Get<ST>(), gmS_[off], params);
        } else {
            AscendC::LocalTensor<ST> buf = buf_[slot].Get<ST>();
            for (int64_t oi = 0; oi < nddmaOuterItersS_; oi++) {
                int64_t elemAdj = 0, tmp = oi;
                for (int64_t d = RANK - nddmaDims_ - 1; d >= k; d--) {
                    int64_t sz = (d == k) ? aISeg : dstShape[d];
                    elemAdj += (tmp % sz) * td_->inputStrides[1][d];
                    tmp /= sz;
                }
                AscendC::DataCopy<ST, ND, cfg>(buf[oi * inner], gmS_[off + elemAdj], params);
            }
        }
    }

    // -----------------------------------------------------------------------
    // CopyOutOne — DataCopyPad from B2 (int8) to GM y
    // -----------------------------------------------------------------------
    __aicore__ inline void CopyOutOne(const int64_t* coord, int outputIdx, int slot, int64_t aISeg)
    {
        int64_t off = CalcOutputOffset(coord, td_->outputStrides[outputIdx], RANK);
        int64_t splitElems = aISeg;
        int64_t innerElems = 1;
        for (int64_t d = td_->split.axis + 1; d < RANK; d++)
            innerElems *= td_->outputShapes[outputIdx][d];
        int64_t cnt = splitElems * innerElems;

        AscendC::DataCopyExtParams extParams;
        extParams.blockCount = 1;
        extParams.blockLen = cnt * sizeof(YT);
        extParams.srcStride = 0;
        extParams.dstStride = 0;
        AscendC::DataCopyPad(gmY_[off], buf_[slot].Get<YT>(), extParams);
    }
};

// ===========================================================================
// RequantVF — vector function for requant compute chain
//
// Implements: y = SaturateInt8(Round_rne(x * scale)) with optional ReLU
//   x: int32, req_scale: uint64 (loaded as int64, same bit representation)
//   y: int8
//
// DO_RELU (compile-time bool template parameter):
//   true  → Maxs(int8, 0) is compiled into the chain (relu_flag=true)
//   false → Maxs step is elided at compile time (relu_flag=false)
//   This replaces the previous runtime `if(doRelu)` branch with a
//   compile-time `if constexpr`, satisfying the VF no-runtime-branch rule.
//
// Chain (all in registers, no UB intermediate):
//   1. LoadAlign int32 from B0 (8 elements per repeat, b32)
//   2. LoadAlign int64 from B1 (8 elements, RegTraitNumTwo b64)
//      — uint64 bits reinterpreted as int64 (same-width, no Cast needed)
//   3. Cast int32→fp32 (CAST_NONE)
//   4. Cast int64→fp32 (CAST_RINT) — SIGNED conversion via vcvt s642f32
//   4b. Unsigned correction: Compares(int64<0)→Adds(2^64 where neg)→Select
//      — For uint64 >= 2^63, signed cast gives negative float; add 2^64
//        (exact in fp32) to match golden's unsigned uint64→fp32 conversion.
//   5. Mul fp32 × fp32 → fp32 (scaled = x * scale)
//   6. Cast fp32→half (CAST_RINT + SAT) — round to nearest, saturate to half range
//   7. Cast half→int8 (CAST_RINT + SAT) — round to nearest, saturate to [-128,127]
//   8. constexpr Maxs(int8, 0) — compiled in only when DO_RELU is true
//   9. StoreAlign int8 (DIST_PACK4_B32)
//
// Note: Direct int32→int8 Reg::Cast is not supported on dav_3510 (only
// uint8 dst). The fp32→half→int8 path produces bitwise-identical results
// to np.rint + np.clip(-128,127) for all int8-range values, since half
// precision is exact for integers in [-1024,1024] and the SAT clips out-of-range.
// ===========================================================================
template <typename XT, typename ST, typename YT, bool DO_RELU>
__simd_vf__ inline void RequantVF(__ubuf__ YT* dstAddr, __ubuf__ XT* src0Addr, __ubuf__ ST* src1Addr, uint32_t count,
                                  uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<XT> xReg;                                      // int32, b32, 8 elems
    AscendC::Reg::RegTensor<int64_t, AscendC::Reg::RegTraitNumTwo> i64Reg; // int64, b64, 8 elems (2 regs)
    AscendC::Reg::RegTensor<float> fp32XReg;                               // float, b32, 8 elems
    AscendC::Reg::RegTensor<float> fp32SReg;                               // float, b32, 8 elems
    AscendC::Reg::RegTensor<float> correctedSReg;                          // float, b32, 8 elems (unsigned correction)
    AscendC::Reg::RegTensor<float> scaledReg;                              // float, b32, 8 elems
    AscendC::Reg::RegTensor<half> f16Reg;                                  // half, b16, 8 used of 16
    AscendC::Reg::RegTensor<YT> yReg;                                      // int8, b8, 8 used of 32
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::MaskReg negMask; // true where int64 < 0 (uint64 >= 2^63)

    // 2^64 as float32 — exact (power of 2 within float32 range).
    // Used to correct signed int64→fp32 cast for uint64 values >= 2^63.
    // static_cast<float>(2^63) is exact, multiply by 2 = 2^64 exact.
    static constexpr float kUint64AsFloat = static_cast<float>(uint64_t(1) << 63) * 2.0f;

    uint32_t sreg = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        // b32 mask: selects min(sreg, oneRepeatSize) b32 elements
        // Works for b32/b64(RegTraitNumTwo)/b16/b8 operations (byte-level mask)
        mask = AscendC::Reg::UpdateMask<uint32_t>(sreg);

        // Step 1-2: Load inputs (pointer arithmetic, no AddrReg — supports RegTraitNumTwo)
        AscendC::Reg::LoadAlign(xReg, src0Addr + i * oneRepeatSize);
        // LoadAlign int64 from uint64 buffer (reinterpret: same bit width, no Cast)
        AscendC::Reg::LoadAlign(i64Reg, (__ubuf__ int64_t*)(src1Addr + i * oneRepeatSize));

        // Step 3: Cast int32 → fp32
        AscendC::Reg::Cast<float, XT, kCastF32FromS32>(fp32XReg, xReg, mask);
        // Step 4: Cast int64 → fp32 (signed conversion via vcvt s642f32)
        AscendC::Reg::Cast<float, int64_t, kCastF32FromS64>(fp32SReg, i64Reg, mask);
        // Step 4b: Unsigned uint64→fp32 correction.
        //   vcvt s642f32 treats int64 as SIGNED. For uint64 >= 2^63 (sign bit set),
        //   the signed cast yields a negative float. Golden does unsigned conversion
        //   (numpy astype(float32) / C++ static_cast<float>(uint64_t)). To match,
        //   detect int64 < 0 and add 2^64 (exact in fp32) to those elements.
        //   Adds(ZEROING) zeros non-masked elements; Select restores originals.
        AscendC::Reg::Compares<int64_t, AscendC::CMPMODE::LT>(negMask, i64Reg, int64_t(0), mask);
        AscendC::Reg::Adds(correctedSReg, fp32SReg, kUint64AsFloat, negMask);
        AscendC::Reg::Select(fp32SReg, correctedSReg, fp32SReg, negMask);
        // Step 5: Mul: scaled = x * scale
        AscendC::Reg::Mul(scaledReg, fp32XReg, fp32SReg, mask);
        // Step 6: Cast fp32 → half (round-to-nearest-even + saturate)
        AscendC::Reg::Cast<half, float, kCastH16FromF32RndSat>(f16Reg, scaledReg, mask);
        // Step 7: Cast half → int8 (round-to-nearest-even + saturate to [-128,127])
        AscendC::Reg::Cast<YT, half, kCastS8FromH16RndSat>(yReg, f16Reg, mask);
        // Step 8: Optional ReLU (max with 0) — compile-time dispatched via DO_RELU
        //   template param. No runtime `if` branch inside the VF chain.
        //   DO_RELU=true  → Maxs(yReg, 0) compiled in
        //   DO_RELU=false → Maxs step elided by compiler
        constexpr bool kApplyMaxZero = DO_RELU;
        if constexpr (kApplyMaxZero) {
            AscendC::Reg::Maxs(yReg, yReg, YT(0), mask);
        }
        // Step 9: Store int8 result (PACK4_B32 packs 4 int8 per b32 slot)
        AscendC::Reg::StoreAlign<YT, AscendC::Reg::StoreDist::DIST_PACK4_B32>(dstAddr + i * oneRepeatSize, yReg, mask);
        // sreg auto-decremented by UpdateMask POST_UPDATE — no manual decrement
    }
}
