/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file clamped_swiglu_grad.h
 * \brief ClampedSwigluGrad kernel — arch35 Ascend950 (RegBase MicroAPI + __simd_vf__)
 *
 * Template params (ASCENDC_TPL_SEL_PARAM):
 *   inType          — bfloat16_t / half / float
 *   HC (HAS_CLAMP)  — 0/1, compile-time prune of clamp/clip subgraph
 *   HTK (HAS_WEIGHT) — 0/1, w_t broadcast & dw computation
 *   HYO (HAS_Y_ORIGIN) — 0/1, yOrigin input provided; DwAccum uses yOrigin when 1, dy·f·ũ when 0
 *   HAT (HAS_GROUP_INDEX) — 0/1, m_r scalar mask
 *
 * Fused compute model (per this rewrite):
 *   One __simd_vf__ ProcessRowVf processes a single row of H elements (or a
 *   chunk of ubChunkH elements when splitHidden=1).
 *   Inside the repeatTimes loop, __simd_callee__ sub-functions are called
 *   consecutively for register-level computation only. All intermediate values
 *   (m_g, m_u, g̃, ũ, s, f, silu', ũ) stay in RegTensor — no UB roundtrip
 *   between stages. Only LoadAlign (inputs) at loop head and StoreAlign (dg, du)
 *   at loop tail touch UB. dw ReduceSum accumulates in registers across the
 *   repeatTimes loop and is written once per row via DIST_FIRST_ELEMENT_B32.
 *
 * UB buffer strategy (address-reuse, SwigluGroupQuant-inspired):
 *   BF16/FP16 path uses 2 VECCALC TBufs (not 4) via same-address reuse:
 *     dyDgBuf_  — Cast(dy→FP32), then StoreAlign(dg) writes to same address
 *                 (LoadAlign reads dy into registers before StoreAlign overwrites)
 *     xDxOutBuf_ — Cast(x→FP32 split g/u), then StoreAlign(du) writes to u's
 *                  address (LoadAlign reads g/u into registers first)
 *   FP32 path uses 0 VECCALC TBufs — ProcessRowVf reads/writes Queue buffers
 *   directly (no Cast needed, input dtype is already FP32).
 *
 * splitHidden mode (td->splitHidden == 1):
 *   When H is too large for UB, each row is processed in chunks of ubChunkH.
 *   ProcessRowVf receives separate g/u addresses (g and u are at different
 *   offsets in the row). dw partial sums per chunk are stored in dwAccumBuf_
 *   and accumulated at row end.
 *
 * __simd_callee__ sub-functions (register-only, no LoadAlign/StoreAlign):
 *   ClampMask       — CompareScalar → MaskReg output
 *   SelectMask         — Select(cmpMask → float 0/1)
 *   ClipMask        — CompareScalar*2 → MaskReg outputs
 *   ClampClip     — Mins/Maxs on g/u in-place
 *   Sigmoid         — s = 1/(1+exp(-g̃))
 *   Silu            — f = g̃·s (vG → f, in-place)
 *   SiluPrime      — silu' = s + f - f·s
 *   Dg             — dg = dy·silu'·ũ·w_t·m_g·m_r
 *   Du             — du = dy·f·w_t·m_u·m_r
 *   DwAccum        — dw_buf = dy·f·ũ, accumulate in register (HYO=0 path)
 *   DwAccumYOrigin — dw_buf = dy·yOrigin, accumulate in register (HYO=1 path)
 *
 * Register reuse plan:
 *   vG:  g → g̃ → f       (overwritten by clamp, then silu)
 *   vU:  u → ũ            (kept until Dg/DwAccum done)
 *   vS:  sigmoid result    (kept until SiluPrime done)
 *   vSP: silu'             (kept until Dg done)
 *   vFS: f·s temp          (consumed by SiluPrime, then freed)
 *
 * m_r handling:
 *   No pre-fill m_r buffer — mrVal (1.0 or 0.0) is passed as a float scalar
 *   and applied via Muls at the end of Dg/Du.
 *
 * w_t handling:
 *   No pre-fill w_t buffer — loaded once per row via LoadAlign<DIST_BRC_B32>
 *   and reused across all repeatTimes iterations inside ProcessRowVf.
 */

#ifndef OPP_CLAMPED_SWIGLU_GRAD_HPP
#define OPP_CLAMPED_SWIGLU_GRAD_HPP

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "op_kernel/platform_util.h"
#include "../clamped_swiglu_grad_tiling_key.h"

namespace ClampedSwigluGradOps {
using namespace AscendC;
using namespace AscendC::MicroAPI;

constexpr int64_t FP32_ALIGN = 8;
constexpr int64_t FP32_BYTES = sizeof(float);
constexpr uint32_t VL_FP32 = Ops::Base::GetVRegSize() / sizeof(float); // 64 for arch35 (VReg=256B)

// ── Cast traits (B16→FP32 / FP32→B16) ──────────────────────────────────────
constexpr CastTrait castTraitB162B32 = {
    RegLayout::ZERO,
    SatMode::UNKNOWN,
    MaskMergeMode::ZEROING,
    RoundMode::UNKNOWN,
};

constexpr CastTrait castTraitB322B16 = {
    RegLayout::ZERO,
    SatMode::NO_SAT,
    MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT,
};

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
class ClampedSwigluGradBase {
public:
    __aicore__ inline ClampedSwigluGradBase() {}
    __aicore__ inline void Init(
        GM_ADDR grad_output, GM_ADDR x, GM_ADDR weight, GM_ADDR y_origin, GM_ADDR group_index, GM_ADDR grad_x,
        GM_ADDR grad_weight, GM_ADDR workspace, const ClampedSwigluGradTilingData* td);
    __aicore__ inline void Process();

private:
    static __aicore__ inline int64_t AlignUp(int64_t n, int64_t a) { return ((n + a - 1) / a) * a; }

    __aicore__ inline int64_t B0_ComputeRealBs();

    __aicore__ inline float GetMrVal(int64_t rowIdx, int64_t realBs);
    __aicore__ inline void ProcessNormal(int64_t effLen, int64_t realBs);
    __aicore__ inline void ProcessChunk(int64_t effLen, int64_t realBs);

    __aicore__ inline void CopyIn(int64_t rows, int64_t rowsA, int64_t cH, int64_t c2H, int64_t gmOff);
    __aicore__ inline void CastAndSplit(int64_t rows, int64_t rowsA, int64_t cH, int64_t c2H);
    __aicore__ inline void CopyOut(LocalTensor<inType>& dxOutLocal, int64_t rows, int64_t gmOff);
    __aicore__ inline void CopyInChunk(int64_t r, int64_t chunkOffset, int64_t chunkCount);
    __aicore__ inline void CopyOutChunk(int64_t r, int64_t chunkOffset, int64_t chunkCount);

    // ── __simd_callee__ sub-functions (register-only, no LoadAlign/StoreAlign) ──

    /// B1: CompareScalar(g ≤ c) → MaskReg output
    static __simd_callee__ inline void ClampMask(
        MaskReg& cmpMaskOut, RegTensor<float>& vG, float clampLimit, MaskReg& pregMask);

    /// Select: cmpMask → float 0/1 mask (vOnes/vZeros provided by caller)
    static __simd_callee__ inline void SelectMask(
        RegTensor<float>& vMaskOut, MaskReg& cmpMask, RegTensor<float>& vOnes, RegTensor<float>& vZeros,
        MaskReg& pregMask);

    /// B2: CompareScalar(u≤c) and CompareScalar(-u≤c) → two MaskReg outputs
    static __simd_callee__ inline void ClipMask(
        MaskReg& cmpUleOut, MaskReg& cmpNegUleOut, RegTensor<float>& vNegU, RegTensor<float>& vU, float clampLimit,
        MaskReg& pregMask);

    /// B1+B2: Clamp g̃=min(c,g), Clip ũ=clip(u,-c,c) — in-place on vG/vU
    static __simd_callee__ inline void ClampClip(
        RegTensor<float>& vG, RegTensor<float>& vU, float clampLimit, MaskReg& pregMask);

    /// B3: Sigmoid s = 1/(1+exp(-g̃)), uses vOnes for Div numerator
    static __simd_callee__ inline void Sigmoid(
        RegTensor<float>& vS, RegTensor<float>& vG, RegTensor<float>& vOnes, MaskReg& pregMask);

    /// B4: Silu f = g̃·s (overwrites vG → f in-place)
    static __simd_callee__ inline void Silu(RegTensor<float>& vG, RegTensor<float>& vS, MaskReg& pregMask);

    /// B5 SiluPrime: silu' = s + f - f·s
    static __simd_callee__ inline void SiluPrime(
        RegTensor<float>& vSP, RegTensor<float>& vFS, RegTensor<float>& vS, RegTensor<float>& vF, MaskReg& pregMask);

    /// B6 Dg: dg = dy·silu'·ũ·w_t·m_g·m_r
    /// vWt/vMg are dummy when !HTK/!HC (callee uses if constexpr internally)
    static __simd_callee__ inline void Dg(
        RegTensor<float>& vDg, RegTensor<float>& vDy, RegTensor<float>& vSP, RegTensor<float>& vU,
        RegTensor<float>& vWt, RegTensor<float>& vMg, float mrVal, MaskReg& pregMask);

    /// B7 Du: du = dy·f·w_t·m_u·m_r
    static __simd_callee__ inline void Du(
        RegTensor<float>& vDu, RegTensor<float>& vDy, RegTensor<float>& vF, RegTensor<float>& vWt,
        RegTensor<float>& vMu, float mrVal, MaskReg& pregMask);

    /// B8 DwAccum: dw_buf = dy·f·ũ, accumulate into vDwAccum (HYO=0 path)
    static __simd_callee__ inline void DwAccum(
        RegTensor<float>& vDwAccum, RegTensor<float>& vDy, RegTensor<float>& vF, RegTensor<float>& vU,
        MaskReg& pregMask);

    /// B8 DwAccumYOrigin: dw_buf = dy·yOrigin, accumulate into vDwAccum (HYO=1 path)
    static __simd_callee__ inline void DwAccumYOrigin(
        RegTensor<float>& vDwAccum, RegTensor<float>& vDy, RegTensor<float>& vYO, MaskReg& pregMask);

    // ── __simd_vf__ main compute function ────────────────────────────────────

    /// ProcessRowVf: Fused per-row (or per-chunk) computation.
    /// One __simd_vf__ handles calCount elements:
    ///   LoadAlign inputs → register pipeline → StoreAlign dg/du.
    /// dw (if HTK) is ReduceSum'd and stored via DIST_FIRST_ELEMENT_B32.
    /// g and u are loaded from separate addresses (gRowAddr, uRowAddr)
    /// to support splitHidden mode where g/u chunks are at different offsets.
    static __simd_vf__ inline void ProcessRowVf(
        __ubuf__ float* dyRowAddr,
        __ubuf__ float* gRowAddr,  // g start address (first chunk/row of g)
        __ubuf__ float* uRowAddr,  // u start address (first chunk/row of u)
        __ubuf__ float* tkRowAddr, // topkWeight scalar per row (nullptr if !HTK)
        __ubuf__ float* dgRowAddr, // dg output start (dgOutBuf_)
        __ubuf__ float* duRowAddr, // du output start (duOutBuf_)
        __ubuf__ float* dwOutAddr, // dw scalar output (nullptr if !HTK)
        __ubuf__ float* yoRowAddr, // yOrigin FP32 row address (nullptr if !(HTK&&HYO))
        float clampLimit,
        float mrVal,        // m_r scalar (1.0 or 0.0)
        uint32_t calCount); // number of elements to process (ubChunkH or HA_)

    // ── __simd_vf__ output cast function (unchanged) ────────────────────────

    static __simd_vf__ inline void CastOutRowVf(
        __ubuf__ float* dgRowPtr, __ubuf__ float* duRowPtr, __ubuf__ inType* dxOutGatePtr, __ubuf__ inType* dxOutUpPtr,
        uint32_t rowLen);

    // ── Member variables ────────────────────────────────────────────────────

    GlobalTensor<inType> gradOutputGm_, xGm_, dxOutGm_, yOriginGm_;
    GlobalTensor<float> weightGm_, gradWeightOutGm_;
    GlobalTensor<int64_t> groupIndexGm_;

    TPipe pipe_;
    TQue<QuePosition::VECIN, 2> dyQ_, xQ_;
    TQue<QuePosition::VECIN, 1> weightQ_, yOriginQ_;
    TQue<QuePosition::VECOUT, 1> dxOutQ_, dwOutQ_;
    TBuf<TPosition::VECCALC> dyDgBuf_, xDxOutBuf_, yoBuf_, dwAccumBuf_;

    const ClampedSwigluGradTilingData* td_ = nullptr;
    int64_t H_ = 0, dim2H_ = 0, HA_ = 0, dim2HA_ = 0, blkHA_ = 0;
    int64_t splitHidden_ = 0, ubChunkH_ = 0, numChunksPerRow_ = 0;
    float c_ = 0.0f;
    int64_t bOff_ = 0, bLen_ = 0, ubF_ = 0;
};

// ═══════════════════════════════════════════════════════════════════════════════
// Init — buffer allocation
// splitHidden=0: buffers sized for blkHA_ rows (multiple rows per UB tile)
// splitHidden=1: buffers sized for one chunk (ubChunkH_ elements), DB=1
// ═══════════════════════════════════════════════════════════════════════════════
template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline void ClampedSwigluGradBase<inType, HC, HTK, HYO, HAT>::Init(
    GM_ADDR grad_output, GM_ADDR x, GM_ADDR weight, GM_ADDR y_origin, GM_ADDR group_index, GM_ADDR grad_x,
    GM_ADDR grad_weight, GM_ADDR workspace, const ClampedSwigluGradTilingData* td)
{
    td_ = td;
    H_ = td->H;
    dim2H_ = H_ * 2;
    c_ = td->clampLimit;
    HA_ = AlignUp(H_, FP32_ALIGN);
    dim2HA_ = AlignUp(dim2H_, FP32_ALIGN);
    splitHidden_ = td->splitHidden;
    ubChunkH_ = td->ubChunkH;
    numChunksPerRow_ = td->numChunksPerRow;

    if (td->totalRows == 0 || td->blkH == 0) {
        bOff_ = 0;
        bLen_ = 0;
        return;
    }

    int64_t rFB = (td->totalRows + td->coreNumAll - 1) / td->coreNumAll;
    bOff_ = GetBlockIdx() * rFB;
    int64_t rem = td->totalRows - bOff_;
    if (rem <= 0) {
        bLen_ = 0;
        return;
    }
    bLen_ = (rem > rFB) ? rFB : rem;
    ubF_ = td->blkH;
    blkHA_ = AlignUp(ubF_, FP32_ALIGN);

    gradOutputGm_.SetGlobalBuffer((__gm__ inType*)grad_output);
    xGm_.SetGlobalBuffer((__gm__ inType*)x);
    dxOutGm_.SetGlobalBuffer((__gm__ inType*)grad_x);
    if constexpr (HTK && HYO) {
        yOriginGm_.SetGlobalBuffer((__gm__ inType*)y_origin);
    }
    if constexpr (HTK) {
        weightGm_.SetGlobalBuffer((__gm__ float*)weight);
        gradWeightOutGm_.SetGlobalBuffer((__gm__ float*)grad_weight);
    }
    if constexpr (HAT) {
        groupIndexGm_.SetGlobalBuffer((__gm__ int64_t*)group_index);
    }

    int64_t dt = sizeof(inType);

    if (splitHidden_ == 0) {
        // ── Normal mode: multiple rows per UB tile ──────────────────────────
        int64_t cH = blkHA_ * HA_;
        int64_t c2H = blkHA_ * dim2HA_;

        pipe_.InitBuffer(dyQ_, 2, cH * dt);
        pipe_.InitBuffer(xQ_, 2, c2H * dt);
        pipe_.InitBuffer(dxOutQ_, 1, c2H * dt);
        if constexpr (!IsSameType<inType, float>::value) {
            pipe_.InitBuffer(dyDgBuf_, cH * FP32_BYTES);
            pipe_.InitBuffer(xDxOutBuf_, c2H * FP32_BYTES);
        }
        if constexpr (HTK && HYO) {
            pipe_.InitBuffer(yOriginQ_, 1, cH * dt);
            if constexpr (!IsSameType<inType, float>::value) {
                pipe_.InitBuffer(yoBuf_, cH * FP32_BYTES);
            }
        }
        if constexpr (HTK) {
            pipe_.InitBuffer(weightQ_, 1, blkHA_ * FP32_BYTES);
            pipe_.InitBuffer(dwOutQ_, 1, blkHA_ * FP32_BYTES);
        }
    } else {
        // ── splitHidden mode: one chunk per UB tile, DB=1 ──────────────────
        int64_t chunkH = ubChunkH_;
        int64_t chunk2H = 2 * ubChunkH_;

        pipe_.InitBuffer(dyQ_, 1, chunkH * dt);
        pipe_.InitBuffer(xQ_, 1, chunk2H * dt);
        pipe_.InitBuffer(dxOutQ_, 1, chunk2H * dt);
        if constexpr (!IsSameType<inType, float>::value) {
            pipe_.InitBuffer(dyDgBuf_, chunkH * FP32_BYTES);
            pipe_.InitBuffer(xDxOutBuf_, chunk2H * FP32_BYTES);
        }
        if constexpr (HTK && HYO) {
            pipe_.InitBuffer(yOriginQ_, 1, chunkH * dt);
            if constexpr (!IsSameType<inType, float>::value) {
                pipe_.InitBuffer(yoBuf_, chunkH * FP32_BYTES);
            }
        }
        pipe_.InitBuffer(dwAccumBuf_, AlignUp(numChunksPerRow_ * FP32_BYTES, 32));
        if constexpr (HTK) {
            pipe_.InitBuffer(weightQ_, 1, AlignUp(1, FP32_ALIGN) * FP32_BYTES);
            pipe_.InitBuffer(dwOutQ_, 1, AlignUp(1, FP32_ALIGN) * FP32_BYTES);
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// B0: Compute realBs from groupIndexOptional — iterate over groupIndexG elements
// ═══════════════════════════════════════════════════════════════════════════════
template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline int64_t ClampedSwigluGradBase<inType, HC, HTK, HYO, HAT>::B0_ComputeRealBs()
{
    int64_t realBs = td_->totalRows;
    if constexpr (HAT) {
        realBs = 0;
        for (int64_t g = 0; g < td_->groupIndexG; g++) {
            realBs += groupIndexGm_.GetValue(g);
        }
        if (realBs > td_->totalRows)
            realBs = td_->totalRows;
        if (realBs < 0)
            realBs = 0;
    }
    return realBs;
}

// ═══════════════════════════════════════════════════════════════════════════════
// CopyIn: GM → UB (gradOutput, x, weight) — unchanged
// ═══════════════════════════════════════════════════════════════════════════════
template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline void ClampedSwigluGradBase<inType, HC, HTK, HYO, HAT>::CopyIn(
    int64_t rows, int64_t rowsA, int64_t cH, int64_t c2H, int64_t gmOff)
{
    DataCopyParams dyP = {static_cast<uint16_t>(rows), static_cast<uint16_t>(H_ * sizeof(inType)), 0, 0};
    DataCopyPadParams padP = {false, 0, 0, 0};
    LocalTensor<inType> dyD = dyQ_.AllocTensor<inType>();
    DataCopyPad(dyD, gradOutputGm_[gmOff * H_], dyP, padP);
    dyQ_.EnQue(dyD);

    DataCopyParams xP = {static_cast<uint16_t>(rows), static_cast<uint16_t>(dim2H_ * sizeof(inType)), 0, 0};
    LocalTensor<inType> xD = xQ_.AllocTensor<inType>();
    DataCopyPad(xD, xGm_[gmOff * dim2H_], xP, padP);
    xQ_.EnQue(xD);

    if constexpr (HTK && HYO) {
        DataCopyParams yoP = {static_cast<uint16_t>(rows), static_cast<uint16_t>(H_ * sizeof(inType)), 0, 0};
        LocalTensor<inType> yoD = yOriginQ_.AllocTensor<inType>();
        DataCopyPad(yoD, yOriginGm_[gmOff * H_], yoP, padP);
        yOriginQ_.EnQue(yoD);
    }

    if constexpr (HTK) {
        DataCopyParams tkP = {1, static_cast<uint16_t>(rows * FP32_BYTES), 0, 0};
        LocalTensor<float> tkD = weightQ_.AllocTensor<float>();
        DataCopyPad(tkD, weightGm_[gmOff], tkP, padP);
        weightQ_.EnQue(tkD);
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// CastAndSplit: Cast dy/x → FP32 only (Split removed; g/u read from xF32_ directly)
// ═══════════════════════════════════════════════════════════════════════════════
template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline void ClampedSwigluGradBase<inType, HC, HTK, HYO, HAT>::CastAndSplit(
    int64_t rows, int64_t rowsA, int64_t cH, int64_t c2H)
{
    LocalTensor<inType> dyD = dyQ_.DeQue<inType>();
    LocalTensor<inType> xD = xQ_.DeQue<inType>();
    LocalTensor<float> dyF = dyDgBuf_.Get<float>();
    LocalTensor<float> xF = xDxOutBuf_.Get<float>();

    Cast(dyF, dyD, RoundMode::CAST_NONE, rows * H_);
    PipeBarrier<PIPE_V>();
    Cast(xF, xD, RoundMode::CAST_NONE, rows * dim2H_);
    PipeBarrier<PIPE_V>();
    dyQ_.FreeTensor(dyD);
    xQ_.FreeTensor(xD);

    if constexpr (HTK && HYO) {
        LocalTensor<inType> yoD = yOriginQ_.DeQue<inType>();
        LocalTensor<float> yoF = yoBuf_.Get<float>();
        Cast(yoF, yoD, RoundMode::CAST_NONE, rows * H_);
        PipeBarrier<PIPE_V>();
        yOriginQ_.FreeTensor(yoD);
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// __simd_callee__ sub-functions — register-only computation
// ═══════════════════════════════════════════════════════════════════════════════

// ── B1 ClampMask: m_g mask — CompareScalar(g < c) → MaskReg (open interval) ──
template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__simd_callee__ inline void ClampedSwigluGradBase<inType, HC, HTK, HYO, HAT>::ClampMask(
    MaskReg& cmpMaskOut, RegTensor<float>& vG, float clampLimit, MaskReg& pregMask)
{
    CompareScalar<float, CMPMODE::LT>(cmpMaskOut, vG, clampLimit, pregMask);
}

// ── SelectMask: cmpMask → float 1.0/0.0 ──────────────────────
template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__simd_callee__ inline void ClampedSwigluGradBase<inType, HC, HTK, HYO, HAT>::SelectMask(
    RegTensor<float>& vMaskOut, MaskReg& cmpMask, RegTensor<float>& vOnes, RegTensor<float>& vZeros, MaskReg& pregMask)
{
    Select<float>(vMaskOut, vOnes, vZeros, cmpMask);
}

// ── B2 ClipMask: I(u<c) and I(u>-c) — two CompareScalar → MaskReg (open interval) ──
template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__simd_callee__ inline void ClampedSwigluGradBase<inType, HC, HTK, HYO, HAT>::ClipMask(
    MaskReg& cmpUleOut, MaskReg& cmpNegUleOut, RegTensor<float>& vNegU, RegTensor<float>& vU, float clampLimit,
    MaskReg& pregMask)
{
    CompareScalar<float, CMPMODE::LT>(cmpUleOut, vU, clampLimit, pregMask);
    Muls(vNegU, vU, float(-1.0), pregMask);
    CompareScalar<float, CMPMODE::LT>(cmpNegUleOut, vNegU, clampLimit, pregMask);
}

// ── B1+B2 ClampClip: g̃=min(c,g), ũ=clip(u,-c,c) in-place ────────────
template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__simd_callee__ inline void ClampedSwigluGradBase<inType, HC, HTK, HYO, HAT>::ClampClip(
    RegTensor<float>& vG, RegTensor<float>& vU, float clampLimit, MaskReg& pregMask)
{
    Mins(vG, vG, clampLimit, pregMask);
    Mins(vU, vU, clampLimit, pregMask);
    Maxs(vU, vU, float(-clampLimit), pregMask);
}

// ── B3 Sigmoid: s = 1/(1+exp(-g̃)) ────────────────────────────────────
template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__simd_callee__ inline void ClampedSwigluGradBase<inType, HC, HTK, HYO, HAT>::Sigmoid(
    RegTensor<float>& vS, RegTensor<float>& vG, RegTensor<float>& vOnes, MaskReg& pregMask)
{
    RegTensor<float> vNegG;
    RegTensor<float> vExpNegG;
    RegTensor<float> vOnePlusExp;
    Muls(vNegG, vG, float(-1.0), pregMask);
    Exp(vExpNegG, vNegG, pregMask);
    Adds(vOnePlusExp, vExpNegG, float(1.0), pregMask);
    Div(vS, vOnes, vOnePlusExp, pregMask);
}

// ── B4 Silu: f = g̃·s (overwrites vG in-place → becomes f) ────────────
template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__simd_callee__ inline void ClampedSwigluGradBase<inType, HC, HTK, HYO, HAT>::Silu(
    RegTensor<float>& vG, RegTensor<float>& vS, MaskReg& pregMask)
{
    Mul(vG, vG, vS, pregMask);
}

// ── B5 SiluPrime: silu' = s + f - f·s ────────────────────────────────
template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__simd_callee__ inline void ClampedSwigluGradBase<inType, HC, HTK, HYO, HAT>::SiluPrime(
    RegTensor<float>& vSP, RegTensor<float>& vFS, RegTensor<float>& vS, RegTensor<float>& vF, MaskReg& pregMask)
{
    Mul(vFS, vF, vS, pregMask);
    Add(vSP, vS, vF, pregMask);
    Sub(vSP, vSP, vFS, pregMask);
}

// ── B6 Dg: dg = dy·silu'·ũ·w_t·m_g·m_r ──────────────────────────────
// vWt is ignored when !HTK, vMg is ignored when !HC (if constexpr pruning)
template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__simd_callee__ inline void ClampedSwigluGradBase<inType, HC, HTK, HYO, HAT>::Dg(
    RegTensor<float>& vDg, RegTensor<float>& vDy, RegTensor<float>& vSP, RegTensor<float>& vU, RegTensor<float>& vWt,
    RegTensor<float>& vMg, float mrVal, MaskReg& pregMask)
{
    Mul(vDg, vDy, vSP, pregMask);
    Mul(vDg, vDg, vU, pregMask);
    if constexpr (HTK) {
        Mul(vDg, vDg, vWt, pregMask);
    }
    if constexpr (HC) {
        Mul(vDg, vDg, vMg, pregMask);
    }
    Muls(vDg, vDg, mrVal, pregMask);
}

// ── B7 Du: du = dy·f·w_t·m_u·m_r ─────────────────────────────────────
template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__simd_callee__ inline void ClampedSwigluGradBase<inType, HC, HTK, HYO, HAT>::Du(
    RegTensor<float>& vDu, RegTensor<float>& vDy, RegTensor<float>& vF, RegTensor<float>& vWt, RegTensor<float>& vMu,
    float mrVal, MaskReg& pregMask)
{
    Mul(vDu, vDy, vF, pregMask);
    if constexpr (HTK) {
        Mul(vDu, vDu, vWt, pregMask);
    }
    if constexpr (HC) {
        Mul(vDu, vDu, vMu, pregMask);
    }
    Muls(vDu, vDu, mrVal, pregMask);
}

// ── F8 DwAccum: dw_buf += dy·f·ũ, accumulate into vDwAccum (HYO=0) ────
template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__simd_callee__ inline void ClampedSwigluGradBase<inType, HC, HTK, HYO, HAT>::DwAccum(
    RegTensor<float>& vDwAccum, RegTensor<float>& vDy, RegTensor<float>& vF, RegTensor<float>& vU, MaskReg& pregMask)
{
    RegTensor<float> vTmp;
    Mul(vTmp, vDy, vF, pregMask);
    Mul(vTmp, vTmp, vU, pregMask);
    Add(vDwAccum, vDwAccum, vTmp, pregMask);
}

// ── F8 DwAccumYOrigin: dw_buf += dy·yOrigin, accumulate into vDwAccum (HYO=1) ──
template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__simd_callee__ inline void ClampedSwigluGradBase<inType, HC, HTK, HYO, HAT>::DwAccumYOrigin(
    RegTensor<float>& vDwAccum, RegTensor<float>& vDy, RegTensor<float>& vYO, MaskReg& pregMask)
{
    RegTensor<float> vTmp;
    Mul(vTmp, vDy, vYO, pregMask);
    Add(vDwAccum, vDwAccum, vTmp, pregMask);
}

// ═══════════════════════════════════════════════════════════════════════════════
// ProcessRowVf: Fused per-row (or per-chunk) computation (__simd_vf__)
//
// Data flow per repeatTimes iteration:
//   LoadAlign(dy) from dyRowAddr; LoadAlign(g) from gRowAddr; LoadAlign(u) from uRowAddr
//   → callee chain → StoreAlign(dg,du) to dgRowAddr/duRowAddr
//   All intermediate values in registers; no UB roundtrip between stages.
//
// g is loaded from gRowAddr + offset
// u is loaded from uRowAddr + offset (separate address, supports splitHidden)
//
// In splitHidden=0 mode:
//   gRowAddr = xFAddr + r*dim2HA_  (g starts at row beginning)
//   uRowAddr = xFAddr + r*dim2HA_ + HA_  (u starts at HA_ offset in x row)
//
// In splitHidden=1 mode:
//   gRowAddr = gAddr  (g chunk at offset 0 in xF32_)
//   uRowAddr = uAddr  (u chunk at offset ubChunkH_ in xF32_)
//
// dw (if HTK): vDwAccum accumulate across repeatTimes, ReduceSum at
// end, stored via DIST_FIRST_ELEMENT_B32 (1 scalar float per row/chunk).
// ═══════════════════════════════════════════════════════════════════════════════
template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__simd_vf__ inline void ClampedSwigluGradBase<inType, HC, HTK, HYO, HAT>::ProcessRowVf(
    __ubuf__ float* dyRowAddr, __ubuf__ float* gRowAddr, __ubuf__ float* uRowAddr, __ubuf__ float* tkRowAddr,
    __ubuf__ float* dgRowAddr, __ubuf__ float* duRowAddr, __ubuf__ float* dwOutAddr, __ubuf__ float* yoRowAddr,
    float clampLimit, float mrVal, uint32_t calCount)
{
    MaskReg mask;
    MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregVL1 = CreateMask<float, MaskPattern::VL1>();

    // ── Constants ────────────────────────────────────────────────────────────
    RegTensor<float> vOnes, vZeros;
    Duplicate(vOnes, float(1.0), pregAll);
    Duplicate(vZeros, float(0.0), pregAll);

    // ── Per-row registers (persist across repeatTimes) ──────────────────
    // w_t: broadcast once per row (if HTK)
    RegTensor<float> vWt;
    if constexpr (HTK) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(vWt, tkRowAddr);
    }

    // dw accumulator: zeroed before loop, accumulated inside, ReduceSum'd after
    RegTensor<float> vDwAccum;
    if constexpr (HTK) {
        Duplicate(vDwAccum, float(0.0), pregAll);
    }

    // ── Per-VL registers (used inside repeatTimes loop) ──────────────────
    RegTensor<float> vDy;
    RegTensor<float> vG;  // g → g̃ → f (reused)
    RegTensor<float> vU;  // u → ũ (kept until Dg/GradDw done)
    RegTensor<float> vS;  // sigmoid result
    RegTensor<float> vSP; // silu prime
    RegTensor<float> vFS; // f·s temp
    RegTensor<float> vDg; // dg output
    RegTensor<float> vDu; // du output

    // Conditional per-VL registers (allocated even when feature is off;
    // if constexpr inside callee prunes the actual computation)
    RegTensor<float> vMg; // m_g mask as float (if HC)
    RegTensor<float> vMu; // m_u mask as float (if HC)

    // ── repeatTimes loop ────────────────────────────────────────────────
    uint16_t repeatTimes = static_cast<uint16_t>((calCount + VL_FP32 - 1) / VL_FP32);

    for (uint16_t i = 0; i < repeatTimes; i++) {
        uint32_t offset = i * VL_FP32;
        mask = UpdateMask<float>(calCount);

        // ── Load inputs ─────────────────────────────────────────────────────
        LoadAlign(vDy, dyRowAddr + offset);
        LoadAlign(vG, gRowAddr + offset);
        LoadAlign(vU, uRowAddr + offset);

        // ── B1: m_g = I(g ≤ c) (if HC) ──────────────────────────────────────
        if constexpr (HC) {
            MaskReg cmpMask_g;
            ClampMask(cmpMask_g, vG, clampLimit, mask);
            SelectMask(vMg, cmpMask_g, vOnes, vZeros, mask);
        }

        // ── B2: m_u = I(|u| ≤ c) (if HC) ───────────────────────────────────
        if constexpr (HC) {
            MaskReg cmpUle, cmpNegUle;
            RegTensor<float> vNegU;
            ClipMask(cmpUle, cmpNegUle, vNegU, vU, clampLimit, mask);
            RegTensor<float> vMuLe, vMge;
            SelectMask(vMuLe, cmpUle, vOnes, vZeros, mask);
            SelectMask(vMge, cmpNegUle, vOnes, vZeros, mask);
            Mul(vMu, vMuLe, vMge, mask);
        }

        // ── B1+B2: Clamp g̃ = min(c, g), Clip ũ = clip(u, -c, c) (if HC) ──
        if constexpr (HC) {
            ClampClip(vG, vU, clampLimit, mask);
        }

        // ── B3: Sigmoid s = 1/(1+exp(-g̃)) ─────────────────────────────────
        Sigmoid(vS, vG, vOnes, mask);

        // ── B4: Silu f = g̃·s (vG now becomes f) ────────────────────────────
        Silu(vG, vS, mask); // vG → f

        // ── GradDw accumulate: dw_buf += dy·f·ũ or dy·yOrigin (if HTK) ────
        if constexpr (HTK) {
            if constexpr (HYO) {
                RegTensor<float> vYO;
                LoadAlign(vYO, yoRowAddr + offset);
                DwAccumYOrigin(vDwAccum, vDy, vYO, mask);
            } else {
                DwAccum(vDwAccum, vDy, vG, vU, mask);
            }
        }

        // ── SiluPrime: silu' = s + f - f·s ────────────────────────────
        SiluPrime(vSP, vFS, vS, vG, mask);

        // ── Dg: dg = dy·silu'·ũ·w_t·m_g·m_r ─────────────────────────
        Dg(vDg, vDy, vSP, vU, vWt, vMg, mrVal, mask);

        // ── Du: du = dy·f·w_t·m_u·m_r ─────────────────────────────────
        Du(vDu, vDy, vG, vWt, vMu, mrVal, mask);

        // ── Store dg, du ────────────────────────────────────────────────────
        StoreAlign(dgRowAddr + offset, vDg, mask);
        StoreAlign(duRowAddr + offset, vDu, mask);
    }

    // ── dw: ReduceSum at row end (if HTK) ────────────────────────────────
    if constexpr (HTK) {
        RegTensor<float> vDwResult;
        ReduceSum(vDwResult, vDwAccum, pregAll);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dwOutAddr, vDwResult, pregVL1);
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// CastOutRowVf: Cast dg/du FP32 row → inType row, interleaved into dxOut
// Processes one row. FP32: direct StoreAlign. BF16/FP16: Cast + DataCopy.
// ═══════════════════════════════════════════════════════════════════════════════
template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__simd_vf__ inline void ClampedSwigluGradBase<inType, HC, HTK, HYO, HAT>::CastOutRowVf(
    __ubuf__ float* dgRowPtr, __ubuf__ float* duRowPtr, __ubuf__ inType* dxOutGatePtr, __ubuf__ inType* dxOutUpPtr,
    uint32_t rowLen)
{
    MaskReg mask;

    uint16_t repeatTimes = static_cast<uint16_t>((rowLen + VL_FP32 - 1) / VL_FP32);

    if constexpr (IsSameType<inType, float>::value) {
        RegTensor<float> vDg;
        RegTensor<float> vDu;

        for (uint16_t j = 0; j < repeatTimes; j++) {
            uint32_t vlOff = j * VL_FP32;
            mask = UpdateMask<float>(rowLen);
            LoadAlign(vDg, dgRowPtr + vlOff);
            StoreAlign(dxOutGatePtr + vlOff, vDg, mask);
            LoadAlign(vDu, duRowPtr + vlOff);
            StoreAlign(dxOutUpPtr + vlOff, vDu, mask);
        }
    } else {
        RegTensor<float> vDg;
        RegTensor<float> vDu;
        RegTensor<inType> vDgB;
        RegTensor<inType> vDuB;

        for (uint16_t j = 0; j < repeatTimes; j++) {
            uint32_t vlOff = j * VL_FP32;
            mask = UpdateMask<float>(rowLen);
            LoadAlign(vDg, dgRowPtr + vlOff);
            Cast<inType, float, castTraitB322B16>(vDgB, vDg, mask);
            DataCopy<inType, StoreDist::DIST_PACK_B32>(dxOutGatePtr + vlOff, vDgB, mask);
            LoadAlign(vDu, duRowPtr + vlOff);
            Cast<inType, float, castTraitB322B16>(vDuB, vDu, mask);
            DataCopy<inType, StoreDist::DIST_PACK_B32>(dxOutUpPtr + vlOff, vDuB, mask);
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// CopyOut: dxOutQ/dwOutQ → GM — unchanged
// ═══════════════════════════════════════════════════════════════════════════════
template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline void ClampedSwigluGradBase<inType, HC, HTK, HYO, HAT>::CopyOut(
    LocalTensor<inType>& dxOutLocal, int64_t rows, int64_t gmOff)
{
    dxOutLocal = dxOutQ_.DeQue<inType>();
    DataCopyParams dxP;
    dxP.blockCount = rows;
    dxP.blockLen = dim2H_ * sizeof(inType);
    dxP.srcStride = 0;
    dxP.dstStride = 0;
    DataCopyPad(dxOutGm_[gmOff * dim2H_], dxOutLocal, dxP);
    dxOutQ_.FreeTensor(dxOutLocal);

    if constexpr (HTK) {
        LocalTensor<float> dwOutLocal = dwOutQ_.DeQue<float>();
        DataCopyParams dwP;
        dwP.blockCount = 1;
        dwP.blockLen = rows * FP32_BYTES;
        dwP.srcStride = 0;
        dwP.dstStride = 0;
        DataCopyPad(gradWeightOutGm_[gmOff], dwOutLocal, dwP);
        dwOutQ_.FreeTensor(dwOutLocal);
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// GetMrVal: compute m_r scalar — HAT? (row < realBs ? 1.0 : 0.0) : 1.0
// ═══════════════════════════════════════════════════════════════════════════════
template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline float ClampedSwigluGradBase<inType, HC, HTK, HYO, HAT>::GetMrVal(int64_t rowIdx, int64_t realBs)
{
    return HAT ? (rowIdx < realBs ? 1.0f : 0.0f) : 1.0f;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Process: orchestrator — dispatch to ProcessNormal or ProcessChunk
// ═══════════════════════════════════════════════════════════════════════════════
template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline void ClampedSwigluGradBase<inType, HC, HTK, HYO, HAT>::Process()
{
    if (bLen_ <= 0)
        return;

    int64_t realBs = B0_ComputeRealBs();
    int64_t effEnd = (bOff_ + bLen_ < realBs) ? (bOff_ + bLen_) : realBs;
    if (bOff_ >= effEnd)
        return;

    if (splitHidden_ == 0) {
        ProcessNormal(effEnd - bOff_, realBs);
    } else {
        ProcessChunk(effEnd - bOff_, realBs);
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// ProcessNormal: splitHidden=0, full row fits in UB, DB=2 pipeline
// ═══════════════════════════════════════════════════════════════════════════════
template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline void ClampedSwigluGradBase<inType, HC, HTK, HYO, HAT>::ProcessNormal(int64_t effLen, int64_t realBs)
{
    int64_t loops = (effLen + ubF_ - 1) / ubF_;
    uint32_t rowLenU32 = static_cast<uint32_t>(HA_);

    for (int64_t li = 0; li < loops; li++) {
        int64_t off = li * ubF_;
        int64_t rows = (li == loops - 1) ? (effLen - off) : ubF_;
        int64_t rowsA = AlignUp(rows, FP32_ALIGN);
        int64_t gmOff = bOff_ + off;

        CopyIn(rows, rowsA, rowsA * HA_, rowsA * dim2HA_, gmOff);

        LocalTensor<float> tkF;
        __ubuf__ float* tkAddr = nullptr;
        if constexpr (HTK) {
            tkF = weightQ_.DeQue<float>();
            tkAddr = (__ubuf__ float*)tkF.GetPhyAddr();
        }

        LocalTensor<float> dwOutLocal;
        __ubuf__ float* dwOutAddr = nullptr;
        if constexpr (HTK) {
            dwOutLocal = dwOutQ_.AllocTensor<float>();
            dwOutAddr = (__ubuf__ float*)dwOutLocal.GetPhyAddr();
        }

        LocalTensor<inType> dxOutLocal = dxOutQ_.AllocTensor<inType>();

        if constexpr (IsSameType<inType, float>::value) {
            // FP32: ProcessRowVf reads/writes Queue buffers directly — no Cast
            LocalTensor<float> dyD = dyQ_.DeQue<float>();
            LocalTensor<float> xD = xQ_.DeQue<float>();
            LocalTensor<float> yoD;
            __ubuf__ float* yoAddr = nullptr;
            if constexpr (HTK && HYO) {
                yoD = yOriginQ_.DeQue<float>();
                yoAddr = (__ubuf__ float*)yoD.GetPhyAddr();
            }
            __ubuf__ float* dyAddr = (__ubuf__ float*)dyD.GetPhyAddr();
            __ubuf__ float* xAddr = (__ubuf__ float*)xD.GetPhyAddr();
            __ubuf__ float* dxOutAddr = (__ubuf__ float*)dxOutLocal.GetPhyAddr();

            PipeBarrier<PIPE_V>();
            for (int64_t r = 0; r < rows; r++) {
                ProcessRowVf(
                    dyAddr + r * HA_, xAddr + r * dim2HA_, xAddr + r * dim2HA_ + HA_, tkAddr ? tkAddr + r : nullptr,
                    dxOutAddr + r * dim2HA_, dxOutAddr + r * dim2HA_ + HA_, dwOutAddr ? dwOutAddr + r : nullptr,
                    yoAddr ? yoAddr + r * HA_ : nullptr, c_, GetMrVal(gmOff + r, realBs), rowLenU32);
            }
            PipeBarrier<PIPE_V>();
            dyQ_.FreeTensor(dyD);
            xQ_.FreeTensor(xD);
            if constexpr (HTK && HYO) {
                yOriginQ_.FreeTensor(yoD);
            }
        } else {
            // BF16/FP16: CastAndSplit → ProcessRowVf (address-reuse) → CastOut
            CastAndSplit(rows, rowsA, rowsA * HA_, rowsA * dim2HA_);
            LocalTensor<float> dyDgF = dyDgBuf_.Get<float>();
            LocalTensor<float> xDxOutF = xDxOutBuf_.Get<float>();
            LocalTensor<float> yoF;
            __ubuf__ float* yoAddr = nullptr;
            if constexpr (HTK && HYO) {
                yoF = yoBuf_.Get<float>();
                yoAddr = (__ubuf__ float*)yoF.GetPhyAddr();
            }
            __ubuf__ float* dyDgAddr = (__ubuf__ float*)dyDgF.GetPhyAddr();
            __ubuf__ float* xDxOutAddr = (__ubuf__ float*)xDxOutF.GetPhyAddr();

            PipeBarrier<PIPE_V>();
            for (int64_t r = 0; r < rows; r++) {
                ProcessRowVf(
                    dyDgAddr + r * HA_, xDxOutAddr + r * dim2HA_, xDxOutAddr + r * dim2HA_ + HA_,
                    tkAddr ? tkAddr + r : nullptr, dyDgAddr + r * HA_, xDxOutAddr + r * dim2HA_ + HA_,
                    dwOutAddr ? dwOutAddr + r : nullptr, yoAddr ? yoAddr + r * HA_ : nullptr, c_,
                    GetMrVal(gmOff + r, realBs), rowLenU32);
            }
            PipeBarrier<PIPE_V>();

            __ubuf__ inType* dxOutAddr = (__ubuf__ inType*)dxOutLocal.GetPhyAddr();
            for (int64_t r = 0; r < rows; r++) {
                CastOutRowVf(
                    dyDgAddr + r * HA_, xDxOutAddr + r * dim2HA_ + HA_, dxOutAddr + r * dim2HA_,
                    dxOutAddr + r * dim2HA_ + HA_, rowLenU32);
            }
            PipeBarrier<PIPE_V>();
        }

        dxOutQ_.EnQue(dxOutLocal);
        if constexpr (HTK) {
            dwOutQ_.EnQue(dwOutLocal);
        }
        if constexpr (HTK) {
            weightQ_.FreeTensor(tkF);
        }
        CopyOut(dxOutLocal, rows, gmOff);
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// ProcessChunk: splitHidden=1, one row at a time, chunks within each row
// ═══════════════════════════════════════════════════════════════════════════════
template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline void ClampedSwigluGradBase<inType, HC, HTK, HYO, HAT>::ProcessChunk(int64_t effLen, int64_t realBs)
{
    DataCopyPadParams padP = {false, 0, 0, 0};

    for (int64_t r = bOff_; r < bOff_ + effLen; r++) {
        float mrVal = GetMrVal(r, realBs);

        // Weight: per-row scalar load
        LocalTensor<float> tkF;
        __ubuf__ float* tkAddr = nullptr;
        if constexpr (HTK) {
            DataCopyParams tkP = {1, static_cast<uint16_t>(FP32_BYTES), 0, 0};
            tkF = weightQ_.AllocTensor<float>();
            DataCopyPad(tkF, weightGm_[r], tkP, padP);
            weightQ_.EnQue(tkF);
            tkF = weightQ_.DeQue<float>();
            tkAddr = (__ubuf__ float*)tkF.GetPhyAddr();
        }

        // dwAccum buffer for partial sums across chunks
        LocalTensor<float> dwAccumLocal;
        __ubuf__ float* dwAccumAddr = nullptr;
        if constexpr (HTK) {
            dwAccumLocal = dwAccumBuf_.Get<float>();
            dwAccumAddr = (__ubuf__ float*)dwAccumLocal.GetPhyAddr();
        }

        for (int64_t c = 0; c < numChunksPerRow_; c++) {
            int64_t chunkOffset = c * ubChunkH_;
            int64_t chunkCount = (c == numChunksPerRow_ - 1) ? (HA_ - chunkOffset) : ubChunkH_;
            uint32_t chunkCountU32 = static_cast<uint32_t>(chunkCount);

            CopyInChunk(r, chunkOffset, chunkCount);

            if constexpr (IsSameType<inType, float>::value) {
                // FP32 chunk: no Cast, ProcessRowVf reads from Queues, writes to dxOutQ
                LocalTensor<float> dyD = dyQ_.DeQue<float>();
                LocalTensor<float> xD = xQ_.DeQue<float>();
                LocalTensor<float> yoD;
                __ubuf__ float* yoAddr = nullptr;
                if constexpr (HTK && HYO) {
                    yoD = yOriginQ_.DeQue<float>();
                    yoAddr = (__ubuf__ float*)yoD.GetPhyAddr();
                }
                __ubuf__ float* dyAddr = (__ubuf__ float*)dyD.GetPhyAddr();
                __ubuf__ float* xAddr = (__ubuf__ float*)xD.GetPhyAddr();
                LocalTensor<float> dxOutLocal = dxOutQ_.AllocTensor<float>();
                __ubuf__ float* dxOutAddr = (__ubuf__ float*)dxOutLocal.GetPhyAddr();

                PipeBarrier<PIPE_V>();
                ProcessRowVf(
                    dyAddr, xAddr, xAddr + ubChunkH_, tkAddr, dxOutAddr, dxOutAddr + ubChunkH_,
                    dwAccumAddr ? dwAccumAddr + c : nullptr, yoAddr, c_, mrVal, chunkCountU32);
                PipeBarrier<PIPE_V>();

                dyQ_.FreeTensor(dyD);
                xQ_.FreeTensor(xD);
                if constexpr (HTK && HYO) {
                    yOriginQ_.FreeTensor(yoD);
                }
                dxOutQ_.EnQue(dxOutLocal);
            } else {
                // BF16/FP16 chunk: Cast → ProcessRowVf → CastOut
                LocalTensor<inType> dyD = dyQ_.DeQue<inType>();
                LocalTensor<inType> xD = xQ_.DeQue<inType>();
                LocalTensor<float> dyF = dyDgBuf_.Get<float>();
                LocalTensor<float> xF = xDxOutBuf_.Get<float>();

                Cast(dyF, dyD, RoundMode::CAST_NONE, chunkCount);
                PipeBarrier<PIPE_V>();
                Cast(xF, xD, RoundMode::CAST_NONE, chunkCount);
                PipeBarrier<PIPE_V>();
                Cast(xF[ubChunkH_], xD[ubChunkH_], RoundMode::CAST_NONE, chunkCount);
                PipeBarrier<PIPE_V>();
                dyQ_.FreeTensor(dyD);
                xQ_.FreeTensor(xD);

                LocalTensor<float> yoF;
                __ubuf__ float* yoAddr = nullptr;
                if constexpr (HTK && HYO) {
                    LocalTensor<inType> yoD = yOriginQ_.DeQue<inType>();
                    yoF = yoBuf_.Get<float>();
                    Cast(yoF, yoD, RoundMode::CAST_NONE, chunkCount);
                    PipeBarrier<PIPE_V>();
                    yOriginQ_.FreeTensor(yoD);
                    yoAddr = (__ubuf__ float*)yoF.GetPhyAddr();
                }

                __ubuf__ float* dyFAddr = (__ubuf__ float*)dyF.GetPhyAddr();
                __ubuf__ float* gAddr = (__ubuf__ float*)xF.GetPhyAddr();
                __ubuf__ float* uAddr = (__ubuf__ float*)xF.GetPhyAddr() + ubChunkH_;

                PipeBarrier<PIPE_V>();
                ProcessRowVf(
                    dyFAddr, gAddr, uAddr, tkAddr, dyFAddr, uAddr, dwAccumAddr ? dwAccumAddr + c : nullptr, yoAddr, c_,
                    mrVal, chunkCountU32);
                PipeBarrier<PIPE_V>();

                LocalTensor<inType> dxOutLocal = dxOutQ_.AllocTensor<inType>();
                __ubuf__ inType* dxOutAddr = (__ubuf__ inType*)dxOutLocal.GetPhyAddr();
                CastOutRowVf(dyFAddr, uAddr, dxOutAddr, dxOutAddr + ubChunkH_, chunkCountU32);
                PipeBarrier<PIPE_V>();
                dxOutQ_.EnQue(dxOutLocal);
            }

            CopyOutChunk(r, chunkOffset, chunkCount);
        }

        // Row end: ReduceSum dw partial sums → gradWeight (Vector mode, no V_S sync)
        if constexpr (HTK) {
            weightQ_.FreeTensor(tkF);
            PipeBarrier<PIPE_V>();

            __ubuf__ float* dwAccumAddr = (__ubuf__ float*)dwAccumLocal.GetPhyAddr();
            LocalTensor<float> dwOutLocal = dwOutQ_.AllocTensor<float>();
            __ubuf__ float* dwOutAddr = (__ubuf__ float*)dwOutLocal.GetPhyAddr();

            __VEC_SCOPE__
            {
                RegTensor<float> vregChunks;
                uint32_t chunkCount = static_cast<uint32_t>(numChunksPerRow_);
                MaskReg preg = UpdateMask<float>(chunkCount);
                LoadAlign(vregChunks, dwAccumAddr);

                RegTensor<float> vregResult;
                MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
                ReduceSum(vregResult, vregChunks, pregAll);

                UnalignReg uregGW;
                DataCopyUnAlign<float>(dwOutAddr, vregResult, uregGW, 1);
            }

            dwOutQ_.EnQue(dwOutLocal);
            LocalTensor<float> dwOutFinal = dwOutQ_.DeQue<float>();
            DataCopyParams dwP;
            dwP.blockCount = 1;
            dwP.blockLen = FP32_BYTES;
            dwP.srcStride = 0;
            dwP.dstStride = 0;
            DataCopyPad(gradWeightOutGm_[r], dwOutFinal, dwP);
            dwOutQ_.FreeTensor(dwOutFinal);
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// CopyInChunk: GM → dyQ, xQ for one chunk (splitHidden=1)
// ═══════════════════════════════════════════════════════════════════════════════
template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline void ClampedSwigluGradBase<inType, HC, HTK, HYO, HAT>::CopyInChunk(
    int64_t r, int64_t chunkOffset, int64_t chunkCount)
{
    DataCopyPadParams padP = {false, 0, 0, 0};
    uint16_t chunkBytes = static_cast<uint16_t>(chunkCount * sizeof(inType));

    LocalTensor<inType> dyD = dyQ_.AllocTensor<inType>();
    DataCopyParams dyP = {1, chunkBytes, 0, 0};
    DataCopyPad(dyD, gradOutputGm_[r * H_ + chunkOffset], dyP, padP);
    dyQ_.EnQue(dyD);

    LocalTensor<inType> xD = xQ_.AllocTensor<inType>();
    DataCopyParams gP = {1, chunkBytes, 0, 0};
    DataCopyPad(xD, xGm_[r * dim2H_ + chunkOffset], gP, padP);
    DataCopyParams uP = {1, chunkBytes, 0, 0};
    DataCopyPad(xD[ubChunkH_], xGm_[r * dim2H_ + H_ + chunkOffset], uP, padP);
    xQ_.EnQue(xD);

    if constexpr (HTK && HYO) {
        LocalTensor<inType> yoD = yOriginQ_.AllocTensor<inType>();
        DataCopyParams yoP = {1, chunkBytes, 0, 0};
        DataCopyPad(yoD, yOriginGm_[r * H_ + chunkOffset], yoP, padP);
        yOriginQ_.EnQue(yoD);
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// CopyOutChunk: dxOutQ → GM for one chunk (splitHidden=1), shared FP32/B16
// ═══════════════════════════════════════════════════════════════════════════════
template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline void ClampedSwigluGradBase<inType, HC, HTK, HYO, HAT>::CopyOutChunk(
    int64_t r, int64_t chunkOffset, int64_t chunkCount)
{
    uint16_t chunkBytes = static_cast<uint16_t>(chunkCount * sizeof(inType));

    LocalTensor<inType> dxOutLocal = dxOutQ_.DeQue<inType>();
    DataCopyParams dgP = {1, chunkBytes, 0, 0};
    DataCopyPad(dxOutGm_[r * dim2H_ + chunkOffset], dxOutLocal, dgP);
    DataCopyParams duP = {1, chunkBytes, 0, 0};
    DataCopyPad(dxOutGm_[r * dim2H_ + H_ + chunkOffset], dxOutLocal[ubChunkH_], duP);
    dxOutQ_.FreeTensor(dxOutLocal);
}

} // namespace ClampedSwigluGradOps
#endif // OPP_CLAMPED_SWIGLU_GRAD_HPP