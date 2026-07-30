/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * ApplyAdamV2 Kernel — ApplyAdamV2Kernel<T, RANK>
 * RegBase route, DAV_3510, Broadcast paradigm
 * Iteration 2: Full TilingKey support (FP32/FP16 × adam/mbart_adam)
 *
 * VF function chains:
 *   adam mode:      AdamMomentsVF → AdamDivVF → AdamUpdateVF
 *   mbart_adam mode: MbartMomentsVF → AdamDivVF → MbartUpdateVF
 * Sync events: MTE2_V → V_MTE3 → MTE3_MTE2
 * Buffer model: P=5, per_buf_bytes from TilingData
 *   B0: grad → (consumed) → u → (overwritten) → var_out
 *   B1: m → (consumed)
 *   B2: v → v_t → v_out (persists to CopyOut)
 *   B3: var → (consumed)
 *   B4: m_t → m_out
 *
 * FP16 path: CopyIn(FP16) → Cast(FP16→FP32) → VF(FP32) → Cast(FP32→FP16) → CopyOut(FP16)
 */
#pragma once
#include "kernel_operator.h"
#include "apply_adam_v2_tiling_struct.h"
#include "apply_adam_v2_struct.h"

// ============================================================
// Kernel-side helper functions (int64_t* version, no std::vector)
// ============================================================

__aicore__ inline void GetCoreRange(int64_t core_id, int64_t tiles_main, int64_t cores_tail,
    int64_t& start, int64_t& end)
{
    if (core_id < cores_tail) {
        start = core_id * (tiles_main + 1);
        end = start + tiles_main + 1;
    } else {
        start = cores_tail * (tiles_main + 1) + (core_id - cores_tail) * tiles_main;
        end = start + tiles_main;
    }
}

__aicore__ inline int64_t GetUBSplitRange(
    int64_t a_o_off, int64_t a_o, int64_t a_i, int64_t a_i_tail)
{
    return (a_o_off == a_o - 1) ? a_i_tail : a_i;
}

__aicore__ inline bool FlatToEffectiveCoord(int64_t flat, const int64_t* max_bro_shape,
    int64_t rank, int64_t split_axis, int64_t a_i, int64_t a_o, int64_t* eff_coord)
{
    for (int64_t d = 0; d < rank; d++)
        eff_coord[d] = 0;
    int64_t a_o_off = flat % a_o;
    int64_t outer = flat / a_o;
    for (int64_t d = split_axis - 1; d >= 0; d--) {
        eff_coord[d] = outer % max_bro_shape[d];
        outer /= max_bro_shape[d];
    }
    eff_coord[split_axis] = a_o_off * a_i;
    return true;
}

__aicore__ inline int64_t CalcInputOffset(
    const int64_t* eff_coord, const int64_t* strides, int64_t rank)
{
    int64_t offset = 0;
    for (int64_t d = 0; d < rank; d++)
        offset += eff_coord[d] * strides[d];
    return offset;
}

__aicore__ inline int64_t CalcOutputOffset(
    const int64_t* eff_coord, const int64_t* strides, int64_t rank)
{
    int64_t offset = 0;
    for (int64_t d = 0; d < rank; d++)
        offset += eff_coord[d] * strides[d];
    return offset;
}

__aicore__ inline int64_t CalcOutputTransferCount(
    const int64_t* normal_shape, int64_t rank, int64_t split_axis, int64_t a_i_seg)
{
    int64_t split_elems = (normal_shape[split_axis] == 1) ? 1 : a_i_seg;
    int64_t inner_elems = 1;
    for (int64_t d = split_axis + 1; d < rank; d++)
        inner_elems *= normal_shape[d];
    return split_elems * inner_elems;
}

// ============================================================
// VF Functions — Register-level fusion chains
// ============================================================

/**
 * VF_AdamMoments: Gradient clipping + 1st moment + 2nd moment update
 * Covers S1+S2+S3 (6 vector instructions, chain length ≤ 7)
 *
 * S1: g_t = grad * clip_coeff
 * S2: m_t = beta1 * m + (1-beta1) * g_t
 * S3: v_t = beta2 * v + (1-beta2) * g_t^2  (v_t overwrites B2)
 *
 * Buffer mapping:
 *   grad(B0, input), m(B1, input), v(B2, input→output v_t),
 *   var(B3, unused placeholder), mt_out(B4, output m_t)
 */
template <typename T>
__simd_vf__ inline void AdamMomentsVF(
    __ubuf__ T* gradAddr, __ubuf__ T* mAddr, __ubuf__ T* vAddr,
    __ubuf__ T* varAddr /* unused */, __ubuf__ T* mtAddr,
    uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes,
    float clipCoeff, float beta1, float beta2)
{
    AscendC::Reg::RegTensor<T> regG, regM, regMt, regV, regVt, regTmp;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(count);

        // S1: g_t = grad * clip_coeff
        AscendC::Reg::LoadAlign(regG, gradAddr, aReg);
        AscendC::Reg::Muls(regG, regG, T(clipCoeff), mask);

        // S2: m_t = beta1 * m + (1-beta1) * g_t
        AscendC::Reg::LoadAlign(regM, mAddr, aReg);
        AscendC::Reg::Muls(regMt, regM, T(beta1), mask);
        AscendC::Reg::Muls(regTmp, regG, T(1.0f - beta1), mask);
        AscendC::Reg::Add(regMt, regMt, regTmp, mask);
        AscendC::Reg::StoreAlign(mtAddr, regMt, aReg, mask);

        // S3: v_t = beta2 * v + (1-beta2) * g_t^2
        AscendC::Reg::LoadAlign(regV, vAddr, aReg);
        AscendC::Reg::Muls(regVt, regV, T(beta2), mask);
        AscendC::Reg::Mul(regG, regG, regG, mask);  // g_t^2 (overwrites regG)
        AscendC::Reg::Muls(regTmp, regG, T(1.0f - beta2), mask);
        AscendC::Reg::Add(regVt, regVt, regTmp, mask);
        AscendC::Reg::StoreAlign(vAddr, regVt, aReg, mask);  // v_t overwrites B2
    }
}

/**
 * VF_AdamDiv: Update amount computation
 * Covers S4 (3 vector instructions, chain length ≤ 7)
 *
 * S4: u = m_t / (sqrt(v_t) + epsilon)
 *
 * Buffer mapping:
 *   u_out(B0, output u), v(B2, input v_t), mt(B4, input m_t)
 */
template <typename T>
__simd_vf__ inline void AdamDivVF(
    __ubuf__ T* uAddr, __ubuf__ T* vAddr, __ubuf__ T* mtAddr,
    uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes,
    float epsilon)
{
    AscendC::Reg::RegTensor<T> regVt, regSqrt, regMt, regU;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(count);

        // S4: u = m_t / (sqrt(v_t) + epsilon)
        AscendC::Reg::LoadAlign(regVt, vAddr, aReg);
        AscendC::Reg::Sqrt(regSqrt, regVt, mask);            // sqrt(v_t)
        AscendC::Reg::Adds(regSqrt, regSqrt, T(epsilon), mask);  // sqrt(v_t) + epsilon
        AscendC::Reg::LoadAlign(regMt, mtAddr, aReg);
        AscendC::Reg::Div(regU, regMt, regSqrt, mask);       // m_t / (sqrt(v_t) + epsilon)
        AscendC::Reg::StoreAlign(uAddr, regU, aReg, mask);   // u → B0
    }
}

/**
 * VF_AdamUpdate: Weight decay + parameter update (adam mode)
 * Covers S5+S6 (2~4 vector instructions, chain length ≤ 7)
 *
 * S5: u_final = u + weight_decay * var  [conditional: weight_decay > 0]
 * S6: var_out = var - lr * u_final
 *
 * Buffer mapping:
 *   u(B0, input→output var_out), v(B2, unused), var(B3, input), mt(B4, unused)
 */
template <typename T>
__simd_vf__ inline void AdamUpdateVF(
    __ubuf__ T* uAddr, __ubuf__ T* vAddr /* unused */,
    __ubuf__ T* varAddr, __ubuf__ T* mtAddr /* unused */,
    uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes,
    float weightDecay, float lr)
{
    AscendC::Reg::RegTensor<T> regU, regVar, regWdVar, regLrU, regVarOut;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(count);

        AscendC::Reg::LoadAlign(regU, uAddr, aReg);
        AscendC::Reg::LoadAlign(regVar, varAddr, aReg);

        // S5: weight decay (conditional on weight_decay > 0)
        if (weightDecay > 0.0f) {
            AscendC::Reg::Muls(regWdVar, regVar, T(weightDecay), mask);
            AscendC::Reg::Add(regU, regU, regWdVar, mask);  // u_final = u + wd * var
        }

        // S6: var_out = var - lr * u_final
        AscendC::Reg::Muls(regLrU, regU, T(lr), mask);
        AscendC::Reg::Sub(regVarOut, regVar, regLrU, mask);
        AscendC::Reg::StoreAlign(uAddr, regVarOut, aReg, mask);  // var_out → B0
    }
}

/**
 * VF_MbartMoments: 1st moment + 2nd moment update (NO gradient clipping)
 * Covers S2+S3 (5 vector instructions, chain length ≤ 7)
 *
 * S2: m_t = beta1 * m + (1-beta1) * g
 * S3: v_t = beta2 * v + (1-beta2) * g^2  (v_t overwrites B2)
 *
 * Buffer mapping:
 *   grad(B0, input), m(B1, input), v(B2, input→output v_t),
 *   var(B3, unused placeholder), mt_out(B4, output m_t)
 */
template <typename T>
__simd_vf__ inline void MbartMomentsVF(
    __ubuf__ T* gradAddr, __ubuf__ T* mAddr, __ubuf__ T* vAddr,
    __ubuf__ T* varAddr /* unused */, __ubuf__ T* mtAddr,
    uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes,
    float beta1, float beta2)
{
    AscendC::Reg::RegTensor<T> regG, regM, regMt, regV, regVt, regTmp;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(count);

        // g = grad (no clipping for mbart_adam)
        AscendC::Reg::LoadAlign(regG, gradAddr, aReg);

        // S2: m_t = beta1 * m + (1-beta1) * g
        AscendC::Reg::LoadAlign(regM, mAddr, aReg);
        AscendC::Reg::Muls(regMt, regM, T(beta1), mask);
        AscendC::Reg::Muls(regTmp, regG, T(1.0f - beta1), mask);
        AscendC::Reg::Add(regMt, regMt, regTmp, mask);
        AscendC::Reg::StoreAlign(mtAddr, regMt, aReg, mask);

        // S3: v_t = beta2 * v + (1-beta2) * g^2
        AscendC::Reg::LoadAlign(regV, vAddr, aReg);
        AscendC::Reg::Muls(regVt, regV, T(beta2), mask);
        AscendC::Reg::Mul(regG, regG, regG, mask);  // g^2 (overwrites regG)
        AscendC::Reg::Muls(regTmp, regG, T(1.0f - beta2), mask);
        AscendC::Reg::Add(regVt, regVt, regTmp, mask);
        AscendC::Reg::StoreAlign(vAddr, regVt, aReg, mask);  // v_t overwrites B2
    }
}

/**
 * VF_MbartUpdate: Step size scaling + weight decay + parameter update (mbart_adam mode)
 * Covers S5+S6+S7 (2~4 vector instructions, chain length ≤ 7)
 *
 * S5: u_st = step_size * u  (step_size already includes lr factor from external computation)
 * S6: u_st += weight_decay * lr * var  [conditional: weight_decay > 0]
 * S7: var_out = var - u_st
 *
 * Buffer mapping:
 *   u(B0, input→output var_out), v(B2, unused), var(B3, input), mt(B4, unused)
 */
template <typename T>
__simd_vf__ inline void MbartUpdateVF(
    __ubuf__ T* uAddr, __ubuf__ T* vAddr /* unused */,
    __ubuf__ T* varAddr, __ubuf__ T* mtAddr /* unused */,
    uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes,
    float weightDecay, float stepSize, float lr)
{
    AscendC::Reg::RegTensor<T> regU, regVar, regUst, regWdLrVar, regVarOut;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(count);

        AscendC::Reg::LoadAlign(regU, uAddr, aReg);
        AscendC::Reg::LoadAlign(regVar, varAddr, aReg);

        // S5: u_st = step_size * u  (step_size already includes lr factor)
        AscendC::Reg::Muls(regUst, regU, T(stepSize), mask);

        // S6: weight decay (conditional, with lr factor)
        if (weightDecay > 0.0f) {
            AscendC::Reg::Muls(regWdLrVar, regVar, T(weightDecay * lr), mask);
            AscendC::Reg::Add(regUst, regUst, regWdLrVar, mask);  // u_st += wd * lr * var
        }

        // S7: var_out = var - u_st
        AscendC::Reg::Sub(regVarOut, regVar, regUst, mask);
        AscendC::Reg::StoreAlign(uAddr, regVarOut, aReg, mask);  // var_out → B0
    }
}

// ============================================================
// Kernel class
// ============================================================

template <typename T, int64_t RANK>
class ApplyAdamV2Kernel {
    // NDDMA dimension count (max 5), RANK>5 uses outer loop for flat transport
    static constexpr int64_t ND = (RANK <= 5) ? RANK : 5;
    static constexpr uint32_t VL = AscendC::GetVecLen() / sizeof(T);

    AscendC::TPipe pipe_;
    const ApplyAdamV2TilingData<RANK>* td_;
    AscendC::GlobalTensor<T> gmIn_[kMaxInputSlots];
    AscendC::GlobalTensor<T> gmOut_[kMaxOutputSlots];
    __gm__ T* gmInPtr_[kMaxInputSlots];
    // TBuf for UB management (Broadcast paradigm: TBuf only, no TQue)
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_[kPhysNodes];
    AscendC::MultiCopyParams<T, ND> nddmaParams_[kMaxInputSlots];
    int64_t nddmaOuterIters_[kMaxInputSlots];
    int64_t nddma_dims_;

public:
    __aicore__ inline void Init(GM_ADDR inputs[kMaxInputSlots], GM_ADDR outputs[kMaxOutputSlots],
                                const ApplyAdamV2TilingData<RANK>* td)
    {
        td_ = td;
        // GM binding: 12 inputs + 3 outputs
        for (int i = 0; i < kMaxInputSlots; i++) {
            gmInPtr_[i] = (__gm__ T*)inputs[i];
            gmIn_[i].SetGlobalBuffer(gmInPtr_[i]);
        }
        for (int i = 0; i < kMaxOutputSlots; i++)
            gmOut_[i].SetGlobalBuffer((__gm__ T*)outputs[i]);
        // TBuf initialization: 5 slots, using per_buf_bytes from TilingData
        // per_buf_bytes = (UB / P) & ~31, computed by host tiling
        for (int i = 0; i < kPhysNodes; i++)
            pipe_.InitBuffer(buf_[i], td_->per_buf_bytes);

        // NDDMA parameter precomputation (following adam kernel.h:116-142)
        const int64_t* dstShape = td_->max_bro_shape;
        int64_t k = td_->split.axis;
        nddma_dims_ = (RANK - k <= ND) ? (RANK - k) : ND;
        for (int inp = 0; inp < kMaxInputSlots; inp++) {
            int64_t inner = 1;
            int64_t nd = 0;
            for (int64_t d = RANK - 1; d >= k && nd < ND; d--) {
                nddmaParams_[inp].loopInfo.loopSize[nd]      = (d == k) ? 0 : dstShape[d];
                nddmaParams_[inp].loopInfo.loopSrcStride[nd] = td_->input_strides[inp][d];
                nddmaParams_[inp].loopInfo.loopDstStride[nd] = inner;
                nddmaParams_[inp].loopInfo.loopLpSize[nd]     = 0;
                nddmaParams_[inp].loopInfo.loopRpSize[nd]     = 0;
                inner *= (d == k) ? td_->split.a_i : dstShape[d];
                nd++;
            }
            for (; nd < ND; nd++) {
                nddmaParams_[inp].loopInfo.loopSize[nd]      = 1;
                nddmaParams_[inp].loopInfo.loopSrcStride[nd] = 0;
                nddmaParams_[inp].loopInfo.loopDstStride[nd] = inner;
                nddmaParams_[inp].loopInfo.loopLpSize[nd]     = 0;
                nddmaParams_[inp].loopInfo.loopRpSize[nd]     = 0;
            }
            nddmaOuterIters_[inp] = 1;
            for (int64_t d = k; d < RANK - nddma_dims_; d++)
                nddmaOuterIters_[inp] *= (d == k) ? td_->split.a_i : dstShape[d];
        }
    }

    __aicore__ inline void Process()
    {
        int32_t evMTE2toV    = static_cast<int32_t>(
            GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
        int32_t evVtoMTE3    = static_cast<int32_t>(
            GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
        int32_t evMTE3toMTE2 = static_cast<int32_t>(
            GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2));

        int64_t start, end;
        GetCoreRange(AscendC::GetBlockIdx(), td_->multicore.tiles_main,
                     td_->multicore.cores_tail, start, end);

        // Buffer slot mapping (from P trace)
        constexpr int B0 = 0, B1 = 1, B2 = 2, B3 = 3, B4 = 4;
        // Input indices: var=0, m=1, v=2, lr=3, beta1=4, beta2=5, epsilon=6,
        //                grad=7, max_grad_norm=8, global_grad_norm=9, weight_decay=10, step_size=11
        constexpr int IN_VAR = 0, IN_M = 1, IN_V = 2, IN_GRAD = 7;
        constexpr int IN_LR = 3, IN_BETA1 = 4, IN_BETA2 = 5, IN_EPSILON = 6;
        constexpr int IN_MAX_GRAD_NORM = 8, IN_GLOBAL_GRAD_NORM = 9;
        constexpr int IN_WEIGHT_DECAY = 10, IN_STEP_SIZE = 11;
        // Output indices: var_out=0, m_out=1, v_out=2
        constexpr int OUT_VAR = 0, OUT_M = 1, OUT_V = 2;

        // Inner element count (dimensions after split axis)
        int64_t inner_count = 1;
        for (int64_t d = td_->split.axis + 1; d < RANK; d++)
            inner_count *= td_->max_bro_shape[d];

        // Read scalar parameters from GM (shape=[1] tensors) via direct pointer dereference
        float lr         = static_cast<float>(*(gmInPtr_[IN_LR]));
        float beta1      = static_cast<float>(*(gmInPtr_[IN_BETA1]));
        float beta2      = static_cast<float>(*(gmInPtr_[IN_BETA2]));
        float epsilon    = static_cast<float>(*(gmInPtr_[IN_EPSILON]));
        float weightDecay = static_cast<float>(*(gmInPtr_[IN_WEIGHT_DECAY]));

        // Compute clip_coeff from GM scalar values (adam mode only)
        float clipCoeff = 1.0f;  // default: no clipping
        if (td_->adam_mode_flag == 0 && td_->has_max_grad_norm) {
            float maxGradNorm = static_cast<float>(*(gmInPtr_[IN_MAX_GRAD_NORM]));
            float globalGradNorm = static_cast<float>(*(gmInPtr_[IN_GLOBAL_GRAD_NORM]));
            // NaN/Inf guard: if globalGradNorm is NaN or Inf, skip clipping
            bool isNaN = (globalGradNorm != globalGradNorm);
            bool isInf = (globalGradNorm > 1e30f || globalGradNorm < -1e30f);
            if (isNaN || isInf) {
                clipCoeff = 1.0f;
            } else {
                // global_grad_norm < 1e-10 → set to 1.0 (prevent reciprocal explosion)
                if (globalGradNorm < 1e-10f) globalGradNorm = 1.0f;
                // clip_coeff = (max_grad_norm > 0 && global_grad_norm > 1) ? 1/global_grad_norm : 1.0
                if (maxGradNorm > 0.0f && globalGradNorm > 1.0f) {
                    clipCoeff = 1.0f / globalGradNorm;
                }
            }
        }

        // Read step_size for mbart_adam mode
        float stepSize = 0.0f;
        if (td_->adam_mode_flag == 1) {
            if (td_->has_step_size) {
                stepSize = static_cast<float>(*(gmInPtr_[IN_STEP_SIZE]));
            } else {
                // Fallback: use lr as step_size if step_size not provided
                stepSize = lr;
            }
        }

        // FP16 path: use FP32 VL for VF function calls (after Cast to FP32)
        constexpr uint32_t VL_FP32 = AscendC::GetVecLen() / sizeof(float);
        constexpr bool IS_FP16 = (sizeof(T) == 2);

        int64_t coord[8] = {};
        for (int64_t flat = start; flat < end; flat++) {
            int64_t a_i_seg = GetUBSplitRange(flat % td_->split.a_o, td_->split.a_o,
                                              td_->split.a_i, td_->split.a_i_tail);
            int64_t count = a_i_seg * inner_count;
            FlatToEffectiveCoord(flat, td_->max_bro_shape, RANK,
                                 td_->split.axis, td_->split.a_i, td_->split.a_o, coord);

            // === Sync: MTE3_MTE2 (non-first iteration) ===
            if (flat != start) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);

            // === CopyIn: 4 element tensors → UB (MTE2) ===
            CopyInBrc(coord, IN_GRAD, B0, a_i_seg);
            CopyInBrc(coord, IN_M, B1, a_i_seg);
            CopyInBrc(coord, IN_V, B2, a_i_seg);
            CopyInBrc(coord, IN_VAR, B3, a_i_seg);

            // === Sync: MTE2_V (RAW) ===
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);

            // === FP16 path: Cast FP16→FP32 (in-place, 4 buffers) ===
            if constexpr (IS_FP16) {
                AscendC::Cast(buf_[B0].Get<float>(), buf_[B0].Get<T>(),
                              AscendC::RoundMode::CAST_NONE, count);
                AscendC::Cast(buf_[B1].Get<float>(), buf_[B1].Get<T>(),
                              AscendC::RoundMode::CAST_NONE, count);
                AscendC::Cast(buf_[B2].Get<float>(), buf_[B2].Get<T>(),
                              AscendC::RoundMode::CAST_NONE, count);
                AscendC::Cast(buf_[B3].Get<float>(), buf_[B3].Get<T>(),
                              AscendC::RoundMode::CAST_NONE, count);
            }

            // === VF chain: Moments → Div → Update ===
            // Use FP32 type for VF calls in FP16 path (after Cast)
            using ComputeT = typename std::conditional<IS_FP16, float, T>::type;
            uint16_t repCount = AscendC::CeilDivision(count, VL_FP32);

            // Moments VF: adam or mbart_adam
            if (td_->adam_mode_flag == 0) {
                // adam mode: AdamMomentsVF (with gradient clipping)
                asc_vf_call<AdamMomentsVF<ComputeT>>(
                    (__ubuf__ ComputeT*)buf_[B0].Get<ComputeT>().GetPhyAddr(),
                    (__ubuf__ ComputeT*)buf_[B1].Get<ComputeT>().GetPhyAddr(),
                    (__ubuf__ ComputeT*)buf_[B2].Get<ComputeT>().GetPhyAddr(),
                    (__ubuf__ ComputeT*)buf_[B3].Get<ComputeT>().GetPhyAddr(),
                    (__ubuf__ ComputeT*)buf_[B4].Get<ComputeT>().GetPhyAddr(),
                    count, VL_FP32, repCount,
                    clipCoeff, beta1, beta2);
            } else {
                // mbart_adam mode: MbartMomentsVF (no gradient clipping)
                asc_vf_call<MbartMomentsVF<ComputeT>>(
                    (__ubuf__ ComputeT*)buf_[B0].Get<ComputeT>().GetPhyAddr(),
                    (__ubuf__ ComputeT*)buf_[B1].Get<ComputeT>().GetPhyAddr(),
                    (__ubuf__ ComputeT*)buf_[B2].Get<ComputeT>().GetPhyAddr(),
                    (__ubuf__ ComputeT*)buf_[B3].Get<ComputeT>().GetPhyAddr(),
                    (__ubuf__ ComputeT*)buf_[B4].Get<ComputeT>().GetPhyAddr(),
                    count, VL_FP32, repCount,
                    beta1, beta2);
            }

            // Div VF: shared between both modes
            asc_vf_call<AdamDivVF<ComputeT>>(
                (__ubuf__ ComputeT*)buf_[B0].Get<ComputeT>().GetPhyAddr(),
                (__ubuf__ ComputeT*)buf_[B2].Get<ComputeT>().GetPhyAddr(),
                (__ubuf__ ComputeT*)buf_[B4].Get<ComputeT>().GetPhyAddr(),
                count, VL_FP32, repCount,
                epsilon);

            // Update VF: adam or mbart_adam
            if (td_->adam_mode_flag == 0) {
                // adam mode: AdamUpdateVF (weight_decay * var, lr * u_final)
                asc_vf_call<AdamUpdateVF<ComputeT>>(
                    (__ubuf__ ComputeT*)buf_[B0].Get<ComputeT>().GetPhyAddr(),
                    (__ubuf__ ComputeT*)buf_[B2].Get<ComputeT>().GetPhyAddr(),
                    (__ubuf__ ComputeT*)buf_[B3].Get<ComputeT>().GetPhyAddr(),
                    (__ubuf__ ComputeT*)buf_[B4].Get<ComputeT>().GetPhyAddr(),
                    count, VL_FP32, repCount,
                    weightDecay, lr);
            } else {
                // mbart_adam mode: MbartUpdateVF (step_size * u, weight_decay * lr * var)
                asc_vf_call<MbartUpdateVF<ComputeT>>(
                    (__ubuf__ ComputeT*)buf_[B0].Get<ComputeT>().GetPhyAddr(),
                    (__ubuf__ ComputeT*)buf_[B2].Get<ComputeT>().GetPhyAddr(),
                    (__ubuf__ ComputeT*)buf_[B3].Get<ComputeT>().GetPhyAddr(),
                    (__ubuf__ ComputeT*)buf_[B4].Get<ComputeT>().GetPhyAddr(),
                    count, VL_FP32, repCount,
                    weightDecay, stepSize, lr);
            }

            // === FP16 path: Cast FP32→FP16 (output buffers only: B0, B4, B2) ===
            if constexpr (IS_FP16) {
                AscendC::Cast(buf_[B0].Get<T>(), buf_[B0].Get<float>(),
                              AscendC::RoundMode::CAST_RINT, count);
                AscendC::Cast(buf_[B4].Get<T>(), buf_[B4].Get<float>(),
                              AscendC::RoundMode::CAST_RINT, count);
                AscendC::Cast(buf_[B2].Get<T>(), buf_[B2].Get<float>(),
                              AscendC::RoundMode::CAST_RINT, count);
            }

            // === Sync: V_MTE3 (WAR) ===
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);

            // === CopyOut: 3 outputs (MTE3) ===
            CopyOutOne(coord, OUT_VAR, B0, a_i_seg);  // var_out
            CopyOutOne(coord, OUT_M, B4, a_i_seg);    // m_out
            CopyOutOne(coord, OUT_V, B2, a_i_seg);    // v_out

            // === Sync: MTE3_MTE2 (non-last iteration) ===
            if (flat != end - 1)
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);
        }
    }

private:
    __aicore__ inline void CopyInBrc(
        const int64_t* coord, int inputIdx, int slot, int64_t a_i_seg)
    {
        int64_t k = td_->split.axis;
        int64_t off = CalcInputOffset(coord, td_->input_strides[inputIdx], RANK);

        // Compute total contiguous element count for this tile
        int64_t inner_count = 1;
        for (int64_t d = k + 1; d < RANK; d++)
            inner_count *= td_->max_bro_shape[d];
        int64_t count = a_i_seg * inner_count;

        // Simple 1D DataCopyPad (same pattern as working probe)
        AscendC::LocalTensor<T> bufLocal = buf_[slot].Get<T>();
        AscendC::DataCopyPad(bufLocal, gmIn_[inputIdx][off],
            {1, static_cast<uint16_t>(count * sizeof(T)), 0, 0},
            {false, 0, 0, 0});
    }

    __aicore__ inline void CopyOutOne(
        const int64_t* coord, int outputIdx, int slot, int64_t a_i_seg)
    {
        int64_t off = CalcOutputOffset(coord, td_->output_strides[outputIdx], RANK);
        int64_t cnt = CalcOutputTransferCount(td_->output_shapes[outputIdx], RANK,
                                              td_->split.axis, a_i_seg);
        AscendC::DataCopyExtParams extParams;
        extParams.blockCount = 1;
        extParams.blockLen   = cnt * sizeof(T);
        extParams.srcStride  = 0;
        extParams.dstStride  = 0;
        AscendC::DataCopyPad(gmOut_[outputIdx][off], buf_[slot].Get<T>(), extParams);
    }
};
