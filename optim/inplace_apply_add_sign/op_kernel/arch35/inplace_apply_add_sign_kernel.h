/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file inplace_apply_add_sign_kernel.h
 * \brief inplace_apply_add_sign kernel head file
 */
#ifndef INPLACE_APPLY_ADD_SIGN_KERNEL_H
#define INPLACE_APPLY_ADD_SIGN_KERNEL_H

#include "kernel_operator.h"
#include "inplace_apply_add_sign_tiling_data.h"

// ===========================================================================
// Constants (DESIGN-BRANCH-0 §4 / §10.2)
// ===========================================================================

// kPhysNodes: total declared UB buffer slots (DESIGN.md §10.2 / §11.5).
//   FP32 branch (key=0): uses B0-B4 (5 buffers); B5-B7 eliminated via
//     `if constexpr (sizeof(T) == sizeof(float))` in Init.
//   FP16/BF16 promote branch (key=1/2): uses all 8 buffers B0-B7
//     (3 input-dtype + 5 FP32 intermediate, DESIGN-BRANCH-1 §4.2).
constexpr int32_t kPhysNodes = 8;

// kFp32Buffers: number of UB buffers actually allocated for the FP32-direct
//   branch (B0_var / B1_m_out / B2_grad / B3_sign_grad / B4_sign_m_out).
constexpr int32_t kFp32Buffers = 5;

// Buffer index aliases — shared slot indices, role differs by branch:
//   FP32 (Branch-0): B0=var, B1=m, B2=grad, B3=sign_grad, B4=sign_m_out
//   FP16 (Branch-1): B0/B1/B2=half inputs, B3-B7=FP32 intermediates
//                    B0=var_h, B1=m_h, B2=grad_h,
//                    B3=var_f32, B4=m_f32, B5=grad_f32→u_f32,
//                    B6=sign_grad_f32, B7=sign_m_out_f32
constexpr int32_t B0 = 0;  // FP32: var → var_out (inplace)  | FP16: var_h → var_out_h (inplace, half)
constexpr int32_t B1 = 1;  // FP32: m   → m_out   (inplace)  | FP16: m_h   → m_out_h   (inplace, half)
constexpr int32_t B2 = 2;  // FP32: grad → u      (reuse)    | FP16: grad_h (temp, freed after Cast)
constexpr int32_t B3 = 3;  // FP32: sign_grad                 | FP16: var_f32 → var_out_f32 (inplace, FP32)
constexpr int32_t B4 = 4;  // FP32: sign_m_out                | FP16: m_f32   → m_out_f32   (inplace, FP32)
constexpr int32_t B5 = 5;  // FP16 only: grad_f32 → u_f32 (reuse, FP32)
constexpr int32_t B6 = 6;  // FP16 only: sign_grad_f32 (FP32)
constexpr int32_t B7 = 7;  // FP16 only: sign_m_out_f32 (FP32)

// Input slot indices (DESIGN-BRANCH-0 §5.1 S1 CopyIn)
constexpr int32_t IN_VAR  = 0;  // gmIn_[0] = var
constexpr int32_t IN_M    = 1;  // gmIn_[1] = m
constexpr int32_t IN_GRAD = 2;  // gmIn_[2] = grad

// Output slot indices (DESIGN-BRANCH-0 §5.1 S7 CopyOut, inplace)
constexpr int32_t OUT_VAR = 0;  // gmOut_[0] = var_out (aliases var GM)
constexpr int32_t OUT_M   = 1;  // gmOut_[1] = m_out   (aliases m GM)

// ===========================================================================
// Forward declarations of the three VF (vector-fused) functions.
// Each is instantiated only for T=float in Branch-0 (DESIGN-BRANCH-0 §5.2).
// ===========================================================================

// MomentumUpdateVF (chain length 3 = Muls + Muls + Add):
//   m_out = beta * m + (1-beta) * grad, written inplace to dst (=srcMAddr).
template <typename T>
__simd_vf__ inline void MomentumUpdateVF(
    __ubuf__ T* dstAddr, __ubuf__ T* srcMAddr, __ubuf__ T* srcGradAddr,
    T beta, T oneMinusBeta,
    uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes);

// AddSignStep1VF (chain length 4 = Mul + Muls + Adds + Mul):
//   u = (alpha + signDecay * sign(grad) * sign(m_out)) * grad → dstU.
//   dstU reuses the grad slot (B2) after grad is consumed.
template <typename T>
__simd_vf__ inline void AddSignStep1VF(
    __ubuf__ T* dstUAddr,
    __ubuf__ T* srcSignGradAddr, __ubuf__ T* srcSignMOutAddr,
    __ubuf__ T* srcGradAddr,
    T alpha, T signDecay,
    uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes);

// AddSignStep2VF (chain length 2 = Muls + Sub):
//   var_out = var - lr * u, written inplace to dst (=srcVarAddr).
template <typename T>
__simd_vf__ inline void AddSignStep2VF(
    __ubuf__ T* dstAddr, __ubuf__ T* srcVarAddr, __ubuf__ T* srcUAddr,
    T lr,
    uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes);

// ===========================================================================
// InplaceApplyAddSignKernel<T> — main kernel orchestrator
//   Template parameter T: float (Branch-0 FP32-direct, the only instantiation
//   in this task).  FP16/BF16 branches (key=1/2) are handled by separate tasks.
// ===========================================================================
template <typename T>
class InplaceApplyAddSignKernel {
    // VL_F32: vector register width in FP32 elements (AscendC::GetVecLen()
    //   returns the register width in bytes; /sizeof(float) → element count).
    //   On Ascend950 (arch35): 32 bytes / 4 = 8 FP32 elements per repeat.
    static constexpr uint32_t VL_F32 = AscendC::GetVecLen() / sizeof(float);

    AscendC::TPipe pipe_;
    const InplaceApplyAddSignTilingData* td_;
    AscendC::GlobalTensor<T> gmIn_[3];   // var, m, grad
    AscendC::GlobalTensor<T> gmOut_[2];  // var_out, m_out (inplace aliases)
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_[kPhysNodes];

public:
    __aicore__ inline InplaceApplyAddSignKernel() : td_(nullptr) {}

    // -----------------------------------------------------------------------
    // Init(ins, outs, td)
    //   Binds GM tensors and allocates UB buffers (DESIGN-BRANCH-0 §10.2).
    //   For empty tensors (isEmpty==1), GM is bound but UB allocation is
    //   skipped — Process() short-circuits before touching UB.
    // -----------------------------------------------------------------------
    __aicore__ inline void Init(GM_ADDR ins[3], GM_ADDR outs[2],
                                const InplaceApplyAddSignTilingData* td)
    {
        td_ = td;
        // Bind GM input tensors (var/m/grad; scalars lr/alpha/sign_decay/beta
        // are in TilingData, not bound to GM — DESIGN-BRANCH-0 §6.2).
        gmIn_[IN_VAR].SetGlobalBuffer((__gm__ T*)ins[IN_VAR]);
        gmIn_[IN_M].SetGlobalBuffer((__gm__ T*)ins[IN_M]);
        gmIn_[IN_GRAD].SetGlobalBuffer((__gm__ T*)ins[IN_GRAD]);
        // Bind GM output tensors (inplace: var_out/m_out alias var/m GM).
        gmOut_[OUT_VAR].SetGlobalBuffer((__gm__ T*)outs[OUT_VAR]);
        gmOut_[OUT_M].SetGlobalBuffer((__gm__ T*)outs[OUT_M]);

        // Empty-tensor short-circuit: skip UB allocation (DESIGN §8.1 / §10.3).
        if (td_->isEmpty == 1) return;

        // Allocate UB buffers (DESIGN.md §10.2 / §11.5).
        if constexpr (sizeof(T) == sizeof(float)) {
            // FP32-direct: 5 buffers of ubFormer * sizeof(float) bytes each (B0-B4).
            uint32_t perBufBytes = static_cast<uint32_t>(td_->ubFormer) * sizeof(T);
            for (int32_t i = 0; i < kFp32Buffers; ++i) {
                pipe_.InitBuffer(buf_[i], perBufBytes);
            }
        } else if constexpr (sizeof(T) < sizeof(float)) {
            // FP16/BF16 promote: 3 input-dtype buffers (B0-B2) + 5 FP32 buffers (B3-B7).
            // DESIGN-BRANCH-1 §4.2 / §10.2 Init.
            uint32_t inBufBytes   = static_cast<uint32_t>(td_->ubFormer) * sizeof(T);       // half/bf16
            uint32_t fp32BufBytes = static_cast<uint32_t>(td_->ubFormer) * sizeof(float);  // FP32 mid
            for (int32_t i = 0; i < 3; ++i) {
                pipe_.InitBuffer(buf_[i], inBufBytes);      // B0/B1/B2: input dtype
            }
            for (int32_t i = 3; i < kPhysNodes; ++i) {
                pipe_.InitBuffer(buf_[i], fp32BufBytes);    // B3-B7: FP32 intermediate
            }
        }
    }

    // -----------------------------------------------------------------------
    // Process() — main kernel execution (DESIGN-BRANCH-0 §3.1)
    //
    //   First/last block double-loop with cross-tile MTE3_MTE2 sync:
    //     for i in [0, loopNum-1): ProcessTile(offset, ubFormer)
    //     ProcessTile(offset, tailNum)
    //   Cross-tile sync (inplace alias + DB=1): WaitFlag(MTE3_MTE2) at the
    //   start of each tile except the first; SetFlag(MTE3_MTE2) at the end of
    //   each tile except the last.
    // -----------------------------------------------------------------------
    __aicore__ inline void Process()
    {
        // Empty-tensor short-circuit (DESIGN-BRANCH-0 §0 / §3.1).
        if (td_->isEmpty == 1) return;

        int64_t blockIdx = AscendC::GetBlockIdx();
        // F1 fix: idle-core short-circuit. Tiling sets blockDim = min(coreNum,
        // blockNum); when blockFormer 512-alignment makes blockNum < coreNum,
        // idle cores (blockIdx ∈ [blockNum, blockDim-1]) have offset > dim0
        // and must not touch GM. This guard is defensive: with the Tiling-side
        // fix, blockDim ≤ blockNum so idle cores are not launched at all.
        if (blockIdx >= td_->blockNum) return;
        bool isLastBlock = (blockIdx == td_->blockNum - 1);
        int64_t loopNum = isLastBlock ? td_->ubLoopOfTailBlock
                                      : td_->ubLoopOfFormerBlock;
        int64_t tailNum = isLastBlock ? td_->ubTailOfTailBlock
                                      : td_->ubTailOfFormerBlock;
        int64_t offset = td_->blockFormer * blockIdx;

        // Fetch event IDs for pipeline synchronisation (DESIGN-BRANCH-0 §3.2).
        //   MTE2_V   : CopyIn(MTE2) → Compute(V) RAW sync (per tile)
        //   V_MTE3   : Compute(V) → CopyOut(MTE3) WAR sync (per tile)
        //   MTE3_MTE2: cross-tile CopyOut(MTE3) → next CopyIn(MTE2) sync
        //              (inplace alias + DB=1 UB reuse, DESIGN §10.6)
        int32_t evMTE2toV    = static_cast<int32_t>(
            pipe_.FetchEventID(AscendC::HardEvent::MTE2_V));
        int32_t evVtoMTE3    = static_cast<int32_t>(
            pipe_.FetchEventID(AscendC::HardEvent::V_MTE3));
        int32_t evMTE3toMTE2 = static_cast<int32_t>(
            pipe_.FetchEventID(AscendC::HardEvent::MTE3_MTE2));

        int64_t tileIdx = 0;

        // Main loop: (loopNum - 1) full UB tiles (DESIGN-BRANCH-0 §3.1).
        for (int64_t i = 0; i < loopNum - 1; ++i) {
            if (tileIdx != 0) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);
            }
            ProcessTile(offset, td_->ubFormer, evMTE2toV, evVtoMTE3);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);
            offset += td_->ubFormer;
            ++tileIdx;
        }

        // Tail tile (last tile, may be non-32B aligned — DataCopyPad handles).
        if (tileIdx != 0) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);
        }
        ProcessTile(offset, tailNum, evMTE2toV, evVtoMTE3);
        // No SetFlag after the last tile.
    }

private:
    // -----------------------------------------------------------------------
    // ProcessTile(offset, calCount, evMTE2toV, evVtoMTE3)
    //   Single-tile pipeline: CopyIn → Compute → CopyOut (DESIGN-BRANCH-0 §3.2).
    // -----------------------------------------------------------------------
    __aicore__ inline void ProcessTile(int64_t offset, int64_t calCount,
                                       int32_t evMTE2toV, int32_t evVtoMTE3)
    {
        uint32_t count = static_cast<uint32_t>(calCount);

        // --- S1: CopyIn var/m/grad → B0/B1/B2 (DESIGN-BRANCH-0 §5.1 S1) ---
        AscendC::DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen   = count * sizeof(T);
        copyParams.srcStride  = 0;
        copyParams.dstStride  = 0;
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};

        AscendC::DataCopyPad(buf_[B0].template Get<T>(),
                             gmIn_[IN_VAR][offset], copyParams, padParams);
        AscendC::DataCopyPad(buf_[B1].template Get<T>(),
                             gmIn_[IN_M][offset], copyParams, padParams);
        AscendC::DataCopyPad(buf_[B2].template Get<T>(),
                             gmIn_[IN_GRAD][offset], copyParams, padParams);

        // MTE2_V sync: 3 CopyIn share one SetFlag/WaitFlag pair (DESIGN §10.6).
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);

        // --- Compute (V) ---
        uint16_t rep = CeilDivU16(count, VL_F32);

        if constexpr (sizeof(T) == sizeof(float)) {
            // ---- FP32-direct path (Branch-0, DESIGN-BRANCH-0 §5.1 S2-S6) ----

            // S2: m_out = beta * m + (1-beta) * grad → inplace B1
            //     (MomentumUpdateVF, chain length 3: Muls + Muls + Add)
            asc_vf_call<MomentumUpdateVF<T>>(
                (__ubuf__ T*)buf_[B1].template Get<T>().GetPhyAddr(),  // dst: B1 (m_out, inplace)
                (__ubuf__ T*)buf_[B1].template Get<T>().GetPhyAddr(),  // src_m: B1 (m, read)
                (__ubuf__ T*)buf_[B2].template Get<T>().GetPhyAddr(),  // src_grad: B2
                td_->betaFp32, td_->oneMinusBetaFp32,
                count, VL_F32, rep);

            // S3: sign_grad = Sign(grad) → B3 (kernel-side AscendC::Sign, §11.1)
            AscendC::Sign(buf_[B3].template Get<T>(),
                          buf_[B2].template Get<T>(), count);

            // S4: sign_m_out = Sign(m_out) → B4 (kernel-side AscendC::Sign)
            AscendC::Sign(buf_[B4].template Get<T>(),
                          buf_[B1].template Get<T>(), count);

            // S5: u = (alpha + signDecay * sign_grad * sign_m_out) * grad → B2
            //     (AddSignStep1VF, chain length 4: Mul + Muls + Adds + Mul)
            //     B2 (grad) is consumed and reused as dst_u (DESIGN §11.5).
            asc_vf_call<AddSignStep1VF<T>>(
                (__ubuf__ T*)buf_[B2].template Get<T>().GetPhyAddr(),  // dst_u: B2 (reuse grad slot)
                (__ubuf__ T*)buf_[B3].template Get<T>().GetPhyAddr(),  // src_sign_grad: B3
                (__ubuf__ T*)buf_[B4].template Get<T>().GetPhyAddr(),  // src_sign_m_out: B4
                (__ubuf__ T*)buf_[B2].template Get<T>().GetPhyAddr(),  // src_grad: B2
                td_->alphaFp32, td_->signDecayFp32,
                count, VL_F32, rep);

            // S6: var_out = var - lr * u → inplace B0
            //     (AddSignStep2VF, chain length 2: Muls + Sub)
            asc_vf_call<AddSignStep2VF<T>>(
                (__ubuf__ T*)buf_[B0].template Get<T>().GetPhyAddr(),  // dst: B0 (var_out, inplace)
                (__ubuf__ T*)buf_[B0].template Get<T>().GetPhyAddr(),  // src_var: B0
                (__ubuf__ T*)buf_[B2].template Get<T>().GetPhyAddr(),  // src_u: B2
                td_->lrFp32,
                count, VL_F32, rep);
        } else if constexpr (sizeof(T) < sizeof(float)) {
            // ---- FP16/BF16 promote path (Branch-1/2, DESIGN-BRANCH-1 §5.1 S2-S8) ----
            // VF chains operate on FP32 buffers (Cast'd from input dtype in S2).
            // The __simd_vf__ functions are shared with FP32 branch via T=float.

            // S2: Cast half→FP32 (CAST_NONE, lossless) → B3/B4/B5 from B0/B1/B2
            //     B2 (grad_h) freed after Cast (DESIGN-BRANCH-1 §5.1 S2).
            AscendC::Cast(buf_[B3].template Get<float>(), buf_[B0].template Get<T>(),
                          AscendC::RoundMode::CAST_NONE, count);  // var_h → var_f32
            AscendC::Cast(buf_[B4].template Get<float>(), buf_[B1].template Get<T>(),
                          AscendC::RoundMode::CAST_NONE, count);  // m_h → m_f32
            AscendC::Cast(buf_[B5].template Get<float>(), buf_[B2].template Get<T>(),
                          AscendC::RoundMode::CAST_NONE, count);  // grad_h → grad_f32

            // S3: m_out_f32 = beta*m_f32 + (1-beta)*grad_f32 → inplace B4
            //     (MomentumUpdateVF<float>, chain length 3, FP32 domain)
            asc_vf_call<MomentumUpdateVF<float>>(
                (__ubuf__ float*)buf_[B4].template Get<float>().GetPhyAddr(),  // dst: B4 (m_out_f32, inplace)
                (__ubuf__ float*)buf_[B4].template Get<float>().GetPhyAddr(),  // src_m: B4 (m_f32, read)
                (__ubuf__ float*)buf_[B5].template Get<float>().GetPhyAddr(),  // src_grad: B5 (grad_f32)
                td_->betaFp32, td_->oneMinusBetaFp32,
                count, VL_F32, rep);

            // S4: sign_grad_f32 = Sign(grad_f32) → B6 (AscendC::Sign, FP32 domain)
            AscendC::Sign(buf_[B6].template Get<float>(),
                          buf_[B5].template Get<float>(), count);

            // S5: sign_m_out_f32 = Sign(m_out_f32) → B7 (AscendC::Sign) — P_fp16=7 peak
            AscendC::Sign(buf_[B7].template Get<float>(),
                          buf_[B4].template Get<float>(), count);

            // S6: u_f32 = (alpha + signDecay*sign_grad*sign_m_out)*grad_f32 → B5
            //     (AddSignStep1VF<float>, chain length 4, FP32 domain)
            //     B5 (grad_f32) consumed and reused as u_f32 (DESIGN-BRANCH-1 §4.2 B5 role).
            asc_vf_call<AddSignStep1VF<float>>(
                (__ubuf__ float*)buf_[B5].template Get<float>().GetPhyAddr(),  // dst_u: B5 (reuse grad_f32 slot)
                (__ubuf__ float*)buf_[B6].template Get<float>().GetPhyAddr(),  // src_sign_grad: B6
                (__ubuf__ float*)buf_[B7].template Get<float>().GetPhyAddr(),  // src_sign_m_out: B7
                (__ubuf__ float*)buf_[B5].template Get<float>().GetPhyAddr(),  // src_grad: B5 (grad_f32)
                td_->alphaFp32, td_->signDecayFp32,
                count, VL_F32, rep);

            // S7: var_out_f32 = var_f32 - lr*u_f32 → inplace B3
            //     (AddSignStep2VF<float>, chain length 2, FP32 domain)
            asc_vf_call<AddSignStep2VF<float>>(
                (__ubuf__ float*)buf_[B3].template Get<float>().GetPhyAddr(),  // dst: B3 (var_out_f32, inplace)
                (__ubuf__ float*)buf_[B3].template Get<float>().GetPhyAddr(),  // src_var: B3 (var_f32, read)
                (__ubuf__ float*)buf_[B5].template Get<float>().GetPhyAddr(),  // src_u: B5 (u_f32)
                td_->lrFp32,
                count, VL_F32, rep);

            // S8: Cast FP32→half (CAST_RINT, round-to-nearest-even) → B1/B0 inplace
            //     m_out_f32 (B4) → B1 (m_out_h), var_out_f32 (B3) → B0 (var_out_h)
            //     B3/B4 Cast sources freed after Cast (DESIGN-BRANCH-1 §5.1 S8).
            //     CAST_RINT implements IEEE 754 round-to-nearest-even (ties to even),
            //     matching PyTorch .to() and TF semantics. CAST_ROUND (ties away from
            //     zero) causes 1-ULP mismatches at exact midpoints (e.g. 1.45703125
            //     between BF16 1.453125 and 1.4609375).
            AscendC::Cast(buf_[B1].template Get<T>(), buf_[B4].template Get<float>(),
                          AscendC::RoundMode::CAST_RINT, count);  // m_out_f32 → m_out_h
            AscendC::Cast(buf_[B0].template Get<T>(), buf_[B3].template Get<float>(),
                          AscendC::RoundMode::CAST_RINT, count);  // var_out_f32 → var_out_h
        }

        // V_MTE3 sync: 2 CopyOut share one SetFlag/WaitFlag pair (DESIGN §10.6).
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);

        // --- S7: CopyOut var_out/m_out → GM (inplace, DESIGN-BRANCH-0 §5.1 S7) ---
        AscendC::DataCopyPad(gmOut_[OUT_VAR][offset],
                             buf_[B0].template Get<T>(), copyParams);
        AscendC::DataCopyPad(gmOut_[OUT_M][offset],
                             buf_[B1].template Get<T>(), copyParams);
    }

    // CeilDivU16: ceil(count / oneRepeatSize) as uint16_t for VF repeatTimes.
    static __aicore__ inline uint16_t CeilDivU16(uint32_t num, uint32_t den)
    {
        return static_cast<uint16_t>((num + den - 1) / den);
    }
};

// ===========================================================================
// VF function implementations (DESIGN-BRANCH-0 §5.2 / §11.1)
//
// Each VF function uses the Reg:: API (VF-safe whitelist, DESIGN §11.3):
//   RegTensor<T>  — vector register tensor
//   MaskReg       — bitmask for partial-tail handling
//   AddrReg       — address register for LoadAlign/StoreAlign offsets
//   CreateAddrReg — creates AddrReg at repeat index i * oneRepeatSize
//   UpdateMask    — creates mask for min(remain, oneRepeatSize) elements
//   LoadAlign     — aligned load from UB to register
//   StoreAlign    — aligned store from register to UB
//   Muls/Add/Sub/Mul/Adds — VF-safe vector arithmetic
//
// Inplace alias safety (DESIGN-BRANCH-0 §5.5 / §11.1):
//   MomentumUpdateVF and AddSignStep2VF write inplace to their src address.
//   They LoadAlign all sources into registers BEFORE StoreAlign writes back,
//   avoiding RAW hazards on the same UB address.
// ===========================================================================

// ---------------------------------------------------------------------------
// MomentumUpdateVF (chain length 3 = Muls + Muls + Add):
//   m_out = beta * m + (1 - beta) * grad
//   Written inplace to dstAddr (== srcMAddr, DESIGN-BRANCH-0 §5.2).
// ---------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void MomentumUpdateVF(
    __ubuf__ T* dstAddr, __ubuf__ T* srcMAddr, __ubuf__ T* srcGradAddr,
    T beta, T oneMinusBeta,
    uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> srcMReg, srcGradReg, dstReg;
    AscendC::Reg::RegTensor<T> tmpBetaM, tmpOMBGrad;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;

    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        uint32_t remain = count - static_cast<uint32_t>(i) * oneRepeatSize;
        mask = AscendC::Reg::UpdateMask<T>(remain);

        // Load sources into registers BEFORE any store (inplace alias safety).
        AscendC::Reg::LoadAlign(srcMReg, srcMAddr, aReg);
        AscendC::Reg::LoadAlign(srcGradReg, srcGradAddr, aReg);

        // Chain: Muls(tmpBetaM, m, beta) + Muls(tmpOMBGrad, grad, 1-beta) + Add(dst, ...)
        AscendC::Reg::Muls(tmpBetaM, srcMReg, beta, mask);
        AscendC::Reg::Muls(tmpOMBGrad, srcGradReg, oneMinusBeta, mask);
        AscendC::Reg::Add(dstReg, tmpBetaM, tmpOMBGrad, mask);

        AscendC::Reg::StoreAlign(dstAddr, dstReg, aReg, mask);
    }
}

// ---------------------------------------------------------------------------
// AddSignStep1VF (chain length 4 = Mul + Muls + Adds + Mul):
//   u = (alpha + signDecay * sign(grad) * sign(m_out)) * grad
//   Written to dstUAddr (reuses grad's B2 slot after grad is consumed).
//   Non-inplace: dstU may alias srcGrad (grad is read last, then overwritten).
//   LoadAlign all sources before StoreAlign to avoid alias hazards.
// ---------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void AddSignStep1VF(
    __ubuf__ T* dstUAddr,
    __ubuf__ T* srcSignGradAddr, __ubuf__ T* srcSignMOutAddr,
    __ubuf__ T* srcGradAddr,
    T alpha, T signDecay,
    uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> signGradReg, signMOutReg, gradReg, dstUReg;
    AscendC::Reg::RegTensor<T> prodSign, alphaPlus;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;

    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        uint32_t remain = count - static_cast<uint32_t>(i) * oneRepeatSize;
        mask = AscendC::Reg::UpdateMask<T>(remain);

        // Load all sources into registers before computing (alias safety:
        // dstUAddr may == srcGradAddr).
        AscendC::Reg::LoadAlign(signGradReg, srcSignGradAddr, aReg);
        AscendC::Reg::LoadAlign(signMOutReg, srcSignMOutAddr, aReg);
        AscendC::Reg::LoadAlign(gradReg, srcGradAddr, aReg);

        // Chain: Mul(prod, signG, signM) + Muls(prod, prod, σ) + Adds(α+prod) + Mul(u, ...)
        AscendC::Reg::Mul(prodSign, signGradReg, signMOutReg, mask);
        AscendC::Reg::Muls(prodSign, prodSign, signDecay, mask);
        AscendC::Reg::Adds(alphaPlus, prodSign, alpha, mask);
        AscendC::Reg::Mul(dstUReg, alphaPlus, gradReg, mask);

        AscendC::Reg::StoreAlign(dstUAddr, dstUReg, aReg, mask);
    }
}

// ---------------------------------------------------------------------------
// AddSignStep2VF (chain length 2 = Muls + Sub):
//   var_out = var - lr * u
//   Written inplace to dstAddr (== srcVarAddr, DESIGN-BRANCH-0 §5.2).
//   LoadAlign both sources before StoreAlign (inplace alias safety).
// ---------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void AddSignStep2VF(
    __ubuf__ T* dstAddr, __ubuf__ T* srcVarAddr, __ubuf__ T* srcUAddr,
    T lr,
    uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> varReg, srcUReg, dstReg;
    AscendC::Reg::RegTensor<T> mulLr;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;

    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        uint32_t remain = count - static_cast<uint32_t>(i) * oneRepeatSize;
        mask = AscendC::Reg::UpdateMask<T>(remain);

        // Load sources into registers BEFORE any store (inplace alias safety).
        AscendC::Reg::LoadAlign(varReg, srcVarAddr, aReg);
        AscendC::Reg::LoadAlign(srcUReg, srcUAddr, aReg);

        // Chain: Muls(mulLr, u, lr) + Sub(dst, var, mulLr)
        AscendC::Reg::Muls(mulLr, srcUReg, lr, mask);
        AscendC::Reg::Sub(dstReg, varReg, mulLr, mask);

        AscendC::Reg::StoreAlign(dstAddr, dstReg, aReg, mask);
    }
}

#endif // INPLACE_APPLY_ADD_SIGN_KERNEL_H
