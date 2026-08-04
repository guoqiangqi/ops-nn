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
 * \file apply_ftrl_regbase.h
 * \brief RegBase (DAV_3510 SIMD-Regbase) VF implementation for ApplyFtrl.
 *
 * Functionally identical to the arch35 DAG baseline (apply_ftrl_dag.h). FTRL-proximal
 * in-place update of var/accum/linear. All intermediate computation is carried in FP32,
 * with terminal Cast back to the original dtype U (bf16/fp16/fp32).
 *
 * Power (accum^(-lr_power)) has no native RegBase VF API, so it is computed via the
 * identity  accum^(-lr_power) = Exp( (-lr_power) * Ln(accum) )  (DESIGN_PREP §3.2).
 *
 * ============================================================================
 * PERFORMANCE STRUCTURE (this file productionizes two measured optimizations —
 * see tests/reports/vf_split_perf_experiment.md and perf_multicore_db_experiment.md):
 *
 *   (1) Double-buffer (depth-2 ping-pong). The 4 input + 3 output UB payload tiles
 *       are depth-2 TQue (VECIN / VECOUT) instead of single-buffer TBuf. The queue
 *       EnQue/DeQue auto-generate the MTE2->V and V->MTE3 events; with depth 2 the
 *       framework overlaps tile N+1's CopyIn (MTE2) with tile N's compute (V) +
 *       CopyOut (MTE3). This replaces the former manual serial HardEvent pipeline
 *       (MTE2_V -> V_MTE3 -> MTE3_MTE2, zero cross-tile overlap) and hides the
 *       serialized DMA latency that dominated single-core time (measured ~1.9-2.0x
 *       fp32 / ~1.5x fp16&bf16 — latency hiding, NOT bandwidth: HBM util < 2.5%).
 *
 *   (2) 3-way VF split. The single long VF register chain (~19 live RegTensor<float>
 *       + 4 MaskReg) is split into three independent __simd_vf__ scopes to reduce peak
 *       live registers and let the vector pipeline schedule the two transcendental
 *       Ln/Exp pairs better (measured +2% fp32 / +10% fp16&bf16):
 *         VF1AccumPowers : accum_new = accum + grad*grad ; two powers via Exp(k*Ln(x))
 *         VF2LinearQuad  : linear_new ; quadratic
 *         VF3Var         : sign(linear_new) ; |linear_new|>l1 var branch
 *
 * BIT-EXACTNESS CONTRACT (identical math to the pre-optimization single-VF body):
 *   - Same Ln/Muls/Exp/Mul/Add/Sub/Div/Compare/Select op sequence and order.
 *   - Power decomposition accum^(-lr_power) = Exp((-lr_power)*Ln(accum)).
 *   - sign(0)=0 via double Compare (GT + LT, then Sub).
 *   - |linear_new| > l1 STRICT-GT branch (Compares<GT>), else var = 0.
 *   - Every cross-VF intermediate that feeds further math crosses at FP32. RegTensors do
 *     NOT survive a VF boundary, so each crossing spills to a dedicated single-buffered
 *     fp32 UB scratch tile (TBuf<VECCALC>, x1 — NOT the depth-2 ping-pong slots). In
 *     particular linear_new (VF2->VF3) ALWAYS crosses through its own fp32 carrier for
 *     ALL U (incl. fp32): reading an fp32 value back out of a depth-2 VECOUT ping-pong
 *     tensor across the VF boundary is unreliable and diverges var_out (a real bug caught
 *     in perf_multicore_db_experiment §3). A stable single-buffer fp32 carrier is lossless
 *     and keeps the result bit-identical.
 *
 * UB budget (arch35 = 248 KB). DB doubles the 7 payload tiles; the fp32 scratch carriers
 * are single-buffered (x1). Per element: 7 * dsize * 2 + 4 * 4B(scratch).
 *   fp32 : 7*4*2 + 16 = 72 B/elem  -> ubFormer <= 3527
 *   fp16 : 7*2*2 + 16 = 44 B/elem  -> ubFormer <= 5771
 *   bf16 : 7*2*2 + 16 = 44 B/elem  -> ubFormer <= 5771
 * The host tiling (ElewiseBaseTiling) picks ubFormer within these bounds for this DAG's
 * tensor footprint; the ST direct-invoke harness uses ubFormer <= 512 (36 KB), well within.
 *
 * Host tiling is self-written (ApplyFtrlOpTiling::ApplyFtrlEleTiling, no atvoss dependency);
 * this kernel consumes the same elewiseTiling fields and replicates the loop structure. Per-core
 * partitioning (GetBlockIdx + blockOffset_) is unchanged. Init/Process external signatures
 * are unchanged (the ST harness op_kernel/apply_ftrl_st_kernel.asc depends on them).
 */

#ifndef APPLY_FTRL_REGBASE_H
#define APPLY_FTRL_REGBASE_H

#include "kernel_operator.h"
#include "apply_ftrl_tiling_data.h"

namespace ApplyFtrlRegbase {
using namespace AscendC;

// 256B vector register / 4B per FP32 element => 64 elements per VF register.
constexpr uint32_t FP32_VL = 64;
// Number of UB-resident payload tensors: 4 inputs (var/accum/linear/grad) + 3 outputs.
constexpr uint32_t IN_TENSOR_NUM = 4;
constexpr uint32_t OUT_TENSOR_NUM = 3;
// Depth-2 ping-pong: tile N+1 CopyIn overlaps tile N compute + CopyOut.
constexpr int32_t DB_DEPTH = 2;

// Cast traits: bf16/fp16 -> fp32 (up) and fp32 -> bf16/fp16 (down).
constexpr AscendC::MicroAPI::CastTrait CAST_TRAIT_B16_TO_B32 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};
constexpr AscendC::MicroAPI::CastTrait CAST_TRAIT_B32_TO_B16 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::NO_SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

/**
 * \brief Load a UB tile (dtype U) into an FP32 RegTensor, casting up if U != float.
 * Register-level VF helper: invoked inside a __simd_vf__ scope (VF_CALL body).
 */
template <typename U>
__simd_callee__ inline void LoadTileToFp32(AscendC::MicroAPI::RegTensor<float>& dstFp32, __local_mem__ U* srcAddr,
                                           uint32_t offset, AscendC::MicroAPI::MaskReg& preg)
{
    if constexpr (AscendC::IsSameType<U, float>::value) {
        AscendC::MicroAPI::DataCopy(dstFp32, srcAddr + offset);
    } else {
        AscendC::MicroAPI::RegTensor<U> raw;
        AscendC::MicroAPI::DataCopy<U, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(raw, srcAddr + offset);
        AscendC::MicroAPI::Cast<float, U, CAST_TRAIT_B16_TO_B32>(dstFp32, raw, preg);
    }
}

/**
 * \brief Store an FP32 RegTensor back to a UB tile (dtype U), casting down if U != float.
 * Register-level VF helper: invoked inside a __simd_vf__ scope (VF_CALL body).
 */
template <typename U>
__simd_callee__ inline void StoreFp32ToTile(__local_mem__ U* dstAddr, AscendC::MicroAPI::RegTensor<float>& srcFp32,
                                            uint32_t offset, AscendC::MicroAPI::MaskReg& preg)
{
    if constexpr (AscendC::IsSameType<U, float>::value) {
        AscendC::MicroAPI::DataCopy(dstAddr + offset, srcFp32, preg);
    } else {
        AscendC::MicroAPI::RegTensor<U> raw;
        AscendC::MicroAPI::Cast<U, float, CAST_TRAIT_B32_TO_B16>(raw, srcFp32, preg);
        AscendC::MicroAPI::DataCopy<U, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(dstAddr + offset, raw, preg);
    }
}

// --- FP32 UB scratch load/store (no cast; scratch tiles are always fp32, single-buffered) ---
// A cross-VF intermediate is spilled to / re-read from a dedicated fp32 UB scratch tile.
// Lossless for the fp32 payloads carried across VF boundaries.
__simd_callee__ inline void LoadFp32Scratch(AscendC::MicroAPI::RegTensor<float>& dst, __local_mem__ float* src,
                                            uint32_t offset)
{
    AscendC::MicroAPI::DataCopy(dst, src + offset);
}
__simd_callee__ inline void StoreFp32Scratch(__local_mem__ float* dst, AscendC::MicroAPI::RegTensor<float>& src,
                                             uint32_t offset, AscendC::MicroAPI::MaskReg& preg)
{
    AscendC::MicroAPI::DataCopy(dst + offset, src, preg);
}

// ---------------------------------------------------------------------------
// VF1: accum_new = accum + grad*grad ; two powers via Exp((-lr_power)*Ln(x)).
//   accum_new -> accumOut (U, in-place accum writeback) ; the two fp32 powers -> fp32 scratch.
// Op order bit-identical to the pre-optimization single-VF body (Step 1 + Power block).
// ---------------------------------------------------------------------------
template <typename U>
__simd_vf__ inline void VF1AccumPowers(__local_mem__ U* accumPtr, __local_mem__ U* gradPtr,
                                       __local_mem__ U* accumOutPtr, __local_mem__ float* powNewScratch,
                                       __local_mem__ float* powScratch, uint16_t loopNum, uint32_t curLen,
                                       float negLrPower)
{
    AscendC::MicroAPI::RegTensor<float> vAccum;
    AscendC::MicroAPI::RegTensor<float> vGrad;
    AscendC::MicroAPI::RegTensor<float> vTmp;
    AscendC::MicroAPI::RegTensor<float> vAccumNew;
    AscendC::MicroAPI::RegTensor<float> vAccumNewPow;
    AscendC::MicroAPI::RegTensor<float> vAccumPow;
    AscendC::MicroAPI::MaskReg pMask;

    uint32_t remain = curLen;
    for (uint16_t i = 0; i < loopNum; ++i) {
        pMask = AscendC::MicroAPI::UpdateMask<float>(remain);
        uint32_t regOff = i * FP32_VL;
        LoadTileToFp32<U>(vAccum, accumPtr, regOff, pMask);
        LoadTileToFp32<U>(vGrad, gradPtr, regOff, pMask);

        // Step 1: accum_new = accum + grad * grad
        AscendC::MicroAPI::Mul(vTmp, vGrad, vGrad, pMask);
        AscendC::MicroAPI::Add(vAccumNew, vAccum, vTmp, pMask);

        // Power decomposition: x^(-lr_power) = Exp((-lr_power) * Ln(x))
        //   accum_new_pow = accum_new^(-lr_power)
        AscendC::MicroAPI::Ln(vTmp, vAccumNew, pMask);
        AscendC::MicroAPI::Muls(vTmp, vTmp, negLrPower, pMask);
        AscendC::MicroAPI::Exp(vAccumNewPow, vTmp, pMask);
        //   accum_pow = accum^(-lr_power)
        AscendC::MicroAPI::Ln(vTmp, vAccum, pMask);
        AscendC::MicroAPI::Muls(vTmp, vTmp, negLrPower, pMask);
        AscendC::MicroAPI::Exp(vAccumPow, vTmp, pMask);

        // Step 5 writeback (accum_out = accum_new) + fp32 carriers for VF2.
        StoreFp32ToTile<U>(accumOutPtr, vAccumNew, regOff, pMask);
        StoreFp32Scratch(powNewScratch, vAccumNewPow, regOff, pMask);
        StoreFp32Scratch(powScratch, vAccumPow, regOff, pMask);
    }
}

// ---------------------------------------------------------------------------
// VF2: linear_new + quadratic (Step 2 + Step 3).
//   linear = linear + grad - (accum_new_pow - accum_pow)/lr * var
//   quadratic = accum_new_pow / lr + 2*l2
//   linear_new -> linearOut (U, in-place linear writeback) AND fp32 carrier (ALL U) ;
//   quadratic  -> fp32 scratch.
// linear_new is ALWAYS also written to a dedicated single-buffer fp32 carrier (even for
// fp32 U) because linearOut is a depth-2 VECOUT ping-pong slot; re-reading fp32 back out
// of it across the VF2->VF3 boundary is unreliable (perf_multicore_db_experiment §3 bug).
// ---------------------------------------------------------------------------
template <typename U>
__simd_vf__ inline void VF2LinearQuad(__local_mem__ U* varPtr, __local_mem__ U* linearPtr, __local_mem__ U* gradPtr,
                                      __local_mem__ float* powNewScratch, __local_mem__ float* powScratch,
                                      __local_mem__ U* linearOutPtr, __local_mem__ float* linearNewScratch,
                                      __local_mem__ float* quadScratch, uint16_t loopNum, uint32_t curLen, float lr,
                                      float twoL2)
{
    AscendC::MicroAPI::RegTensor<float> vVar;
    AscendC::MicroAPI::RegTensor<float> vLinear;
    AscendC::MicroAPI::RegTensor<float> vGrad;
    AscendC::MicroAPI::RegTensor<float> vAccumNewPow;
    AscendC::MicroAPI::RegTensor<float> vAccumPow;
    AscendC::MicroAPI::RegTensor<float> vTmp;
    AscendC::MicroAPI::RegTensor<float> vTmp2;
    AscendC::MicroAPI::RegTensor<float> vLinearNew;
    AscendC::MicroAPI::RegTensor<float> vQuadratic;
    AscendC::MicroAPI::MaskReg pMask;

    uint32_t remain = curLen;
    for (uint16_t i = 0; i < loopNum; ++i) {
        pMask = AscendC::MicroAPI::UpdateMask<float>(remain);
        uint32_t regOff = i * FP32_VL;

        LoadTileToFp32<U>(vVar, varPtr, regOff, pMask);
        LoadTileToFp32<U>(vLinear, linearPtr, regOff, pMask);
        LoadTileToFp32<U>(vGrad, gradPtr, regOff, pMask);
        LoadFp32Scratch(vAccumNewPow, powNewScratch, regOff);
        LoadFp32Scratch(vAccumPow, powScratch, regOff);

        // Step 2: linear = linear + grad - (accum_new_pow - accum_pow) / lr * var
        AscendC::MicroAPI::Sub(vTmp, vAccumNewPow, vAccumPow, pMask); // dpow
        AscendC::MicroAPI::Muls(vTmp, vTmp, 1.0f / lr, pMask);        // dpow / lr
        AscendC::MicroAPI::Mul(vTmp, vTmp, vVar, pMask);              // * var
        AscendC::MicroAPI::Add(vTmp2, vLinear, vGrad, pMask);         // linear + grad
        AscendC::MicroAPI::Sub(vLinearNew, vTmp2, vTmp, pMask);       // - dlv

        // Step 3: quadratic = accum_new_pow / lr + 2*l2
        AscendC::MicroAPI::Muls(vTmp, vAccumNewPow, 1.0f / lr, pMask);
        AscendC::MicroAPI::Adds(vQuadratic, vTmp, twoL2, pMask);

        StoreFp32ToTile<U>(linearOutPtr, vLinearNew, regOff, pMask);   // linear_new -> linearOut (U, final)
        StoreFp32Scratch(linearNewScratch, vLinearNew, regOff, pMask); // fp32 carrier for VF3 (ALL U)
        StoreFp32Scratch(quadScratch, vQuadratic, regOff, pMask);      // quadratic -> fp32 scratch
    }
}

// ---------------------------------------------------------------------------
// VF3: sign(linear_new) + var branch (sign block + Step 4).
//   sign(linear_new) via double compare (sign(0)=0):
//     pGT=(ln>0)?1:0 ; pLT=(ln<0)?1:0 ; sign = pGT - pLT
//   var = |linear_new| > l1 ? (sign*l1 - linear_new)/quadratic : 0   (strict GT)
//   linear_new re-read from its fp32 carrier (ALL U, bit-exact) ; quadratic from scratch.
// ---------------------------------------------------------------------------
template <typename U>
__simd_vf__ inline void VF3Var(__local_mem__ float* linearNewScratch, __local_mem__ float* quadScratch,
                               __local_mem__ U* varOutPtr, uint16_t loopNum, uint32_t curLen, float l1)
{
    AscendC::MicroAPI::RegTensor<float> vLinearNew;
    AscendC::MicroAPI::RegTensor<float> vQuadratic;
    AscendC::MicroAPI::RegTensor<float> vTmp;
    AscendC::MicroAPI::RegTensor<float> vSign;
    AscendC::MicroAPI::RegTensor<float> vSignPos;
    AscendC::MicroAPI::RegTensor<float> vSignNeg;
    AscendC::MicroAPI::RegTensor<float> vAbs;
    AscendC::MicroAPI::RegTensor<float> vVarTrue;
    AscendC::MicroAPI::RegTensor<float> vVarNew;
    AscendC::MicroAPI::RegTensor<float> vZero;
    AscendC::MicroAPI::RegTensor<float> vOne;
    AscendC::MicroAPI::MaskReg pMask;
    AscendC::MicroAPI::MaskReg mGT;
    AscendC::MicroAPI::MaskReg mLT;
    AscendC::MicroAPI::MaskReg mBranch;

    AscendC::MicroAPI::Duplicate(vZero, 0.0f);
    AscendC::MicroAPI::Duplicate(vOne, 1.0f);

    uint32_t remain = curLen;
    for (uint16_t i = 0; i < loopNum; ++i) {
        pMask = AscendC::MicroAPI::UpdateMask<float>(remain);
        uint32_t regOff = i * FP32_VL;

        LoadFp32Scratch(vLinearNew, linearNewScratch, regOff); // linear_new fp32 carrier (bit-exact)
        LoadFp32Scratch(vQuadratic, quadScratch, regOff);

        // sign(linear_new) via double compare (sign(0)=0).
        AscendC::MicroAPI::Compare<float, CMPMODE::GT>(mGT, vLinearNew, vZero, pMask);
        AscendC::MicroAPI::Compare<float, CMPMODE::LT>(mLT, vLinearNew, vZero, pMask);
        AscendC::MicroAPI::Select(vSignPos, vOne, vZero, mGT);
        AscendC::MicroAPI::Select(vSignNeg, vOne, vZero, mLT);
        AscendC::MicroAPI::Sub(vSign, vSignPos, vSignNeg, pMask);

        // Step 4: var branch = |linear_new| > l1 ? (sign*l1 - linear_new)/quadratic : 0
        AscendC::MicroAPI::Muls(vTmp, vSign, l1, pMask);                           // sign * l1
        AscendC::MicroAPI::Sub(vTmp, vTmp, vLinearNew, pMask);                     // sign*l1 - linear_new
        AscendC::MicroAPI::Div(vVarTrue, vTmp, vQuadratic, pMask);                 // / quadratic
        AscendC::MicroAPI::Abs(vAbs, vLinearNew, pMask);                           // |linear_new|
        AscendC::MicroAPI::Compares<float, CMPMODE::GT>(mBranch, vAbs, l1, pMask); // > l1 (strict)
        AscendC::MicroAPI::Select(vVarNew, vVarTrue, vZero, mBranch);              // else 0

        StoreFp32ToTile<U>(varOutPtr, vVarNew, regOff, pMask);
    }
}

template <typename U>
class Kernel {
public:
    __aicore__ inline Kernel() {}

    __aicore__ inline void Init(GM_ADDR var, GM_ADDR accum, GM_ADDR linear, GM_ADDR grad, GM_ADDR lr, GM_ADDR l1,
                                GM_ADDR l2, GM_ADDR lr_power, GM_ADDR var_out,
                                const ApplyFtrlOpTiling::ApplyFtrlEleTiling& tiling, TPipe* pipe)
    {
        blockIdx_ = static_cast<uint32_t>(GetBlockIdx());
        blockNum_ = static_cast<uint32_t>(tiling.blockNum);
        blockFormer_ = static_cast<uint64_t>(tiling.blockFormer);
        ubFormer_ = static_cast<uint32_t>(tiling.ubFormer);
        ubLoopOfFormerBlock_ = static_cast<uint32_t>(tiling.ubLoopOfFormerBlock);
        ubLoopOfTailBlock_ = static_cast<uint32_t>(tiling.ubLoopOfTailBlock);
        ubTailOfFormerBlock_ = static_cast<uint32_t>(tiling.ubTailOfFormerBlock);
        ubTailOfTailBlock_ = static_cast<uint32_t>(tiling.ubTailOfTailBlock);

        // Per-core element start offset (element count).
        blockOffset_ = blockFormer_ * static_cast<uint64_t>(blockIdx_);

        // GM bindings. Tensors are offset per-core; scalars are read from element 0.
        varGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(var) + blockOffset_);
        accumGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(accum) + blockOffset_);
        linearGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(linear) + blockOffset_);
        gradGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(grad) + blockOffset_);
        varOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(var_out) + blockOffset_);
        // accum / linear write back in-place to their own GM.
        accumOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(accum) + blockOffset_);
        linearOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(linear) + blockOffset_);

        // Scalars: read value 0 (0-D or size-1, broadcast semantics).
        lrGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(lr));
        l1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(l1));
        l2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(l2));
        lrPowerGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(lr_power));

        // Depth-2 ping-pong payload queues: 4 inputs + 3 outputs, each ubFormer elems of U, x2 buffers.
        pipe->InitBuffer(varInQ_, DB_DEPTH, ubFormer_ * sizeof(U));
        pipe->InitBuffer(accumInQ_, DB_DEPTH, ubFormer_ * sizeof(U));
        pipe->InitBuffer(linearInQ_, DB_DEPTH, ubFormer_ * sizeof(U));
        pipe->InitBuffer(gradInQ_, DB_DEPTH, ubFormer_ * sizeof(U));
        pipe->InitBuffer(varOutQ_, DB_DEPTH, ubFormer_ * sizeof(U));
        pipe->InitBuffer(accumOutQ_, DB_DEPTH, ubFormer_ * sizeof(U));
        pipe->InitBuffer(linearOutQ_, DB_DEPTH, ubFormer_ * sizeof(U));

        // Cross-VF fp32 carriers: single-buffered (x1), produced+consumed within one tile's VF chain.
        //   powNew/pow : VF1 -> VF2   quad : VF2 -> VF3   linearNew : VF2 -> VF3 (ALL U, see header note)
        pipe->InitBuffer(powNewScratchBuf_, ubFormer_ * sizeof(float));
        pipe->InitBuffer(powScratchBuf_, ubFormer_ * sizeof(float));
        pipe->InitBuffer(quadScratchBuf_, ubFormer_ * sizeof(float));
        pipe->InitBuffer(linearNewScratchBuf_, ubFormer_ * sizeof(float));
    }

    // Read a size-1 scalar of dtype U from GM and promote to FP32.
    // bf16 must go through the ToFloat() intrinsic: the AICore scalar unit does NOT
    // support a direct bf16->float cast ("not support bf16 type cast" backend error),
    // whereas half/float promote fine via static_cast. (arch35 canonical pattern.)
    __aicore__ inline float ReadScalarF(const GlobalTensor<U>& g)
    {
        if constexpr (AscendC::IsSameType<U, bfloat16_t>::value) {
            return ToFloat(g.GetValue(0));
        } else {
            return static_cast<float>(g.GetValue(0));
        }
    }

    __aicore__ inline void Process()
    {
        // Read the 4 scalars once (promote to FP32); broadcast semantics.
        lrF_ = ReadScalarF(lrGm_);
        l1F_ = ReadScalarF(l1Gm_);
        l2F_ = ReadScalarF(l2Gm_);
        lrPowerF_ = ReadScalarF(lrPowerGm_);
        negLrPowerF_ = -lrPowerF_; // exponent (-lr_power) for Power decomposition
        twoL2F_ = 2.0f * l2F_;     // quadratic += 2*l2

        bool isTailCore = (blockIdx_ == blockNum_ - 1);
        uint32_t loopNum = isTailCore ? ubLoopOfTailBlock_ : ubLoopOfFormerBlock_;
        uint32_t tailNum = isTailCore ? ubTailOfTailBlock_ : ubTailOfFormerBlock_;

        if (loopNum == 0) {
            return; // empty / 0-element on this core
        }

        uint64_t offset = 0;
        // Full tiles.
        for (uint32_t i = 0; i + 1 < loopNum; ++i) {
            ProcessTile(offset, ubFormer_);
            offset += ubFormer_;
        }
        // Tail tile.
        ProcessTile(offset, tailNum);
    }

private:
    __aicore__ inline void ProcessTile(uint64_t offset, uint32_t curLen)
    {
        if (curLen == 0) {
            return;
        }

        // ---- CopyIn (GM -> UB) into ping-pong input buffers; EnQue produces MTE2->V event ----
        LocalTensor<U> varLocal = varInQ_.template AllocTensor<U>();
        LocalTensor<U> accumLocal = accumInQ_.template AllocTensor<U>();
        LocalTensor<U> linearLocal = linearInQ_.template AllocTensor<U>();
        LocalTensor<U> gradLocal = gradInQ_.template AllocTensor<U>();

        DataCopyExtParams cp{1, static_cast<uint32_t>(curLen * sizeof(U)), 0, 0, 0};
        DataCopyPadExtParams<U> pad{false, 0, 0, 0};
        DataCopyPad(varLocal, varGm_[offset], cp, pad);
        DataCopyPad(accumLocal, accumGm_[offset], cp, pad);
        DataCopyPad(linearLocal, linearGm_[offset], cp, pad);
        DataCopyPad(gradLocal, gradGm_[offset], cp, pad);

        varInQ_.EnQue(varLocal);
        accumInQ_.EnQue(accumLocal);
        linearInQ_.EnQue(linearLocal);
        gradInQ_.EnQue(gradLocal);

        // ---- DeQue (waits MTE2->V) ----
        LocalTensor<U> varIn = varInQ_.template DeQue<U>();
        LocalTensor<U> accumIn = accumInQ_.template DeQue<U>();
        LocalTensor<U> linearIn = linearInQ_.template DeQue<U>();
        LocalTensor<U> gradIn = gradInQ_.template DeQue<U>();

        LocalTensor<U> varOutLocal = varOutQ_.template AllocTensor<U>();
        LocalTensor<U> accumOutLocal = accumOutQ_.template AllocTensor<U>();
        LocalTensor<U> linearOutLocal = linearOutQ_.template AllocTensor<U>();
        LocalTensor<float> powNewLocal = powNewScratchBuf_.template Get<float>();
        LocalTensor<float> powLocal = powScratchBuf_.template Get<float>();
        LocalTensor<float> quadLocal = quadScratchBuf_.template Get<float>();
        LocalTensor<float> linearNewLocal = linearNewScratchBuf_.template Get<float>();

        // ---- Compute: 3-way VF split (bit-identical math to the former single VF) ----
        ComputeTile(varIn, accumIn, linearIn, gradIn, varOutLocal, accumOutLocal, linearOutLocal, powNewLocal, powLocal,
                    quadLocal, linearNewLocal, curLen);

        // free input ping-pong slots (allows next tile CopyIn to overlap)
        varInQ_.FreeTensor(varIn);
        accumInQ_.FreeTensor(accumIn);
        linearInQ_.FreeTensor(linearIn);
        gradInQ_.FreeTensor(gradIn);

        // ---- CopyOut (UB -> GM); EnQue produces V->MTE3 event, DeQue waits it ----
        varOutQ_.EnQue(varOutLocal);
        accumOutQ_.EnQue(accumOutLocal);
        linearOutQ_.EnQue(linearOutLocal);
        LocalTensor<U> varOut = varOutQ_.template DeQue<U>();
        LocalTensor<U> accumOut = accumOutQ_.template DeQue<U>();
        LocalTensor<U> linearOut = linearOutQ_.template DeQue<U>();

        // three-way in-place writeback: var(Out0)/accum(Out1)/linear(Out2).
        DataCopyExtParams cpo{1, static_cast<uint32_t>(curLen * sizeof(U)), 0, 0, 0};
        DataCopyPad(varOutGm_[offset], varOut, cpo);
        DataCopyPad(accumOutGm_[offset], accumOut, cpo);
        DataCopyPad(linearOutGm_[offset], linearOut, cpo);

        varOutQ_.FreeTensor(varOut);
        accumOutQ_.FreeTensor(accumOut);
        linearOutQ_.FreeTensor(linearOut);
    }

    __aicore__ inline void ComputeTile(const LocalTensor<U>& varLocal, const LocalTensor<U>& accumLocal,
                                       const LocalTensor<U>& linearLocal, const LocalTensor<U>& gradLocal,
                                       const LocalTensor<U>& varOutLocal, const LocalTensor<U>& accumOutLocal,
                                       const LocalTensor<U>& linearOutLocal, const LocalTensor<float>& powNewLocal,
                                       const LocalTensor<float>& powLocal, const LocalTensor<float>& quadLocal,
                                       const LocalTensor<float>& linearNewLocal, uint32_t curLen)
    {
#ifdef __CCE_AICORE__
        __local_mem__ U* varPtr = reinterpret_cast<__local_mem__ U*>(varLocal.GetPhyAddr());
        __local_mem__ U* accumPtr = reinterpret_cast<__local_mem__ U*>(accumLocal.GetPhyAddr());
        __local_mem__ U* linearPtr = reinterpret_cast<__local_mem__ U*>(linearLocal.GetPhyAddr());
        __local_mem__ U* gradPtr = reinterpret_cast<__local_mem__ U*>(gradLocal.GetPhyAddr());
        __local_mem__ U* varOutPtr = reinterpret_cast<__local_mem__ U*>(varOutLocal.GetPhyAddr());
        __local_mem__ U* accumOutPtr = reinterpret_cast<__local_mem__ U*>(accumOutLocal.GetPhyAddr());
        __local_mem__ U* linearOutPtr = reinterpret_cast<__local_mem__ U*>(linearOutLocal.GetPhyAddr());
        __local_mem__ float* powNewPtr = reinterpret_cast<__local_mem__ float*>(powNewLocal.GetPhyAddr());
        __local_mem__ float* powPtr = reinterpret_cast<__local_mem__ float*>(powLocal.GetPhyAddr());
        __local_mem__ float* quadPtr = reinterpret_cast<__local_mem__ float*>(quadLocal.GetPhyAddr());
        __local_mem__ float* linearNewPtr = reinterpret_cast<__local_mem__ float*>(linearNewLocal.GetPhyAddr());

        const float negLrPower = negLrPowerF_;
        const float lr = lrF_;
        const float l1 = l1F_;
        const float twoL2 = twoL2F_;

        uint16_t loopNum = static_cast<uint16_t>((curLen + FP32_VL - 1) / FP32_VL);

        // Three independent __simd_vf__ scopes (VF_CALL wraps each as __VEC_SCOPE__). The
        // fp32 carriers (powNew/pow VF1->VF2 ; quad/linearNew VF2->VF3) make every cross-VF
        // intermediate lossless. Compute logic is bit-identical to the former single VF.
        AscendC::VF_CALL<VF1AccumPowers<U>>(accumPtr, gradPtr, accumOutPtr, powNewPtr, powPtr, loopNum, curLen,
                                            negLrPower);
        AscendC::VF_CALL<VF2LinearQuad<U>>(varPtr, linearPtr, gradPtr, powNewPtr, powPtr, linearOutPtr, linearNewPtr,
                                           quadPtr, loopNum, curLen, lr, twoL2);
        AscendC::VF_CALL<VF3Var<U>>(linearNewPtr, quadPtr, varOutPtr, loopNum, curLen, l1);
#endif
    }

    TPipe* pipePtr_ = nullptr;
    GlobalTensor<U> varGm_;
    GlobalTensor<U> accumGm_;
    GlobalTensor<U> linearGm_;
    GlobalTensor<U> gradGm_;
    GlobalTensor<U> varOutGm_;
    GlobalTensor<U> accumOutGm_;
    GlobalTensor<U> linearOutGm_;
    GlobalTensor<U> lrGm_;
    GlobalTensor<U> l1Gm_;
    GlobalTensor<U> l2Gm_;
    GlobalTensor<U> lrPowerGm_;

    // Depth-2 ping-pong payload queues (DB).
    TQue<TPosition::VECIN, DB_DEPTH> varInQ_;
    TQue<TPosition::VECIN, DB_DEPTH> accumInQ_;
    TQue<TPosition::VECIN, DB_DEPTH> linearInQ_;
    TQue<TPosition::VECIN, DB_DEPTH> gradInQ_;
    TQue<TPosition::VECOUT, DB_DEPTH> varOutQ_;
    TQue<TPosition::VECOUT, DB_DEPTH> accumOutQ_;
    TQue<TPosition::VECOUT, DB_DEPTH> linearOutQ_;

    // Single-buffered fp32 cross-VF carriers (intra-tile).
    TBuf<TPosition::VECCALC> powNewScratchBuf_;
    TBuf<TPosition::VECCALC> powScratchBuf_;
    TBuf<TPosition::VECCALC> quadScratchBuf_;
    TBuf<TPosition::VECCALC> linearNewScratchBuf_;

    uint32_t blockIdx_ = 0;
    uint32_t blockNum_ = 0;
    uint64_t blockFormer_ = 0;
    uint64_t blockOffset_ = 0;
    uint32_t ubFormer_ = 0;
    uint32_t ubLoopOfFormerBlock_ = 0;
    uint32_t ubLoopOfTailBlock_ = 0;
    uint32_t ubTailOfFormerBlock_ = 0;
    uint32_t ubTailOfTailBlock_ = 0;

    float lrF_ = 0.0f;
    float l1F_ = 0.0f;
    float l2F_ = 0.0f;
    float lrPowerF_ = 0.0f;
    float negLrPowerF_ = 0.0f;
    float twoL2F_ = 0.0f;
};

} // namespace ApplyFtrlRegbase

#endif // APPLY_FTRL_REGBASE_H
