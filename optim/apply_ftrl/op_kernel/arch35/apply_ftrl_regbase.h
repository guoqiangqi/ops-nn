/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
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
 * Power (accum^(-lr_power)) is computed via the AscendC high-level API
 *   AscendC::Power<float, false, DOUBLE_FLOAT_TECH>(dst, src, negLrPower, calCount)
 * which internally handles all special cases (ProcessSpecialCaseForPowF) and uses
 * double-float arithmetic for improved precision. The manual Exp/Ln decomposition and
 * FixPowSpecialCases correction from the previous version are removed entirely.
 *
 * ============================================================================
 * COMPUTATION STRUCTURE (follows original DAG order, power extracted as independent stage):
 *
 *   VF1AccumNew  : accum_new = accum + grad*grad  -> accumOut + fp32 carriers (accumNew, accum)
 *   Power stage  : accNewPow = accum_new^(-lr_power) ; accPow = accum^(-lr_power)
 *                  via AscendC::Power (independent high-level API, NOT inside a __simd_vf__)
 *   VF2LinearQuad: linear_new + quadratic         -> linearOut + fp32 carriers (linearNew, quad)
 *   VF3Var       : sign(linear_new) + var branch   -> varOut
 *
 * The Power computation is an INDEPENDENT stage between VF1 and VF2 (the user requirement
 * "power计算使用AscendC的高阶api，独立一个VF"). It operates on LocalTensor<float> (UB tiles)
 * and internally manages its own __simd_vf__ scope and special-case correction, so it cannot
 * be nested inside a RegTensor __simd_vf__ block. PipeBarrier<PIPE_V> isolates it from the
 * surrounding RegTensor VF scopes.
 *
 * ============================================================================
 * PERFORMANCE STRUCTURE:
 *
 *   (1) Double-buffer (depth-2 ping-pong). The 4 input + 3 output UB payload tiles
 *       are depth-2 TQue (VECIN / VECOUT). tile N+1 CopyIn overlaps tile N compute + CopyOut.
 *
 *   (2) 3-way RegTensor VF split + 1 independent Power stage. The RegTensor computation is
 *       split into three __simd_vf__ scopes (VF1/VF2/VF3) to reduce peak live registers.
 *       Power is a separate high-level API call between VF1 and VF2.
 *
 * ============================================================================
 * CROSS-STAGE DATA: fp32 single-buffer carriers
 *
 *   RegTensors do NOT survive a __simd_vf__ boundary, and the high-level Power API operates
 *   on LocalTensor (UB), not RegTensor. Every cross-stage intermediate spills to a dedicated
 *   single-buffered fp32 UB tile (TBuf<VECCALC>, x1):
 *
 *     Carrier         Produced by    Consumed by    Content
 *     --------------- -------------- -------------- --------------------------------
 *     accumNewBuf     VF1            Power stage    accum_new (fp32, Power base)
 *     accumBuf        VF1            Power stage    accum      (fp32, Power base)
 *     powNewBuf       Power stage    VF2            accum_new^(-lr_power)
 *     powBuf          Power stage    VF2            accum^(-lr_power)
 *     quadBuf         VF2            VF3            quadratic
 *     linearNewBuf    VF2            VF3            linear_new (ALL U, see note below)
 *
 *   linear_new ALWAYS crosses through its own fp32 carrier (even for fp32 U) because
 *   linearOut is a depth-2 VECOUT ping-pong slot; re-reading fp32 back out of it across
 *   the VF2->VF3 boundary is unreliable.
 *
 * UB budget (arch35 = 248 KB). DB doubles the 7 payload tiles; the 7 fp32 carriers are
 * single-buffered (x1). Per element: 7 * dsize * 2 + 7 * 4B.
 *   fp32 : 7*4*2 + 28 = 84 B/elem
 *   fp16 : 7*2*2 + 28 = 56 B/elem
 *   bf16 : 7*2*2 + 28 = 56 B/elem
 *
 * Host tiling is self-written (ApplyFtrlOpTiling::ApplyFtrlEleTiling, no atvoss dependency).
 */

#ifndef APPLY_FTRL_REGBASE_H
#define APPLY_FTRL_REGBASE_H

#include "kernel_operator.h"
#include "adv_api/math/power.h"
#include "apply_ftrl_tiling_data.h"

namespace ApplyFtrlRegbase {
using namespace AscendC;

constexpr uint32_t FP32_VL = AscendC::GetVecLen() / sizeof(float);
constexpr uint32_t IN_TENSOR_NUM = 4;
constexpr uint32_t OUT_TENSOR_NUM = 3;
constexpr int32_t DB_DEPTH = 2;

// Power config: DOUBLE_FLOAT_TECH matches the original DAG's Vec::Power config for precision.
static constexpr AscendC::PowerConfig kDoubleFloatPowerConfig = {AscendC::PowerAlgo::DOUBLE_FLOAT_TECH};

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
// VF1: accum_new = accum + grad*grad  (Step 1 of FTRL update).
//   Stores accum_out (U, in-place writeback) + two fp32 carriers for the Power stage:
//     accumNewBuf = accum_new (fp32, Power base)
//     accumBuf    = accum     (fp32, Power base, the original value before update)
//   NO power computation here — power is the independent AscendC::Power stage after VF1.
// ---------------------------------------------------------------------------
template <typename U>
__simd_vf__ inline void VF1AccumNew(__local_mem__ U* accumPtr, __local_mem__ U* gradPtr, __local_mem__ U* accumOutPtr,
                                    __local_mem__ float* accumNewScratch, __local_mem__ float* accumScratch,
                                    uint16_t loopNum, uint32_t curLen)
{
    AscendC::MicroAPI::RegTensor<float> vAccum;
    AscendC::MicroAPI::RegTensor<float> vGrad;
    AscendC::MicroAPI::RegTensor<float> vTmp;
    AscendC::MicroAPI::RegTensor<float> vAccumNew;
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

        // accum_out = accum_new (in-place writeback, cast to U)
        StoreFp32ToTile<U>(accumOutPtr, vAccumNew, regOff, pMask);
        // fp32 carriers for the Power stage
        StoreFp32Scratch(accumNewScratch, vAccumNew, regOff, pMask);
        StoreFp32Scratch(accumScratch, vAccum, regOff, pMask);
    }
}

// ---------------------------------------------------------------------------
// VF2: linear_new + quadratic (Step 2 + Step 3).
//   linear = linear + grad - (accum_new_pow - accum_pow)/lr * var
//   quadratic = accum_new_pow / lr + 2*l2
//   Reads powNew/pow from the Power stage's fp32 carriers.
//   linear_new -> linearOut (U, in-place writeback) AND fp32 carrier (ALL U) ;
//   quadratic  -> fp32 scratch for VF3.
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
    AscendC::MicroAPI::RegTensor<float> vLr;
    AscendC::MicroAPI::MaskReg pMask;

    AscendC::MicroAPI::Duplicate(vLr, lr);

    uint32_t remain = curLen;
    for (uint16_t i = 0; i < loopNum; ++i) {
        pMask = AscendC::MicroAPI::UpdateMask<float>(remain);
        uint32_t regOff = i * FP32_VL;

        LoadTileToFp32<U>(vVar, varPtr, regOff, pMask);
        LoadTileToFp32<U>(vLinear, linearPtr, regOff, pMask);
        LoadTileToFp32<U>(vGrad, gradPtr, regOff, pMask);
        LoadFp32Scratch(vAccumNewPow, powNewScratch, regOff);
        LoadFp32Scratch(vAccumPow, powScratch, regOff);

        // Step 2: dlv = (pow_new - pow_old) * var / lr  [DAG order: Mul(dpow, var) then Div(, lr)]
        AscendC::MicroAPI::Sub(vTmp, vAccumNewPow, vAccumPow, pMask); // dpow
        AscendC::MicroAPI::Mul(vTmp, vTmp, vVar, pMask);              // dpow * var
        AscendC::MicroAPI::Div(vTmp, vTmp, vLr, pMask);               // / lr = dlv
        AscendC::MicroAPI::Sub(vTmp2, vGrad, vTmp, pMask);            // grad - dlv
        AscendC::MicroAPI::Add(vLinearNew, vLinear, vTmp2, pMask);    // linear + (grad - dlv)

        // Step 3: quadratic = pow_new / lr + 2*l2  [DAG uses Div, not Muls(1/lr)]
        AscendC::MicroAPI::Div(vTmp, vAccumNewPow, vLr, pMask);
        AscendC::MicroAPI::Adds(vQuadratic, vTmp, twoL2, pMask);

        StoreFp32ToTile<U>(linearOutPtr, vLinearNew, regOff, pMask);
        StoreFp32Scratch(linearNewScratch, vLinearNew, regOff, pMask);
        StoreFp32Scratch(quadScratch, vQuadratic, regOff, pMask);
    }
}

// ---------------------------------------------------------------------------
// VF3: sign(linear_new) + var branch (sign block + Step 4).
//   sign(linear_new) via double compare (sign(0)=0):
//     pGT=(ln>0)?1:0 ; pLT=(ln<0)?1:0 ; sign = pGT - pLT
//   var = |linear_new| > l1 ? (sign*l1 - linear_new)/quadratic : 0   (strict GT)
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

        LoadFp32Scratch(vLinearNew, linearNewScratch, regOff);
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

        blockOffset_ = blockFormer_ * static_cast<uint64_t>(blockIdx_);

        varGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(var) + blockOffset_);
        accumGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(accum) + blockOffset_);
        linearGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(linear) + blockOffset_);
        gradGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(grad) + blockOffset_);
        varOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(var_out) + blockOffset_);
        accumOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(accum) + blockOffset_);
        linearOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(linear) + blockOffset_);

        lrGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(lr));
        l1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(l1));
        l2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(l2));
        lrPowerGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(lr_power));

        // Depth-2 ping-pong payload queues: 4 inputs + 3 outputs.
        pipe->InitBuffer(varInQ_, DB_DEPTH, ubFormer_ * sizeof(U));
        pipe->InitBuffer(accumInQ_, DB_DEPTH, ubFormer_ * sizeof(U));
        pipe->InitBuffer(linearInQ_, DB_DEPTH, ubFormer_ * sizeof(U));
        pipe->InitBuffer(gradInQ_, DB_DEPTH, ubFormer_ * sizeof(U));
        pipe->InitBuffer(varOutQ_, DB_DEPTH, ubFormer_ * sizeof(U));
        pipe->InitBuffer(accumOutQ_, DB_DEPTH, ubFormer_ * sizeof(U));
        pipe->InitBuffer(linearOutQ_, DB_DEPTH, ubFormer_ * sizeof(U));

        // Cross-stage fp32 carriers: single-buffered (x1).
        //   accumNew/accum : VF1 -> Power stage (Power base)
        //   powNew/pow     : Power stage -> VF2 (Power result)
        //   quad/linearNew : VF2 -> VF3
        //   negLrPow       : broadcast negLrPower for tensor-tensor Power (matches DAG)
        pipe->InitBuffer(accumNewBuf_, ubFormer_ * sizeof(float));
        pipe->InitBuffer(accumBuf_, ubFormer_ * sizeof(float));
        pipe->InitBuffer(powNewBuf_, ubFormer_ * sizeof(float));
        pipe->InitBuffer(powBuf_, ubFormer_ * sizeof(float));
        pipe->InitBuffer(quadBuf_, ubFormer_ * sizeof(float));
        pipe->InitBuffer(linearNewBuf_, ubFormer_ * sizeof(float));
        pipe->InitBuffer(negLrPowBuf_, ubFormer_ * sizeof(float));
    }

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
        lrF_ = ReadScalarF(lrGm_);
        l1F_ = ReadScalarF(l1Gm_);
        l2F_ = ReadScalarF(l2Gm_);
        lrPowerF_ = ReadScalarF(lrPowerGm_);
        negLrPowerF_ = -lrPowerF_;
        twoL2F_ = 2.0f * l2F_;

        bool isTailCore = (blockIdx_ == blockNum_ - 1);
        uint32_t loopNum = isTailCore ? ubLoopOfTailBlock_ : ubLoopOfFormerBlock_;
        uint32_t tailNum = isTailCore ? ubTailOfTailBlock_ : ubTailOfFormerBlock_;

        if (loopNum == 0) {
            return;
        }

        uint64_t offset = 0;
        for (uint32_t i = 0; i + 1 < loopNum; ++i) {
            ProcessTile(offset, ubFormer_);
            offset += ubFormer_;
        }
        ProcessTile(offset, tailNum);
    }

private:
    __aicore__ inline void ProcessTile(uint64_t offset, uint32_t curLen)
    {
        if (curLen == 0) {
            return;
        }

        // ---- CopyIn (GM -> UB) ----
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

        // ---- DeQue ----
        LocalTensor<U> varIn = varInQ_.template DeQue<U>();
        LocalTensor<U> accumIn = accumInQ_.template DeQue<U>();
        LocalTensor<U> linearIn = linearInQ_.template DeQue<U>();
        LocalTensor<U> gradIn = gradInQ_.template DeQue<U>();

        LocalTensor<U> varOutLocal = varOutQ_.template AllocTensor<U>();
        LocalTensor<U> accumOutLocal = accumOutQ_.template AllocTensor<U>();
        LocalTensor<U> linearOutLocal = linearOutQ_.template AllocTensor<U>();
        LocalTensor<float> accumNewLocal = accumNewBuf_.template Get<float>();
        LocalTensor<float> accumFp32Local = accumBuf_.template Get<float>();
        LocalTensor<float> powNewLocal = powNewBuf_.template Get<float>();
        LocalTensor<float> powLocal = powBuf_.template Get<float>();
        LocalTensor<float> quadLocal = quadBuf_.template Get<float>();
        LocalTensor<float> linearNewLocal = linearNewBuf_.template Get<float>();

        // ---- Compute: VF1 -> Power stage -> VF2 -> VF3 ----
        ComputeTile(varIn, accumIn, linearIn, gradIn, varOutLocal, accumOutLocal, linearOutLocal, accumNewLocal,
                    accumFp32Local, powNewLocal, powLocal, quadLocal, linearNewLocal, curLen);

        // free input ping-pong slots
        varInQ_.FreeTensor(varIn);
        accumInQ_.FreeTensor(accumIn);
        linearInQ_.FreeTensor(linearIn);
        gradInQ_.FreeTensor(gradIn);

        // ---- CopyOut (UB -> GM) ----
        varOutQ_.EnQue(varOutLocal);
        accumOutQ_.EnQue(accumOutLocal);
        linearOutQ_.EnQue(linearOutLocal);
        LocalTensor<U> varOut = varOutQ_.template DeQue<U>();
        LocalTensor<U> accumOut = accumOutQ_.template DeQue<U>();
        LocalTensor<U> linearOut = linearOutQ_.template DeQue<U>();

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
                                       const LocalTensor<U>& linearOutLocal, const LocalTensor<float>& accumNewLocal,
                                       const LocalTensor<float>& accumFp32Local, const LocalTensor<float>& powNewLocal,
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
        __local_mem__ float* accumNewPtr = reinterpret_cast<__local_mem__ float*>(accumNewLocal.GetPhyAddr());
        __local_mem__ float* accumFp32Ptr = reinterpret_cast<__local_mem__ float*>(accumFp32Local.GetPhyAddr());
        __local_mem__ float* powNewPtr = reinterpret_cast<__local_mem__ float*>(powNewLocal.GetPhyAddr());
        __local_mem__ float* powPtr = reinterpret_cast<__local_mem__ float*>(powLocal.GetPhyAddr());
        __local_mem__ float* quadPtr = reinterpret_cast<__local_mem__ float*>(quadLocal.GetPhyAddr());
        __local_mem__ float* linearNewPtr = reinterpret_cast<__local_mem__ float*>(linearNewLocal.GetPhyAddr());

        const float lr = lrF_;
        const float l1 = l1F_;
        const float twoL2 = twoL2F_;
        const float negLrPower = negLrPowerF_;

        uint16_t loopNum = static_cast<uint16_t>((curLen + FP32_VL - 1) / FP32_VL);

        // ---- VF1: accum_new = accum + grad*grad -> accumOut + fp32 carriers ----
        AscendC::VF_CALL<VF1AccumNew<U>>(accumPtr, gradPtr, accumOutPtr, accumNewPtr, accumFp32Ptr, loopNum, curLen);

        // ---- Power stage (independent): AscendC::Power high-level API ----
        //   Uses tensor-tensor Power overload to match DAG's Vec::Power<T> which passes
        //   negLrPower as a full tensor (Vec::Muls result). The tensor-scalar overload uses
        //   a different internal algorithm and produces slightly different fp32 results.
        AscendC::PipeBarrier<PIPE_V>();
        LocalTensor<float> negLrPowLocal = negLrPowBuf_.template Get<float>();
        AscendC::Duplicate(negLrPowLocal, negLrPower, static_cast<int32_t>(curLen));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Power<float, false, kDoubleFloatPowerConfig>(powNewLocal, accumNewLocal, negLrPowLocal, curLen);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Power<float, false, kDoubleFloatPowerConfig>(powLocal, accumFp32Local, negLrPowLocal, curLen);
        AscendC::PipeBarrier<PIPE_V>();

        // ---- VF2: linear_new + quadratic -> linearOut + fp32 carriers ----
        AscendC::VF_CALL<VF2LinearQuad<U>>(varPtr, linearPtr, gradPtr, powNewPtr, powPtr, linearOutPtr, linearNewPtr,
                                           quadPtr, loopNum, curLen, lr, twoL2);

        // ---- VF3: sign + var branch -> varOut ----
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

    TQue<TPosition::VECIN, DB_DEPTH> varInQ_;
    TQue<TPosition::VECIN, DB_DEPTH> accumInQ_;
    TQue<TPosition::VECIN, DB_DEPTH> linearInQ_;
    TQue<TPosition::VECIN, DB_DEPTH> gradInQ_;
    TQue<TPosition::VECOUT, DB_DEPTH> varOutQ_;
    TQue<TPosition::VECOUT, DB_DEPTH> accumOutQ_;
    TQue<TPosition::VECOUT, DB_DEPTH> linearOutQ_;

    // Cross-stage fp32 carriers (single-buffered).
    TBuf<TPosition::VECCALC> accumNewBuf_;
    TBuf<TPosition::VECCALC> accumBuf_;
    TBuf<TPosition::VECCALC> powNewBuf_;
    TBuf<TPosition::VECCALC> powBuf_;
    TBuf<TPosition::VECCALC> quadBuf_;
    TBuf<TPosition::VECCALC> linearNewBuf_;
    TBuf<TPosition::VECCALC> negLrPowBuf_;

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
