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
 * \file apply_power_sign_d.h
 * \brief ApplyPowerSignD kernel class definition (arch35 / DAV_3510: Ascend950PR/950DT)
 *
 * Iteration 2: Multi-dtype support (FP32 + FP16 + BF16).
 *
 * Formula:
 *   m_new = beta * m + (1 - beta) * grad
 *   sign_gm = Sign(m_new) * Sign(grad)
 *   var_new = var - lr * Exp(logbase * sign_decay * sign_gm) * grad
 *   m = m_new (in-place writeback)
 *
 * Memory Strategy:
 *   FP32 path:     5 FP32 Queues + 2 FP32 Buf + sharedTmp
 *   FP16/BF16 path: 5 T-type Queues + 5 FP32 Buf + sharedTmp
 *
 * Probe findings integrated:
 *   - Sign API: 3-param version Sign(dst, src, count) — no sharedTmp needed
 *   - Exp API: basic version Exp(dst, src, count) — no sharedTmp needed
 *   - Allocate output queue tensors early, compute directly into them
 *   - DataCopyExtParams for GM<->UB transport (uint32_t blockLen)
 */

#ifndef APPLY_POWER_SIGN_D_H
#define APPLY_POWER_SIGN_D_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "apply_power_sign_d_tiling_data.h"
#include "apply_power_sign_d_tiling_key.h"

namespace NsApplyPowerSign {

using namespace AscendC;

// Type trait: check if T is float (FP32 direct path)
template <typename T>
struct IsFloat32 { static constexpr bool value = false; };
template <>
struct IsFloat32<float> { static constexpr bool value = true; };

// Type trait: check if T is bfloat16_t (needs manual Cast on arch35)
// Note: bfloat16_t is a compiler built-in type, not in AscendC namespace
template <typename T>
struct IsBFloat16 { static constexpr bool value = false; };
template <>
struct IsBFloat16<bfloat16_t> { static constexpr bool value = true; };

template <typename T>
class ApplyPowerSign {
public:
    __aicore__ inline ApplyPowerSign() {}

    __aicore__ inline void Init(GM_ADDR var, GM_ADDR m,
                                 GM_ADDR lr, GM_ADDR logbase,
                                 GM_ADDR signDecay, GM_ADDR beta,
                                 GM_ADDR grad,
                                 GM_ADDR varOut, GM_ADDR mOut,
                                 const ApplyPowerSignTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessTile(int64_t offset, int64_t count);
    __aicore__ inline void CopyIn(int64_t offset, int64_t count);
    __aicore__ inline void Compute(int64_t count);
    __aicore__ inline void CopyOut(int64_t offset, int64_t count);

private:
    TPipe pipe;

    // VECIN Queues: 3 input tensors (stored in original dtype T)
    TQue<QuePosition::VECIN, 1> varQueue;
    TQue<QuePosition::VECIN, 1> mQueue;
    TQue<QuePosition::VECIN, 1> gradQueue;

    // VECOUT Queues: 2 output tensors (stored in original dtype T)
    TQue<QuePosition::VECOUT, 1> varOutQueue;
    TQue<QuePosition::VECOUT, 1> mOutQueue;

    // FP32 intermediate buffers
    // FP32 path (2 buffers):
    //   fp32Buf0: tmp/signM/expVal/update (reused sequentially)
    //   fp32Buf1: signG (Sign(grad) output)
    // FP16/BF16 path (5 buffers):
    //   fp32Buf0: varFp32 (cast from var input)
    //   fp32Buf1: mFp32 (cast from m, holds m_new for output)
    //   fp32Buf2: gradFp32 (cast from grad)
    //   fp32Buf3: tempBuf (reusable temp for Sign/Exp/Mul results)
    //   fp32Buf4: varOrigFp32 (saved copy of original var for Step 7)
    TBuf<QuePosition::VECCALC> fp32Buf0;
    TBuf<QuePosition::VECCALC> fp32Buf1;
    TBuf<QuePosition::VECCALC> fp32Buf2;
    TBuf<QuePosition::VECCALC> fp32Buf3;
    TBuf<QuePosition::VECCALC> fp32Buf4;
    // BF16 conversion intermediate buffer (arch35 only: manual bit manipulation)
    // Used as uint32_t intermediate during FP32→BF16 conversion
    TBuf<QuePosition::VECCALC> fp32Buf5;

    // Shared temp buffer for Sign/Exp APIs
    TBuf<QuePosition::VECCALC> sharedTmpBuf;

    // Global memory tensors
    GlobalTensor<T> varGM;
    GlobalTensor<T> mGM;
    GlobalTensor<T> gradGM;
    GlobalTensor<T> varOutGM;  // in-place with varGM
    GlobalTensor<T> mOutGM;    // in-place with mGM

    int64_t blockFormer_ = 0;
    int64_t blockNum_ = 0;
    int32_t ubFormer_ = 0;
    int64_t ubLoopOfFormerBlock_ = 0;
    int64_t ubTailOfFormerBlock_ = 0;
    int64_t ubLoopOfTailBlock_ = 0;
    int64_t ubTailOfTailBlock_ = 0;

    // Scalar values
    float lr_ = 0.0f;
    float logbase_ = 0.0f;
    float signDecay_ = 0.0f;
    float beta_ = 0.0f;
};

template <typename T>
__aicore__ inline void ApplyPowerSign<T>::Init(GM_ADDR var, GM_ADDR m,
                                                 GM_ADDR lrAddr, GM_ADDR logbaseAddr,
                                                 GM_ADDR signDecayAddr, GM_ADDR betaAddr,
                                                 GM_ADDR grad,
                                                 GM_ADDR varOut, GM_ADDR mOut,
                                                 const ApplyPowerSignTilingData* tilingData)
{
    // Cache tiling params
    blockFormer_ = tilingData->blockFormer;
    blockNum_ = tilingData->blockNum;
    ubFormer_ = tilingData->ubFormer;
    ubLoopOfFormerBlock_ = tilingData->ubLoopOfFormerBlock;
    ubTailOfFormerBlock_ = tilingData->ubTailOfFormerBlock;
    ubLoopOfTailBlock_ = tilingData->ubLoopOfTailBlock;
    ubTailOfTailBlock_ = tilingData->ubTailOfTailBlock;

    // Read scalar values from GM (rank-0 tensors with 1 element of type T)
    // GetValue works for all dtypes (float/half/bfloat16_t), returns T, cast to float
    // Note: For bfloat16_t on arch35, static_cast<float> triggers unsupported bf16 cast.
    // Use manual bit manipulation instead.
    AscendC::GlobalTensor<T> lrGM;
    AscendC::GlobalTensor<T> logbaseGM;
    AscendC::GlobalTensor<T> signDecayGM;
    AscendC::GlobalTensor<T> betaGM;
    lrGM.SetGlobalBuffer((__gm__ T*)lrAddr, 1);
    logbaseGM.SetGlobalBuffer((__gm__ T*)logbaseAddr, 1);
    signDecayGM.SetGlobalBuffer((__gm__ T*)signDecayAddr, 1);
    betaGM.SetGlobalBuffer((__gm__ T*)betaAddr, 1);

    if constexpr (IsBFloat16<T>::value) {
        // BF16→FP32 via bit manipulation (avoid compiler bf16 cast)
        // BF16 is the upper 16 bits of FP32: shift left 16 to convert
        auto bf16ToFloat = [](const T& val) -> float {
            union { T bf16; uint16_t u16; } inUnion;
            inUnion.bf16 = val;
            uint32_t fp32Bits = static_cast<uint32_t>(inUnion.u16) << 16;
            union { uint32_t u32; float f32; } outUnion;
            outUnion.u32 = fp32Bits;
            return outUnion.f32;
        };
        lr_ = bf16ToFloat(lrGM.GetValue(0));
        logbase_ = bf16ToFloat(logbaseGM.GetValue(0));
        signDecay_ = bf16ToFloat(signDecayGM.GetValue(0));
        beta_ = bf16ToFloat(betaGM.GetValue(0));
    } else {
        lr_ = static_cast<float>(lrGM.GetValue(0));
        logbase_ = static_cast<float>(logbaseGM.GetValue(0));
        signDecay_ = static_cast<float>(signDecayGM.GetValue(0));
        beta_ = static_cast<float>(betaGM.GetValue(0));
    }

    // Calculate this core's offset and length
    int64_t blockIdx = AscendC::GetBlockIdx();
    int64_t offset = blockFormer_ * blockIdx;
    int64_t remainderLength = tilingData->dim0 - offset;
    int64_t blockLength = (remainderLength > blockFormer_) ? blockFormer_ : remainderLength;

    // Set global buffers
    varGM.SetGlobalBuffer((__gm__ T*)var + offset, blockLength);
    mGM.SetGlobalBuffer((__gm__ T*)m + offset, blockLength);
    gradGM.SetGlobalBuffer((__gm__ T*)grad + offset, blockLength);
    varOutGM.SetGlobalBuffer((__gm__ T*)varOut + offset, blockLength);
    mOutGM.SetGlobalBuffer((__gm__ T*)mOut + offset, blockLength);

    // Initialize Queues (original dtype T)
    pipe.InitBuffer(varQueue, 1, ubFormer_ * sizeof(T));
    pipe.InitBuffer(mQueue, 1, ubFormer_ * sizeof(T));
    pipe.InitBuffer(gradQueue, 1, ubFormer_ * sizeof(T));
    pipe.InitBuffer(varOutQueue, 1, ubFormer_ * sizeof(T));
    pipe.InitBuffer(mOutQueue, 1, ubFormer_ * sizeof(T));

    // Initialize FP32 buffers
    // All paths need at least 2 FP32 buffers
    pipe.InitBuffer(fp32Buf0, ubFormer_ * sizeof(float));
    pipe.InitBuffer(fp32Buf1, ubFormer_ * sizeof(float));

    // FP16/BF16 path needs 3 additional FP32 buffers (total 5)
    if constexpr (!IsFloat32<T>::value) {
        pipe.InitBuffer(fp32Buf2, ubFormer_ * sizeof(float));
        pipe.InitBuffer(fp32Buf3, ubFormer_ * sizeof(float));
        pipe.InitBuffer(fp32Buf4, ubFormer_ * sizeof(float));
    }

    // BF16 path on DAV_3510 needs 1 extra buffer for manual bit-manipulation Cast
    // (FP32→BF16 conversion needs a uint32_t intermediate that can't share with tempBuf)
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if constexpr (IsBFloat16<T>::value) {
        pipe.InitBuffer(fp32Buf5, ubFormer_ * sizeof(float));
    }
#endif

    if constexpr (IsFloat32<T>::value) {
        uint32_t tmpSize = tilingData->sharedTmpSize;
        if (tmpSize > 0) {
            pipe.InitBuffer(sharedTmpBuf, tmpSize);
        }
    }
}

template <typename T>
__aicore__ inline void ApplyPowerSign<T>::Process()
{
    // Early return for empty tensor (integrated from probe_empty_tensor)
    if (blockNum_ == 0) {
        return;
    }

    int64_t blockIdx = AscendC::GetBlockIdx();
    bool isLastBlock = (blockIdx == blockNum_ - 1);

    int64_t loopNum = isLastBlock ? ubLoopOfTailBlock_ : ubLoopOfFormerBlock_;
    int64_t tailNum = isLastBlock ? ubTailOfTailBlock_ : ubTailOfFormerBlock_;

    int64_t offset = 0;
    for (int64_t i = 0; i < loopNum - 1; i++) {
        ProcessTile(offset, ubFormer_);
        offset += ubFormer_;
    }
    if (loopNum > 0) {
        ProcessTile(offset, tailNum);
    }
}

template <typename T>
__aicore__ inline void ApplyPowerSign<T>::ProcessTile(int64_t offset, int64_t count)
{
    CopyIn(offset, count);
    constexpr int64_t vecAlign = (sizeof(T) == 4) ? 8 : 16;
    int64_t alignedCount = (count + vecAlign - 1) / vecAlign * vecAlign;
    Compute(alignedCount);
    CopyOut(offset, count);
}

template <typename T>
__aicore__ inline void ApplyPowerSign<T>::CopyIn(int64_t offset, int64_t count)
{
    AscendC::LocalTensor<T> varLocal = varQueue.template AllocTensor<T>();
    AscendC::LocalTensor<T> mLocal = mQueue.template AllocTensor<T>();
    AscendC::LocalTensor<T> gradLocal = gradQueue.template AllocTensor<T>();

    // DataCopyExtParams: uint32_t blockLen supports large tiles (>65535 bytes)
    AscendC::DataCopyExtParams copyParams(1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0);
    AscendC::DataCopyPadExtParams<T> padParams(false, 0, 0, 0);

    AscendC::DataCopyPad(varLocal, varGM[offset], copyParams, padParams);
    AscendC::DataCopyPad(mLocal, mGM[offset], copyParams, padParams);
    AscendC::DataCopyPad(gradLocal, gradGM[offset], copyParams, padParams);

    varQueue.EnQue(varLocal);
    mQueue.EnQue(mLocal);
    gradQueue.EnQue(gradLocal);
}

template <typename T>
__aicore__ inline void ApplyPowerSign<T>::Compute(int64_t count)
{
    // Dequeue input tensors
    AscendC::LocalTensor<T> varLocal = varQueue.template DeQue<T>();
    AscendC::LocalTensor<T> mLocal = mQueue.template DeQue<T>();
    AscendC::LocalTensor<T> gradLocal = gradQueue.template DeQue<T>();

    // Allocate output tensors EARLY (compute directly into them)
    AscendC::LocalTensor<T> varOutLocal = varOutQueue.template AllocTensor<T>();
    AscendC::LocalTensor<T> mOutLocal = mOutQueue.template AllocTensor<T>();

    if constexpr (IsFloat32<T>::value) {
        // ============================================================
        // FP32 direct computation path
        // Buffers: fp32Buf0=tmp/reusable, fp32Buf1=signG
        // ============================================================
        AscendC::LocalTensor<uint8_t> sharedTmp = sharedTmpBuf.template AllocTensor<uint8_t>();
        AscendC::LocalTensor<float> varFp32 = varLocal;
        AscendC::LocalTensor<float> mFp32 = mLocal;
        AscendC::LocalTensor<float> gradFp32 = gradLocal;

        AscendC::LocalTensor<float> tmpBuf = fp32Buf0.template AllocTensor<float>();
        AscendC::LocalTensor<float> signGBuf = fp32Buf1.template AllocTensor<float>();

        // Step 3: m_new = beta * m + (1 - beta) * grad
        AscendC::Muls(tmpBuf, mFp32, beta_, count);
        float oneMinusBeta = 1.0f - beta_;
        AscendC::Muls(mFp32, gradFp32, oneMinusBeta, count);
        AscendC::Add(mFp32, tmpBuf, mFp32, count);

        // Save m_new to output BEFORE Sign overwrites mFp32's dependencies
        AscendC::DataCopy(mOutLocal, mFp32, count);

        // Step 4: sign_gm = Sign(m_new) * Sign(grad)
        AscendC::Sign(tmpBuf, mFp32, sharedTmp, count);       // tmpBuf = sign(m_new)
        AscendC::Sign(signGBuf, gradFp32, sharedTmp, count);  // signGBuf = sign(grad)
        AscendC::Mul(tmpBuf, tmpBuf, signGBuf, count);         // tmpBuf = sign_gm

        // Step 5: exp_val = Exp(logbase * sign_decay * sign_gm)
        float coeff = logbase_ * signDecay_;
        AscendC::Muls(tmpBuf, tmpBuf, coeff, count);           // tmpBuf *= coeff
        AscendC::Exp<float, 12, true>(signGBuf, tmpBuf, sharedTmp, count); // signGBuf = exp_val

        // Step 6: update = exp_val * grad
        AscendC::Mul(tmpBuf, signGBuf, gradFp32, count);      // tmpBuf = exp_val * grad

        // Step 7: var_new = var - lr * update (directly into varOutLocal)
        AscendC::Muls(tmpBuf, tmpBuf, lr_, count);            // tmpBuf = lr * update
        AscendC::Sub(varOutLocal, varLocal, tmpBuf, count);   // varOutLocal = var_new

    } else if constexpr (IsBFloat16<T>::value) {
        // ============================================================
        // BF16 path: Architecture-dependent Cast handling
        // DAV_3510 (arch35): Manual bit-manipulation Cast (compiler doesn't support Cast<float, bfloat16_t>)
        // DAV_2201 (arch22): Standard Cast API (Cast<float, bfloat16_t> is supported)
        // BF16→FP32: reinterpret as uint16, zero-extend to uint32, shift left 16, reinterpret as float
        // FP32→BF16: reinterpret as uint32, shift right 16, truncate to uint16, reinterpret as bfloat16
        // Buffers: fp32Buf0=varFp32, fp32Buf1=mFp32, fp32Buf2=gradFp32,
        //          fp32Buf3=tempBuf, fp32Buf4=varOrigFp32, fp32Buf5=bf16ConvBuf
        // ============================================================
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        // DAV_3510: Manual bit-manipulation Cast path
        AscendC::LocalTensor<float> varFp32 = fp32Buf0.template AllocTensor<float>();
        AscendC::LocalTensor<float> mFp32 = fp32Buf1.template AllocTensor<float>();
        AscendC::LocalTensor<float> gradFp32 = fp32Buf2.template AllocTensor<float>();
        AscendC::LocalTensor<float> tempBuf = fp32Buf3.template AllocTensor<float>();
        AscendC::LocalTensor<float> varOrigFp32 = fp32Buf4.template AllocTensor<float>();
        AscendC::LocalTensor<uint32_t> bf16ConvU32 = fp32Buf5.template AllocTensor<uint32_t>();

        // Step 2: BF16 → FP32 via manual bit manipulation
        // tempBuf (uint32_t view) is free at this point — use as intermediate
        {
            AscendC::LocalTensor<uint32_t> tmpU32 = tempBuf.template ReinterpretCast<uint32_t>();
            // var: bf16 → u16 → u32 → shift left 16 → float
            AscendC::Cast<uint32_t, uint16_t>(tmpU32,
                varLocal.template ReinterpretCast<uint16_t>(),
                AscendC::RoundMode::CAST_NONE, count);
            AscendC::ShiftLeft<uint32_t>(varFp32.template ReinterpretCast<uint32_t>(),
                tmpU32, static_cast<uint32_t>(16), count);
            // m: bf16 → u16 → u32 → shift left 16 → float
            AscendC::Cast<uint32_t, uint16_t>(tmpU32,
                mLocal.template ReinterpretCast<uint16_t>(),
                AscendC::RoundMode::CAST_NONE, count);
            AscendC::ShiftLeft<uint32_t>(mFp32.template ReinterpretCast<uint32_t>(),
                tmpU32, static_cast<uint32_t>(16), count);
            // grad: bf16 → u16 → u32 → shift left 16 → float
            AscendC::Cast<uint32_t, uint16_t>(tmpU32,
                gradLocal.template ReinterpretCast<uint16_t>(),
                AscendC::RoundMode::CAST_NONE, count);
            AscendC::ShiftLeft<uint32_t>(gradFp32.template ReinterpretCast<uint32_t>(),
                tmpU32, static_cast<uint32_t>(16), count);
        }

        // Save original var for Step 7 (varFp32 will be overwritten by Sign)
        AscendC::DataCopy(varOrigFp32, varFp32, count);

        // Step 3: m_new = beta * m + (1 - beta) * grad
        AscendC::Muls(tempBuf, mFp32, beta_, count);          // tempBuf = beta * m
        float oneMinusBeta = 1.0f - beta_;
        AscendC::Muls(mFp32, gradFp32, oneMinusBeta, count);  // mFp32 = (1-beta) * grad
        AscendC::Add(mFp32, tempBuf, mFp32, count);           // mFp32 = m_new

        // Step 4: sign_gm = Sign(m_new) * Sign(grad)
        AscendC::Sign(tempBuf, mFp32, count);                  // tempBuf = sign(m_new)
        AscendC::Sign(varFp32, gradFp32, count);               // varFp32 = sign(grad) (reuse varFp32)
        AscendC::Mul(tempBuf, tempBuf, varFp32, count);        // tempBuf = sign_gm

        // Step 5: exp_val = Exp(logbase * sign_decay * sign_gm)
        float coeff = logbase_ * signDecay_;
        AscendC::Muls(tempBuf, tempBuf, coeff, count);         // tempBuf *= coeff
        AscendC::Exp(varFp32, tempBuf, static_cast<int32_t>(count)); // varFp32 = exp_val

        // Step 6: update = exp_val * grad
        AscendC::Mul(tempBuf, varFp32, gradFp32, count);      // tempBuf = exp_val * grad

        // Step 7: var_new = var_orig - lr * update
        AscendC::Muls(tempBuf, tempBuf, lr_, count);           // tempBuf = lr * update
        AscendC::Sub(varFp32, varOrigFp32, tempBuf, count);   // varFp32 = var_new

        // Step 8: FP32 → BF16 with round-to-nearest rounding
        // Add rounding bias 0x7FFF before truncation to implement round-to-nearest.
        // For exact round-to-nearest-even (IEEE 754), the bias would be 0x7FFF + ((fp32>>16)&1),
        // but the And API does not support 32-bit types on this architecture.
        // The fixed 0x7FFF bias provides round-half-up, which differs from round-to-nearest-even
        // only at exact halfway cases (statistically negligible for DL workloads).
        // Max error: 1/2 BF16 ULP in both modes.

        // var_new → bf16: add rounding bias then truncate
        AscendC::Adds<int32_t>(bf16ConvU32.template ReinterpretCast<int32_t>(),
            varFp32.template ReinterpretCast<uint32_t>().template ReinterpretCast<int32_t>(),
            static_cast<int32_t>(0x7FFF), count);
        AscendC::ShiftRight<uint32_t>(bf16ConvU32, bf16ConvU32,
            static_cast<uint32_t>(16), count);
        AscendC::Cast<uint16_t, uint32_t>(
            varOutLocal.template ReinterpretCast<uint16_t>(),
            bf16ConvU32, AscendC::RoundMode::CAST_NONE, count);

        // m_new → bf16: add rounding bias then truncate (tempBuf is free now)
        {
            AscendC::LocalTensor<uint32_t> tmpU32 = tempBuf.template ReinterpretCast<uint32_t>();
            AscendC::Adds<int32_t>(tmpU32.template ReinterpretCast<int32_t>(),
                mFp32.template ReinterpretCast<uint32_t>().template ReinterpretCast<int32_t>(),
                static_cast<int32_t>(0x7FFF), count);
            AscendC::ShiftRight<uint32_t>(tmpU32, tmpU32,
                static_cast<uint32_t>(16), count);
            AscendC::Cast<uint16_t, uint32_t>(
                mOutLocal.template ReinterpretCast<uint16_t>(),
                tmpU32, AscendC::RoundMode::CAST_NONE, count);
        }

#else
        // DAV_2201 (or other architectures): Standard Cast API supports BF16
        // Buffers: fp32Buf0=varFp32, fp32Buf1=mFp32, fp32Buf2=gradFp32,
        //          fp32Buf3=tempBuf, fp32Buf4=varOrigFp32
        AscendC::LocalTensor<float> varFp32 = fp32Buf0.template AllocTensor<float>();
        AscendC::LocalTensor<float> mFp32 = fp32Buf1.template AllocTensor<float>();
        AscendC::LocalTensor<float> gradFp32 = fp32Buf2.template AllocTensor<float>();
        AscendC::LocalTensor<float> tempBuf = fp32Buf3.template AllocTensor<float>();
        AscendC::LocalTensor<float> varOrigFp32 = fp32Buf4.template AllocTensor<float>();

        // Step 2: Cast inputs to FP32 (Cast<float, bfloat16_t> supported on DAV_2201)
        AscendC::Cast<float, T>(varFp32, varLocal, AscendC::RoundMode::CAST_NONE, count);
        AscendC::Cast<float, T>(mFp32, mLocal, AscendC::RoundMode::CAST_NONE, count);
        AscendC::Cast<float, T>(gradFp32, gradLocal, AscendC::RoundMode::CAST_NONE, count);

        // Save original var for Step 7
        AscendC::DataCopy(varOrigFp32, varFp32, count);

        // Step 3: m_new = beta * m + (1 - beta) * grad
        AscendC::Muls(tempBuf, mFp32, beta_, count);
        float oneMinusBeta = 1.0f - beta_;
        AscendC::Muls(mFp32, gradFp32, oneMinusBeta, count);
        AscendC::Add(mFp32, tempBuf, mFp32, count);

        // Step 4: sign_gm = Sign(m_new) * Sign(grad)
        AscendC::Sign(tempBuf, mFp32, count);
        AscendC::Sign(varFp32, gradFp32, count);
        AscendC::Mul(tempBuf, tempBuf, varFp32, count);

        // Step 5: exp_val = Exp(logbase * sign_decay * sign_gm)
        float coeff = logbase_ * signDecay_;
        AscendC::Muls(tempBuf, tempBuf, coeff, count);
        AscendC::Exp(varFp32, tempBuf, static_cast<int32_t>(count));

        // Step 6: update = exp_val * grad
        AscendC::Mul(tempBuf, varFp32, gradFp32, count);

        // Step 7: var_new = var_orig - lr * update
        AscendC::Muls(tempBuf, tempBuf, lr_, count);
        AscendC::Sub(varFp32, varOrigFp32, tempBuf, count);

        // Step 8: Cast results back to BF16 (Cast<bfloat16_t, float> supported on DAV_2201)
        AscendC::Cast<T, float>(varOutLocal, varFp32, AscendC::RoundMode::CAST_ROUND, count);
        AscendC::Cast<T, float>(mOutLocal, mFp32, AscendC::RoundMode::CAST_ROUND, count);
#endif // __NPU_ARCH__ == 3510

    } else {
        // ============================================================
        // FP16 path: Standard Cast → FP32 → Compute → Cast back
        // (FP16 Cast is supported on all architectures)
        // Buffers: fp32Buf0=varFp32, fp32Buf1=mFp32, fp32Buf2=gradFp32,
        //          fp32Buf3=tempBuf, fp32Buf4=varOrigFp32
        // ============================================================
        AscendC::LocalTensor<float> varFp32 = fp32Buf0.template AllocTensor<float>();
        AscendC::LocalTensor<float> mFp32 = fp32Buf1.template AllocTensor<float>();
        AscendC::LocalTensor<float> gradFp32 = fp32Buf2.template AllocTensor<float>();
        AscendC::LocalTensor<float> tempBuf = fp32Buf3.template AllocTensor<float>();
        AscendC::LocalTensor<float> varOrigFp32 = fp32Buf4.template AllocTensor<float>();

        // Step 2: Cast inputs to FP32
        AscendC::Cast<float, T>(varFp32, varLocal, AscendC::RoundMode::CAST_NONE, count);
        AscendC::Cast<float, T>(mFp32, mLocal, AscendC::RoundMode::CAST_NONE, count);
        AscendC::Cast<float, T>(gradFp32, gradLocal, AscendC::RoundMode::CAST_NONE, count);

        // Save original var for Step 7 (varFp32 will be overwritten by Sign)
        AscendC::DataCopy(varOrigFp32, varFp32, count);

        // Step 3: m_new = beta * m + (1 - beta) * grad
        AscendC::Muls(tempBuf, mFp32, beta_, count);          // tempBuf = beta * m
        float oneMinusBeta = 1.0f - beta_;
        AscendC::Muls(mFp32, gradFp32, oneMinusBeta, count);  // mFp32 = (1-beta) * grad
        AscendC::Add(mFp32, tempBuf, mFp32, count);           // mFp32 = m_new

        // Step 4: sign_gm = Sign(m_new) * Sign(grad)
        AscendC::Sign(tempBuf, mFp32, count);                  // tempBuf = sign(m_new)
        AscendC::Sign(varFp32, gradFp32, count);               // varFp32 = sign(grad) (reuse varFp32)
        AscendC::Mul(tempBuf, tempBuf, varFp32, count);        // tempBuf = sign_gm

        // Step 5: exp_val = Exp(logbase * sign_decay * sign_gm)
        float coeff = logbase_ * signDecay_;
        AscendC::Muls(tempBuf, tempBuf, coeff, count);         // tempBuf *= coeff
        AscendC::Exp(varFp32, tempBuf, static_cast<int32_t>(count)); // varFp32 = exp_val

        // Step 6: update = exp_val * grad
        AscendC::Mul(tempBuf, varFp32, gradFp32, count);      // tempBuf = exp_val * grad

        // Step 7: var_new = var_orig - lr * update
        AscendC::Muls(tempBuf, tempBuf, lr_, count);           // tempBuf = lr * update
        AscendC::Sub(varFp32, varOrigFp32, tempBuf, count);   // varFp32 = var_new

        // Step 8: Cast results back to original dtype (with rounding)
        AscendC::Cast<T, float>(varOutLocal, varFp32, AscendC::RoundMode::CAST_ROUND, count);
        AscendC::Cast<T, float>(mOutLocal, mFp32, AscendC::RoundMode::CAST_ROUND, count);
    }

    // Enqueue outputs
    varOutQueue.template EnQue<T>(varOutLocal);
    mOutQueue.template EnQue<T>(mOutLocal);

    // Free inputs
    varQueue.FreeTensor(varLocal);
    mQueue.FreeTensor(mLocal);
    gradQueue.FreeTensor(gradLocal);
}

template <typename T>
__aicore__ inline void ApplyPowerSign<T>::CopyOut(int64_t offset, int64_t count)
{
    AscendC::LocalTensor<T> varOutLocal = varOutQueue.template DeQue<T>();
    AscendC::LocalTensor<T> mOutLocal = mOutQueue.template DeQue<T>();

    AscendC::DataCopyExtParams copyParams(1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0);

    AscendC::DataCopyPad(varOutGM[offset], varOutLocal, copyParams);
    AscendC::DataCopyPad(mOutGM[offset], mOutLocal, copyParams);

    varOutQueue.FreeTensor(varOutLocal);
    mOutQueue.FreeTensor(mOutLocal);
}

} // namespace NsApplyPowerSign

#endif // APPLY_POWER_SIGN_D_H
