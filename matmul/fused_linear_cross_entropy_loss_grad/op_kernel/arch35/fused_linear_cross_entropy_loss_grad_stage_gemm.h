/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_linear_cross_entropy_loss_grad_stage_gemm.h
 * \brief GEMM stage: fwdGemm (memSave prologue) plus the dual backward GEMMs,
 *        dgrad = U * weight (K=V) and wgrad = U^T * input (K=BT).
 *
 * KFC client-server model: on the vec partition AscendC::Matmul aliases
 * MatmulClient (AIV drives the GEMM via the paired AIC), while REGIST_MATMUL_OBJ
 * starts the KfcServer loop on AIC. IterateAll(sync=true) returns only after
 * the C face is written back to GM. Determinism: split over M/N only (K never
 * split across cores), enAtomic=0, FP32 L0C accumulation with a single
 * rounding on output; U^T is expressed via SetTensorA(isTransposeA=true).
 */

#ifndef FUSED_LINEAR_CROSS_ENTROPY_LOSS_GRAD_STAGE_GEMM_H
#define FUSED_LINEAR_CROSS_ENTROPY_LOSS_GRAD_STAGE_GEMM_H

#include "kernel_operator.h"
#include "fused_linear_cross_entropy_loss_grad_tiling_data.h"
#include "adv_api/matmul/matmul_intf.h"

using namespace AscendC;

namespace NsFusedLinearCrossEntropyLossGrad {

template <typename TIn>
class FlcegGemmStage {
public:
    __aicore__ inline FlcegGemmStage() {}
    // Bind GM tensors only (Matmul objects are Init'd by REGIST_MATMUL_OBJ, no mm.Init here)
    __aicore__ inline void Init(const FusedLinearCrossEntropyLossGradTilingData *__restrict tilingData,
        GM_ADDR userWorkspace, GM_ADDR input, GM_ADDR weight, GM_ADDR inputGradOut, GM_ADDR weightGradOut);
    // Stage 1 (memSave): AIV client drives the fwd GEMM blocks of both stripes in a wave
    __aicore__ inline void ProcessFwdWave(uint32_t wave);
    // End the fwd Matmul object (per-object, does not stop KfcServer)
    __aicore__ inline void EndFwd();
    __aicore__ inline void ProcessDualGemm();

    // Matmul objects (public: REGIST_MATMUL_OBJ takes their addresses)
    // dgrad: M=BT, N=H, K=V; A=U (transA=false), B=weight
    using UTypeDgrad = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, TIn, false>;
    using WeightType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, TIn, false>;
    // wgrad: M=V, N=H, K=BT; A=U^T (transA=true), B=input
    using UTypeWgrad = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, TIn, true>;
    using InputType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, TIn, false>;
    using OutType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, TIn>;
    using BiasType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, TIn>;
    // fwd (memSave prologue): M=stripeRows, N=V, K=H; A=input, B=weight (transB=true), C=FP32 logits
    using FwdWeightType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, TIn, true>;
    using LogitsType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float>;

    Matmul<UTypeDgrad, WeightType, OutType, BiasType> dgradMm_;
    Matmul<UTypeWgrad, InputType, OutType, BiasType> wgradMm_;
    Matmul<InputType, FwdWeightType, LogitsType, BiasType> fwdMm_;

private:
    const FusedLinearCrossEntropyLossGradTilingData *__restrict tilingData_ = nullptr;
    GlobalTensor<TIn> uGm_;          // GM workspace U [BT, V]
    GlobalTensor<TIn> inputGm_;      // [BT, H]
    GlobalTensor<TIn> weightGm_;     // [V, H]
    GlobalTensor<TIn> dgradGm_;      // inputGradOut [BT, H]
    GlobalTensor<TIn> wgradGm_;      // weightGradOut [V, H]
    GlobalTensor<float> logitsGm_;   // memSave: logits double-buffer slots after U in workspace (2 x [R,V] FP32)

    uint32_t blockIdx_ = 0;      // AIV global core id (MIX: block_idx * ration + sub_idx)
    uint32_t blockDim_ = 0;
    uint32_t aivStride_ = 1;     // Total AIV count (blockDim * GetTaskRation()); task rotation stride
    uint32_t bt_ = 0;
    uint32_t v_ = 0;
    uint32_t h_ = 0;
    uint32_t stripeRows_ = 0;
    uint32_t stripeCnt_ = 0;
    uint32_t fwdMIdxCnt_ = 0;
    uint32_t fwdNIdxCnt_ = 0;
    uint32_t dgradBlockCnt_ = 0;
    uint32_t wgradBlockCnt_ = 0;
};

template <typename TIn>
__aicore__ inline void FlcegGemmStage<TIn>::Init(const FusedLinearCrossEntropyLossGradTilingData *__restrict tilingData,
    GM_ADDR userWorkspace, GM_ADDR input, GM_ADDR weight, GM_ADDR inputGradOut, GM_ADDR weightGradOut)
{
    tilingData_ = tilingData;
    bt_ = static_cast<uint32_t>(tilingData->bt);
    v_ = static_cast<uint32_t>(tilingData->v);
    h_ = static_cast<uint32_t>(tilingData->h);
    stripeRows_ = tilingData->stripeRows;
    stripeCnt_ = tilingData->stripeCnt;
    fwdMIdxCnt_ = tilingData->fwdMIdxCnt;
    fwdNIdxCnt_ = tilingData->fwdNIdxCnt;
    dgradBlockCnt_ = tilingData->dgradBlockCnt;
    wgradBlockCnt_ = tilingData->wgradBlockCnt;
    blockIdx_ = GetBlockIdx();  // AIV global core id (MIX: block_idx * ration + sub_idx)
    blockDim_ = tilingData->blockDim;
    // Task rotation stride = total AIV count, prevents duplicate execution when t >= blockDim
    const int64_t taskRation = GetTaskRation();
    // Guard against zero stride (t += 0 would loop forever)
    aivStride_ = blockDim_ * static_cast<uint32_t>(taskRation > 0 ? taskRation : 1);
    if (aivStride_ == 0) {
        aivStride_ = 1;
    }

    uGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TIn *>(userWorkspace));
    inputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TIn *>(input));
    weightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TIn *>(weight));
    dgradGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TIn *>(inputGradOut));
    wgradGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TIn *>(weightGradOut));
    // Logits double-buffer layout: [U | slot0 [R,V] FP32 | slot1 [R,V] FP32]
    logitsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(userWorkspace) +
        tilingData->wsUSize / static_cast<int64_t>(sizeof(float)));
    // Matmul objects are registered/Init'd by REGIST_MATMUL_OBJ at kernel entry, not here
}

template <typename TIn>
__aicore__ inline void FlcegGemmStage<TIn>::ProcessFwdWave(uint32_t wave)
{
    SetAtomicNone();
    const uint32_t s0 = wave * FLCEG_STRIPES_PER_WAVE;  
    const uint32_t s1 = s0 + 1;
    const bool hasS1 = s1 < stripeCnt_;
    // Tail stripe row count is derived at runtime as bt - (stripeCnt - 1) * stripeRows
    const uint32_t rows0 = (s0 == stripeCnt_ - 1) ?
        static_cast<uint32_t>(bt_ - (stripeCnt_ - 1) * stripeRows_) : stripeRows_;
    const uint32_t rows1 = hasS1 ?
        ((s1 == stripeCnt_ - 1) ? static_cast<uint32_t>(bt_ - (stripeCnt_ - 1) * stripeRows_) : stripeRows_) : 0;
    const uint32_t scM = static_cast<uint32_t>(tilingData_->fwdT.singleCoreM);
    const uint32_t scN = static_cast<uint32_t>(tilingData_->fwdT.singleCoreN);
    const int32_t fwdK = tilingData_->fwdT.Ka;  // K=H full length (never split)
    const uint32_t mCnt0 = (rows0 + scM - 1) / scM;
    const uint32_t mCnt1 = hasS1 ? (rows1 + scM - 1) / scM : 0;
    const uint32_t blocks0 = mCnt0 * fwdNIdxCnt_;
    const uint32_t totalBlocks = blocks0 + mCnt1 * fwdNIdxCnt_;

    // Fwd blocks of this wave rotate across all AIVs; each block = (stripe, mIdx, nIdx)
    for (uint32_t t = blockIdx_; t < totalBlocks; t += aivStride_) {
        uint32_t stripe;
        uint32_t mIdx;
        uint32_t nIdx;
        if (t < blocks0) {
            stripe = s0;
            mIdx = t / fwdNIdxCnt_;
            nIdx = t % fwdNIdxCnt_;
        } else {
            const uint32_t taskIdxInS1 = t - blocks0;
            stripe = s1;
            mIdx = taskIdxInS1 / fwdNIdxCnt_;
            nIdx = taskIdxInS1 % fwdNIdxCnt_;
        }
        const uint32_t rows = (stripe == s0) ? rows0 : rows1;
        const uint32_t rowInStripe = mIdx * scM;
        const uint32_t curM = (rowInStripe + scM <= rows) ? scM : (rows - rowInStripe);  
        const uint32_t colBase = nIdx * scN;
        const uint32_t curN = (colBase + scN <= v_) ? scN : (v_ - colBase);              
        const uint32_t slot = stripe & 1U;
        const int64_t slotBase = static_cast<int64_t>(slot) * stripeRows_ * v_;
        // A=input row block (base = input + (s*R + m0)*H); B=weight^T col block (base = weight + n0*H,
        // physical rows [n0, n0+curN)); C=logits slot [R,V] with row stride V (base = slot + m0*V + n0)
        fwdMm_.SetOrgShape(static_cast<int32_t>(rows), static_cast<int32_t>(v_), fwdK);
        fwdMm_.SetSingleShape(static_cast<int32_t>(curM), static_cast<int32_t>(curN), fwdK);
        fwdMm_.SetTensorA(inputGm_[(static_cast<int64_t>(stripe) * stripeRows_ + rowInStripe) * h_], false);
        fwdMm_.SetTensorB(weightGm_[static_cast<int64_t>(colBase) * h_], true);
        fwdMm_.IterateAll(
            logitsGm_[slotBase + static_cast<int64_t>(rowInStripe) * v_ + colBase], 0);
    }
}

template <typename TIn>
__aicore__ inline void FlcegGemmStage<TIn>::EndFwd()
{
    fwdMm_.End();
}

template <typename TIn>
__aicore__ inline void FlcegGemmStage<TIn>::ProcessDualGemm()
{
    SetAtomicNone();
    const uint32_t totalCnt = dgradBlockCnt_ + wgradBlockCnt_;
    if (totalCnt == 0) {
        return;
    }
    // Task mapping: union rotation across all AIVs (AIV i handles tasks i, i+aivStride_, ...)
    const uint32_t dgradMCnt = tilingData_->dgradMIdxCnt;
    const uint32_t dgradNCnt = tilingData_->dgradNIdxCnt;
    const uint32_t dgradScM = static_cast<uint32_t>(tilingData_->dgradT.singleCoreM);
    const uint32_t dgradScN = static_cast<uint32_t>(tilingData_->dgradT.singleCoreN);
    const int32_t dgradK = tilingData_->dgradT.Ka;

    const uint32_t wgradMCnt = tilingData_->wgradMIdxCnt;
    const uint32_t wgradNCnt = tilingData_->wgradNIdxCnt;
    const uint32_t wgradScM = static_cast<uint32_t>(tilingData_->wgradT.singleCoreM);
    const uint32_t wgradScN = static_cast<uint32_t>(tilingData_->wgradT.singleCoreN);
    const int32_t wgradK = tilingData_->wgradT.Ka;

    for (uint32_t t = blockIdx_; t < totalCnt; t += aivStride_) {
        if (t < dgradBlockCnt_) {
            // dgrad: inputGrad[M,N] = U[M,K=V] * weight[K=V,N]
            const uint32_t mIdx = t / dgradNCnt;
            const uint32_t nIdx = t % dgradNCnt;
            const uint32_t curM = (mIdx == dgradMCnt - 1) ? static_cast<uint32_t>(tilingData_->dgradTailM) : dgradScM;
            const uint32_t curN = (nIdx == dgradNCnt - 1) ? static_cast<uint32_t>(tilingData_->dgradTailN) : dgradScN;
            dgradMm_.SetOrgShape(static_cast<int32_t>(bt_), static_cast<int32_t>(h_), dgradK);
            dgradMm_.SetSingleShape(static_cast<int32_t>(curM), static_cast<int32_t>(curN), dgradK);
            dgradMm_.SetTensorA(uGm_[static_cast<int64_t>(mIdx) * dgradScM * v_], false);
            dgradMm_.SetTensorB(weightGm_[static_cast<int64_t>(nIdx) * dgradScN], false);
            dgradMm_.IterateAll(
                dgradGm_[static_cast<int64_t>(mIdx) * dgradScM * h_ + static_cast<int64_t>(nIdx) * dgradScN], 0);
        } else {
            // wgrad: weightGrad[M=V,N] = U^T[M,K=BT] * input[K=BT,N] (isTransposeA expresses the transpose)
            const uint32_t taskIdxInWgrad = t - dgradBlockCnt_;
            const uint32_t mIdx = taskIdxInWgrad / wgradNCnt;
            const uint32_t nIdx = taskIdxInWgrad % wgradNCnt;
            const uint32_t curM = (mIdx == wgradMCnt - 1) ? static_cast<uint32_t>(tilingData_->wgradTailM) : wgradScM;
            const uint32_t curN = (nIdx == wgradNCnt - 1) ? static_cast<uint32_t>(tilingData_->wgradTailN) : wgradScN;
            wgradMm_.SetOrgShape(static_cast<int32_t>(v_), static_cast<int32_t>(h_), wgradK);
            wgradMm_.SetSingleShape(static_cast<int32_t>(curM), static_cast<int32_t>(curN), wgradK);
            wgradMm_.SetTensorA(uGm_[static_cast<int64_t>(mIdx) * wgradScM], true);
            wgradMm_.SetTensorB(inputGm_[static_cast<int64_t>(nIdx) * wgradScN], false);
            wgradMm_.IterateAll(
                wgradGm_[static_cast<int64_t>(mIdx) * wgradScM * h_ + static_cast<int64_t>(nIdx) * wgradScN], 0);
        }
    }
    dgradMm_.End();
    wgradMm_.End();
    // Only the dual-GEMM writeback (fixpipe/MTE3) completion needs serialization here,
    // so use a fine-grained PIPE_MTE3 barrier instead of blocking the whole pipeline.
    PipeBarrier<PIPE_MTE3>();
}

}  // namespace NsFusedLinearCrossEntropyLossGrad

#endif  // FUSED_LINEAR_CROSS_ENTROPY_LOSS_GRAD_STAGE_GEMM_H
